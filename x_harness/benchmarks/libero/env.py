# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LIBERO episode runner: env, cameras, executing validated actions, success, video.

One LBEnv per task and condition (make_env) holds one LIBERO OffScreenRenderEnv of the task's suite under a LIBERO-PRO
condition (256 x 256 agentview and wrist camera observations with depth), built at its first Episode and reused:
every Episode seeds it (7), resets it (robosuite's hard reset builds a new MuJoCo model and data, so nothing below
keeps the sim across episodes), sets LIBERO init state SEED_MAP[task][seed] and runs 10 env steps of the dummy action
(arm still, gripper opening), not counted. A start depends on its init state only, not on what ran before it in the
process. At its first build LBEnv checks the task's instruction (tasks.tasks_for(condition)) against LIBERO's: the
benchmark task's language under std and swap, the BDDL file's under task.

Robot: Panda on a fixed mount, OSC_POSE controller (robosuite 1.4.1: delta position and axis-angle rotation in the
world frame, scaled by 0.05 m / 0.5 rad; the world's axes are the base's in every scene), 20 Hz. Budget = the task's
horizon (tasks.py) in env steps after the settling steps. Success = LIBERO's _check_success() after each env step (the
done flag of env.step); the episode ends at the first success, at "done", or when the budget is used up.

Action frame (contract.py, primitives.py): fixed for the episode; origin at the body robot0_base (= robot0_link0,
where the arm's first joint turns), x forward from the robot over the table, y to its left, z up (the base's yaw, 0 in
every LIBERO scene, about world z), metres.

Cameras: "front" = agentview (fixed across the table, facing the robot; fovy 45 deg), "hand" = robot0_eye_in_hand
(fovy 75 deg), 256 x 256, rendered on demand with depth and segmentation; MuJoCo renders bottom-up and images are
flipped upright. Depth is int16 mm, 0 on unknown pixels (beyond MAX_DEPTH_M or the far plane) and on the robot's own
pixels (segmentation restricted to the geoms of robot0_*, gripper0_* and mount0_* bodies; no object information). K
is the pinhole matrix of the camera; T_w2c is the 3x4 OpenCV world-to-camera transform with the action frame as
"world" (the camera geometry functions are copies of robosuite's camera_utils, which imports h5py). The policy's
images are the env's own camera observations of the last env step (vla_observation), and so are the video frames
(agentview, upright).
"""
import contextlib
import pathlib
import time

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from . import primitives as P
from .tasks import SEED_MAP, SUITE_SUFFIX, TASKS, tasks_for

CAMERA_RES = 256
CAMERAS = {"agentview": "front", "robot0_eye_in_hand": "hand"}
ROBOT_PREFIXES = ("robot0_", "gripper0_", "mount0_")
MAX_DEPTH_M = 20.0
ENV_SEED = 7                      # upstream openpi examples/libero/main.py
SETTLE_STEPS = 10                 # upstream num_steps_wait
DUMMY_ACTION = [0.0] * 6 + [-1.0]  # upstream LIBERO_DUMMY_ACTION
VLA_RES = 224                     # upstream resize_size


# ---- camera geometry (robosuite 1.4.1 camera_utils, copied) ---------------------------------------------------------
def camera_intrinsics(sim, name, height=CAMERA_RES, width=CAMERA_RES):
    fovy = sim.model.cam_fovy[sim.model.camera_name2id(name)]
    f = 0.5 * height / np.tan(fovy * np.pi / 360)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])


def camera_to_world(sim, name):
    """4x4 OpenCV camera (x right, y down, z forward) -> MuJoCo world."""
    cam_id = sim.model.camera_name2id(name)
    pose = np.eye(4)
    pose[:3, :3] = sim.data.cam_xmat[cam_id].reshape(3, 3)
    pose[:3, 3] = sim.data.cam_xpos[cam_id]
    return pose @ np.diag([1.0, -1.0, -1.0, 1.0])


def real_depth(sim, depth):
    extent = sim.model.stat.extent
    far, near = sim.model.vis.map.zfar * extent, sim.model.vis.map.znear * extent
    return near / (1.0 - depth * (1.0 - near / far))


class LBEnv:
    """make_env's object: the task, the LIBERO-PRO condition, hide_success, and the task's LIBERO env (built at the
    first Episode).

    With hide_success=True the success check never ends an episode; true_success_step is the first env step (of the
    current episode) at which the real check passed, for the caller's records only.
    """

    def __init__(self, task, hide_success=False, condition="std"):
        assert task in TASKS, task
        self.task, self.hide_success, self.condition = task, bool(hide_success), condition
        self.spec = tasks_for(condition)[task]
        self.language = self.spec["instruction"]
        self.suite_name = self.spec["suite"] + SUITE_SUFFIX[condition]
        self.raw, self.true_success_step, self.n_steps = None, None, 0

    def build(self):
        if self.raw is None:
            suite = benchmark.get_benchmark_dict()[self.suite_name]()
            task_id = self.spec["task_id"]
            bench = suite.get_task(task_id)
            self.bddl = str(pathlib.Path(get_libero_path("bddl_files")) / bench.problem_folder / bench.bddl_file)
            self.init_states = suite.get_task_init_states(task_id)
            self.raw = OffScreenRenderEnv(bddl_file_name=self.bddl, camera_heights=CAMERA_RES,
                                          camera_widths=CAMERA_RES, camera_depths=True)
            self.raw.seed(ENV_SEED)
            self.language = str(self.raw.language_instruction if self.condition in ("lan", "task") else bench.language)
            if self.language != self.spec["instruction"]:
                from x_harness.core.errors import InfrastructureError
                raise InfrastructureError(f"{self.task} ({self.suite_name}): LIBERO's instruction {self.language!r} "
                                          f"is not tasks.py's {self.spec['instruction']!r}")
        self.true_success_step, self.n_steps = None, 0
        return self.raw

    def close(self):
        if self.raw is not None:
            try:
                self.raw.close()
            except Exception:  # noqa: BLE001  (a renderer that is already gone)
                pass
            self.raw = None


def make_env(task, hide_success=False, condition="std"):
    return LBEnv(task, hide_success=hide_success, condition=condition)


def env_seed_of(task, seed):
    """The LIBERO init state index of a logical seed (tasks.SEED_MAP; KeyError for any other seed)."""
    return int(SEED_MAP[task][int(seed)])


def _base_frame(pos, mat):
    """4x4 world-from-action: origin at the base, rotation = the base's yaw about world z."""
    yaw = float(np.arctan2(mat[1, 0], mat[0, 0]))
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = pos
    return T, yaw


class Episode:
    def __init__(self, env, task, seed, video=False):
        assert isinstance(env, LBEnv) and env.task == task, (task, getattr(env, "task", None))
        self.env, self.task, self.seed = env, task, int(seed)
        self.env_seed = env_seed_of(task, self.seed)
        self.robot = TASKS[task]["robot"]
        self.budget = int(TASKS[task]["horizon"])
        self.raw = env.build()
        self.raw.seed(ENV_SEED)
        self.raw.reset()
        self.obs = self.raw.set_init_state(env.init_states[self.env_seed])
        for _ in range(SETTLE_STEPS):
            self.obs, _, _, _ = self.raw.step(list(DUMMY_ACTION))
        self.inner = self.raw.env
        self.sim = self.inner.sim  # after the reset: robosuite's hard reset built a new sim
        self.arm = self.inner.robots[0]
        m = self.sim.model
        base = m.body_name2id("robot0_base")
        self.T_wa, self.base_yaw = _base_frame(self.sim.data.body_xpos[base].copy(),
                                               self.sim.data.body_xmat[base].reshape(3, 3).copy())
        self.T_aw = np.linalg.inv(self.T_wa)
        self.robot_geoms = np.array(sorted(g for g in range(m.ngeom)
                                           if (m.body_id2name(int(m.geom_bodyid[g])) or "").startswith(ROBOT_PREFIXES)),
                                    dtype=np.int64)
        self.eef_site = int(self.arm.eef_site_id)
        self.finger_qpos = [int(a) for a in self.arm._ref_gripper_joint_pos_indexes]
        self.steps, self.success, self.success_step, self.done_called = 0, False, None, False
        self.gripper_cmd = 1.0 if P.gripper_opening(self.finger_values()) > P.GRASP_MAX else -1.0
        self._refusing = False
        self.vla = None  # primitives.VLAClient, made on the first policy action
        self.frames = [] if video else None
        self._frame()
        self.actions = []

    @property
    def instruction(self):
        """The episode's language instruction: LIBERO's own under the env's condition."""
        return self.env.language

    # frames --------------------------------------------------------------------------------------------------
    def to_action(self, p_world):
        return (self.T_aw[:3, :3] @ np.asarray(p_world, dtype=np.float64) + self.T_aw[:3, 3])

    def rot_to_action(self, R_world):
        return self.T_aw[:3, :3] @ np.asarray(R_world, dtype=np.float64)

    def origin_rot(self):
        """Rotation of the OSC input frame (the world frame, robosuite 1.4.1) in the action frame."""
        return self.T_aw[:3, :3].copy()

    def tcp_pose(self):
        """(xyz, R) of the TCP in the action frame; R columns = TCP axes (z approach, y finger-closing)."""
        d = self.sim.data
        p = self.to_action(d.site_xpos[self.eef_site])
        R = self.rot_to_action(d.site_xmat[self.eef_site].reshape(3, 3)) @ P.SITE_TO_TCP
        return p, R

    def finger_values(self):
        return [float(self.sim.data.qpos[a]) for a in self.finger_qpos]

    # observations ------------------------------------------------------------------------------------------
    def _render(self, cam, segmentation=False):
        rgb, z = self.sim.render(camera_name=cam, width=CAMERA_RES, height=CAMERA_RES, depth=True)
        out = {"rgb": np.ascontiguousarray(rgb[::-1]), "depth_m": real_depth(self.sim, z[::-1])}
        if segmentation:
            seg = self.sim.render(camera_name=cam, width=CAMERA_RES, height=CAMERA_RES, segmentation=True)
            out["seg"] = np.ascontiguousarray(seg[::-1])
        return out

    def camera(self, name="front", segmentation=False):
        """{"rgb", "depth" (int16 mm, 0 = unknown or robot), "K", "T_w2c" (3x4 OpenCV, action frame)}, copied."""
        cam = next(k for k, v in CAMERAS.items() if v == name)
        r = self._render(cam, segmentation=True)
        seg = r["seg"]
        robot = (seg[..., 0] == 5) & np.isin(seg[..., 1], self.robot_geoms)  # mjOBJ_GEOM = 5
        z = np.asarray(r["depth_m"], dtype=np.float64).reshape(CAMERA_RES, CAMERA_RES)
        far = float(self.sim.model.vis.map.zfar * self.sim.model.stat.extent)
        bad = ~np.isfinite(z) | (z <= 0) | (z >= min(MAX_DEPTH_M, 0.999 * far)) | robot
        depth = np.where(bad, 0.0, np.round(z * 1000.0)).astype(np.int16)
        K = np.asarray(camera_intrinsics(self.sim, cam), dtype=np.float64)
        T_ac = self.T_aw @ camera_to_world(self.sim, cam)
        T_ca = np.linalg.inv(T_ac)
        out = {"rgb": r["rgb"].astype(np.uint8), "depth": depth, "K": K, "T_w2c": T_ca[:3, :4].copy()}
        if segmentation:
            out["segmentation"] = seg
        return out

    def camera_names(self):
        return list(CAMERAS.values())

    def camera_xyz(self, cam):
        """A camera's centre in the action frame."""
        return self.to_action(self.sim.data.cam_xpos[self.sim.model.camera_name2id(cam)])

    def vla_observation(self):
        """The policy's inputs (as upstream openpi examples/libero/main.py): the env's agentview and wrist images of the last env step, rotated
        180 degrees and resized with padding to 224 (uint8), and the state eef_pos + axis-angle(eef_quat) +
        gripper_qpos (8 numbers)."""
        from openpi_client import image_tools

        def image(key):
            img = np.ascontiguousarray(self.obs[key][::-1, ::-1])
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, VLA_RES, VLA_RES))

        state = np.concatenate((self.obs["robot0_eef_pos"], P.quat2axisangle(self.obs["robot0_eef_quat"]),
                                self.obs["robot0_gripper_qpos"]))
        return {"agentview": image("agentview_image"), "wrist": image("robot0_eye_in_hand_image")}, state

    def tcp_state(self):
        p, R = self.tcp_pose()
        yaw, pitch, roll = P.tcp_angles(P.mat_to_quat(R))
        opening = P.gripper_opening(self.finger_values())
        return {"xyz": [round(float(v), 4) for v in p], "yaw_deg": round(yaw, 2), "pitch_deg": round(pitch, 2),
                "roll_deg": round(roll, 2), "gripper_opening_m": round(opening, 4),
                "holding": P.is_grasping(opening), "gripper_command": self.gripper_cmd}

    @property
    def control_hz(self):
        return float(self.inner.control_freq)

    @property
    def over(self):
        return self.success or self.done_called or self.steps >= self.budget

    def meta(self):
        m = self.sim.model
        return {"robot": self.robot, "cameras": self.camera_names(), "budget": self.budget,
                "control_hz": round(self.control_hz, 6), "horizon": int(TASKS[self.task]["horizon"]),
                "task": self.task, "cond": self.env.condition, "suite": self.env.suite_name, "task_id": TASKS[self.task]["task_id"],
                "bddl": pathlib.Path(self.env.bddl).name, "language": self.env.language, "env_seed": self.env_seed,
                "base_xyz_world": [round(float(v), 4) for v in self.T_wa[:3, 3]],
                "base_yaw_deg_world": round(float(np.degrees(self.base_yaw)), 3),
                "shoulder_xyz": [round(float(v), 4) for v in
                                 self.to_action(self.sim.data.body_xpos[m.body_name2id("robot0_link0")])],
                "shoulder_joint_xyz": [round(float(v), 4) for v in
                                       self.to_action(self.sim.data.body_xpos[m.body_name2id("robot0_link2")])],
                "front_camera_xyz": [round(float(v), 4) for v in self.camera_xyz("agentview")]}

    # execution ---------------------------------------------------------------------------------------------
    def _frame(self):
        if self.frames is not None:
            self.frames.append(np.ascontiguousarray(self.obs["agentview_image"][::-1]))

    @contextlib.contextmanager
    def refusing(self):
        """Every motion (contract.MOTIONS) fails as "unreachable" and the robot holds 1 env step."""
        before, self._refusing = self._refusing, True
        try:
            yield
        finally:
            self._refusing = before

    def step_env(self, row):
        """One env step with a 7-D action row (arm OSC delta, gripper)."""
        row = np.asarray(row, dtype=np.float64)
        assert row.shape == (P.ACTION_DIM,), row.shape
        self.obs, _, done, _ = self.raw.step(row.tolist())
        self.steps += 1
        self.env.n_steps = self.steps
        self._frame()
        if bool(done):
            if self.env.true_success_step is None:
                self.env.true_success_step = self.steps
            if not self.env.hide_success:
                self.success, self.success_step = True, self.steps

    def execute(self, action):
        """Run one validated action (contract.validate_action) to completion, success, or budget end."""
        started, step0 = time.monotonic(), self.steps
        if action["control"] == "done":
            self.done_called = True
            report = {"control": "done", "status": "done", "steps": 0}
        else:
            run = P.PrimitiveRun(self, action, self.gripper_cmd, refused=self._refusing)
            while not self.over:
                row = run.next_row()
                if row is None:
                    break
                self.step_env(row)
            self.gripper_cmd = run.gripper_cmd
            report = run.report()
        report.update(env_step=self.steps, success=self.success, wall_s=round(time.monotonic() - started, 2))
        self.actions.append({"action": action, "report": report, "start_step": step0})
        return report

    def summary(self):
        return {"task": self.task, "seed": self.seed, "robot": self.robot, "success": self.success,
                "success_step": self.success_step, "steps": self.steps, "budget": self.budget,
                "done_called": self.done_called, "n_actions": len(self.actions), "env_seed": self.env_seed,
                "cond": self.env.condition}

    def close(self):
        """Close the VLA websocket connection (the env stays with LiberoEnv until its next episode)."""
        if self.vla is not None:
            self.vla.close()
            self.vla = None

    def write_video(self, path, fps=20):
        if not self.frames:
            return None
        import imageio.v2 as imageio
        imageio.mimwrite(str(path), self.frames, fps=fps, macro_block_size=1)
        return str(path)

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

"""VLABench benchmark episode runner: env, cameras, executing validated actions, success, video.

The Episode interface of this package's simulator adapters on VLABench (dm_control / MuJoCo). One VBEnv per unit (make_env); every Episode builds a fresh VLABench env for its seed, exactly as VLABench's
own evaluator does (evaluation/evaluator/base.py: envs.load_env(task, episode_config=..., random_init=False,
eval=False, run_mode="eval"), whose load_env resets once, then env.reset() again), with deep copies of the global
configs where load_env updates them in place. The Python and NumPy global generators are seeded with the episode code
first (VLABench draws some choices from them).

Robot: VLABench's Franka (link0 at (0, -0.40, 0.78), facing +y), joint-position actuators, 9-D action (7 arm joints,
2 fingers). Control: one env step = 0.1 s (10 Hz). Budget = the task's max_episode_length (tasks.py). Success =
VLABench's: the env step's timestep.last() (the task's termination = its success conditions hold). The episode ends
at the first success, at "done", or at the budget; a simulator exception records ep.sim_error and raises
InfrastructureError (never scored as a policy failure).
dm_control marks the env for a reset after a last() timestep; we never step on after it.

Episodes: Episode takes a LOGICAL seed (tasks.TEST_SEEDS / TRAIN_SEEDS), maps it through tasks.SEED_MAP to an episode
code and builds episode_config(unit, code); any other seed is a KeyError. The instruction is the scene's VLABench
instruction (env.task.get_instruction() after the resets), frozen for the episode.

Action frame: VLABench's world frame (metres, z up, origin at the table centre on the floor); T_wa = identity.

Cameras: "front" = VLABench camera 2 (the task's forward-facing scene camera; pose and field of view per task),
"hand" = camera 3 (the wrist camera on link7), 256 x 256, rendered on demand. Depth is int16 mm, 0 on unknown pixels
(beyond MAX_DEPTH_M, the far plane, or out of int16 range) and on the robot's own pixels (MuJoCo segmentation
restricted to the robot's geoms; no object information). K is the pinhole matrix (VLABench's get_camera_matrix
intrinsics); T_w2c is the 3x4 OpenCV world-to-camera transform from cam_xpos / cam_xmat (MuJoCo cameras look along
-z with y up, so the OpenCV axes are cam_xmat @ diag(1, -1, -1)). The VLA sees cameras 2, 0 and 3 at 480 x 480, as
VLABench's evaluator renders them.
"""
import contextlib
import copy
import functools
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np

import VLABench.envs as VE
import VLABench.robots  # noqa: F401  (registers the robots)
import VLABench.tasks  # noqa: F401  (registers the tasks)
from VLABench.configs import name2config
from VLABench.envs.dm_env import LM4ManipDMEnv
from VLABench.utils.register import register

from x_harness.core.errors import InfrastructureError
from VLABench.utils.utils import euler_to_quaternion, find_key_by_value, quaternion_to_euler

from . import primitives as P
from .tasks import ALL_TASKS, SEED_MAP, TASKS

def _vlabench_root() -> Path:
    env_root = os.environ.get("VLABENCH_ROOT")
    return Path(env_root) if env_root else Path(VE.__file__).resolve().parents[1]
CAMERA_RES = 256
VLA_RES = 480
CAMERAS = {2: "front", 3: "hand"}
VLA_CAMERAS = {"image": 2, "second_image": 0, "wrist_image": 3}
FRAME_CAMERA = 2
MAX_DEPTH_M = 10.0
ROBOT = "franka"
RESET_WAIT_STEPS = 10
INSTRUCTION_MAX_CHARS = 400
CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])
VLA_BASE = np.array([0.0, -0.4, 0.78])   # VLABench's evaluator subtracts this constant from the state position


@functools.lru_cache(maxsize=None)
def track_episodes(track):
    return json.loads((_vlabench_root() / "configs" / "evaluation" / "tracks" / f"{track}.json").read_text())


def episode_config(unit, code):
    """The VLABench episode config of a code (tasks.py): variant 0 the track file's episode, 1 mirrored (x -> -x),
    2 the three flowers' xy cyclically permuted."""
    spec = ALL_TASKS[unit]
    variant, idx = divmod(int(code), 100)
    cfg = copy.deepcopy(track_episodes(spec["track"])[spec["vlab_task"]][idx])
    comps = cfg["task"]["components"]
    if variant == 1:
        assert spec["vlab_task"] == "insert_flower", unit
        for c in comps:
            if c["class"] == "Table":
                continue
            c["position"][0] = -float(c["position"][0])
            w, x, y, z = (float(v) for v in c["orientation"])
            c["orientation"] = [w, x, -y, -z]
    elif variant == 2:
        assert spec["vlab_task"] == "insert_flower", unit
        flowers = [c for c in comps if c["class"] == "CommonGraspedEntity"]
        assert len(flowers) == 3, [c["class"] for c in comps]
        xys = [list(c["position"][:2]) for c in flowers]
        for i, c in enumerate(flowers):
            c["position"][:2] = xys[(i + 1) % 3]
    else:
        assert variant == 0, code
    return cfg


def config_sha(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def load_vlab_env(task, cfg):
    """VLABench's envs.load_env(task, episode_config=cfg, random_init=False, eval=False, run_mode="eval") without its
    in-place updates of the global configs; it resets the env once, as load_env does."""
    series = find_key_by_value(name2config, task)
    tc = copy.deepcopy(VE.TASK_CONFIG["default"])
    tc.update(copy.deepcopy(VE.TASK_CONFIG.get(series, {})))
    robot_config = copy.deepcopy(VE.ROBOT_CONFIG[ROBOT])
    robot_config.update(copy.deepcopy(tc.get("robot", {})))
    robot = register.load_robot(ROBOT)(**robot_config)
    t = register.load_task(task)(task, robot, episode_config=copy.deepcopy(cfg), random_init=False, eval=False,
                                 run_mode="eval")
    env = LM4ManipDMEnv(task=t, time_limit=float("inf"), reset_wait_step=RESET_WAIT_STEPS)
    env.reset()
    return env


class VBEnv:
    """make_env's object: the unit, hide_success, and the VLABench env of the current Episode.

    With hide_success=True the success check never ends an episode; true_success_step is the first env step (of
    the current episode) at which the real check passed, for the caller's records only.
    """

    def __init__(self, task, hide_success=False):
        assert task in TASKS, task
        self.task, self.hide_success = task, bool(hide_success)
        self.raw, self.true_success_step, self.n_steps = None, None, 0

    def build(self, code):
        self.close()
        np.random.seed(int(code) % 2**32)
        random.seed(int(code))
        cfg = episode_config(self.task, code)
        self.raw = load_vlab_env(TASKS[self.task]["vlab_task"], cfg)
        self.raw.reset()           # the evaluator's second reset
        self.true_success_step, self.n_steps = None, 0
        return self.raw, cfg

    def close(self):
        if self.raw is not None:
            try:
                self.raw.close()
            except Exception:  # noqa: BLE001  (a renderer that is already gone)
                pass
            self.raw = None


def make_env(task, hide_success=False):
    return VBEnv(task, hide_success=hide_success)


def env_seed_of(task, seed):
    """The episode code of a logical seed (tasks.SEED_MAP; KeyError for any other seed)."""
    return int(SEED_MAP[task][int(seed)])


class _Data:
    """robosuite-style names (body_xpos / body_xmat / geom_xpos / geom_xmat) over a MuJoCo MjData."""

    def __init__(self, data):
        self._data = data

    @property
    def body_xpos(self):
        return self._data.xpos

    @property
    def body_xmat(self):
        return self._data.xmat

    def __getattr__(self, name):
        return getattr(self._data, name)


class _Sim:
    def __init__(self, physics):
        self.model = physics.model.ptr
        self.data = _Data(physics.data.ptr)


class Episode:
    def __init__(self, env, task, seed, video=False, raw_seed=False):
        """raw_seed=True (tests only): seed is the episode code itself, no mapping."""
        assert isinstance(env, VBEnv) and env.task == task, (task, getattr(env, "task", None))
        self.env, self.task, self.seed = env, task, int(seed)
        self.env_seed = self.seed if raw_seed else env_seed_of(task, self.seed)
        self.robot = TASKS[task]["robot"]
        self.budget = int(TASKS[task]["horizon"])
        self.raw, self.cfg = env.build(self.env_seed)
        self.ph = self.raw.physics
        self.sim = _Sim(self.ph)
        self.arm = self.raw.task.robot
        self.T_wa = np.eye(4)
        self.T_aw = np.eye(4)
        self.robot_geoms = np.array(sorted(int(g) for g in self.ph.bind(self.arm.mjcf_model.find_all("geom")).element_id),
                                    dtype=np.int64)
        self.site = self.arm.end_effector_site
        self.fingers = [self.arm.mjcf_model.find("joint", n) for n in ("finger_joint1", "finger_joint2")]
        model = self.ph.model
        assert int(model.ncam) == 4 and model.id2name(3, "camera").endswith("wrist_cam"), \
            [model.id2name(i, "camera") for i in range(int(model.ncam))]
        text = self.raw.task.get_instruction()
        assert isinstance(text, str) and text.strip() and len(text) <= INSTRUCTION_MAX_CHARS, text
        self._instruction = text.strip()
        self.q_target = np.asarray(self.arm.get_qpos(self.ph), dtype=np.float64).reshape(-1)[:7].copy()
        self.steps, self.success, self.success_step, self.done_called = 0, False, None, False
        self.sim_error = None
        self.gripper_cmd = 1.0 if P.gripper_opening(self.finger_values()) > P.GRASP_MAX else -1.0
        self._refusing = False
        self.vla = None  # primitives.VLAClient, made on the first policy action
        self.frames = [] if video else None
        self._frame()
        self.actions = []

    # frames --------------------------------------------------------------------------------------------------
    def to_action(self, p_world):
        return np.asarray(p_world, dtype=np.float64).copy()

    def rot_to_action(self, R_world):
        return np.asarray(R_world, dtype=np.float64).copy()

    def site_pose(self):
        b = self.ph.bind(self.site)
        return np.asarray(b.xpos, dtype=np.float64).copy(), np.asarray(b.xmat, dtype=np.float64).reshape(3, 3).copy()

    def tcp_pose(self):
        """(xyz, R) of the TCP in the action frame; R columns = TCP axes (z approach, y finger-closing)."""
        p, R = self.site_pose()
        R = R @ P.SITE_TO_TCP
        return p + P.TCP_OFFSET_M * R[:, 2], R

    def finger_values(self):
        return [float(np.asarray(self.ph.bind(j).qpos).reshape(-1)[0]) for j in self.fingers]

    def _ik(self, site_xyz, R):
        ok, q = self.arm.get_qpos_from_ee_pos(physics=self.ph, pos=np.asarray(site_xyz, dtype=np.float64),
                                              quat=np.asarray(P.mat_to_quat(R), dtype=np.float64))
        q = np.asarray(q, dtype=np.float64).reshape(-1)[:7]
        return q if q.shape == (7,) and np.isfinite(q).all() else None

    def arm_row(self, tcp_xyz, R, finger):
        """The 9-D row that sends the TCP toward (tcp_xyz, R): IK on the end_effector site (best effort, as
        VLABench's evaluator uses it); the last joint target is kept when IK returns no finite solution."""
        R = np.asarray(R, dtype=np.float64)
        q = self._ik(np.asarray(tcp_xyz, dtype=np.float64) - P.TCP_OFFSET_M * R[:, 2], R @ P.SITE_TO_TCP.T)
        if q is not None:
            self.q_target = q
        row = np.zeros(P.ACTION_DIM)
        row[P.ARM_DIMS], row[P.FINGER_DIMS] = self.q_target, float(finger)
        return row

    def vla_row(self, a):
        """A VLA action (VLABench's evaluator, ee mode): position relative to the robot base, euler angles, gripper
        (>= 0.1 open) -> IK on the end_effector site -> 9-D row."""
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        pos = a[:3] + np.asarray(self.raw.get_robot_frame_position(), dtype=np.float64)
        quat = np.asarray(euler_to_quaternion(*a[3:6]), dtype=np.float64)
        ok, q = self.arm.get_qpos_from_ee_pos(physics=self.ph, pos=pos, quat=quat)
        q = np.asarray(q, dtype=np.float64).reshape(-1)[:7]
        if q.shape == (7,) and np.isfinite(q).all():
            self.q_target = q
        row = np.zeros(P.ACTION_DIM)
        row[P.ARM_DIMS], row[P.FINGER_DIMS] = self.q_target, (P.FINGER_OPEN_M if a[6] >= 0.1 else 0.0)
        return row

    # observations ------------------------------------------------------------------------------------------
    def _render(self, cam_id, res=CAMERA_RES, depth=True, segmentation=False):
        out = {"rgb": np.ascontiguousarray(self.ph.render(height=res, width=res, camera_id=cam_id))}
        if depth:
            out["depth_m"] = np.asarray(self.ph.render(height=res, width=res, camera_id=cam_id, depth=True))
        if segmentation:
            seg = self.ph.render(height=res, width=res, camera_id=cam_id, segmentation=True)
            out["seg"] = np.ascontiguousarray(np.asarray(seg)[..., ::-1])   # dm_control: (id, type) -> (type, id)
        return out

    def camera_pose(self, cam_id):
        """(centre, R_wc OpenCV) of a camera in the action frame."""
        d = self.ph.data
        p = np.asarray(d.cam_xpos[cam_id], dtype=np.float64).copy()
        R = np.asarray(d.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3) @ CV_FROM_MJ
        return p, R

    def K_of(self, cam_id, res=CAMERA_RES):
        f = res / (2.0 * np.tan(np.radians(float(self.ph.model.cam_fovy[cam_id])) / 2.0))
        return np.array([[f, 0.0, res / 2.0], [0.0, f, res / 2.0], [0.0, 0.0, 1.0]])

    def camera(self, name="front", segmentation=False):
        """{"rgb", "depth" (int16 mm, 0 = unknown or robot), "K", "T_w2c" (3x4 OpenCV, action frame)}, copied."""
        cam = next(k for k, v in CAMERAS.items() if v == name)
        r = self._render(cam, depth=True, segmentation=True)
        seg = r["seg"]
        robot = (seg[..., 0] == 5) & np.isin(seg[..., 1], self.robot_geoms)  # mjOBJ_GEOM = 5
        z = np.asarray(r["depth_m"], dtype=np.float64).reshape(CAMERA_RES, CAMERA_RES)
        far = float(self.ph.model.vis.map.zfar * self.ph.model.stat.extent)
        bad = ~np.isfinite(z) | (z <= 0) | (z >= min(MAX_DEPTH_M, 0.999 * far)) | robot
        depth = np.where(bad, 0.0, np.round(z * 1000.0)).astype(np.int16)
        p, R = self.camera_pose(cam)
        T_w2c = np.concatenate([R.T, (-R.T @ p)[:, None]], axis=1)
        out = {"rgb": r["rgb"].astype(np.uint8), "depth": depth, "K": self.K_of(cam), "T_w2c": T_w2c}
        if segmentation:
            out["segmentation"] = seg
        return out

    def camera_names(self):
        return list(CAMERAS.values())

    def vla_observation(self):
        """The VLA's inputs as VLABench's evaluator builds them: cameras 2, 0, 3 at 480 x 480 and the 7-D state
        (end_effector position minus (0, -0.4, 0.78), its euler angles, VLABench's open flag, which is 1 when both
        fingers are below 0.035 m, as the checkpoints were trained)."""
        images = {k: self._render(c, res=VLA_RES, depth=False)["rgb"] for k, c in VLA_CAMERAS.items()}
        s = np.asarray(self.arm.get_ee_state(self.ph), dtype=np.float64).reshape(-1)
        state = np.concatenate([s[:3] - VLA_BASE, np.asarray(quaternion_to_euler(s[3:7]), dtype=np.float64),
                                s[-1:]])
        return images, state

    def tcp_state(self):
        p, R = self.tcp_pose()
        yaw, pitch, roll = P.tcp_angles(P.mat_to_quat(R))
        opening = P.gripper_opening(self.finger_values())
        return {"xyz": [round(float(v), 4) for v in p], "yaw_deg": round(yaw, 2), "pitch_deg": round(pitch, 2),
                "roll_deg": round(roll, 2), "gripper_opening_m": round(opening, 4),
                "holding": P.is_grasping(opening), "gripper_command": self.gripper_cmd}

    @property
    def instruction(self):
        """This episode's VLABench instruction (frozen after the resets)."""
        return self._instruction

    @property
    def control_hz(self):
        return float(round(1.0 / float(self.raw.control_timestep()), 6))

    @property
    def over(self):
        return self.success or self.done_called or self.steps >= self.budget or self.sim_error is not None

    def meta(self):
        cams = {}
        for cid, name in CAMERAS.items():
            p, _ = self.camera_pose(cid)
            cams[name] = {"xyz": [round(float(v), 4) for v in p],
                          "fovy_deg": round(float(self.ph.model.cam_fovy[cid]), 3)}
        link0 = np.asarray(self.raw.get_robot_frame_position(), dtype=np.float64)
        spec = TASKS[self.task]
        return {"robot": self.robot, "cameras": self.camera_names(), "budget": self.budget,
                "control_hz": round(self.control_hz, 6), "horizon": int(spec["horizon"]), "env_seed": self.env_seed,
                "track": spec["track"], "vlab_task": spec["vlab_task"], "cfg_sha256": config_sha(self.cfg),
                "instruction": self._instruction, "camera_poses": cams,
                "shoulder_xyz": [round(float(v), 4) for v in link0]}

    # execution ---------------------------------------------------------------------------------------------
    def _frame(self):
        if self.frames is not None:
            try:
                self.frames.append(self._render(FRAME_CAMERA, depth=False)["rgb"])
            except Exception:  # noqa: BLE001  (video only)
                pass

    @contextlib.contextmanager
    def refusing(self):
        """Every motion (contract.MOTIONS) fails as "unreachable" and the robot holds 1 env step."""
        before, self._refusing = self._refusing, True
        try:
            yield
        finally:
            self._refusing = before

    def step_env(self, row):
        """One env step with a 9-D row; a simulator exception raises InfrastructureError."""
        row = np.asarray(row, dtype=np.float64).reshape(-1).copy()
        assert row.shape == (P.ACTION_DIM,), row.shape
        try:
            ts = self.raw.step(row)
        except Exception as exc:  # noqa: BLE001  (MuJoCo instability: never scored as a program failure)
            self.sim_error = f"{type(exc).__name__}: {exc}"[:300]
            raise InfrastructureError(f"vlabench: simulator failed during step: {self.sim_error}") from exc
        self.raw._reset_next_step = False   # composer: never reset on the next step
        self.steps += 1
        self.env.n_steps = self.steps
        self._frame()
        if ts.last():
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
        if self.sim_error is not None:
            report["sim_error"] = self.sim_error
        self.actions.append({"action": action, "report": report, "start_step": step0})
        return report

    def summary(self):
        return {"task": self.task, "seed": self.seed, "robot": self.robot, "success": self.success,
                "success_step": self.success_step, "steps": self.steps, "budget": self.budget,
                "done_called": self.done_called, "n_actions": len(self.actions), "env_seed": self.env_seed,
                "sim_error": self.sim_error}

    def write_video(self, path, fps=10):
        if not self.frames:
            return None
        import imageio.v2 as imageio
        imageio.mimwrite(str(path), self.frames, fps=fps, macro_block_size=1)
        return str(path)

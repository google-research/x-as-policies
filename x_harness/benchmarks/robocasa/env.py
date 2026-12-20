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

"""RoboCasa365 episode runner: env, cameras, executing validated actions, success, video.

One RCEnv per task (make_env); every Episode builds a fresh robosuite env for its seed, so a seed gives the same
scene whatever ran before it in the process. Determinism fix: robocasa/models/fixtures/counter.py dedupes the
candidate counter tops with list(set(...)) over XML elements, an order that follows memory addresses; importing this
module replaces that `set` (in counter.py's namespace only) by an order-preserving dedupe before any env is built.
The robocasa source stays unmodified.

Robot: PandaOmron, HYBRID_MOBILE_BASE composite controller, arm OSC_POSE (delta, in the frame of the site
robot0_right_center, which has the mobile base's orientation); base and torso actions zero and base_mode -1 on every
step (the base stays fixed). 20 Hz control. Split "target" (layout/style pairs 1..10). Budget = the task's registry
horizon. Success = the env's _check_success() after each env step; the episode ends at the first success, at "done",
or when the budget is used up.

Seeds: Episode takes a LOGICAL seed (tasks.TEST_SEEDS / TRAIN_SEEDS) and builds the env with the env seed
SEED_MAP[task][seed] (tasks.py, per-seed reach rule); any other seed is a KeyError. After reset the
layout's reach is measured again (reach.measure, privileged, not shown to programs): Episode.reach_max_m is its
largest shoulder-to-target xy distance, and a layout beyond reach.REACH_M raises InfrastructureError (resets are
deterministic, so this never fires unless the env changed). Episode.env_seed is the env seed used; summary() carries
both.

Action frame (contract.py, primitives.py): fixed at the episode's start; origin on the floor (z = 0) below the
centre of the body mobilebase0_base, x forward from the robot (the base's x axis), y to its left, z up, metres.

Cameras: "base" = robot0_agentview_left (fovy 60 deg), "hand" = robot0_eye_in_hand (fovy 75 deg), 256 x 256, rendered
on demand (use_camera_obs off, so env steps do not render). MuJoCo renders bottom-up; images are flipped upright.
Depth is int16 mm, 0 on unknown pixels (beyond MAX_DEPTH_M, the far plane, or out of int16 range) and on the
robot's own pixels (robosuite segmentation restricted to the geoms of robot0_*, gripper0_* and mobilebase0_* bodies;
no object information). K is the pinhole matrix of the camera; T_w2c is the 3x4 OpenCV world-to-camera transform
with the action frame as "world". robot0_agentview_right is rendered only for the policy.
"""
import contextlib
import random
import time

import numpy as np

import robocasa  # noqa: F401  (registers the kitchen envs)
import robocasa.models.fixtures.counter as _counter
import robosuite
from robosuite.controllers import load_composite_controller_config
from robosuite.utils import camera_utils as CU

from . import primitives as P
from . import reach as RCH
from .tasks import SEED_MAP, TASKS


def _ordered_unique(items):
    """counter.py's `list(set(valid_geoms))` becomes list(dict.fromkeys(valid_geoms)), first-seen order."""
    return dict.fromkeys(items)


_counter.set = _ordered_unique  # shadows the builtin in counter.py only

CAMERA_RES = 256
CAMERAS = {"robot0_agentview_left": "base", "robot0_eye_in_hand": "hand"}
VLA_CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
ROBOT_PREFIXES = ("robot0_", "gripper0_", "mobilebase0_")
MAX_DEPTH_M = 20.0
SPLIT = "target"
ROBOT = "PandaOmron"
SETTLE_MAX_STEPS, SETTLE_TOL_M = 40, 0.0002  # Episode._settle_gripper


def build_robosuite_env(task, seed):
    """robocasa.utils.env_utils.create_env(split="target") with use_camera_obs off (cameras render on demand)."""
    return robosuite.make(
        env_name=task, robots=ROBOT, controller_configs=load_composite_controller_config(controller=None, robot=ROBOT),
        camera_names=list(VLA_CAMERAS), camera_widths=CAMERA_RES, camera_heights=CAMERA_RES,
        has_renderer=False, has_offscreen_renderer=True, ignore_done=True, use_object_obs=True,
        use_camera_obs=False, camera_depths=False, seed=int(seed), obj_instance_split="target",
        generative_textures=None, randomize_cameras=False,
        layout_and_style_ids=list(zip(range(1, 11), range(1, 11))), layout_ids=None, style_ids=None,
        translucent_robot=False)


class RCEnv:
    """make_env's object: the task, hide_success, and the robosuite env of the current Episode.

    With hide_success=True the success check never ends an episode; true_success_step is the first env step (of
    the current episode) at which the real check passed, for the caller's records only.
    """

    def __init__(self, task, hide_success=False, allow_mobile_base=False):
        assert task in TASKS, task
        self.task, self.hide_success = task, bool(hide_success)
        self.allow_mobile_base = bool(allow_mobile_base)
        self.raw, self.true_success_step, self.n_steps = None, None, 0

    def build(self, seed):
        self.close()
        np.random.seed(int(seed) % 2**32)  # robocasa draws debug colours from the global generators
        random.seed(int(seed))
        self.raw = build_robosuite_env(self.task, seed)
        self.true_success_step, self.n_steps = None, 0
        return self.raw

    def close(self):
        if self.raw is not None:
            try:
                self.raw.close()
            except Exception:  # noqa: BLE001  (a renderer that is already gone)
                pass
            self.raw = None


def make_env(task, hide_success=False, allow_mobile_base=False):
    """Build an RCEnv. allow_mobile_base=True (opt-in, not verified by CPU CI) lets policy actions pass
    base [7:10], torso [10] and base_mode [11] through to robosuite instead of locking the base fixed."""
    return RCEnv(task, hide_success=hide_success, allow_mobile_base=allow_mobile_base)


def env_seed_of(task, seed):
    """The RoboCasa env seed of a logical seed (tasks.SEED_MAP; KeyError for any other seed)."""
    return int(SEED_MAP[task][int(seed)])


def _yaw_frame(pos, mat):
    """4x4 world-from-action: origin (x, y, 0) of the base, rotation = the base's yaw about world z."""
    yaw = float(np.arctan2(mat[1, 0], mat[0, 0]))
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:2, 3] = pos[:2]
    return T, yaw


class Episode:
    def __init__(self, env, task, seed, video=False, raw_seed=False, allow_mobile_base=None):
        """raw_seed=True (tests only: the reach screen): seed is the env seed itself, no mapping
        and no reach guard. allow_mobile_base: overrides env.allow_mobile_base when set (opt-in)."""
        assert isinstance(env, RCEnv) and env.task == task, (task, getattr(env, "task", None))
        self.env, self.task, self.seed = env, task, int(seed)
        self.allow_mobile_base = bool(env.allow_mobile_base if allow_mobile_base is None else allow_mobile_base)
        self.env_seed = self.seed if raw_seed else env_seed_of(task, self.seed)
        self.robot = TASKS[task]["robot"]
        self.budget = int(TASKS[task]["horizon"])
        self.raw = env.build(self.env_seed)
        self.raw.reset()
        self.sim = self.raw.sim
        self.arm = self.raw.robots[0]
        m = self.sim.model
        base = m.body_name2id("mobilebase0_base")
        self.T_wa, self.base_yaw = _yaw_frame(self.sim.data.body_xpos[base].copy(),
                                              self.sim.data.body_xmat[base].reshape(3, 3).copy())
        self.T_aw = np.linalg.inv(self.T_wa)
        self.robot_geoms = np.array(sorted(g for g in range(m.ngeom)
                                           if (m.body_id2name(int(m.geom_bodyid[g])) or "").startswith(ROBOT_PREFIXES)),
                                    dtype=np.int64)
        self.eef_site = int(self.arm.eef_site_id["right"])
        self.finger_qpos = [m.get_joint_qpos_addr(n) for n in self.arm.gripper_joints["right"]]
        self.origin_site = m.site_name2id("robot0_right_center")
        self.reach = RCH.measure(self)
        self.reach_max_m = self.reach["max_dist"]
        if not raw_seed and not TASKS[task].get("mobile_base") and (self.reach_max_m is None or self.reach_max_m > RCH.REACH_M):
            from x_harness.core.errors import InfrastructureError
            raise InfrastructureError(
                f"{task} logical seed {self.seed} (env seed {self.env_seed}): layout out of reach, "
                f"{self.reach['far']} at {self.reach_max_m} m > {RCH.REACH_M} m (reset not deterministic?)")
        self._settle_gripper()
        self.steps, self.success, self.success_step, self.done_called = 0, False, None, False
        self.gripper_cmd = 1.0 if P.gripper_opening(self.finger_values()) > P.GRASP_MAX else -1.0
        self._refusing = False
        self.vla = None  # primitives.VLAClient, made on the first policy action
        self.frames = [] if video else None
        self._frame()
        self.actions = []

    def _settle_gripper(self):
        """Reset leaves the fingers half open (0.041 m) and moving: before step 0, open them with the arm held
        (zero OSC delta) until they stop, at most SETTLE_MAX_STEPS uncounted env steps, so the first action starts
        from rest (a hold is no progress)."""
        row = np.zeros(P.ACTION_DIM)
        row[P.GRIPPER_DIM] = -1.0  # robosuite: -1 opens
        row[P.MODE_DIM] = -1.0
        prev = P.gripper_opening(self.finger_values())
        for _ in range(SETTLE_MAX_STEPS):
            self.raw.step(row)
            now = P.gripper_opening(self.finger_values())
            if abs(now - prev) < SETTLE_TOL_M:
                break
            prev = now

    # frames --------------------------------------------------------------------------------------------------
    def to_action(self, p_world):
        return (self.T_aw[:3, :3] @ np.asarray(p_world, dtype=np.float64) + self.T_aw[:3, 3])

    def rot_to_action(self, R_world):
        return self.T_aw[:3, :3] @ np.asarray(R_world, dtype=np.float64)

    def origin_rot(self):
        """Rotation of the OSC input frame (robot0_right_center) in the action frame."""
        return self.rot_to_action(self.sim.data.site_xmat[self.origin_site].reshape(3, 3))

    def tcp_pose(self):
        """(xyz, R) of the TCP in the action frame; R columns = TCP axes (z approach, y finger-closing)."""
        d = self.sim.data
        p = self.to_action(d.site_xpos[self.eef_site])
        R = self.rot_to_action(d.site_xmat[self.eef_site].reshape(3, 3)) @ P.SITE_TO_TCP
        return p, R

    def finger_values(self):
        return [float(self.sim.data.qpos[a]) for a in self.finger_qpos]

    # observations ------------------------------------------------------------------------------------------
    def _render(self, cam, depth=True, segmentation=False):
        out = {}
        if depth:
            rgb, z = self.sim.render(camera_name=cam, width=CAMERA_RES, height=CAMERA_RES, depth=True)
            out["rgb"], out["depth_m"] = np.ascontiguousarray(rgb[::-1]), CU.get_real_depth_map(self.sim, z[::-1])
        else:
            out["rgb"] = np.ascontiguousarray(
                self.sim.render(camera_name=cam, width=CAMERA_RES, height=CAMERA_RES, depth=False)[::-1])
        if segmentation:
            seg = self.sim.render(camera_name=cam, width=CAMERA_RES, height=CAMERA_RES, segmentation=True)
            out["seg"] = np.ascontiguousarray(seg[::-1])
        return out

    def camera(self, name="base", segmentation=False):
        """{"rgb", "depth" (int16 mm, 0 = unknown or robot), "K", "T_w2c" (3x4 OpenCV, action frame)}, copied."""
        cam = next(k for k, v in CAMERAS.items() if v == name)
        r = self._render(cam, depth=True, segmentation=True)
        seg = r["seg"]
        robot = (seg[..., 0] == 5) & np.isin(seg[..., 1], self.robot_geoms)  # mjOBJ_GEOM = 5
        z = np.asarray(r["depth_m"], dtype=np.float64).reshape(CAMERA_RES, CAMERA_RES)
        far = float(self.sim.model.vis.map.zfar * self.sim.model.stat.extent)
        bad = ~np.isfinite(z) | (z <= 0) | (z >= min(MAX_DEPTH_M, 0.999 * far)) | robot
        depth = np.where(bad, 0.0, np.round(z * 1000.0)).astype(np.int16)
        K = np.asarray(CU.get_camera_intrinsic_matrix(self.sim, cam, CAMERA_RES, CAMERA_RES), dtype=np.float64)
        T_wc = np.asarray(CU.get_camera_extrinsic_matrix(self.sim, cam), dtype=np.float64)  # cam -> world, OpenCV
        T_ac = self.T_aw @ T_wc
        T_ca = np.linalg.inv(T_ac)
        out = {"rgb": r["rgb"].astype(np.uint8), "depth": depth, "K": K, "T_w2c": T_ca[:3, :4].copy()}
        if segmentation:
            out["segmentation"] = seg
        return out

    def camera_names(self):
        return list(CAMERAS.values())

    def vla_observation(self):
        """The VLA's inputs: its three trained cameras (upright uint8) and the robot's own state vector pieces."""
        obs = self.raw._get_observations(force_update=True)
        images = {cam: self._render(cam, depth=False)["rgb"] for cam in VLA_CAMERAS}
        state = {k: np.asarray(obs[k], dtype=np.float64) for k in
                 ("robot0_base_to_eef_pos", "robot0_base_to_eef_quat", "robot0_base_pos", "robot0_base_quat",
                  "robot0_gripper_qpos")}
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
        """This episode's RoboCasa language instruction (ep_meta["lang"]), else the task's generic one."""
        lang = str(self.raw.get_ep_meta().get("lang", "") or "").strip()
        return lang or TASKS[self.task]["instruction"]

    @property
    def control_hz(self):
        return float(self.raw.control_freq)

    @property
    def over(self):
        return self.success or self.done_called or self.steps >= self.budget

    def meta(self):
        ep_meta = self.raw.get_ep_meta()
        return {"robot": self.robot, "cameras": self.camera_names(), "budget": self.budget,
                "control_hz": round(self.control_hz, 6), "horizon": int(TASKS[self.task]["horizon"]),
                "split": SPLIT, "env_seed": self.env_seed, "reach_max_m": self.reach_max_m,
                "layout_id": int(ep_meta.get("layout_id", -1)),
                "style_id": int(ep_meta.get("style_id", -1)), "lang": str(ep_meta.get("lang", "")),
                "base_xyz_world": [round(float(v), 4) for v in self.T_wa[:3, 3]],
                "base_yaw_deg_world": round(float(np.degrees(self.base_yaw)), 3),
                "shoulder_xyz": [round(float(v), 4) for v in
                                 self.to_action(self.sim.data.body_xpos[self.sim.model.body_name2id("robot0_link0")])]}

    # execution ---------------------------------------------------------------------------------------------
    def _frame(self):
        if self.frames is not None:
            self.frames.append(self._render("robot0_agentview_left", depth=False)["rgb"])

    @contextlib.contextmanager
    def refusing(self):
        """Every motion (contract.MOTIONS) fails as "unreachable" and the robot holds 1 env step."""
        before, self._refusing = self._refusing, True
        try:
            yield
        finally:
            self._refusing = before

    def step_env(self, row):
        """One env step with a 12-D action row (base, torso zero and base_mode -1 unless allow_mobile_base=True)."""
        row = np.asarray(row, dtype=np.float64).copy()
        if self.allow_mobile_base:
            row[P.BASE_DIMS] = np.clip(row[P.BASE_DIMS], -1.0, 1.0)
            row[P.TORSO_DIM] = float(np.clip(row[P.TORSO_DIM], -1.0, 1.0))
            row[P.MODE_DIM] = 1.0 if row[P.MODE_DIM] > 0 else -1.0
        else:
            row[P.BASE_DIMS] = 0.0
            row[P.TORSO_DIM] = 0.0
            row[P.MODE_DIM] = -1.0
        self.raw.step(row)
        self.steps += 1
        self.env.n_steps = self.steps
        self._frame()
        if bool(self.raw._check_success()):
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
                "reach_max_m": self.reach_max_m}

    def write_video(self, path, fps=20):
        if not self.frames:
            return None
        import imageio.v2 as imageio
        imageio.mimwrite(str(path), self.frames, fps=fps, macro_block_size=1)
        return str(path)

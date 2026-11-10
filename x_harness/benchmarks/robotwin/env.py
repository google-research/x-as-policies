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

"""E8 RoboTwin 2.0 episode runner: env, cameras, executing validated actions, success, video.

The rc runner (tracks/rc/sim/env.py) for RoboTwin 2.0 (SAPIEN 3), task config demo_clean, embodiment aloha-agilex
(two 6-joint arms with parallel grippers on a fixed base). One RTEnv per task (make_env) holds one RoboTwin task
object; every Episode rebuilds its scene with setup_demo(seed=SEED_MAP[task][s], is_test=True) as RoboTwin's eval does
(the previous scene is closed first, RoboTwin's cache cleared every CLEAR_CACHE_EVERY episodes as the eval's
clear_cache_freq). RoboTwin opens files relative to its checkout, so building runs inside rtbase.in_robotwin().

Steps: one step = one RoboTwin take_action(row, "qpos") call with a 14-D row [left arm 6 joint targets, left gripper
(0 closed .. 1 open), right arm 6, right gripper] (primitives.py). Budget = the task's eval step_lim (tasks.py), which
take_action enforces as well. control_hz = 1 / FRAME_DT, FRAME_DT = 0.06 s, the demo frame interval of demo_clean
(save_freq 15 physics steps of 1/250 s); a take_action call itself runs at least the TOPP time of its move, and 0.2 s
when an arm holds still (primitives.py). Success = RoboTwin's check_success: take_action checks it after every
physics step and stops at the first success (eval_success), and the runner checks it again after every call. The
episode ends at the first success unless hide_success, at "done", or when the budget is used up. With hide_success
the runner clears eval_success after recording the step, so take_action keeps going.

Action frame: RoboTwin's world frame, metres, fixed: x to the robot's right (from the left arm towards the right
arm), y forward (away from the robot, across the table), z up, origin on the floor below the table's centre. The
table top is at z = 0.74 + the scene's table_z_bias (0 in demo_clean except where a task lowers the table; meta()
reports it per episode; 0.64 in place_dual_shoes). The arm bases (each arm's first joint) are reported by meta()
("arm_base_xyz"; measured (-0.30, -0.42, 0.84) and (0.31, -0.42, 0.84)). A wall stands behind the table (y >= 0.40).

Cameras (programs): "head" = head_camera (fixed, above and behind the robot, looking down at the table), "left_wrist"
and "right_wrist" = the wrist cameras on the arms, 320 x 240 (RoboTwin's D435 setting), rendered on demand with
RoboTwin's renderer. rgb uint8. depth int16 mm: the Position picture's -z (the distance along the optical axis), 0 on
pixels without geometry, beyond MAX_DEPTH_M, and on the robot's own pixels (raw actor ids of the Segmentation picture,
[..., 1], matched against the per_scene_id of every link of the robot: no object information). K is the camera's
OpenCV intrinsic matrix (pixel centres at +0.5: column c spans [c, c + 1)), T_w2c its 3x4 OpenCV world-to-camera
transform. The VLA gets the three cameras at the same size and the robot's joint_action vector (vla_observation).
"""
import contextlib
import io
import time

import numpy as np

from . import primitives as P
from . import rtbase as B
from .tasks import INSTRUCTIONS, SEED_MAP, TASK_CONFIG, TASKS

CAMERAS = {"head_camera": "head", "left_camera": "left_wrist", "right_camera": "right_wrist"}
VLA_CAMERAS = {"head_camera": "cam_high", "left_camera": "cam_left_wrist", "right_camera": "cam_right_wrist"}
IMAGE_HW = (240, 320)
MAX_DEPTH_M = 5.0
TABLE_HEIGHT = 0.74
CLEAR_CACHE_EVERY = 5
FINGER_JOINTS = {"left": ("fl_joint7", "fl_joint8"), "right": ("fr_joint7", "fr_joint8")}
BASE_JOINTS = {"left": "fl_joint1", "right": "fr_joint1"}
ROBOT = "aloha_agilex"


class RTEnv:
    """make_env's object: the task, hide_success, and the RoboTwin task object of the current Episode.

    With hide_success=True the success check never ends an episode; true_success_step is the first step (of the
    current episode) at which the real check passed, for our records only.
    """

    def __init__(self, task, hide_success=False):
        assert task in TASKS, task
        self.task, self.hide_success = task, bool(hide_success)
        self.args = B.load_args(task, depth=False)
        self.raw = None
        self.built, self.open = 0, False
        self.true_success_step, self.n_steps = None, 0

    def build(self, env_seed):
        from avo_vla.harness.contracts import InfrastructureError
        self.close()
        if self.raw is None:
            self.raw = B.make_task(self.task)
        try:
            with B.in_robotwin(), contextlib.redirect_stdout(io.StringIO()):
                self.raw.setup_demo(now_ep_num=self.built, seed=int(env_seed), is_test=True, **self.args)
        except Exception as exc:  # noqa: BLE001  (a frozen seed that does not build is an infrastructure fault)
            raise InfrastructureError(f"RoboTwin setup_demo({self.task}, seed {env_seed}) failed: {exc!r}") from exc
        self.built += 1
        self.open = True
        self.true_success_step, self.n_steps = None, 0
        return self.raw

    def close(self):
        if self.raw is not None and self.open:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.raw.close_env(clear_cache=self.built % CLEAR_CACHE_EVERY == 0)
            except Exception:  # noqa: BLE001  (a scene that is already gone)
                pass
            self.open = False


def make_env(task, hide_success=False):
    return RTEnv(task, hide_success=hide_success)


class Episode:
    def __init__(self, env, task, seed, video=False):
        assert isinstance(env, RTEnv) and env.task == task, (task, getattr(env, "task", None))
        self.env, self.task, self.seed = env, task, int(seed)
        self.env_seed = int(SEED_MAP[task][self.seed])
        self.robot = TASKS[task]["robot"]
        self.budget = int(TASKS[task]["budget"])
        self.raw = env.build(self.env_seed)
        assert self.raw.step_lim == self.budget, (self.raw.step_lim, self.budget)
        self.R = self.raw.robot
        self.cams = {"left_camera": self.raw.cameras.left_camera, "right_camera": self.raw.cameras.right_camera}
        self.cams.update(dict(zip(self.raw.cameras.static_camera_name, self.raw.cameras.static_camera_list)))
        art = self.R.left_entity
        names = [j.get_name() for j in art.get_active_joints()]
        self.finger_idx = {a: [names.index(n) for n in FINGER_JOINTS[a]] for a in P.ARMS}
        ids = set()
        for ent in (self.R.left_entity, self.R.right_entity):
            ids.update(int(link.entity.per_scene_id) for link in ent.get_links())
        self.robot_ids = np.array(sorted(ids), dtype=np.int64)
        self.steps, self.success, self.success_step, self.done_called = 0, False, None, False
        self.gripper_cmd = {a: P.gripper_from_rt(v) for a, v in
                            zip(P.ARMS, (self.R.get_left_gripper_val(), self.R.get_right_gripper_val()))}
        self._refusing = False
        self.vla = None  # primitives.VLAClient, made on the first policy action
        self.frames = [] if video else None
        self._frame()
        self.actions = []

    # robot state ---------------------------------------------------------------------------------------------
    def tcp_pose(self, arm):
        """(xyz, R) of the arm's TCP in the action frame; R columns = TCP axes (z approach, y finger-closing)."""
        p = np.asarray(getattr(self.R, f"get_{arm}_tcp_pose")(), dtype=np.float64)
        return p[:3].copy(), P.quat_to_mat(p[3:]) @ P.RT_TO_TCP

    def opening(self, arm):
        """Finger opening in metres: the sum of the arm's two finger joints (0.089 open, 0 closed on nothing)."""
        q = self.R.left_entity.get_qpos()
        return float(sum(abs(float(q[i])) for i in self.finger_idx[arm]))

    def targets(self):
        """The current 14-D row: both arms' joint drive targets and gripper values (RoboTwin's joint_action)."""
        return np.asarray(self.R.get_left_arm_jointState() + self.R.get_right_arm_jointState(), dtype=np.float64)

    def plan(self, arm, xyz, R_tcp):
        """CuRobo joint path (N x 6 at 1/250 s) moving the arm's TCP to (xyz, R_tcp), or None when planning fails."""
        R_rt = np.asarray(R_tcp, dtype=np.float64) @ P.RT_TO_TCP.T
        p_ee = np.asarray(xyz, dtype=np.float64) - R_rt[:, 0] * P.TCP_OFFSET
        with contextlib.redirect_stdout(io.StringIO()):
            res = getattr(self.R, f"{arm}_plan_path")(list(p_ee) + list(P.mat_to_quat(R_rt)))
        if res.get("status") != "Success" or len(res.get("position", [])) == 0:
            return None
        return np.asarray(res["position"], dtype=np.float64)

    # observations ------------------------------------------------------------------------------------------
    def _pictures(self, cam_key, depth=True):
        cam = self.cams[cam_key]
        self.raw._update_render()
        cam.take_picture()
        rgba = np.asarray(cam.get_picture("Color"))
        out = {"rgb": np.ascontiguousarray((rgba[..., :3] * 255).clip(0, 255).astype(np.uint8))}
        if depth:
            pos = np.asarray(cam.get_picture("Position"))
            seg = np.asarray(cam.get_picture("Segmentation"))
            out["depth_m"], out["alpha"], out["seg"] = -pos[..., 2].astype(np.float64), rgba[..., 3], seg
        return out

    def camera(self, name="head", segmentation=False):
        """{"rgb", "depth" (int16 mm, 0 = unknown or robot), "K", "T_w2c" (3x4 OpenCV, action frame)}, copied."""
        key = next(k for k, v in CAMERAS.items() if v == name)
        r = self._pictures(key, depth=True)
        z = r["depth_m"]
        robot = np.isin(r["seg"][..., 1].astype(np.int64), self.robot_ids)
        bad = ~np.isfinite(z) | (z <= 0) | (z >= MAX_DEPTH_M) | (r["alpha"] <= 0) | robot
        depth = np.where(bad, 0.0, np.round(z * 1000.0)).astype(np.int16)
        cam = self.cams[key]
        K = np.asarray(cam.get_intrinsic_matrix(), dtype=np.float64)
        T = np.asarray(cam.get_extrinsic_matrix(), dtype=np.float64)[:3, :4]
        out = {"rgb": r["rgb"], "depth": depth, "K": K.copy(), "T_w2c": T.copy()}
        if segmentation:
            out["segmentation"] = r["seg"]
        return out

    def camera_names(self):
        return list(CAMERAS.values())

    def vla_observation(self):
        """The VLA's inputs: its three trained cameras (upright uint8, 240 x 320) and the joint_action vector."""
        images = {VLA_CAMERAS[k]: self._pictures(k, depth=False)["rgb"] for k in VLA_CAMERAS}
        return images, self.targets()

    def tcp_state(self):
        out = {}
        for arm in P.ARMS:
            p, R = self.tcp_pose(arm)
            yaw, pitch, roll = P.tcp_angles(P.mat_to_quat(R))
            opening = self.opening(arm)
            out[arm] = {"xyz": [round(float(v), 4) for v in p], "yaw_deg": round(yaw, 2),
                        "pitch_deg": round(pitch, 2), "roll_deg": round(roll, 2),
                        "gripper_opening_m": round(opening, 4), "holding": P.is_grasping(opening),
                        "gripper_command": round(float(self.gripper_cmd[arm]), 4)}
        return out

    @property
    def instruction(self):
        """This episode's RoboTwin eval instruction (tasks.INSTRUCTIONS), else the task's generic one."""
        text = str(INSTRUCTIONS.get(self.task, {}).get(self.seed, "") or "").strip()
        return text or TASKS[self.task]["instruction"]

    @property
    def control_hz(self):
        return 1.0 / P.FRAME_DT

    @property
    def over(self):
        return self.success or self.done_called or self.steps >= self.budget

    def meta(self):
        bases = {}
        for arm in P.ARMS:
            joint = next(j for j in self.R.left_entity.get_active_joints() if j.get_name() == BASE_JOINTS[arm])
            bases[arm] = [round(float(v), 4) for v in joint.get_global_pose().p]
        return {"robot": self.robot, "cameras": self.camera_names(), "budget": self.budget,
                "control_hz": round(self.control_hz, 6), "frame_dt_s": P.FRAME_DT, "task_config": TASK_CONFIG,
                "env_seed": self.env_seed, "step_lim": int(self.raw.step_lim),
                "table_top_z": round(TABLE_HEIGHT + float(getattr(self.raw, "table_z_bias", 0.0)), 4),
                "arm_base_xyz": bases, "image_hw": list(IMAGE_HW),
                "tcp_reference": "yaw=pitch=roll=0: approach straight down, fingers closing along world x"}

    # execution ---------------------------------------------------------------------------------------------
    def _frame(self):
        if self.frames is not None:
            self.frames.append(self._pictures("head_camera", depth=False)["rgb"])

    @contextlib.contextmanager
    def refusing(self):
        """Every motion (contract.MOTIONS) fails as "unreachable" and the robot holds 1 step."""
        before, self._refusing = self._refusing, True
        try:
            yield
        finally:
            self._refusing = before

    def step_env(self, row):
        """One take_action call with a 14-D qpos row (grippers clipped to [0, 1])."""
        from avo_vla.harness.contracts import InfrastructureError
        row = np.asarray(row, dtype=np.float64).copy()
        row[P.GRIP_INDEX["left"]] = min(1.0, max(0.0, row[P.GRIP_INDEX["left"]]))
        row[P.GRIP_INDEX["right"]] = min(1.0, max(0.0, row[P.GRIP_INDEX["right"]]))
        before = self.raw.take_action_cnt
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.raw.take_action(row, action_type="qpos")
        except Exception as exc:  # noqa: BLE001  (a simulator fault, not the program's)
            raise InfrastructureError(f"RoboTwin take_action failed: {exc!r}") from exc
        assert self.raw.take_action_cnt == before + 1, (before, self.raw.take_action_cnt)
        self.steps += 1
        self.env.n_steps = self.steps
        self._frame()
        hit = bool(self.raw.eval_success)
        if not hit:
            with contextlib.redirect_stdout(io.StringIO()):
                hit = bool(self.raw.check_success())
        if hit:
            if self.env.true_success_step is None:
                self.env.true_success_step = self.steps
            if self.env.hide_success:
                self.raw.eval_success = False
            else:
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
            self.gripper_cmd = dict(run.gripper_cmd)
            report = run.report()
        report.update(env_step=self.steps, success=self.success, wall_s=round(time.monotonic() - started, 2))
        self.actions.append({"action": action, "report": report, "start_step": step0})
        return report

    def summary(self):
        return {"task": self.task, "seed": self.seed, "env_seed": self.env_seed, "robot": self.robot,
                "success": self.success, "success_step": self.success_step, "steps": self.steps,
                "budget": self.budget, "done_called": self.done_called, "n_actions": len(self.actions),
                "true_success_step": self.env.true_success_step}

    def write_video(self, path, fps=None):
        if not self.frames:
            return None
        import imageio.v2 as imageio
        imageio.mimwrite(str(path), self.frames, fps=fps or round(self.control_hz), macro_block_size=1)
        return str(path)

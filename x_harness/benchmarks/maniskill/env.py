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

"""Episode runner on ManiSkill3: env, cameras, executing validated actions, success, video.

One env per task (make_env), reset per seed (Episode). pd_joint_pos control at 20 Hz; obs_mode rgb+depth+segmentation;
base_camera re-sized to CAMERA_RES (same 90 deg FOV, so fx = fy = CAMERA_RES / 2); the wrist camera of
panda_wristcam / panda_stick stays at its 256 x 256. Success = info["success"] at any env step; the episode ends at
the first success, at "done", or when the step budget is used up. Segmentation is only used for the robot self-mask
and for perception smoke tests; program observations never include it.

Robot self-mask: depth is 0 on the pixels of the robot's own links, so back-projection never returns robot points. A
real system gets this mask by rendering its model at the current joint state; here it is the simulator's segmentation
restricted to the robot's link ids (no object information).
"""
import contextlib
import time

import gymnasium as gym
import numpy as np

import mani_skill.envs  # noqa: F401  (registers the envs)

from . import primitives as P
from .tasks import TASKS

CAMERA_RES = 256
STEP_BUDGET = 600
CAMERAS = {"base_camera": "base", "hand_camera": "hand"}


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class _FailingPlanner:
    """Stands in for the motion planner during refused-motion checks."""

    SCREW_STATUS = "screw plan failed"
    STATUS = "IK Failed! Cannot find valid solution."

    def plan_screw(self, *args, **kwargs):
        return {"status": self.SCREW_STATUS}

    def plan_qpos_to_pose(self, *args, **kwargs):
        return {"status": self.STATUS}


def hide_success(env):
    """Wrap env with info['success'] masked to False for check runs."""
    class HiddenSuccess(gym.Wrapper):
        def reset(self, **kwargs):
            self.true_success_step, self.n_steps = None, 0
            return self.env.reset(**kwargs)

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.n_steps += 1
            success = info.get("success")
            if success is not None and self.true_success_step is None:
                value = _np(success)
                if bool(np.asarray(value).reshape(-1)[0]):
                    self.true_success_step = self.n_steps
            info = dict(info)
            info["success"] = np.zeros(1, dtype=bool)
            return obs, reward, terminated, truncated, info

    wrapped = HiddenSuccess(env)
    wrapped.true_success_step, wrapped.n_steps = None, 0
    return wrapped


def make_env(task, hide_success_flag=False, **kwargs):
    hide = kwargs.pop("hide_success", hide_success_flag)
    env = gym.make(task, obs_mode="rgb+depth+segmentation", control_mode="pd_joint_pos", num_envs=1,
                   sensor_configs=dict(base_camera=dict(width=CAMERA_RES, height=CAMERA_RES)))
    return hide_success(env) if hide else env


class Episode:
    def __init__(self, env, task, seed, budget=STEP_BUDGET, video=False):
        self.env, self.task, self.seed, self.budget = env, task, int(seed), int(budget)
        self.raw = env.unwrapped
        self.robot = str(self.raw.robot_uids)
        assert self.robot == TASKS[task]["robot"], (self.robot, TASKS[task]["robot"])
        self.stick = self.robot in P.STICK_ROBOTS
        self.obs, self.info = env.reset(seed=self.seed)
        self.solver = P.build_planner(env)
        self.robot_ids = np.array(sorted({int(_np(link.per_scene_id).reshape(-1)[0])
                                          for link in self.raw.agent.robot.links}), dtype=np.int64)
        self.steps, self.success, self.success_step, self.done_called = 0, False, None, False
        self.gripper_cmd = 1.0
        self.frames = [] if video else None
        self._frame()
        self.actions = []

    @property
    def instruction(self):
        """The task's instruction (tasks.py; ManiSkill has no language of its own)."""
        return TASKS[self.task]["instruction"]

    @property
    def control_hz(self):
        return 1.0 / float(self.raw.control_timestep)

    def meta(self):
        base = _np(self.raw.agent.robot.pose.p)
        return {
            "robot": self.robot,
            "stick": self.stick,
            "cameras": self.camera_names(),
            "budget": self.budget,
            "control_hz": round(self.control_hz, 6),
            "base_xyz": [round(float(v), 4) for v in list(base.reshape(-1))[:3]],
        }

    @contextlib.contextmanager
    def refusing(self):
        planner = self.solver.planner
        self.solver.planner = _FailingPlanner()
        try:
            yield
        finally:
            self.solver.planner = planner

    # observations ------------------------------------------------------------------------------------------
    def camera(self, name="base", segmentation=False):
        """{"rgb", "depth" (int16 mm, 0 on robot pixels), "K", "T_w2c" (3x4 OpenCV world-to-camera)}, copied."""
        uid = next(k for k, v in CAMERAS.items() if v == name)
        data, param = self.obs["sensor_data"][uid], self.obs["sensor_param"][uid]
        seg = np.array(_np(data["segmentation"])[0, ..., 0])
        depth = np.array(_np(data["depth"])[0, ..., 0], dtype=np.int16)
        depth[np.isin(seg, self.robot_ids)] = 0
        out = {"rgb": np.array(_np(data["rgb"])[0], dtype=np.uint8), "depth": depth,
               "K": _np(param["intrinsic_cv"])[0].astype(np.float64),
               "T_w2c": _np(param["extrinsic_cv"])[0].astype(np.float64)}
        if segmentation:
            out["segmentation"] = seg
        return out

    def camera_names(self):
        return [CAMERAS[k] for k in self.obs["sensor_data"] if k in CAMERAS]

    def tcp_state(self):
        p = _np(self.raw.agent.tcp.pose.p).reshape(-1)[:3]
        q = tuple(float(v) for v in _np(self.raw.agent.tcp.pose.q).reshape(-1)[:4])
        yaw, pitch, roll = P.tcp_angles(q)
        out = {"xyz": [round(float(v), 4) for v in p], "yaw_deg": round(yaw, 2), "pitch_deg": round(pitch, 2),
               "roll_deg": round(roll, 2)}
        if not self.stick:
            qpos = _np(self.raw.agent.robot.get_qpos())[0]
            opening = P.gripper_opening(qpos)
            out.update(gripper_opening_m=round(opening, 4), holding=P.is_grasping(opening),
                       gripper_command=self.gripper_cmd)
        return out

    @property
    def over(self):
        return self.success or self.done_called or self.steps >= self.budget

    # execution ---------------------------------------------------------------------------------------------
    def _frame(self):
        if self.frames is not None:
            self.frames.append(np.array(_np(self.obs["sensor_data"]["base_camera"]["rgb"])[0], dtype=np.uint8))

    def execute(self, action):
        """Run one validated action (contract.validate_action) to completion, success, or budget end."""
        started, step0 = time.monotonic(), self.steps
        if action["control"] == "done":
            self.done_called = True
            report = {"control": "done", "status": "done", "steps": 0}
        else:
            run = P.PrimitiveRun(self.solver, action, self.gripper_cmd)
            while not self.over:
                rows = run.next_chunk(self.budget - self.steps)
                if rows is None:
                    break
                for row in rows:
                    self.obs, _, _, _, self.info = self.env.step(row)
                    self.steps += 1
                    self._frame()
                    if bool(_np(self.info["success"]).reshape(-1)[0]):
                        self.success, self.success_step = True, self.steps
                        break
            self.gripper_cmd = run.gripper_cmd
            report = run.report()
        report.update(env_step=self.steps, success=self.success, wall_s=round(time.monotonic() - started, 2))
        self.actions.append({"action": action, "report": report, "start_step": step0})
        return report

    def summary(self):
        return {"task": self.task, "seed": self.seed, "robot": self.robot, "success": self.success,
                "success_step": self.success_step, "steps": self.steps, "budget": self.budget,
                "done_called": self.done_called, "n_actions": len(self.actions)}

    def write_video(self, path, fps=20):
        if not self.frames:
            return None
        import imageio.v2 as imageio
        imageio.mimwrite(str(path), self.frames, fps=fps, macro_block_size=1)
        return str(path)

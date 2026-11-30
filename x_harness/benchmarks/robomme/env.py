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

"""RoboMME episode runner: env, cameras, executing validated actions, success, video.

One MMEnv per task (make_env); every Episode builds the RoboMME env of its episode with RoboMME's own runner
(robomme_policy_learning examples/robomme/env_runner.EnvRunner with max_steps HORIZON, make_env(episode),
hold_render_context, get_init_obs). That is RoboMME's BenchmarkEnvBuilder: the ManiSkill3 env with the episode's seed
and difficulty (obs_mode rgb+depth+segmentation, pd_joint_pos), RoboMME's DemonstrationWrapper and FailAwareWrapper.
Its reset runs the task's demonstration (the video of the video-demo tasks) and one initial step; the demonstration's
front frames are the episode's demo_frames, and the budget (tasks.HORIZON env steps) starts after the reset.

Robot: panda_wristcam (base at x = -0.615, table top z = 0; the world frame is ManiSkill's), pd_joint_pos rows (7 arm
joint targets + gripper), control_hz = 1 / the env's control_timestep. Every env step goes through the wrappers;
RoboMME's status after the step decides the outcome: "success" ends the episode with success, "fail" (a terminating
failure, such as a wrong button) ends it without; the episode also ends at "done" or when the budget is used up. A
step that raises (FailAwareWrapper status "error") or returns a malformed observation is an InfrastructureError.

Hidden outcome (make_env(task, hide_success=True), for check runs): neither status ends the episode; the first of
them is kept in true_success_step / true_fail_step for the caller's records only, and from the step after it the
episode steps the ManiSkill env under RoboMME's wrappers directly (the DemonstrationWrapper repeats every terminating
step once more, so its terminated episode would run two physics steps per env step), until "done" or the budget.

Cameras: "front" = base_camera (RoboMME's front camera: look_at from (0.3, 0, 0.4) to (0, 0, -0.2), 90 deg FOV),
"hand" = hand_camera (the wrist camera), 256 x 256, from the ManiSkill observation of the last env step (kept by
wrapping the ManiSkill env's step on this env object; RoboMME's own observation keeps no depth). Depth is int16 mm, 0
on the robot's own pixels (a self-mask from the segmentation); K and T_w2c are ManiSkill's intrinsic_cv and
extrinsic_cv (world to OpenCV camera). The policy's inputs are RoboMME's observation of the last env step:
front_rgb_list[-1], wrist_rgb_list[-1] and the 8-number state (7 joints + first finger joint). Video frames are the
front images.
"""
import contextlib
import os
import sys
import time

import numpy as np

from . import primitives as P
from .tasks import EPISODE_MAP, SPLIT_MAP, TASKS

CAMERA_RES = 256
CAMERAS = {"base_camera": "front", "hand_camera": "hand"}
STATUS_END = ("success", "fail")


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _infra(message):
    from x_harness.core.errors import InfrastructureError
    return InfrastructureError(message)


_RENDER_CONTEXT = None
POLICY_ROOT_ENV = "ROBOMME_POLICY_ROOT"      # the RoboMME policy-learning checkout (examples/robomme, src)


def _env_runner():
    """RoboMME's EnvRunner class, with the checkout named by ROBOMME_POLICY_ROOT put on sys.path."""
    root = os.environ.get(POLICY_ROOT_ENV)
    if root:
        for path in (os.path.join(root, "examples", "robomme"), os.path.join(root, "src")):
            if path not in sys.path:
                sys.path.append(path)
    try:
        from env_runner import EnvRunner
    except ImportError as exc:
        raise _infra(f"RoboMME's env_runner is not importable: set {POLICY_ROOT_ENV} to the RoboMME "
                     f"policy-learning checkout ({exc})") from exc
    return EnvRunner


def hold_render_context(env):
    """Keep SAPIEN's Vulkan context alive for the life of the process. SAPIEN frees its render context with the
    last RenderSystem, so every simulator built after the previous one closed creates a new Vulkan instance, and
    some drivers fail after a few dozen in one process. One extra RenderSystem on the env's device keeps a single
    context that every later env reuses."""
    global _RENDER_CONTEXT
    device = getattr(getattr(env, "unwrapped", env), "_render_device", None)
    if device is None or _RENDER_CONTEXT is not None:
        return
    import sapien
    _RENDER_CONTEXT = sapien.render.RenderSystem(device)


def pack_state(joint_state, gripper_state):
    """robomme_policy_learning examples/robomme/env_runner.pack_state: 7 joints + the first finger joint, float32."""
    return np.concatenate([np.asarray(joint_state).reshape(-1)[:7], np.asarray(gripper_state).reshape(-1)[:1]],
                          axis=0, dtype=np.float32)


class MMEnv:
    """make_env's object: the task, hide_success, and the current episode's RoboMME env (one at a time).

    true_success_step / true_fail_step: the env step (of the current episode) at which RoboMME's status first became
    success / fail (only the first of the two is set), for the caller's records only."""

    def __init__(self, task, hide_success=False):
        assert task in TASKS, task
        self.task, self.hide_success = task, bool(hide_success)
        self.runner, self.true_success_step, self.true_fail_step, self.n_steps = None, None, None, 0

    def start(self, split, episode):
        """Build the episode's env (EnvRunner.make_env), closing the previous one; returns the EnvRunner."""
        EnvRunner = _env_runner()
        self.close()
        runner = EnvRunner(self.task, "", max_steps=int(TASKS[self.task]["horizon"]), dataset=split)
        runner.make_env(int(episode))
        hold_render_context(runner.env)
        self.runner = runner
        self.true_success_step, self.true_fail_step, self.n_steps = None, None, 0
        return runner

    def close(self):
        if self.runner is not None and self.runner.env is not None:
            try:
                self.runner.close_env()
            except Exception:  # noqa: BLE001  (a renderer that is already gone)
                pass
        self.runner = None


def make_env(task, hide_success=False):
    return MMEnv(task, hide_success=hide_success)


class Episode:
    def __init__(self, env, task, seed, video=False):
        assert isinstance(env, MMEnv) and env.task == task, (task, getattr(env, "task", None))
        self.env, self.task, self.seed = env, task, int(seed)
        self.split, self.episode = SPLIT_MAP[task][self.seed], EPISODE_MAP[task][self.seed]
        self.robot = TASKS[task]["robot"]
        self.budget = int(TASKS[task]["horizon"])
        runner = env.start(self.split, self.episode)
        self.wrapped = runner.env                # FailAwareWrapper(DemonstrationWrapper(ManiSkill env))
        self.inner = self.wrapped.env.env        # the ManiSkill env under the DemonstrationWrapper
        self.raw = self.wrapped.unwrapped
        self.difficulty = getattr(runner, "difficulty", None)
        self._raw_obs = None
        inner_reset, inner_step = self.inner.reset, self.inner.step

        def captured_reset(*args, **kwargs):
            out = inner_reset(*args, **kwargs)
            self._raw_obs = out[0]
            return out

        def captured_step(*args, **kwargs):
            out = inner_step(*args, **kwargs)
            self._raw_obs = out[0]
            return out

        self.inner.reset, self.inner.step = captured_reset, captured_step
        init = runner.get_init_obs()
        self.info = runner.info  # RoboMME's info of the last env step (tests only: it holds oracle sub-goals)
        self._instruction = str(init["task_goal"])
        self.demo_frames = [np.asarray(f, dtype=np.uint8) for f in init["images"][:-1]]
        self.front, self.wrist, self.state = init["images"][-1], init["wrist_images"][-1], init["states"][-1]
        if self._raw_obs is None:
            raise _infra(f"{task} episode {self.episode}: no ManiSkill observation after the reset")
        try:
            self.solver = P.build_planner(self.wrapped)
        except Exception as exc:  # noqa: BLE001
            raise _infra(f"Motion planner setup failed: {type(exc).__name__}: {exc}") from exc
        self.robot_ids = np.array(sorted({int(_np(link.per_scene_id).reshape(-1)[0])
                                          for link in self.raw.agent.robot.links}), dtype=np.int64)
        self.steps, self.success, self.success_step, self.done_called = 0, False, None, False
        self.failed, self.fail_step, self.hidden_end = False, None, False
        opening = P.gripper_opening(self._qpos())
        self.gripper_cmd = 1.0 if opening > P.GRASP_MAX else -1.0
        self.vla = None  # primitives.VLAClient, made on the first policy action
        self.frames = [] if video else None
        self._frame()
        self.actions = []

    # observations ------------------------------------------------------------------------------------------
    @property
    def instruction(self):
        """The episode's task goal (RoboMME's reset info)."""
        return self._instruction

    def _qpos(self):
        return _np(self.raw.agent.robot.get_qpos())[0].astype(np.float64)

    def camera(self, name="front", segmentation=False):
        """{"rgb", "depth" (int16 mm, 0 on robot pixels), "K", "T_w2c" (3x4 OpenCV world-to-camera)}, copied."""
        uid = next(k for k, v in CAMERAS.items() if v == name)
        data, param = self._raw_obs["sensor_data"][uid], self._raw_obs["sensor_param"][uid]
        seg = np.array(_np(data["segmentation"])[0, ..., 0])
        depth = np.array(_np(data["depth"])[0, ..., 0], dtype=np.int16)
        depth[np.isin(seg, self.robot_ids)] = 0
        out = {"rgb": np.array(_np(data["rgb"])[0], dtype=np.uint8), "depth": depth,
               "K": _np(param["intrinsic_cv"])[0].astype(np.float64),
               "T_w2c": _np(param["extrinsic_cv"])[0].astype(np.float64)[:3, :4].copy()}
        if segmentation:
            out["segmentation"] = seg
        return out

    def camera_names(self):
        return [CAMERAS[k] for k in CAMERAS if k in self._raw_obs["sensor_data"]]

    def tcp_state(self):
        p = _np(self.raw.agent.tcp.pose.p).reshape(-1)[:3]
        q = tuple(float(v) for v in _np(self.raw.agent.tcp.pose.q).reshape(-1)[:4])
        yaw, pitch, roll = P.tcp_angles(q)
        opening = P.gripper_opening(self._qpos())
        return {"xyz": [round(float(v), 4) for v in p], "yaw_deg": round(yaw, 2), "pitch_deg": round(pitch, 2),
                "roll_deg": round(roll, 2), "gripper_opening_m": round(opening, 4), "holding": P.is_grasping(opening),
                "gripper_command": self.gripper_cmd}

    def vla_element(self, instruction):
        """The policy's input (the MME-VLA symbolic sub-goal mode): the last env step's
        front and wrist images and state, the episode's task goal as the prompt, the instruction as both subgoals."""
        return {"observation/image": self.front, "observation/wrist_image": self.wrist,
                "observation/state": self.state, "prompt": self._instruction,
                "simple_subgoal": instruction, "grounded_subgoal": instruction}

    @property
    def control_hz(self):
        return 1.0 / float(self.raw.control_timestep)

    @property
    def over(self):
        return self.success or self.failed or self.done_called or self.steps >= self.budget

    def meta(self):
        base = _np(self.raw.agent.robot.pose.p).reshape(-1)[:3]
        return {"robot": self.robot, "cameras": self.camera_names(), "budget": self.budget,
                "control_hz": round(self.control_hz, 6), "horizon": int(TASKS[self.task]["horizon"]),
                "task": self.task, "split": self.split, "episode": self.episode, "difficulty": self.difficulty,
                "video_demo": bool(TASKS[self.task]["video_demo"]), "demo_frames": len(self.demo_frames),
                "base_xyz": [round(float(v), 4) for v in base]}

    # execution ---------------------------------------------------------------------------------------------
    def _frame(self):
        if self.frames is not None:
            self.frames.append(np.array(self.front, dtype=np.uint8))

    @contextlib.contextmanager
    def refusing(self):
        """Every motion plan fails (maniskill.env._FailingPlanner), so a motion ends "unreachable" after one held step."""
        from x_harness.benchmarks.maniskill.env import _FailingPlanner
        planner = self.solver.planner
        self.solver.planner = _FailingPlanner()
        try:
            yield
        finally:
            self.solver.planner = planner

    def _raw_view(self):
        """front, wrist and state from the last ManiSkill observation and the live joint positions."""
        data = self._raw_obs["sensor_data"]
        qpos = self._qpos()
        return (np.array(_np(data["base_camera"]["rgb"])[0], dtype=np.uint8),
                np.array(_np(data["hand_camera"]["rgb"])[0], dtype=np.uint8), pack_state(qpos[:7], qpos[7:9]))

    def step_env(self, row):
        """One env step with an 8-D pd_joint_pos row."""
        row = np.asarray(row, dtype=np.float64).reshape(-1)
        assert row.shape == (P.ACTION_DIM,), row.shape
        status = None
        if self.hidden_end:
            try:
                self.inner.step(row)
            except Exception as exc:  # noqa: BLE001
                raise _infra(f"Simulator step failed: {type(exc).__name__}: {exc}") from exc
            self.front, self.wrist, self.state = self._raw_view()
        else:
            try:
                obs, _, _, _, info = self.wrapped.step(row)
            except Exception as exc:  # noqa: BLE001
                raise _infra(f"Simulator step failed: {type(exc).__name__}: {exc}") from exc
            status = (info or {}).get("status")
            self.info = info
            if status == "error" or not isinstance(obs, dict):
                raise _infra(f"Simulator returned error or malformed observation: {(info or {}).get('error_message')}")
            try:
                front, wrist = obs["front_rgb_list"][-1], obs["wrist_rgb_list"][-1]
                state = pack_state(obs["joint_state_list"][-1], obs["gripper_state_list"][-1])
                valid = (np.asarray(front).ndim == 3 and np.asarray(wrist).ndim == 3 and np.asarray(front).size > 0
                         and np.asarray(wrist).size > 0 and state.shape == (P.ACTION_DIM,)
                         and np.isfinite(state).all())
            except (KeyError, IndexError, ValueError, TypeError):
                valid = False
            if not valid:
                raise _infra("Simulator returned missing/invalid image or state")
            self.front, self.wrist, self.state = front, wrist, state
        self.steps += 1
        self.env.n_steps = self.steps
        if not self.hidden_end and status in STATUS_END:
            if self.env.true_success_step is None and self.env.true_fail_step is None:
                if status == "success":
                    self.env.true_success_step = self.steps
                else:
                    self.env.true_fail_step = self.steps
            if self.env.hide_success:
                self.hidden_end = True
                self.front, self.wrist, self.state = self._raw_view()
            elif status == "success":
                self.success, self.success_step = True, self.steps
            else:
                self.failed, self.fail_step = True, self.steps
        self._frame()

    def execute(self, action):
        """Run one validated action (contract.validate_action) to completion, success, failure, or budget end."""
        started, step0 = time.monotonic(), self.steps
        if action["control"] == "done":
            self.done_called = True
            report = {"control": "done", "status": "done", "steps": 0}
        else:
            if action["control"] == "policy":
                run = P.PolicyRun(self, action, self.gripper_cmd)
            else:
                run = P.PrimitiveRun(self.solver, action, self.gripper_cmd)
            while not self.over:
                rows = run.next_chunk(self.budget - self.steps)
                if rows is None:
                    break
                for row in rows:
                    self.step_env(row)
                    if self.over:
                        break
            self.gripper_cmd = run.gripper_cmd
            report = run.report()
            # the env steps that ran: maniskill's PrimitiveRun counts the rows it emitted, more when success or fail ended
            # the episode within a chunk
            report["steps"] = self.steps - step0
        report.update(env_step=self.steps, success=self.success, wall_s=round(time.monotonic() - started, 2))
        self.actions.append({"action": action, "report": report, "start_step": step0})
        return report

    def summary(self):
        return {"task": self.task, "seed": self.seed, "robot": self.robot, "success": self.success,
                "success_step": self.success_step, "failed": self.failed, "fail_step": self.fail_step,
                "steps": self.steps, "budget": self.budget, "done_called": self.done_called,
                "n_actions": len(self.actions), "split": self.split, "episode": self.episode,
                "difficulty": self.difficulty, "instruction": self._instruction,
                "vla_calls": self.vla.calls if self.vla is not None else 0}

    def close(self):
        """Close the VLA connection (the env stays with MMEnv until its next episode)."""
        if self.vla is not None:
            self.vla.close()
            self.vla = None

    def write_video(self, path, fps=20):
        if not self.frames:
            return None
        import imageio.v2 as imageio
        imageio.mimwrite(str(path), self.frames, fps=fps, macro_block_size=1)
        return str(path)

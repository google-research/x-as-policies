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
"""The mock tabletop: a pure-numpy world with one calibrated RGB-D camera, for running the whole harness on a CPU.

It is a toy, not a physics simulator: a point gripper, objects drawn as discs, grasping by proximity. It exists so
that policy code, tools, rescue and evolution can be exercised end to end in seconds without a simulator, a GPU or
a model. Three tasks:

  pick_cube            grasp the red cube and release it on the green pad
  push_to_goal         push the blue block onto the green pad (a low move through the block carries it along)
  button_unmask_swap   a memory task: the red cube is visible only before the first step; then two identical
                       yellow covers hide both slots and swap places. Success is closing the gripper over the
                       cover that hides the cube. A policy without memory follows what is visible and fails.

World frame: metres, origin at the table centre, x right, y away from the camera, z up. The camera "front" looks
at the origin from (0, -0.42, 0.58). Each env step is one move, one gripper command, one policy step, or one hold
step; the episode budget is 24 steps.
"""
import numpy as np

from x_harness.benchmarks.base import Episode
from x_harness.core.errors import InfrastructureError, ProgramError
from x_harness.policies.adapters import first_action

from . import contract as C
from .tasks import TASKS

RED, BLUE, GREEN, YELLOW, GRAY, TABLE = (220, 40, 40), (45, 95, 225), (40, 195, 70), (230, 195, 45), (140, 145, 155), \
    (205, 208, 214)


class MockTabletop:
    """The world state and its rules. MockEpisode wraps one for the harness."""

    def __init__(self, image_size=96, max_steps=24):
        self.image_size, self.max_steps = int(image_size), int(max_steps)
        f, c = float(image_size) * 1.15, float(image_size) / 2.0
        self.K = np.array([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]], dtype=np.float64)
        eye = np.array([0.0, -0.42, 0.58], dtype=np.float64)
        forward = -eye / np.linalg.norm(eye)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        R = np.stack([right, np.cross(forward, right), forward], axis=0)
        self.T_w2c = np.eye(4, dtype=np.float64)
        self.T_w2c[:3, :3], self.T_w2c[:3, 3] = R, -R @ eye
        self.reset("pick_cube", 0)

    def reset(self, task, seed):
        if task not in TASKS:
            raise KeyError(f"the mock benchmark has no task {task!r}; tasks: {list(TASKS)}")
        rng = np.random.default_rng(seed)
        self.task, self.seed, self.step_count = task, int(seed), 0
        self.tcp_xyz = np.array([0.0, -0.06, 0.18], dtype=np.float64)
        self.gripper_open, self.holding_cube, self.swapped = 1.0, False, False
        side = -1.0 if (seed % 2 == 0) else 1.0
        jitter = rng.uniform(-0.02, 0.02, size=2)
        self.cube_xyz = np.array([side * 0.10 + jitter[0], 0.03 + jitter[1], 0.02], dtype=np.float64)
        self.goal_xyz = np.array([-side * 0.11, -0.02, 0.005], dtype=np.float64)
        self.cover_a_xyz = np.array([self.cube_xyz[0], self.cube_xyz[1], 0.03], dtype=np.float64)
        self.cover_b_xyz = np.array([-self.cube_xyz[0], -self.cube_xyz[1], 0.03], dtype=np.float64)
        self.start_distance = float(np.linalg.norm(self.cube_xyz[:2] - self.goal_xyz[:2]))
        self.instruction = TASKS[task]["instruction"]
        return self.instruction

    # ---- sensing
    def render(self):
        """{"rgb": uint8 (H, W, 3), "depth": int16 mm, "K", "T_w2c"}: the table by ray-plane intersection, each
        object as a disc at its center's depth."""
        H = W = self.image_size
        rgb = np.full((H, W, 3), TABLE, dtype=np.uint8)
        R, t = self.T_w2c[:3, :3], self.T_w2c[:3, 3]
        origin = -R.T @ t
        us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        dirs_c = np.stack([(us - self.K[0, 2]) / self.K[0, 0], (vs - self.K[1, 2]) / self.K[1, 1], np.ones_like(us)],
                          axis=-1)
        dirs_w = dirs_c @ R
        t_hit = -origin[2] / np.where(np.abs(dirs_w[..., 2]) < 1e-6, -1e-6, dirs_w[..., 2])
        depth_m = np.where(t_hit > 0, t_hit, 0.0)

        def paint(center, radius_m, color):
            p = R @ center + t
            if p[2] <= 0.05:
                return
            u = self.K[0, 0] * (p[0] / p[2]) + self.K[0, 2]
            v = self.K[1, 1] * (p[1] / p[2]) + self.K[1, 2]
            r_px = max(3.0, self.K[0, 0] * radius_m / p[2])
            mask = (us - u) ** 2 + (vs - v) ** 2 <= r_px ** 2
            rgb[mask] = color
            depth_m[mask] = p[2]

        if self.task in ("pick_cube", "push_to_goal"):
            paint(self.goal_xyz, 0.028, GREEN)
            paint(self.cube_xyz, 0.022, RED if self.task == "pick_cube" else BLUE)
        elif self.step_count == 0:                     # before the first step the cube is in plain view
            paint(self.cube_xyz, 0.022, RED)
            paint(self.cover_b_xyz, 0.026, GRAY)
        else:                                          # then two identical covers hide both slots
            paint(self.cover_a_xyz, 0.028, YELLOW)
            paint(self.cover_b_xyz, 0.028, YELLOW)
        depth = np.clip(np.round(depth_m * 1000.0), 0, 32000).astype(np.int16)
        return {"rgb": rgb, "depth": depth, "K": self.K.copy(), "T_w2c": self.T_w2c.copy()}

    def visible_target(self):
        """Where a policy that only follows the current image would go: the cube (or the goal while carrying);
        in the memory task, after the swap, the wrong cover."""
        if self.task in ("pick_cube", "push_to_goal"):
            return (self.goal_xyz if self.holding_cube else self.cube_xyz).copy()
        return (self.cube_xyz if self.step_count == 0 else self.cover_b_xyz).copy()

    def policy_obs(self):
        state = np.concatenate([self.tcp_xyz, [self.gripper_open, float(self.holding_cube)], self.visible_target()])
        return {"state": state, "images": {"front": self.render()["rgb"]}}

    # ---- rules
    def _tick(self):
        self.step_count += 1
        if self.task == "button_unmask_swap" and self.step_count == 1 and not self.swapped:
            self.cover_a_xyz, self.cover_b_xyz = self.cover_b_xyz.copy(), self.cover_a_xyz.copy()
            self.cube_xyz = np.array([self.cover_a_xyz[0], self.cover_a_xyz[1], 0.02], dtype=np.float64)
            self.swapped = True

    def _set_gripper(self, open_, grasp_radius):
        self.gripper_open = 1.0 if open_ else 0.0
        if not open_:
            if np.linalg.norm(self.tcp_xyz - self.cube_xyz) < grasp_radius:
                self.holding_cube = True
        elif self.holding_cube:
            self.holding_cube = False
            self.cube_xyz[2] = 0.02

    def success(self):
        if self.task == "pick_cube":
            near = float(np.linalg.norm(self.cube_xyz[:2] - self.goal_xyz[:2])) < 0.035
            return near and not self.holding_cube and self.cube_xyz[2] <= 0.035
        if self.task == "push_to_goal":
            return float(np.linalg.norm(self.cube_xyz[:2] - self.goal_xyz[:2])) < 0.04
        return (self.step_count >= 1 and float(np.linalg.norm(self.tcp_xyz[:2] - self.cover_a_xyz[:2])) < 0.04
                and self.gripper_open < 0.5)

    def progress(self):
        """Task progress in [0, 1]: 1 at success; otherwise how much of the way the object (or, in the memory
        task, the gripper toward the right cover) has come."""
        if self.success():
            return 1.0
        if self.task == "button_unmask_swap":
            gap = float(np.linalg.norm(self.tcp_xyz[:2] - self.cover_a_xyz[:2]))
            return round(max(0.0, min(0.9, 0.9 * (1.0 - gap / 0.3))), 4)
        gap = float(np.linalg.norm(self.cube_xyz[:2] - self.goal_xyz[:2]))
        return round(max(0.0, min(0.9, 0.9 * (1.0 - gap / max(self.start_distance, 1e-6)))), 4)

    def run(self, action, policy=None):
        """Run one validated action. Returns (status, env steps used)."""
        control, used, status = action["control"], 1, "reached"
        if control == "move":
            xyz = np.asarray(action["xyz"], dtype=np.float64).reshape(3)
            if any(not lo <= v <= hi for v, (lo, hi) in zip(xyz, C.REACH)):
                status = "unreachable"
            else:
                prev_xy = self.tcp_xyz[:2].copy()
                self.tcp_xyz = xyz.copy()
                if self.holding_cube:
                    self.cube_xyz = self.tcp_xyz.copy()
                elif self.task == "push_to_goal" and self.tcp_xyz[2] < 0.045 \
                        and np.linalg.norm(prev_xy - self.cube_xyz[:2]) < 0.06:
                    self.cube_xyz[:2] = self.tcp_xyz[:2].copy()
                if action.get("gripper") is not None:
                    self._set_gripper(action["gripper"] > 0, 0.045)
            self._tick()
        elif control == "gripper":
            self._set_gripper(action["value"] > 0, 0.045)
            self._tick()
        elif control == "policy":
            if policy is None:
                raise InfrastructureError("the mock benchmark was built without a base policy (policy=None)")
            used = 0
            for _ in range(action["steps"]):
                vec = first_action(policy, self.policy_obs(), action["instruction"])
                self.tcp_xyz = np.clip(self.tcp_xyz + vec[:3], [-0.4, -0.4, 0.01], [0.4, 0.4, 0.45])
                if vec.size >= 4:
                    self.gripper_open = 1.0 if vec[3] > 0.5 else 0.0
                if self.gripper_open < 0.5 and np.linalg.norm(self.tcp_xyz - self.cube_xyz) < 0.04:
                    self.holding_cube = True
                elif self.gripper_open >= 0.5 and self.holding_cube:
                    self.holding_cube = False
                    self.cube_xyz[2] = 0.02
                if self.holding_cube:
                    self.cube_xyz = self.tcp_xyz.copy()
                used += 1
                self._tick()
                if self.success() or self.step_count >= self.max_steps:
                    break
        elif control == "hold":
            used = action["steps"]
            for _ in range(used):
                self._tick()
        elif control == "done":
            status = "done"
            self.step_count += 1
        else:
            raise ProgramError(f"the mock benchmark has no control {control!r}")
        return status, used


class MockEpisode(Episode):
    """One episode of the mock benchmark."""

    robot = "point_gripper"

    def __init__(self, task, seed, policy=None, image_size=96):
        self.task, self.seed, self.policy = task, int(seed), policy
        self.sim = MockTabletop(image_size=image_size, max_steps=TASKS[task]["horizon"])
        self.instruction = self.sim.reset(task, self.seed)
        if policy is not None and hasattr(policy, "reset"):
            policy.reset(self.seed)
        self.budget, self.success, self.done_called, self.actions = self.sim.max_steps, False, False, []

    @property
    def steps(self):
        return self.sim.step_count

    @property
    def over(self):
        return self.success or self.done_called or self.steps >= self.budget

    def observe(self):
        s = self.sim
        return {"cameras": {"front": s.render()},
                "tcp": {"xyz": [round(float(v), 4) for v in s.tcp_xyz], "gripper_command": 1.0 if s.gripper_open > 0.5
                        else -1.0, "gripper_opening_m": 0.08 if s.gripper_open > 0.5 else (
                            0.02 if s.holding_cube else 0.0),       # open; closed on the cube; closed on nothing
                        "holding": bool(s.holding_cube)},
                "controls": list(C.CONTROLS[self.robot]), "robot": self.robot,
                "xyz_bounds": [list(b) for b in C.REACH], "remaining_steps": max(0, self.budget - self.steps),
                "env_step": self.steps}

    def execute(self, action):
        clean = C.validate_action(action, self.robot)
        if self.over:
            raise ProgramError("the episode is over; no further action can run")
        start = self.steps
        status, used = self.sim.run(clean, self.policy)
        self.done_called = self.done_called or clean["control"] == "done"
        self.success = bool(self.sim.success())
        outcome = {"control": clean["control"], "status": status, "steps": int(used), "env_step": self.steps,
                   "success": self.success, "tcp_xyz": [round(float(v), 4) for v in self.sim.tcp_xyz],
                   "holding": bool(self.sim.holding_cube), "note": clean["note"]}
        self.actions.append({"action": clean, "outcome": outcome, "start_step": start})
        return outcome

    def diagnostics(self):
        """Train split only: where the objects ended, task progress in [0, 1], and the action log."""
        super().diagnostics()
        s = self.sim
        target = s.cover_a_xyz if self.task == "button_unmask_swap" else s.goal_xyz
        return {"task": self.task, "seed": self.seed, "success": self.success, "steps": self.steps,
                "budget": self.budget, "done_called": self.done_called, "progress": s.progress(),
                "object_xyz": [round(float(v), 4) for v in s.cube_xyz],
                "target_xyz": [round(float(v), 4) for v in target],
                "tcp_xyz": [round(float(v), 4) for v in s.tcp_xyz], "actions": list(self.actions)}

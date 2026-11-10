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

"""Fixed coroutine interpreter (e5 arm X-Coro): runs the generator Program.run that program.py defines."""
import numpy as np

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

from .kinematics import eef_position, gripper_opening
from .program import Program

CAMERA = ("front_depth", "front_camera_intrinsic", "front_camera_extrinsic")
# Left out of ctx["execution"], as for the other interpreters.
COUNTS = ("infer_count", "chunk_lengths", "history_updates", "primitive_steps")


def context(goal, obs, vision_tool, states, frames):
    states = [np.asarray(s, dtype=float).reshape(-1) for s in states if s is not None]
    return {"task_goal": goal, "robot_state": states[-1] if states else None, "vision_tool": vision_tool,
            "eef": np.array([eef_position(s) for s in states], dtype=float).reshape(-1, 3),
            "gripper": np.array([gripper_opening(s) for s in states], dtype=float),
            "frames": [f for f in frames if f is not None], "front_image": obs.get("front_image"),
            "wrist_image": obs.get("wrist_image"), **{k: obs[k] for k in CAMERA if k in obs},
            "execution": {k: v for k, v in dict(obs.get("execution") or {}).items() if k not in COUNTS}}


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        self.program, self.gen, self.goal, self.ctx = None, None, "", {}
        self.started, self.finished, self.actions = False, False, 0

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        obs = dict(initial_obs or {})
        self.goal = task_goal
        self.ctx = context(task_goal, obs, vision_tool, [obs.get("robot_state")], [obs.get("front_image")])
        init = {**self.ctx, "first_frame": obs.get("first_frame"), "demo_frames": list(obs.get("demo_frames") or [])}
        self.program = Program(task_goal, init)
        self.gen = self.program.run(init)
        if not (callable(getattr(self.gen, "send", None)) and hasattr(self.gen, "gi_frame")):
            raise ValueError("Program.run(self, ctx) must be a generator function (its body must contain yield)")
        self.started, self.finished, self.actions = False, False, 0

    def get_action(self):
        if not self.finished:
            try:
                action = self.gen.send(self.ctx) if self.started else next(self.gen)
            except StopIteration:
                self.finished = True
            else:
                self.started = True
                if not isinstance(action, ExecutionAction):
                    raise ValueError(f"Program.run must yield ExecutionAction objects, got {type(action)}")
                self.actions += 1
                return action
        return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="symbolic")

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        obs = dict(outcome or {})
        self.ctx = context(self.goal, obs, vision_tool, list(obs.get("chunk_states") or [obs.get("robot_state")]),
                           list(obs.get("chunk_frames") or [obs.get("front_image")]))

    def get_context_summary(self):
        frame = self.gen.gi_frame if self.gen is not None else None
        where = "finished" if self.finished or frame is None else f"suspended at program.py line {frame.f_lineno}"
        return f"run() {where}; {self.actions} actions yielded"

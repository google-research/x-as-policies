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
"""The template's world: a slider on a line and a goal mark. Replace SliderEpisode's body with your simulator.

The four things an Episode owes the harness:
  observe()       the obs dict policy code reads
  execute(action) check the action with the contract (ProgramError), run it, return the outcome dict; raise
                  InfrastructureError when the simulator itself fails, so that is never scored as a failure
  over / success  when the loop stops, and how the episode is scored
  diagnostics()   detailed feedback for evolution; the base class already refuses it on a test episode
"""
import random

from x_harness.benchmarks.base import Episode
from x_harness.core.errors import InfrastructureError
from x_harness.policies.adapters import first_action

from . import contract as C
from .tasks import TASKS

MAX_MOVE = 0.2
TOLERANCE = 0.02


class SliderEpisode(Episode):
    robot = "slider"

    def __init__(self, task, seed, policy=None):
        self.task, self.seed, self.policy = task, int(seed), policy
        self.instruction, self.budget = TASKS[task]["instruction"], TASKS[task]["horizon"]
        rng = random.Random(self.seed)                      # everything about a start comes from the seed
        self.x, self.goal = 0.0, round(rng.uniform(-0.8, 0.8), 3)
        self.steps, self.success, self.done_called = 0, False, False

    @property
    def over(self):
        return self.done_called or self.steps >= self.budget

    def observe(self):
        return {"tcp": {"xyz": [self.x, 0.0, 0.0]}, "goal_x": self.goal, "controls": list(C.CONTROLS[self.robot]),
                "remaining_steps": max(0, self.budget - self.steps), "env_step": self.steps}

    def _move_to(self, x):
        step = max(-MAX_MOVE, min(MAX_MOVE, x - self.x))
        self.x = round(self.x + step, 6)
        self.steps += 1
        return "reached" if abs(self.x - x) < 1e-9 else "clipped"

    def execute(self, action):
        action = C.validate_action(action, self.robot)      # ProgramError when the program breaks the contract
        control, status, start = action["control"], "reached", self.steps
        if control == "move":
            status = self._move_to(action["xyz"][0])
        elif control == "policy":
            if self.policy is None:
                raise InfrastructureError("this benchmark was built without a base policy")
            for _ in range(action["steps"]):                # the policy answers with the next slider position
                target = float(first_action(self.policy, {"state": [self.x, self.goal]}, action["instruction"])[0])
                self._move_to(target)
                if self.steps >= self.budget:
                    break
        elif control == "hold":
            self.steps += action["steps"]
        elif control == "done":
            status, self.done_called = "done", True
            self.success = abs(self.x - self.goal) <= TOLERANCE     # scored when the program says it is done
        return {"control": control, "status": status, "steps": self.steps - start, "env_step": self.steps,
                "success": self.success}

    def diagnostics(self):
        super().diagnostics()                               # raises SplitViolation on a test episode
        return {"task": self.task, "seed": self.seed, "success": self.success, "steps": self.steps,
                "distance_to_goal": round(abs(self.x - self.goal), 4),
                "progress": round(max(0.0, 1.0 - abs(self.x - self.goal) / max(abs(self.goal), 1e-6)), 4)}

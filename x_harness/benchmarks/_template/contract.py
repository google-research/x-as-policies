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
"""The template's action contract.

    {"control": "move", "xyz": [x, 0, 0]}                   moves the slider to x (at most 0.2 per action)
    {"control": "policy", "instruction": s, "steps": n}     the base policy drives for n steps, n in [1, 5]
    {"control": "hold", "steps": n}                         n in [1, 5]
    {"control": "done"}

obs: {"tcp": {"xyz": [x, 0, 0]}, "goal_x": the mark's position, "controls", "remaining_steps", "env_step"}.
The outcome of an action: {"control", "status" ("reached" | "clipped" | "done"), "steps", "env_step", "success"}.
"""
from x_harness.benchmarks.base import ActionContract

XYZ_BOUNDS = ((-1.0, 1.0), (0.0, 0.0), (0.0, 0.0))
CONTROLS = {"slider": ("move", "policy", "hold", "done")}
MAX_POLICY_STEPS = 5
CONTRACT = ActionContract(CONTROLS, XYZ_BOUNDS, max_policy_steps=MAX_POLICY_STEPS, max_hold_steps=5)


def validate_action(action, robot="slider"):
    """The action as a clean dict, or ProgramError."""
    return CONTRACT.validate(action, robot)

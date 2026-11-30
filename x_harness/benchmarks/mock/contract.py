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
"""The action contract of the mock benchmark.

    {"control": "move", "xyz": [x, y, z], "gripper"?}      one env step; "gripper" also sets the gripper
    {"control": "gripper", "value": g}                      g > 0 opens, g <= 0 closes (+1 open, -1 closed)
    {"control": "policy", "instruction": s, "steps": n}     the base policy drives for n env steps, n in [1, 8]
    {"control": "hold", "steps": n}                         n in [1, 10]
    {"control": "done"}

Frame: metres; origin at the table centre, x to the right, y away from the camera, z up. XYZ_BOUNDS is what the
contract accepts; the arm reaches less (REACH): a move outside REACH is a valid action that ends "unreachable".
"""
from x_harness.benchmarks.base import ANGLE_BOUNDS, NOTE_MAX_CHARS, ActionContract
from x_harness.core.errors import ProgramError

XYZ_BOUNDS = ((-1.0, 1.0), (-1.0, 1.0), (-0.10, 1.0))
REACH = ((-0.45, 0.45), (-0.45, 0.45), (-0.02, 0.55))
MAX_HOLD_STEPS = 10
MAX_POLICY_STEPS = 8
POLICY_INSTRUCTION_MAX_CHARS = 200
CONTROLS = {"point_gripper": ("move", "gripper", "policy", "hold", "done")}
MOTIONS = ("move",)

CONTRACT = ActionContract(CONTROLS, XYZ_BOUNDS, max_policy_steps=MAX_POLICY_STEPS, max_hold_steps=MAX_HOLD_STEPS,
                          policy_instruction_max=POLICY_INSTRUCTION_MAX_CHARS)


def validate_action(action, robot="point_gripper"):
    """The action as a clean dict, or ProgramError."""
    return CONTRACT.validate(action, robot)


__all__ = ["ANGLE_BOUNDS", "CONTROLS", "MAX_HOLD_STEPS", "MAX_POLICY_STEPS", "MOTIONS", "NOTE_MAX_CHARS",
           "POLICY_INSTRUCTION_MAX_CHARS", "ProgramError", "REACH", "XYZ_BOUNDS", "validate_action"]

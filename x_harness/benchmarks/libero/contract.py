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
"""LIBERO action contract. Pure numpy and standard library (no simulator import).

An action is a dict with "control" and the fields of that control (plus an optional "note" string):

    {"control": "move", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?}
    {"control": "pick", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?}
    {"control": "place", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?}
    {"control": "push", "xyz": [x, y, z], "xyz_end": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?}
    {"control": "gripper", "value": g}          g in [-1, 1]: +1 open, -1 closed
    {"control": "hold", "steps": n}             n in [1, MAX_HOLD_STEPS]
    {"control": "policy", "instruction": s, "steps": n}   s: 1..POLICY_INSTRUCTION_MAX_CHARS chars, n in [1, MAX_POLICY_STEPS]
    {"control": "done"}                         ends the episode

Action frame (env.py): metres, fixed for the episode; origin at the arm's base (robot0_base = robot0_link0, the body
the first joint turns about), x forward from the robot over the table, y to its left, z up (the base's axes; its yaw
is 0 in every LIBERO scene). Angles in degrees relative to the top-down TCP (primitives.tcp_quat); orientation fields
left out keep the current TCP orientation. Bounds and caps are choices of this package: XYZ_BOUNDS is the box in front
of the arm over the table (table tops at z = -0.012 to 0.017; the task objects start within x 0.24-0.74, |y| <= 0.33,
z <= 0.12, except objects that LIBERO-PRO's shifted starts put off the table) up to the arm's reach (Panda: about
0.855 m from its shoulder joint, 0.333 m above the base).

The check itself is the shared one (x_harness.benchmarks.base.ActionContract); this module holds the numbers.
vision is x_harness.tools.vision.Vision for every benchmark.
"""
from x_harness.benchmarks.base import ANGLE_BOUNDS, MAX_HOLD_STEPS, NOTE_MAX_CHARS, ActionContract
from x_harness.core.errors import ProgramError

XYZ_BOUNDS = ((-0.10, 0.95), (-0.60, 0.60), (-0.10, 0.90))
MAX_POLICY_STEPS = 300
POLICY_INSTRUCTION_MAX_CHARS = 200
CONTROLS = {"panda": ("move", "pick", "place", "push", "gripper", "hold", "policy", "done")}
MOTIONS = ("move", "pick", "place", "push")  # the controls that plan a path; Episode.refusing() fails them
CONTRACT = ActionContract(CONTROLS, XYZ_BOUNDS, max_policy_steps=MAX_POLICY_STEPS,
                          policy_instruction_max=POLICY_INSTRUCTION_MAX_CHARS)


def validate_action(action, robot):
    """The action as a clean dict, or ProgramError."""
    return CONTRACT.validate(action, robot)


__all__ = ["ANGLE_BOUNDS", "CONTRACT", "CONTROLS", "MAX_HOLD_STEPS", "MAX_POLICY_STEPS", "MOTIONS",
           "NOTE_MAX_CHARS", "POLICY_INSTRUCTION_MAX_CHARS", "ProgramError", "XYZ_BOUNDS", "validate_action"]

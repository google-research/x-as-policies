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
"""RoboTwin 2.0 action contract. Pure numpy and standard library (no simulator import).

An action is a dict with "control" and the fields of that control (plus an optional "note" string):

    {"control": "move", "arm": "left"|"right", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?}
    {"control": "pick", "arm": a, "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?}
    {"control": "place", "arm": a, "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?}
    {"control": "push", "arm": a, "xyz": [x, y, z], "xyz_end": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?,
     "gripper"?}
    {"control": "gripper", "arm": a, "value": g}         g in [-1, 1]: +1 open, -1 closed
    {"control": "move_both", "left": {"xyz", "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?},
                             "right": {...}}               both arms planned, then executed together
    {"control": "hold", "steps": n}                        n in [1, MAX_HOLD_STEPS]
    {"control": "policy", "instruction": s, "steps": n}    s: 1..POLICY_INSTRUCTION_MAX_CHARS chars, n in [1, MAX_POLICY_STEPS]
    {"control": "done"}                                    ends the episode
hold, policy and done take no "arm": they act on the whole robot.

Action frame (env.py): RoboTwin's world frame, metres, fixed: origin on the floor at the table's centre line, x to
the robot's right (from the left arm's base towards the right arm's), y forward (from the robot across the table),
z up; the table top is at z = 0.74 (0.64 in place_dual_shoes, whose table is lowered). The arm bases (first joints)
are at (-0.30, -0.42, 0.84) (left) and (0.31, -0.42, 0.84) (right) (aloha-agilex). Angles in degrees relative to the
top-down TCP (primitives.tcp_quat); orientation fields left out keep the arm's current TCP orientation. Bounds and
caps are choices of this package: XYZ_BOUNDS is a box over the table, from below the lowest table top (0.64) to
0.56 m above the standard one; it is not the arms' reach: a point inside it that the planner finds no path to makes
the action unreachable.

The check itself is the shared one (x_harness.benchmarks.base.ActionContract); this module holds the numbers.
vision is x_harness.tools.vision.Vision for every benchmark.
"""
from x_harness.benchmarks.base import ANGLE_BOUNDS, MAX_HOLD_STEPS, NOTE_MAX_CHARS, ActionContract
from x_harness.core.errors import ProgramError

XYZ_BOUNDS = ((-0.75, 0.75), (-0.55, 0.45), (0.60, 1.30))
MAX_POLICY_STEPS = 300
POLICY_INSTRUCTION_MAX_CHARS = 200
ARMS = ("left", "right")
CONTROLS = {"aloha_agilex": ("move", "pick", "place", "push", "gripper", "move_both", "hold", "policy", "done")}
MOTIONS = ("move", "pick", "place", "push", "move_both")  # the controls that plan a path; refusing() fails them
CONTRACT = ActionContract(CONTROLS, XYZ_BOUNDS, max_policy_steps=MAX_POLICY_STEPS,
                          policy_instruction_max=POLICY_INSTRUCTION_MAX_CHARS, two_arm=True)


def validate_action(action, robot):
    """The action as a clean dict, or ProgramError."""
    return CONTRACT.validate(action, robot)


__all__ = ["ANGLE_BOUNDS", "ARMS", "CONTRACT", "CONTROLS", "MAX_HOLD_STEPS", "MAX_POLICY_STEPS", "MOTIONS",
           "NOTE_MAX_CHARS", "POLICY_INSTRUCTION_MAX_CHARS", "ProgramError", "XYZ_BOUNDS", "validate_action"]

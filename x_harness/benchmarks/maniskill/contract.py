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
"""ManiSkill3 action contract. Pure numpy and standard library (no simulator import).

An action is a dict with "control" and the fields of that control (plus an optional "note" string):

    {"control": "move", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?}
    {"control": "pick", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?}
    {"control": "place", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?}
    {"control": "push", "xyz": [x, y, z], "xyz_end": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?}
    {"control": "gripper", "value": g}          g in [-1, 1]: +1 open, -1 closed
    {"control": "hold", "steps": n}             n in [1, MAX_HOLD_STEPS]
    {"control": "done"}                         ends the episode

World frame in metres (robot base at x = -0.615, table top z = 0); angles in degrees relative to the top-down TCP
(primitives.tcp_quat); orientation fields left out keep the current TCP orientation. The stick robot (PushT) has
move, push, hold, done and ignores orientation. There is no "policy" control: ManiSkill3 has no public multi-task,
language-conditioned policy checkpoint, so the paper runs it with perception tools and motion primitives alone.
Bounds and caps are choices of this package.

The check itself is the shared one (x_harness.benchmarks.base.ActionContract); this module holds the numbers.
vision is x_harness.tools.vision.Vision for every benchmark.
"""
from x_harness.benchmarks.base import ANGLE_BOUNDS, MAX_HOLD_STEPS, NOTE_MAX_CHARS, ActionContract
from x_harness.core.errors import ProgramError

XYZ_BOUNDS = ((-0.60, 0.50), (-0.50, 0.50), (-0.05, 0.60))
CONTROLS = {"panda": ("move", "pick", "place", "push", "gripper", "hold", "done"),
            "panda_wristcam": ("move", "pick", "place", "push", "gripper", "hold", "done"),
            "panda_stick": ("move", "push", "hold", "done")}
MOTIONS = ("move", "pick", "place", "push")  # the controls that plan a path
CONTRACT = ActionContract(CONTROLS, XYZ_BOUNDS)


def validate_action(action, robot):
    """The action as a clean dict, or ProgramError."""
    return CONTRACT.validate(action, robot)


__all__ = ["ANGLE_BOUNDS", "CONTRACT", "CONTROLS", "MAX_HOLD_STEPS", "MOTIONS", "NOTE_MAX_CHARS",
           "ProgramError", "XYZ_BOUNDS", "validate_action"]

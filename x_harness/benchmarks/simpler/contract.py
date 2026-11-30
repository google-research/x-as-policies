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
"""SimplerEnv action contract. Pure numpy and standard library (no simulator import).

An action is a dict with "control" and the fields of that control (plus an optional "note" string):

    {"control": "move", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?}
    {"control": "pick", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?}
    {"control": "place", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?}
    {"control": "push", "xyz": [x, y, z], "xyz_end": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?}
    {"control": "gripper", "value": g}          g in [-1, 1]: +1 open, -1 closed
    {"control": "hold", "steps": n}             n in [1, MAX_HOLD_STEPS]
    {"control": "policy", "instruction": s, "steps": n}   s: 1..POLICY_INSTRUCTION_MAX_CHARS chars, n in [1, MAX_POLICY_STEPS]
    {"control": "done"}                         holds still to the end of the episode

Action frame (env.py): the robot's base frame, metres, x forward, y left, z up. Angles in degrees relative to the
top-down TCP (primitives.tcp_quat); orientation fields left out keep the current TCP orientation. Bounds and caps are
choices of this package, per robot family: FAMILY_BOUNDS[family] is the box around the table top in front of the
robot that the task objects stand on, up to the arm's reach; the WidowX robots are the "bridge" family, the Google
robot the "google" family, and validate_action picks the box by the robot. MAX_POLICY_STEPS is the longest step
budget of a task (120).

The check itself is the shared one (x_harness.benchmarks.base.ActionContract); this module holds the numbers.
vision is x_harness.tools.vision.Vision for every benchmark.
"""
from x_harness.benchmarks.base import ANGLE_BOUNDS, MAX_HOLD_STEPS, NOTE_MAX_CHARS, ActionContract
from x_harness.core.errors import ProgramError

FAMILY_BOUNDS = {"bridge": ((0.05, 0.55), (-0.35, 0.35), (-0.15, 0.35)),
                 "google": ((0.25, 0.95), (-0.45, 0.45), (0.45, 1.25))}
ROBOT_FAMILY = {"widowx": "bridge", "widowx_sink_camera_setup": "bridge", "google_robot_static": "google"}
XYZ_BOUNDS = {robot: FAMILY_BOUNDS[family] for robot, family in ROBOT_FAMILY.items()}     # per robot
MAX_POLICY_STEPS = 120
POLICY_INSTRUCTION_MAX_CHARS = 200
_ALL = ("move", "pick", "place", "push", "gripper", "hold", "policy", "done")
CONTROLS = {robot: _ALL for robot in ROBOT_FAMILY}
MOTIONS = ("move", "pick", "place", "push")  # the controls that plan a path; Episode.refusing() fails them
CONTRACT = ActionContract(CONTROLS, XYZ_BOUNDS, max_policy_steps=MAX_POLICY_STEPS,
                          policy_instruction_max=POLICY_INSTRUCTION_MAX_CHARS)


def bounds_of(robot):
    """The position bounds of a robot's actions."""
    return CONTRACT.bounds_of(robot)


def validate_action(action, robot):
    """The action as a clean dict, or ProgramError."""
    return CONTRACT.validate(action, robot)


__all__ = ["ANGLE_BOUNDS", "CONTRACT", "CONTROLS", "FAMILY_BOUNDS", "MAX_HOLD_STEPS", "MAX_POLICY_STEPS",
           "MOTIONS", "NOTE_MAX_CHARS", "POLICY_INSTRUCTION_MAX_CHARS", "ProgramError", "ROBOT_FAMILY",
           "XYZ_BOUNDS", "bounds_of", "validate_action"]

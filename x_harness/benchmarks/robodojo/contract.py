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
"""The RoboDojo action contract, as a specification (pure numpy and standard library).

RoboDojo is a two-arm ARX-X5 benchmark in Isaac Sim with three RGB cameras (head, left_wrist, right_wrist) and no
depth sensor. The paper's policy code drives it with three controls:

    {"control": "policy", "steps": n}            the base policy drives both arms for n env steps, n in [1, 250]
    {"control": "move", "targets": {label: x}}   end-effector targets for one or both arms (planned by cuRobo)
    {"control": "hold", "steps": n}              both arms and grippers hold for n env steps

plus an optional "note" string. An arm's end-effector state has the axes STATE_AXES. The target labels of "move" and
their bounds are defined by RoboDojo's own pose module, which is not part of this package: validate_action checks the
shape of an action and, when the caller passes them, the labels and bounds.

Perception: the main results give policy code 2D detections only (vision.detect on the three RGB images); the
run-time tier and pool studies add metric depth recovered from RGB (x_harness/tools/metric_depth.py describes the
method).
"""
import math

from x_harness.core.errors import ProgramError

MAX_STEPS = 250
NOTE_MAX_CHARS = 300
CAMERAS = ("head", "left_wrist", "right_wrist")
ARMS = ("left", "right")
STATE_AXES = ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg", "gripper")
CONTROLS = {"arx_x5": ("policy", "move", "hold")}
_ACTION_KEYS = frozenset({"control", "steps", "targets", "note"})


def _real(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_action(action, robot="arx_x5", *, labels=None, bounds=None):
    """The action as a clean dict, or ProgramError. labels: the valid target labels; bounds: {label: (low, high)};
    both come from the RoboDojo checkout and are checked only when given."""
    if not isinstance(action, dict):
        raise ProgramError(f"get_action returned {type(action).__name__}, expected a dict")
    extra = set(action) - _ACTION_KEYS
    if extra:
        raise ProgramError(f"unknown action keys {sorted(extra)}; allowed {sorted(_ACTION_KEYS)}")
    control = action.get("control")
    if control not in CONTROLS[robot]:
        raise ProgramError(f"control must be one of {list(CONTROLS[robot])}, got {control!r}")
    note = action.get("note") or ""
    if not isinstance(note, str) or len(note) > NOTE_MAX_CHARS:
        raise ProgramError(f"note must be a string of at most {NOTE_MAX_CHARS} characters")
    if control in ("policy", "hold"):
        steps = action.get("steps")
        if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
            raise ProgramError(f"{control} needs an int steps in [1, {MAX_STEPS}], got {steps!r}")
        if action.get("targets") is not None:
            raise ProgramError("targets is only for control='move'")
        return {"control": control, "steps": steps, "targets": None, "note": note}
    targets = action.get("targets")
    if action.get("steps") is not None:
        raise ProgramError("steps is not used by control='move'; the move speed is fixed")
    if not isinstance(targets, dict) or not targets:
        raise ProgramError("move needs a non-empty targets dict")
    clean = {}
    for label, value in targets.items():
        if labels is not None and label not in labels:
            raise ProgramError(f"unknown target {label!r}; valid: {', '.join(labels)}")
        if not _real(value):
            raise ProgramError(f"target {label!r} must be a finite number, got {value!r}")
        if bounds is not None and label in bounds and not bounds[label][0] <= float(value) <= bounds[label][1]:
            raise ProgramError(f"target {label!r}={value} is outside [{bounds[label][0]}, {bounds[label][1]}]")
        clean[label] = float(value)
    return {"control": "move", "steps": None, "targets": clean, "note": note}

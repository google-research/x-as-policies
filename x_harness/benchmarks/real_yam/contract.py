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
"""The Real YAM action contract and the audit limits of its policy code. Pure numpy and standard library.

The robot is driven only through the base policy's language prompts. An action is exactly one of

    {"control": "policy", "steps": n, "subgoal": prompt, "note"?}    n in 1..30; prompt: one of obs["valid_prompts"]
    {"control": "hold",   "steps": n, "note"?}
    {"control": "done",   "note"?}
    {"control": "abort",  "note"?}                                   refuse the episode (safe stop)

There is no Cartesian or joint control: policy code cannot send a target of its own. The subgoal is the policy
server's prompt, one to one. In a masked phase (tasks.py) a policy action is refused.

obs (env.program_obs): {"images": {"head", "left_wrist", "right_wrist"} uint8 RGB, read-only, "state": float32[14],
"left" / "right": {"joints": float32[6], "gripper": float}, "env_step", "step_lim", "valid_prompts", "phase_hint"}.
No depth, no camera calibration, no kinematics.

A program for a task with masked phases also defines reveal_query(self, query): the operator's query reaches the
program only through it, after the masked phases.

AUDIT_LIMITS: besides the usual audit (x_harness/program/host.py), a program may carry at most 400 numeric literals,
24 in one literal table and 8,000 characters of string literals, so it cannot memorize recordings.
"""
import re

import numpy as np

from x_harness.core.errors import ProgramError
from x_harness.program.host import AuditLimits

MAX_STEPS = 30
NOTE_MAX_CHARS = 500
SUBGOAL_MAX_CHARS = 300
CONTROLS = {"yam": ("policy", "hold", "done", "abort")}
ACTION_KEYS = {"policy": {"control", "steps", "subgoal", "note"}, "hold": {"control", "steps", "note"},
               "done": {"control", "note"}, "abort": {"control", "note"}}
AUDIT_LIMITS = AuditLimits(source_max=80_000, num_const_max=400, table_max=24, str_max=400, str_total_max=8000)
ALLOWED_IMPORTS = ("math", "numpy", "collections", "itertools", "functools", "statistics", "dataclasses", "typing",
                   "enum", "bisect", "heapq", "re")
MASKED_METHODS = {"reveal_query": 2}        # the extra method of a program for a task with masked phases
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def check_subgoal(value):
    """value (None or a stripped str) or ValueError: a subgoal is a non-empty str of at most SUBGOAL_MAX_CHARS
    characters without control characters."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"subgoal must be a str or None, got {type(value).__name__}")
    s = value.strip()
    if not s or len(s) > SUBGOAL_MAX_CHARS or _CONTROL_CHARS.search(s):
        raise ValueError(f"subgoal must be a non-empty string of at most {SUBGOAL_MAX_CHARS} characters without "
                         "control characters")
    return s


def validate_action(action, valid_prompts, policy_allowed=True):
    """The action normalized, or ProgramError: one of the four controls with exactly its keys; steps an int 1..30;
    a policy subgoal that is one of the server's prompts."""
    if not isinstance(action, dict):
        raise ProgramError(f"get_action returned {type(action).__name__}, not a dict")
    control = action.get("control")
    if control not in ACTION_KEYS:
        raise ProgramError(f"control {control!r} is not one of policy / hold / done / abort")
    extra = set(action) - ACTION_KEYS[control]
    if extra:
        raise ProgramError(f"{control} action has unknown keys {sorted(map(str, extra))}")
    note = action.get("note", "")
    if not isinstance(note, str):
        raise ProgramError("note must be a str")
    out = {"control": control, "note": note[:NOTE_MAX_CHARS]}
    if control in ("policy", "hold"):
        steps = action.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or not 1 <= steps <= MAX_STEPS:
            raise ProgramError(f"steps must be an int in 1..{MAX_STEPS}, got {steps!r}")
        out["steps"] = int(steps)
    if control == "policy":
        if not policy_allowed:
            raise ProgramError("a policy action is not allowed in a masked phase")
        try:
            subgoal = check_subgoal(action.get("subgoal"))
        except ValueError as exc:
            raise ProgramError(str(exc)) from exc
        if subgoal is None or subgoal not in valid_prompts:
            raise ProgramError(f"subgoal {subgoal!r} is not one of the policy server's prompts")
        out["subgoal"] = subgoal
    return out

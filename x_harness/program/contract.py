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
"""The one contract between the harness and policy code.

Policy code is a Python module that defines `class Program`. The runner makes one instance per episode and calls

    set_task(self, instruction, obs, vision)     once, before the first action
    get_action(self) -> dict                     the next action
    update_step(self, outcome, obs, vision)      after every action, with what it did and the new observation

and repeats get_action / update_step until the episode is over.

obs       a dict built by the benchmark. Common keys: "cameras": {name: {"rgb": uint8 (H, W, 3), "depth": int16
          millimetres or None, "K": 3x3, "T_w2c": 4x4}}, "tcp": {"xyz", "gripper_opening_m", "holding", ...},
          "controls": the action names this robot accepts, "remaining_steps", "env_step". A benchmark documents its
          own keys in its contract module.
vision    the perception tools (x_harness/tools/vision.py): vision.detect(image, text) and
          vision.get_scene_graph(image, depth, K, T_w2c, queries), with call budgets, plus any registered tool.
action    a dict with "control" and that control's fields, plus an optional "note" string:
              {"control": "move", "xyz": [x, y, z], "yaw_deg"?, "pitch_deg"?, "roll_deg"?, "gripper"?}
              {"control": "pick" | "place", "xyz": [x, y, z], ...angles}
              {"control": "push", "xyz": [...], "xyz_end": [...]}
              {"control": "gripper", "value": g}            +1 open ... -1 closed
              {"control": "hold", "steps": n}
              {"control": "policy", "instruction": s, "steps": n}    the base policy drives for n steps under s
              {"control": "done"}                           the program says the task is complete
          Each benchmark accepts a subset and may add its own (two-arm "move_both", a real robot's "abort"); its
          contract module checks every action before it runs.
outcome   a dict describing how the previous action went: at least "control" and "status".

A program may also be written in a structured form (x_harness/program/forms.py): the same three calls are then made
on an interpreter that runs the form's table, tree, operators or stages.

Errors. Anything the program does wrong (an exception, a timeout, an action the benchmark refuses) is a
ProgramError: the episode ends as a failure of the program. Simulator, server and network faults are
InfrastructureError and are never scored.
"""
from x_harness.core.errors import ProgramError

METHODS = {"set_task": 4, "get_action": 1, "update_step": 4}       # method -> positional parameters, self included
CONTROLS = ("move", "pick", "place", "push", "gripper", "hold", "policy", "done", "move_both", "abort")
NOTE_MAX_CHARS = 300

CONTRACT_TEXT = """Write one Python module that defines `class Program` with exactly these methods:

    def set_task(self, instruction, obs, vision):   # called once, before the first action
    def get_action(self):                           # returns the next action, a dict
    def update_step(self, outcome, obs, vision):    # called after every action

`Program()` is built without arguments. `obs` is a dict (cameras, tcp, controls, remaining_steps, ...), `vision`
gives the perception tools, `outcome` describes how the previous action went. An action is a dict with "control"
and that control's fields, plus an optional "note" string. Use only the controls listed in obs["controls"].
Rules: import only the allowed modules; no file, network or process access; no names or attributes that start and
end with two underscores; no bare `except:`; keep all state on `self`."""


def check_action_shape(action):
    """The action as a dict with a string "control" and a string "note", or ProgramError. The benchmark's own
    contract checks the fields and bounds of the control."""
    if not isinstance(action, dict):
        raise ProgramError(f"get_action returned {type(action).__name__}, expected a dict")
    control = action.get("control")
    if not isinstance(control, str) or not control:
        raise ProgramError(f"an action needs a string 'control', got {control!r}")
    note = action.get("note", "")
    if not isinstance(note, str):
        raise ProgramError("note must be a string")
    return action

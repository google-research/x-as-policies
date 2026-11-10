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

"""e5 T-Watchdog: runtime stagnation (R5) and oscillation (R6) rules over all controls (adapter
watchdog=True; RoboMMEEnvTool.execute_subgoal).

The window is the last 6 actions: the 5 executed ones recorded here plus the one being issued.
- Action key: control plus the subgoal text with every <r, c> binned to 8 px, or for a motion the
  target (and push end) binned to 0.02 m plus gripper and yaw (rounded to 0.01).
- No progress over the recorded actions: every executed TCP position stays within 0.015 m of the TCP
  at the start of the first of them, and the gripper opening spans less than 0.003 m.
- R5: the 5 recorded actions share one key with no progress -> warning "STAGNANT_6_CHUNKS" in the 5th
  one's execution; a 6th action with that key is replaced by an unstick action.
- R6: the 5 recorded actions are A, B, A, B, A (A != B) with no progress -> "OSCILLATING_6_CHUNKS";
  a 6th action B is replaced by an unstick action.
After an unstick the window is cleared. The definitions above are ours (protocol change log, e5
registration); the design doc gives the rules in prose (docs/e5_expanded_x_and_tools_design.md 4.4).
e5 fix B (adapter watchdog_wait_exempt=True; protocol change log, e5 fix B): a wait (control "hold", a move
with no target, or a policy chunk on RoboMME's wait subgoal "remain static") is neither checked nor
recorded, so waiting in place does not count as stagnation and does not break a pattern of other actions.
"""
import math
import re

import numpy as np

WINDOW = 6
PIXEL_BIN = 8
METRE_BIN = 0.02
MAX_DISPLACEMENT = 0.015
MAX_GRIPPER_RANGE = 0.003
STAGNANT, OSCILLATING = "STAGNANT_6_CHUNKS", "OSCILLATING_6_CHUNKS"
WAIT_SUBGOAL = "remain static"
POINT = re.compile(r"<\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*>")


def _bin_text(text):
    if text is None:
        return None
    return POINT.sub(lambda m: f"<{math.floor(float(m.group(1)) / PIXEL_BIN)},{math.floor(float(m.group(2)) / PIXEL_BIN)}>", text)


def _bin_point(point):
    return None if point is None else tuple(math.floor(float(v) / METRE_BIN) for v in point)


def _round(value):
    return None if value is None else round(float(value), 2)


def action_key(action):
    if action.control in ("policy", "hold"):
        return (action.control, _bin_text(action.subgoal_prompt))
    return (action.control, _bin_point(action.target), _bin_point(action.target_end),
            _round(action.gripper), _round(action.yaw))


def is_wait(action):
    """e5 fix B: control "hold", a move with no target (gripper only), or a policy chunk on WAIT_SUBGOAL."""
    if action.control == "hold":
        return True
    if action.control == "move":
        return action.target is None
    if action.control == "policy":
        return (action.subgoal_prompt or "").strip().rstrip(".").strip().lower() == WAIT_SUBGOAL
    return False


class LoopWatchdog:
    def __init__(self, wait_exempt=False):
        self.wait_exempt = wait_exempt
        self.records = []

    def exempt(self, action):
        """With wait_exempt (e5 fix B), a wait is neither checked nor recorded."""
        return self.wait_exempt and is_wait(action)

    def clear(self):
        self.records = []

    def _pattern(self):
        """(rule, warning, key that the next action must have to be replaced) of the recorded window."""
        if len(self.records) < WINDOW - 1 or not self._no_progress():
            return None
        keys = [r["key"] for r in self.records]
        if len(set(keys)) == 1:
            return "R5", STAGNANT, keys[0]
        a, b = keys[0], keys[1]
        if a != b and keys == [a, b, a, b, a]:
            return "R6", OSCILLATING, b
        return None

    def _no_progress(self):
        start = self.records[0]["start_tcp"]
        tcps = np.concatenate([np.asarray(r["tcps"], dtype=np.float64).reshape(-1, 3) for r in self.records])
        grips = np.concatenate([[self.records[0]["start_gripper"]], *[np.asarray(r["grippers"], dtype=np.float64)
                                                                       for r in self.records]])
        displacement = float(np.max(np.linalg.norm(tcps - np.asarray(start), axis=1))) if len(tcps) else 0.0
        return displacement < MAX_DISPLACEMENT and float(np.ptp(grips)) < MAX_GRIPPER_RANGE

    def check(self, action):
        """Before execution: the rule ("R5" / "R6") under which this action is replaced, else None."""
        if self.exempt(action):
            return None
        pattern = self._pattern()
        if pattern is not None and action_key(action) == pattern[2]:
            return pattern[0]
        return None

    def record(self, action, start_tcp, start_gripper, tcps, grippers):
        """After execution: keeps the last 5 actions; returns (rule, warning) or None."""
        if self.exempt(action):
            return None
        self.records.append({"key": action_key(action), "start_tcp": [float(v) for v in start_tcp],
                             "start_gripper": float(start_gripper), "tcps": [[float(v) for v in p] for p in tcps],
                             "grippers": [float(g) for g in grippers]})
        self.records = self.records[-(WINDOW - 1):]
        pattern = self._pattern()
        return None if pattern is None else pattern[:2]

    def summary(self):
        """The recorded window for the execution log: keys and the progress measures."""
        if not self.records:
            return {"window": 0}
        start = np.asarray(self.records[0]["start_tcp"])
        tcps = np.concatenate([np.asarray(r["tcps"], dtype=np.float64).reshape(-1, 3) for r in self.records])
        grips = np.concatenate([[self.records[0]["start_gripper"]], *[r["grippers"] for r in self.records]])
        return {"window": len(self.records), "keys": [repr(r["key"]) for r in self.records],
                "max_displacement_m": round(float(np.max(np.linalg.norm(tcps - start, axis=1))) if len(tcps) else 0.0, 4),
                "gripper_range_m": round(float(np.ptp(grips)), 4)}

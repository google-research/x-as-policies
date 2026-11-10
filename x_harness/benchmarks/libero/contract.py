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

"""E10 LIBERO action contract and the vision object programs see. Pure numpy + stdlib (no robosuite import).

Port of scripts/e8/tracks/rc/sim/contract.py (E8 RoboCasa365), the same controls and checks; only the robot name, the
action bounds and this text differ. An action is a dict with "control" and the fields of that control (plus an optional
"note" string):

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
left out keep the current TCP orientation. Bounds and caps are our choices: XYZ_BOUNDS is the box in front of the arm
over the table (table tops at z = -0.012 to 0.017, every task object of inits 10-34 within x 0.24-0.74, |y| <= 0.33,
z <= 0.12 at the start: scene probe 2026-10-09, evaluation run, except objects that LIBERO-PRO's start throws off the
table) up to the arm's reach (Panda: about 0.855 m from its shoulder joint, 0.333 m above the base).
"""
import math
import time

import numpy as np

XYZ_BOUNDS = ((-0.10, 0.95), (-0.60, 0.60), (-0.10, 0.90))
ANGLE_BOUNDS = {"yaw_deg": (-360.0, 360.0), "pitch_deg": (-180.0, 180.0), "roll_deg": (-180.0, 180.0)}
MAX_HOLD_STEPS = 100
MAX_POLICY_STEPS = 300
POLICY_INSTRUCTION_MAX_CHARS = 200
NOTE_MAX_CHARS = 300
CONTROLS = {"panda": ("move", "pick", "place", "push", "gripper", "hold", "policy", "done")}
MOTIONS = ("move", "pick", "place", "push")  # the controls that plan a path; the stress run refuses them in turn
_FIELDS = {"move": {"xyz", "yaw_deg", "pitch_deg", "roll_deg", "gripper"},
           "pick": {"xyz", "yaw_deg", "pitch_deg", "roll_deg"},
           "place": {"xyz", "yaw_deg", "pitch_deg", "roll_deg"},
           "push": {"xyz", "xyz_end", "yaw_deg", "pitch_deg", "roll_deg", "gripper"},
           "gripper": {"value"}, "hold": {"steps"}, "policy": {"instruction", "steps"}, "done": set()}
_REQUIRED = {"move": {"xyz"}, "pick": {"xyz"}, "place": {"xyz"}, "push": {"xyz", "xyz_end"},
             "gripper": {"value"}, "hold": {"steps"}, "policy": {"instruction", "steps"}, "done": set()}
DETECT_MAX_PHRASES = 16
DETECT_MAX_CHARS = 200
VISION_CALLS_PER_PROGRAM_CALL = 16
VISION_CALLS_PER_EPISODE = 200
SCENE_GRAPH_THRESHOLD = 0.15  # = e5 T-Perc3D's default


class ProgramError(Exception):
    """The program broke the contract."""


def _real(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


def _xyz(name, value):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3 or not all(_real(v) for v in value):
        raise ProgramError(f"{name} must be 3 finite numbers [x, y, z], got {value!r}")
    out = [float(v) for v in value]
    for axis, v, (lo, hi) in zip("xyz", out, XYZ_BOUNDS):
        if not lo <= v <= hi:
            raise ProgramError(f"{name} {axis}={v:.3f} is outside [{lo}, {hi}]")
    return out


def _steps(control, steps, cap):
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or not 1 <= steps <= cap:
        raise ProgramError(f"{control} needs an int steps in [1, {cap}], got {steps!r}")
    return int(steps)


def validate_action(action, robot):
    """The action as a clean dict, or ProgramError."""
    if not isinstance(action, dict):
        raise ProgramError(f"get_action returned {type(action).__name__}, expected a dict")
    control = action.get("control")
    if control not in CONTROLS[robot]:
        raise ProgramError(f"control must be one of {list(CONTROLS[robot])}, got {control!r}")
    keys = set(action) - {"control", "note"}
    if keys - _FIELDS[control]:
        raise ProgramError(f"{control} does not take {sorted(keys - _FIELDS[control])}; "
                           f"allowed {sorted(_FIELDS[control])}")
    if _REQUIRED[control] - keys:
        raise ProgramError(f"{control} needs {sorted(_REQUIRED[control] - keys)}")
    note = action.get("note") or ""
    if not isinstance(note, str) or len(note) > NOTE_MAX_CHARS:
        raise ProgramError(f"note must be a string of at most {NOTE_MAX_CHARS} characters")
    out = {"control": control, "note": note}
    for key in ("xyz", "xyz_end"):
        if key in action:
            out[key] = _xyz(key, action[key])
    for key, (lo, hi) in ANGLE_BOUNDS.items():
        if action.get(key) is not None:
            if not _real(action[key]) or not lo <= float(action[key]) <= hi:
                raise ProgramError(f"{key} must be a number in [{lo}, {hi}], got {action[key]!r}")
            out[key] = float(action[key])
    for key in ("gripper", "value"):
        if action.get(key) is not None:
            if not _real(action[key]) or not -1.0 <= float(action[key]) <= 1.0:
                raise ProgramError(f"{key} must be a number in [-1, 1], got {action[key]!r}")
            out[key] = float(action[key])
    if control == "hold":
        out["steps"] = _steps(control, action["steps"], MAX_HOLD_STEPS)
    if control == "policy":
        text = action["instruction"]
        if not isinstance(text, str) or not 1 <= len(text.strip()) or len(text) > POLICY_INSTRUCTION_MAX_CHARS:
            raise ProgramError(f"policy needs an instruction string of 1 to {POLICY_INSTRUCTION_MAX_CHARS} "
                               f"characters, got {text!r}")
        out["instruction"] = text
        out["steps"] = _steps(control, action["steps"], MAX_POLICY_STEPS)
    return out


class Vision:
    """What a program sees as ``vision``: detect and get_scene_graph with input checks and call budgets.

    fm: an FMVision-like client with _post(route, payload); scene_graph_fn: perception.scene_graph.
    (scripts/e7/ms3/contract.py's Vision, unchanged.)
    """

    def __init__(self, fm, scene_graph_fn):
        self._fm, self._scene_graph = fm, scene_graph_fn
        self._window = 0
        self.calls, self.seconds = 0, 0.0

    def start_window(self):
        self._window = 0

    def _admit(self, image, text, threshold):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be a uint8 (H, W, 3) array")
        phrases = [text] if isinstance(text, str) else text
        if not isinstance(phrases, (list, tuple)) or not 1 <= len(phrases) <= DETECT_MAX_PHRASES or not all(
                isinstance(p, str) and 0 < len(p.strip()) <= DETECT_MAX_CHARS for p in phrases):
            raise ValueError(f"text must be a phrase or a list of 1 to {DETECT_MAX_PHRASES} non-empty phrases "
                             f"of at most {DETECT_MAX_CHARS} characters")
        if threshold is not None and not (_real(threshold) and 0.0 < float(threshold) < 1.0):
            raise ValueError("threshold must be None or a number in (0, 1)")
        if self._window >= VISION_CALLS_PER_PROGRAM_CALL:
            raise ValueError(f"at most {VISION_CALLS_PER_PROGRAM_CALL} vision calls per program call")
        if self.calls >= VISION_CALLS_PER_EPISODE:
            raise ValueError(f"at most {VISION_CALLS_PER_EPISODE} vision calls per episode")
        self._window += 1
        self.calls += 1
        return list(phrases)

    def detect(self, image, text, threshold=None):
        """Every candidate above threshold, best first: {"box": [r0, c0, r1, c1], "score", "label", "centroid"}."""
        phrases = self._admit(image, text, threshold)
        payload = {"image": np.ascontiguousarray(image), "text": phrases}
        if threshold is not None:
            payload["threshold"] = float(threshold)
        started = time.monotonic()
        try:
            dets = self._fm._post("detect", payload)
        finally:
            self.seconds += time.monotonic() - started
        return [{k: d[k] for k in ("box", "score", "label", "centroid") if k in d} for d in dets]

    def get_scene_graph(self, image, depth, K, T_w2c, queries, threshold=None, n_points=0):
        """3D objects of the queries in one camera frame: {"objects": [{"id", "label", "score", "xyz", "extent",
        "z_top", "yaw_deg", "major_m", "minor_m", "color", "pixels", "box", "points"?}], "relations": [...]}."""
        phrases = self._admit(image, queries, threshold)
        depth, K, T_w2c = np.asarray(depth), np.asarray(K, dtype=np.float64), np.asarray(T_w2c, dtype=np.float64)
        if depth.shape[:2] != image.shape[:2] or K.shape != (3, 3) or T_w2c.size not in (12, 16):
            raise ValueError("depth must match the image; K must be 3x3 and T_w2c 3x4 or 4x4")
        thr = SCENE_GRAPH_THRESHOLD if threshold is None else float(threshold)
        started = time.monotonic()
        try:
            dets = self._fm._post("detect_masks", {"image": np.ascontiguousarray(image), "text": phrases,
                                                   "threshold": thr})
        finally:
            self.seconds += time.monotonic() - started
        return self._scene_graph(dets, image, depth, K, T_w2c, n_points=n_points)

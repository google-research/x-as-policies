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

"""Fixed interpreter of R-FORM (R-TAG): the evaluation loop loads this file, with program.py bundled into it.

The loop makes Program() (the class at the end of this file) without arguments, calls set_task once at env
step 0, then get_action and update_step alternately, each under the time limits. Program() runs program.py
once, in a namespace of its own; the methods below read the structure program.py defines and run it.
"""
import linecache

import numpy as np

SOURCE = None  # the bundler sets this to the text of program.py, unchanged
IDLE = {"control": "hold", "steps": 20, "note": "interpreter: no action from program.py"}
PREDEFINED = {}  # names that program.py finds already defined when it runs


def load():
    """The namespace of program.py after its module-level code has run; tracebacks name it program.py."""
    linecache.cache["program.py"] = (len(SOURCE), None, SOURCE.splitlines(True), "program.py")
    namespace = {"__name__": "program", **PREDEFINED}
    exec(compile(SOURCE, "program.py", "exec", dont_inherit=True), namespace)
    return namespace


def context(obs, outcome, vision):
    """ctx: the keys of obs, plus "outcome" (of the action just run; None before the first) and "vision"."""
    return {**obs, "outcome": outcome, "vision": vision}


def program_class(namespace, methods):
    cls = namespace.get("Program")
    if not isinstance(cls, type) or not all(callable(getattr(cls, m, None)) for m in methods):
        raise ValueError(f"program.py must define class Program with the methods {', '.join(methods)}")
    return cls


# ---- R-CELL: program.py's STAGES and keypoints are run as keypoint-constrained stages ----
import itertools

RESERVED = ("start", "update_keypoints")
# The action bounds (the same as the runtime checks); every point a stage commands is clipped into them.
BOUNDS = ((-0.40, 1.30), (-1.10, 1.10), (0.00, 2.00))
ANGLES = {"yaw_deg": (-360.0, 360.0), "pitch_deg": (-180.0, 180.0), "roll_deg": (-180.0, 180.0)}
MODES = {"move": (set(), {"target", "cost", "gripper", *ANGLES}), "pick": (set(), {"target", "cost", *ANGLES}),
         "place": (set(), {"target", "cost", *ANGLES}), "push": ({"target", "target_end"}, {"gripper", *ANGLES}),
         "gripper": ({"value"}, set()), "hold": ({"steps"}, set()),
         "policy": ({"instruction", "steps"}, set())}  # per mode: the keys it needs and may also have
STEPS_CAP = {"hold": 100, "policy": 300}
INSTRUCTION_MAX_CHARS = 200
POINT_MODES = ("move", "pick", "place")  # exactly one of target and cost
SCHEMA = ("a stage dict has 'name' (distinct str), 'mode', 'done', 'actions' (int >= 1), 'on_timeout' (stage name), "
          "optional 'fail' with 'on_fail' (stage name); done and fail name Program methods; modes 'move', 'pick' and "
          "'place' need exactly one of 'target' and 'cost' (Program methods) and may have 'yaw_deg' (in [-360, 360]), "
          "'pitch_deg' and 'roll_deg' (in [-180, 180]), and 'move' also 'gripper' (in [-1, 1]); mode 'push' needs "
          "'target' and 'target_end' (Program methods) and may have the angles and 'gripper'; mode 'gripper' needs "
          "'value' (in [-1, 1]), mode 'hold' needs 'steps' (int in [1, 100]) and mode 'policy' needs 'instruction' "
          "(str of 1 to 200 characters) and 'steps' (int in [1, 300]), and nothing else")
# Cost stages: first minimum on a coarse grid around the TCP and each keypoint, then on a fine grid.
COARSE_XY, COARSE_Z, FINE = np.arange(-3, 4) * 0.03, np.arange(0, 7) * 0.03, np.arange(-3, 4) * 0.01


def check_stages(stages, cls):
    names = [s.get("name") if isinstance(s, dict) else None for s in stages] if isinstance(stages, list) else []
    if not (names and all(isinstance(n, str) for n in names) and len(set(names)) == len(names)):
        raise ValueError(f"STAGES is a non-empty list; {SCHEMA}")
    method = lambda v: isinstance(v, str) and v not in RESERVED and callable(getattr(cls, v, None))
    for s in stages:
        need, may = MODES.get(s.get("mode"), (set(), set()))
        need = {"name", "mode", "done", "actions", "on_timeout"} | need
        number = lambda k, lo, hi: k not in s or (type(s[k]) in (int, float) and lo <= s[k] <= hi)
        if not (s.get("mode") in MODES and need <= set(s) <= need | may | {"fail", "on_fail"}
                and (s["mode"] not in POINT_MODES or ("target" in s) != ("cost" in s))
                and ("fail" in s) == ("on_fail" in s)
                and all(method(s[k]) for k in ("target", "target_end", "cost", "done", "fail") if k in s)
                and all(s[k] in names for k in ("on_timeout", "on_fail") if k in s)
                and type(s["actions"]) is int and s["actions"] >= 1
                and type(s.get("steps", 1)) is int and number("steps", 1, STEPS_CAP.get(s["mode"], 0))
                and (s["mode"] != "policy" or (type(s["instruction"]) is str and s["instruction"].strip() != ""
                                               and len(s["instruction"]) <= INSTRUCTION_MAX_CHARS))
                and number("gripper", -1, 1) and number("value", -1, 1)
                and all(number(k, lo, hi) for k, (lo, hi) in ANGLES.items())):
            raise ValueError(f"stage {s['name']!r} is malformed ({SCHEMA}): {s!r}")


def clip(p):
    return np.array([min(max(float(v), lo), hi) for v, (lo, hi) in zip(p, BOUNDS)])


class Program:
    """What the evaluation loop calls."""

    def __init__(self):
        namespace = load()
        self.cls = program_class(namespace, RESERVED)
        self.stages = namespace.get("STAGES")
        check_stages(self.stages, self.cls)
        self.names, self.program, self.ctx = [s["name"] for s in self.stages] + ["END"], None, None
        self.i, self.count, self.path, self.moves = 0, 0, [self.names[0]], {"done": 0, "fail": 0, "timeout": 0}

    def set_task(self, instruction, obs, vision):
        bad = sorted({s["mode"] for s in self.stages} - set(obs["controls"]))
        if bad:
            raise ValueError(f"stage modes {bad} are not controls of this robot ({', '.join(obs['controls'])})")
        self.program, self.ctx = self.cls(), context(obs, None, vision)
        self.program.start(instruction, self.ctx)

    def go(self, i, why):
        self.i, self.count, self.moves[why], self.path = i, 0, self.moves[why] + 1, (self.path + [self.names[i]])[-20:]

    def point(self, s, key, tcp, kp):
        """The stage's point for key "target" or "target_end" (a method's return value) or "cost" (grid search)."""
        fn = getattr(self.program, s[key])
        fresh = lambda: {k: v.copy() for k, v in kp.items()}
        if key != "cost":
            p = np.asarray(fn({**tcp, "xyz": tcp["xyz"].copy()}, fresh()), dtype=float).reshape(-1)
            if p.shape == (3,) and np.all(np.isfinite(p)):
                return clip(p)
            raise ValueError(f"{key} {s[key]!r} must return a finite [x, y, z]")
        for xy, z, bases in ((COARSE_XY, COARSE_Z, [tcp["xyz"], *(kp[k] for k in sorted(kp, key=str))]), (FINE, FINE, None)):
            cands = [clip((b[0] + i, b[1] + j, b[2] + k)) for b in bases or [p]
                     for i, j, k in itertools.product(xy, xy, z)]
            vals = np.nan_to_num([float(fn(c.copy(), fresh())) for c in cands], nan=np.inf, posinf=np.inf, neginf=np.inf)
            p = cands[int(np.argmin(vals))]
        if np.isfinite(vals.min()):
            return p
        raise ValueError(f"cost {s['cost']!r} is not finite at any candidate point")

    def get_action(self):
        kp = {k: np.asarray(v, dtype=float).reshape(3) for k, v in self.program.update_keypoints(self.ctx).items()}
        tcp = {**self.ctx["tcp"], "xyz": np.asarray(self.ctx["tcp"]["xyz"], dtype=float).reshape(3)}
        holds = lambda name: bool(name and getattr(self.program, name)({**tcp, "xyz": tcp["xyz"].copy()},
                                                                       {k: v.copy() for k, v in kp.items()}))
        for first in (True, False):  # skip the done stages, then at most one fail or timeout move, and skip again
            while self.i < len(self.stages) and holds(self.stages[self.i]["done"]):
                self.go(self.i + 1, "done")
            s = self.stages[self.i] if self.i < len(self.stages) else None
            why = first and s and ("fail" if holds(s.get("fail")) else "timeout" * (self.count >= s["actions"]))
            if why:
                self.go(self.names.index(s["on_" + why]), why)
        if s is None:
            return dict(IDLE)
        self.count += 1
        note = f"R-CELL stage {s['name']}"[:300]
        mode = s["mode"]
        if mode == "hold":
            return {"control": "hold", "steps": s["steps"], "note": note}
        if mode == "policy":
            return {"control": "policy", "instruction": s["instruction"], "steps": s["steps"], "note": note}
        if mode == "gripper":
            return {"control": "gripper", "value": float(s["value"]), "note": note}
        xyz = lambda key: [round(float(v), 4) for v in self.point(s, key, tcp, kp)]
        action = {"control": mode, "xyz": xyz("target" if "target" in s else "cost"), "note": note}
        if mode == "push":
            action["xyz_end"] = xyz("target_end")
        action.update({k: float(s[k]) for k in ("gripper", *ANGLES) if k in s})
        return action

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)

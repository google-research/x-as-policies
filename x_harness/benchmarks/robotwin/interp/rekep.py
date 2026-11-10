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
# ---- R-CELL: program.py's STAGES and keypoints are run as keypoint-constrained stages ----
import itertools

RESERVED = ("start", "update_keypoints")
# The action bounds (the same as the runtime checks); every point a stage commands is clipped into them.
BOUNDS = ((-0.75, 0.75), (-0.55, 0.45), (0.60, 1.30))
ARMS = ("left", "right")
ANGLES = {"yaw_deg": (-360.0, 360.0), "pitch_deg": (-180.0, 180.0), "roll_deg": (-180.0, 180.0)}
MODES = {"move": ({"arm"}, {"target", "cost", "gripper", *ANGLES}), "pick": ({"arm"}, {"target", "cost", *ANGLES}),
         "place": ({"arm"}, {"target", "cost", *ANGLES}),
         "push": ({"arm", "target", "target_end"}, {"gripper", *ANGLES}), "gripper": ({"arm", "value"}, set()),
         "move_both": ({"left", "right"}, set()), "hold": ({"steps"}, set()),
         "policy": ({"instruction", "steps"}, set())}  # per mode: the keys it needs and may also have
BOTH = ({"target"}, {"gripper", *ANGLES})  # move_both's "left" and "right" dicts: the keys they need and may have
STEPS_CAP = {"hold": 100, "policy": 300}
INSTRUCTION_MAX_CHARS = 200
POINT_MODES = ("move", "pick", "place")  # exactly one of target and cost
SCHEMA = ("a stage dict has 'name' (distinct str), 'mode', 'done', 'actions' (int >= 1), 'on_timeout' (stage name), "
          "optional 'fail' with 'on_fail' (stage name); done and fail name Program methods; modes 'move', 'pick', "
          "'place', 'push' and 'gripper' need 'arm' ('left' or 'right'); 'move', 'pick' and 'place' need exactly one "
          "of 'target' and 'cost' (Program methods) and may have 'yaw_deg' (in [-360, 360]), 'pitch_deg' and "
          "'roll_deg' (in [-180, 180]), and 'move' also 'gripper' (in [-1, 1]); mode 'push' needs 'target' and "
          "'target_end' (Program methods) and may have the angles and 'gripper'; mode 'gripper' needs 'value' (in "
          "[-1, 1]); mode 'move_both' needs 'left' and 'right', each a dict with 'target' (a Program method) and "
          "optionally the angles and 'gripper'; mode 'hold' needs 'steps' (int in [1, 100]) and mode 'policy' needs "
          "'instruction' (str of 1 to 200 characters) and 'steps' (int in [1, 300]), and nothing else")
# Cost stages: first minimum on a coarse grid around the stage arm's TCP and each keypoint, then on a fine grid.
COARSE_XY, COARSE_Z, FINE = np.arange(-3, 4) * 0.03, np.arange(0, 7) * 0.03, np.arange(-3, 4) * 0.01


def check_stages(stages, cls):
    names = [s.get("name") if isinstance(s, dict) else None for s in stages] if isinstance(stages, list) else []
    if not (names and all(isinstance(n, str) for n in names) and len(set(names)) == len(names)):
        raise ValueError(f"STAGES is a non-empty list; {SCHEMA}")
    method = lambda v: isinstance(v, str) and v not in RESERVED and callable(getattr(cls, v, None))
    number = lambda d, k, lo, hi: k not in d or (type(d[k]) in (int, float) and lo <= d[k] <= hi)
    for s in stages:
        need, may = MODES.get(s.get("mode"), (set(), set()))
        need = {"name", "mode", "done", "actions", "on_timeout"} | need
        subs = [s[a] for a in ARMS if a in s] if s.get("mode") == "move_both" else []
        if not (s.get("mode") in MODES and need <= set(s) <= need | may | {"fail", "on_fail"}
                and (s["mode"] not in POINT_MODES or ("target" in s) != ("cost" in s))
                and ("fail" in s) == ("on_fail" in s)
                and ("arm" not in s or s["arm"] in ARMS)
                and all(isinstance(d, dict) and BOTH[0] <= set(d) <= BOTH[0] | BOTH[1] for d in subs)
                and all(method(d[k]) for d in [s, *subs] for k in ("target", "target_end", "cost", "done", "fail")
                        if k in d)
                and all(s[k] in names for k in ("on_timeout", "on_fail") if k in s)
                and type(s["actions"]) is int and s["actions"] >= 1
                and type(s.get("steps", 1)) is int and number(s, "steps", 1, STEPS_CAP.get(s["mode"], 0))
                and (s["mode"] != "policy" or (type(s["instruction"]) is str and s["instruction"].strip() != ""
                                               and len(s["instruction"]) <= INSTRUCTION_MAX_CHARS))
                and all(number(d, "gripper", -1, 1) and number(d, "value", -1, 1)
                        and all(number(d, k, lo, hi) for k, (lo, hi) in ANGLES.items()) for d in [s, *subs])):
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

    def point(self, spec, key, arm, tcp, kp):
        """The point for key "target" or "target_end" (a method's return value) or "cost" (grid search around arm's
        TCP); spec is the stage, or one arm's dict of a move_both stage."""
        fn = getattr(self.program, spec[key])
        fresh = lambda: {k: v.copy() for k, v in kp.items()}
        if key != "cost":
            p = np.asarray(fn({a: {**t, "xyz": t["xyz"].copy()} for a, t in tcp.items()}, fresh()),
                           dtype=float).reshape(-1)
            if p.shape == (3,) and np.all(np.isfinite(p)):
                return clip(p)
            raise ValueError(f"{key} {spec[key]!r} must return a finite [x, y, z]")
        bases = [tcp[arm]["xyz"], *(kp[k] for k in sorted(kp, key=str))]
        for xy, z, bases in ((COARSE_XY, COARSE_Z, bases), (FINE, FINE, None)):
            cands = [clip((b[0] + i, b[1] + j, b[2] + k)) for b in bases or [p]
                     for i, j, k in itertools.product(xy, xy, z)]
            vals = np.nan_to_num([float(fn(c.copy(), fresh())) for c in cands], nan=np.inf, posinf=np.inf, neginf=np.inf)
            p = cands[int(np.argmin(vals))]
        if np.isfinite(vals.min()):
            return p
        raise ValueError(f"cost {spec['cost']!r} is not finite at any candidate point")

    def get_action(self):
        kp = {k: np.asarray(v, dtype=float).reshape(3) for k, v in self.program.update_keypoints(self.ctx).items()}
        tcp = {a: {**self.ctx["tcp"][a], "xyz": np.asarray(self.ctx["tcp"][a]["xyz"], dtype=float).reshape(3)}
               for a in ARMS}
        holds = lambda name: bool(name and getattr(self.program, name)(
            {a: {**t, "xyz": t["xyz"].copy()} for a, t in tcp.items()}, {k: v.copy() for k, v in kp.items()}))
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
        xyz = lambda spec, key, arm: [round(float(v), 4) for v in self.point(spec, key, arm, tcp, kp)]
        extra = lambda spec: {k: float(spec[k]) for k in ("gripper", *ANGLES) if k in spec}
        if mode == "move_both":
            return {"control": "move_both", "note": note,
                    **{a: {"xyz": xyz(s[a], "target", a), **extra(s[a])} for a in ARMS}}
        arm = s["arm"]
        if mode == "gripper":
            return {"control": "gripper", "arm": arm, "value": float(s["value"]), "note": note}
        action = {"control": mode, "arm": arm, "xyz": xyz(s, "target" if "target" in s else "cost", arm), "note": note}
        if mode == "push":
            action["xyz_end"] = xyz(s, "target_end", arm)
        action.update(extra(s))
        return action

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)

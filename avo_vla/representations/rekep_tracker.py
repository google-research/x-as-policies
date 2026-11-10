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

"""Fixed keypoint-stage interpreter (e5 arm X-ReKep): runs the STAGES and keypoints that program.py defines."""
import itertools

import numpy as np

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

from .camera import world_to_pixel
from .kinematics import eef_position, gripper_opening
from .program import STAGES, Program

CAMERA = ("front_depth", "front_camera_intrinsic", "front_camera_extrinsic")
# Left out of ctx["execution"], so that no stage function can depend on a count.
COUNTS = ("infer_count", "chunk_lengths", "history_updates", "primitive_steps")
RESERVED = ("start", "update_keypoints")
MODES = {"primitive_move": ({"step_budget"}, {"gripper", "yaw"}), "primitive_press": ({"step_budget"}, {"yaw"}),
         "vla_grounded": ({"subgoal"}, set())}  # per mode: the keys it needs and the ones it may also have
SCHEMA = ("a stage dict has 'name' (distinct str), 'mode', one of 'target' and 'cost', 'done', 'chunks' (int >= 1), "
          "'on_timeout' (stage name), optional 'fail' with 'on_fail' (stage name); target, cost, done and fail name "
          "Program methods; primitive_move needs 'step_budget' (int in [1, 300]), may have 'gripper' (in [-1, 1]) and "
          "'yaw'; primitive_press needs 'step_budget', may have 'yaw'; vla_grounded needs 'subgoal' (str with {point})")
# Cost stages: first minimum on a coarse grid around the TCP and each keypoint, then on a fine grid; z is clipped at 0.
COARSE_XY, COARSE_Z, FINE = np.arange(-3, 4) * 0.03, np.arange(0, 7) * 0.03, np.arange(-3, 4) * 0.01
IDLE = {"subgoal_prompt": None, "step_budget": 16, "language_mode": "symbolic"}


def context(goal, obs, vision_tool, states, frames):
    states = [np.asarray(s, dtype=float).reshape(-1) for s in states if s is not None]
    return {"task_goal": goal, "robot_state": states[-1] if states else None, "vision_tool": vision_tool,
            "eef": np.array([eef_position(s) for s in states], dtype=float).reshape(-1, 3),
            "gripper": np.array([gripper_opening(s) for s in states], dtype=float),
            "frames": [f for f in frames if f is not None], "front_image": obs.get("front_image"),
            "wrist_image": obs.get("wrist_image"), **{k: obs[k] for k in CAMERA if k in obs},
            "execution": {k: v for k, v in dict(obs.get("execution") or {}).items() if k not in COUNTS}}


def check_stages():
    names = [s.get("name") if isinstance(s, dict) else None for s in STAGES] if isinstance(STAGES, list) else []
    if not (all(callable(getattr(Program, m, None)) for m in RESERVED) and names
            and all(isinstance(n, str) for n in names) and len(set(names)) == len(names)):
        raise ValueError(f"Program needs start and update_keypoints; STAGES is a non-empty list; {SCHEMA}")
    method = lambda v: isinstance(v, str) and v not in RESERVED and callable(getattr(Program, v, None))
    for s in STAGES:
        need, may = MODES.get(s.get("mode"), (set(), set()))
        need = {"name", "mode", "done", "chunks", "on_timeout"} | need
        number = lambda k, lo=-np.inf, hi=np.inf: s.get(k) is None or (type(s[k]) in (int, float) and lo <= s[k] <= hi)
        if not (s.get("mode") in MODES and need <= set(s) <= need | may | {"target", "cost", "fail", "on_fail"}
                and ("target" in s) != ("cost" in s) and ("fail" in s) == ("on_fail" in s)
                and all(method(s[k]) for k in ("target", "cost", "done", "fail") if k in s)
                and all(s[k] in names for k in ("on_timeout", "on_fail") if k in s)
                and type(s["chunks"]) is int and s["chunks"] >= 1 and type(s.get("step_budget", 1)) is int
                and number("step_budget", 1, 300) and number("gripper", -1, 1) and number("yaw")
                and ("subgoal" not in s or isinstance(s["subgoal"], str) and "{point}" in s["subgoal"])):
            raise ValueError(f"stage {s['name']!r} is malformed ({SCHEMA}): {s!r}")


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        check_stages()
        self.names, self.program, self.goal, self.ctx = [s["name"] for s in STAGES] + ["END"], None, "", {}

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        obs, self.program, self.goal = dict(initial_obs or {}), Program(), task_goal
        self.i, self.count, self.path, self.moves = 0, 0, [self.names[0]], {"done": 0, "fail": 0, "timeout": 0}
        self.ctx = context(task_goal, obs, vision_tool, [obs.get("robot_state")], [obs.get("front_image")])
        self.program.start(task_goal, {**self.ctx, "first_frame": obs.get("first_frame"),
                                       "demo_frames": list(obs.get("demo_frames") or [])})

    def go(self, i, why):
        self.i, self.count, self.moves[why], self.path = i, 0, self.moves[why] + 1, (self.path + [self.names[i]])[-20:]

    def point(self, s, ee, kp):
        fn = getattr(self.program, s.get("target") or s["cost"])
        if "target" in s:
            p = np.asarray(fn(ee.copy(), dict(kp)), dtype=float).reshape(-1)
            if p.shape == (3,) and np.all(np.isfinite(p)):
                return p
            raise ValueError(f"target {s['target']!r} must return a finite [x, y, z]")
        for xy, z, bases in ((COARSE_XY, COARSE_Z, [ee, *(kp[k] for k in sorted(kp, key=str))]), (FINE, FINE, None)):
            cands = [np.array([b[0] + i, b[1] + j, max(b[2] + k, 0.0)])
                     for b in bases or [p] for i, j, k in itertools.product(xy, xy, z)]
            vals = np.nan_to_num([float(fn(c, dict(kp))) for c in cands], nan=np.inf, posinf=np.inf, neginf=np.inf)
            p = cands[int(np.argmin(vals))]
        if np.isfinite(vals.min()):
            return p
        raise ValueError(f"cost {s['cost']!r} is not finite at any candidate point")

    def get_action(self):
        kp = {k: np.asarray(v, dtype=float).reshape(3) for k, v in self.program.update_keypoints(self.ctx).items()}
        ee, grip = np.asarray(self.ctx["eef"][-1], dtype=float), float(self.ctx["gripper"][-1])
        holds = lambda name: bool(name and getattr(self.program, name)(ee.copy(), grip, dict(kp)))
        for first in (True, False):  # skip the done stages, then at most one fail or timeout move, and skip again
            while self.i < len(STAGES) and holds(STAGES[self.i]["done"]):
                self.go(self.i + 1, "done")
            s = STAGES[self.i] if self.i < len(STAGES) else None
            why = first and s and ("fail" if holds(s.get("fail")) else "timeout" * (self.count >= s["chunks"]))
            if why:
                self.go(self.names.index(s["on_" + why]), why)
        # Without the camera fields (only in the preflight) a vla_grounded stage cannot project its point.
        if s is None or (s["mode"] == "vla_grounded" and not all(k in self.ctx for k in CAMERA[1:])):
            return ExecutionAction(**IDLE)
        p, self.count = self.point(s, ee, kp), self.count + 1
        if s["mode"] == "vla_grounded":
            rc = world_to_pixel(p, self.ctx["front_camera_intrinsic"], self.ctx["front_camera_extrinsic"])
            size = np.shape(self.ctx["front_image"])[:2] or (256, 256)
            r, c = (int(round(min(max(float(v), 0.0), n - 1))) for v, n in zip(rc, size))
            return ExecutionAction(**{**IDLE, "subgoal_prompt": s["subgoal"].replace("{point}", f"<{r}, {c}>")})
        return ExecutionAction(control="move" if s["mode"] == "primitive_move" else "press", language_mode="symbolic",
                               target=[round(float(v), 4) for v in p], step_budget=s["step_budget"],
                               **{k: s[k] for k in ("gripper", "yaw") if k in s})

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        obs = dict(outcome or {})
        self.ctx = context(self.goal, obs, vision_tool, list(obs.get("chunk_states") or [obs.get("robot_state")]),
                           list(obs.get("chunk_frames") or [obs.get("front_image")]))

    def get_context_summary(self):
        return (f"stage {self.names[self.i]} ({self.count} actions in it); path {' > '.join(self.path[-8:])}; "
                f"transitions {self.moves}")

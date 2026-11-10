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

"""Fixed symbolic-planning interpreter of e6 arm R2-Online-PDDL: the e5 X-PDDL interpreter (pddl_tracker.py), plus a
correction of S by a model, made through online_hook.

The correction lists the vocabulary predicates (those in GOAL and the operators) that hold: the planner then uses
S = (own S - vocabulary predicates not listed) | listed ones, where own S = Program.get_predicates(ctx), until own S
changes or a new correction comes. Like any change of S, a change by a correction clears the stall penalties and the
current operator run.
"""
import numpy as np

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

from .kinematics import eef_position, gripper_opening
from .program import GOAL, OPERATORS, Program

CAMERA = ("front_depth", "front_camera_intrinsic", "front_camera_extrinsic")
# Left out of ctx["execution"], so that no predicate can depend on a count.
COUNTS = ("infer_count", "chunk_lengths", "history_updates", "primitive_steps")
RESERVED = ("start", "observe", "get_predicates", "on_operator_stalled")
MAX_STATES, STALL_PENALTY = 20000, 100.0  # states expanded per plan; cost added to a stalled operator until S changes


def context(goal, obs, vision_tool, states, frames):
    states = [np.asarray(s, dtype=float).reshape(-1) for s in states if s is not None]
    return {"task_goal": goal, "robot_state": states[-1] if states else None, "vision_tool": vision_tool,
            "eef": np.array([eef_position(s) for s in states], dtype=float).reshape(-1, 3),
            "gripper": np.array([gripper_opening(s) for s in states], dtype=float),
            "frames": [f for f in frames if f is not None], "front_image": obs.get("front_image"),
            "wrist_image": obs.get("wrist_image"), **{k: obs[k] for k in CAMERA if k in obs},
            "execution": {k: v for k, v in dict(obs.get("execution") or {}).items() if k not in COUNTS}}


def atoms(value, what):
    if not isinstance(value, (list, tuple, set, frozenset)) or not all(isinstance(a, str) for a in value):
        raise ValueError(f"{what} must be a list or set of predicate strings, got {value!r}")
    return frozenset(value)


def check_domain():
    """Raises ValueError unless GOAL, OPERATORS and Program are valid; returns the operators with frozenset atoms."""
    if not (all(callable(getattr(Program, m, None)) for m in RESERVED[:3]) and atoms(GOAL, "GOAL") and OPERATORS):
        raise ValueError("Program must define start(task_goal, ctx), observe(ctx) and get_predicates(ctx); GOAL and "
                         "OPERATORS must be non-empty lists")
    ops = []
    for op in OPERATORS:
        if not (isinstance(op, dict) and set(op) == {"name", "pre", "add", "del", "cost", "act", "max_chunks"}
                and isinstance(op["name"], str) and op["name"] not in [o["name"] for o in ops]
                and type(op["cost"]) in (int, float) and op["cost"] > 0 and type(op["max_chunks"]) is int
                and op["max_chunks"] >= 1 and isinstance(op["act"], str) and op["act"] not in RESERVED
                and callable(getattr(Program, op["act"], None))):
            raise ValueError("each operator is {'name': <distinct str>, 'pre': [...], 'add': [...], 'del': [...], "
                             f"'cost': <number > 0>, 'act': <Program method>, 'max_chunks': <int >= 1>}}, got {op!r}")
        ops.append({**op, **{k: atoms(op[k], f"operator {op['name']!r} {k}") for k in ("pre", "add", "del")}})
    return ops


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        self.ops, self.goal_set, self.program, self.goal, self.ctx = check_domain(), frozenset(GOAL), None, "", {}
        self.vocabulary = self.goal_set.union(*(op[k] for op in self.ops for k in ("pre", "add", "del")))

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        obs = dict(initial_obs or {})
        self.program, self.goal = Program(), task_goal
        self.state, self.penalty, self.op, self.run, self.replans, self.stalls, self.noplan = None, {}, None, 0, 0, 0, 0
        self.own, self.correction, self.corrections, self.fresh = None, None, 0, False
        self.ctx = context(task_goal, obs, vision_tool, [obs.get("robot_state")], [obs.get("front_image")])
        self.program.start(task_goal, {**self.ctx, "first_frame": obs.get("first_frame"),
                                       "demo_frames": list(obs.get("demo_frames") or [])})
        self.program.observe(self.ctx)

    def effective(self):  # S from own S and the correction; a change clears all penalties and the current operator run
        state = self.own if self.correction is None else (self.own - self.correction[1]) | self.correction[0]
        if state != self.state:
            self.state, self.penalty, self.run = state, {}, 0
        return state

    def refresh(self):  # recomputes own S; a change drops the correction
        own = atoms(self.program.get_predicates(self.ctx), "get_predicates(ctx)")
        if own != self.own:
            self.own, self.correction = own, None
        return self.effective()

    def plan(self, state):
        """First operator of a cheapest plan from state to a superset of GOAL; None if GOAL holds or there is none."""
        best, frontier, tie, expanded = {state: 0.0}, [(0.0, 0, state, None)], 0, 0
        while frontier and expanded < MAX_STATES:
            cost, _, s, first = frontier.pop(0)
            if cost > best[s]:
                continue
            if self.goal_set <= s:
                return first
            expanded += 1
            for op in self.ops:
                if op["pre"] <= s:
                    nxt, c = (s - op["del"]) | op["add"], cost + op["cost"] + self.penalty.get(op["name"], 0.0)
                    if c < best.get(nxt, float("inf")):
                        best[nxt], tie, lo, hi = c, tie + 1, 0, len(frontier)
                        while lo < hi:  # binary insertion: frontier stays sorted by cost, then insertion order
                            mid = (lo + hi) // 2
                            lo, hi = (mid + 1, hi) if frontier[mid][0] <= c else (lo, mid)
                        frontier.insert(lo, (c, tie, nxt, first or op))
        return None

    def get_action(self):
        # online_hook "predicates" / "correct" just computed S from this ctx: get_predicates is not called again.
        state, self.fresh = (self.state if self.fresh else self.refresh()), False
        op = self.plan(state)
        if op is not None and op is self.op and self.run >= op["max_chunks"]:  # stalled: same operator, S unchanged
            self.stalls += 1
            getattr(self.program, "on_operator_stalled", lambda name, ctx: None)(op["name"], self.ctx)
            if self.refresh() == state:
                self.penalty[op["name"]] = self.penalty.get(op["name"], 0.0) + STALL_PENALTY
            state, self.run, op = self.state, 0, self.plan(self.state)
        self.noplan += op is None and not self.goal_set <= state
        self.replans += op is not None and self.op is not None and op is not self.op
        self.run, self.op = (self.run + 1 if op is self.op else 1) if op is not None else 0, op
        if op is None:
            return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="symbolic")
        action = getattr(self.program, op["act"])(self.ctx)
        if not isinstance(action, ExecutionAction):
            raise ValueError(f"act {op['act']!r} must return an ExecutionAction, got {type(action)}")
        return action

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        obs = dict(outcome or {})
        self.ctx = context(self.goal, obs, vision_tool, list(obs.get("chunk_states") or [obs.get("robot_state")]),
                           list(obs.get("chunk_frames") or [obs.get("front_image")]))
        self.program.observe(self.ctx)
        self.fresh = False

    def online_hook(self, request):
        """{"op": "domain"}: GOAL, the operators and the vocabulary. {"op": "predicates"}: own S and S before the next
        get_action, and whether that get_action stalls if S stays. {"op": "correct", "true": [...]}: the correction."""
        op = request.get("op")
        if op == "domain":
            return {"goal": sorted(self.goal_set), "vocabulary": sorted(self.vocabulary),
                    "operators": [{"name": o["name"], **{k: sorted(o[k]) for k in ("pre", "add", "del")}} for o in self.ops]}
        if op not in ("predicates", "correct"):
            raise ValueError(f"unknown online_hook op {op!r}")
        if not self.fresh:
            self.refresh()
        if op == "correct":
            listed = atoms(request.get("true"), "true") & self.vocabulary
            self.correction = (listed - self.own, (self.own & self.vocabulary) - listed)
            self.corrections += 1
            self.effective()
        self.fresh = True
        nxt = self.plan(self.state)
        return {"own": sorted(self.own), "effective": sorted(self.state), "operator": self.op and self.op["name"],
                "run": self.run, "stalls": self.stalls, "next": nxt and nxt["name"],
                "would_stall": nxt is not None and nxt is self.op and self.run >= nxt["max_chunks"],
                "correction": None if self.correction is None else {"add": sorted(self.correction[0]),
                                                                     "remove": sorted(self.correction[1])}}

    def get_context_summary(self):
        corrected = "" if self.correction is None else (
            f" (own S {sorted(self.own)}; corrected: added {sorted(self.correction[0])}, removed {sorted(self.correction[1])})")
        return (f"S = {sorted(self.state or ())}{corrected}; operator {self.op and self.op['name']} ({self.run} in a row); "
                f"{self.replans} replans, {self.stalls} stalls, {self.noplan} steps without a plan")

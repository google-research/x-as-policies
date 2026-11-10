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


# ---- RD-R2-Online-PDDL: R-PDDL's planner, plus a correction of S by a model, made through online_hook ----
# The correction lists the vocabulary predicates (those in GOAL and the operators) that hold: the planner then uses
# S = (own S - vocabulary predicates not listed) | listed ones, where own S = Program.get_predicates(ctx), until own S
# changes or a new correction comes. Like any change of S, a change by a correction clears the stall penalties and
# the current operator run.
RESERVED = ("start", "observe", "get_predicates", "on_operator_stalled")
KEYS = {"name", "pre", "add", "del", "cost", "act", "max_actions"}
MAX_STATES, STALL_PENALTY = 20000, 100.0  # states expanded per plan; cost added to a stalled operator until S changes


def atoms(value, what):
    if not isinstance(value, (list, tuple, set, frozenset)) or not all(isinstance(a, str) for a in value):
        raise ValueError(f"{what} must be a list or set of predicate strings, got {value!r}")
    return frozenset(value)


def check_domain(goal, operators, cls):
    """Raises ValueError unless goal and operators are a valid GOAL and OPERATORS for cls, program.py's Program;
    returns the operators with frozenset atoms."""
    if not (atoms(goal, "GOAL") and isinstance(operators, list) and operators):
        raise ValueError("GOAL and OPERATORS must be non-empty lists")
    ops = []
    for op in operators:
        if not (isinstance(op, dict) and set(op) == KEYS
                and isinstance(op["name"], str) and op["name"] not in [o["name"] for o in ops]
                and type(op["cost"]) in (int, float) and op["cost"] > 0 and type(op["max_actions"]) is int
                and op["max_actions"] >= 1 and isinstance(op["act"], str) and op["act"] not in RESERVED
                and callable(getattr(cls, op["act"], None))):
            raise ValueError("each operator is {'name': <distinct str>, 'pre': [...], 'add': [...], 'del': [...], "
                             f"'cost': <number > 0>, 'act': <Program method>, 'max_actions': <int >= 1>}}, got {op!r}")
        ops.append({**op, **{k: atoms(op[k], f"operator {op['name']!r} {k}") for k in ("pre", "add", "del")}})
    return ops


class Program:
    """What the evaluation loop calls."""

    def __init__(self):
        namespace = load()
        self.cls = program_class(namespace, RESERVED[:3])
        self.goal_set = atoms(namespace.get("GOAL"), "GOAL")
        self.ops = check_domain(namespace.get("GOAL"), namespace.get("OPERATORS"), self.cls)
        self.vocabulary = self.goal_set.union(*(op[k] for op in self.ops for k in ("pre", "add", "del")))
        self.program, self.ctx = None, None
        self.state, self.penalty, self.op, self.run, self.replans, self.stalls, self.noplan = None, {}, None, 0, 0, 0, 0
        self.own, self.correction, self.corrections, self.fresh = None, None, 0, False

    def set_task(self, instruction, obs, vision):
        self.program, self.ctx = self.cls(), context(obs, None, vision)
        self.program.start(instruction, self.ctx)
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
        if op is not None and op is self.op and self.run >= op["max_actions"]:  # stalled: same operator, S unchanged
            self.stalls += 1
            hook = getattr(self.program, "on_operator_stalled", None)
            if callable(hook):
                hook(op["name"], self.ctx)
            if self.refresh() == state:
                self.penalty[op["name"]] = self.penalty.get(op["name"], 0.0) + STALL_PENALTY
            state, self.run, op = self.state, 0, self.plan(self.state)
        self.noplan += op is None and not self.goal_set <= state
        self.replans += op is not None and self.op is not None and op is not self.op
        self.run, self.op = (self.run + 1 if op is self.op else 1) if op is not None else 0, op
        if op is None:
            return dict(IDLE)
        return getattr(self.program, op["act"])(self.ctx)

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)
        self.program.observe(self.ctx)
        self.fresh = False

    def online_hook(self, request):
        """{"op": "domain"}: GOAL, the operators and the vocabulary. {"op": "predicates"}: own S and S before the next
        get_action, and whether that get_action stalls if S stays. {"op": "correct", "true": [...]}: the correction."""
        op = request.get("op")
        if op == "domain":
            return {"goal": sorted(self.goal_set), "vocabulary": sorted(self.vocabulary),
                    "operators": [{"name": o["name"], **{k: sorted(o[k]) for k in ("pre", "add", "del")}}
                                  for o in self.ops]}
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
                "would_stall": nxt is not None and nxt is self.op and self.run >= nxt["max_actions"],
                "correction": None if self.correction is None else {"add": sorted(self.correction[0]),
                                                                     "remove": sorted(self.correction[1])}}

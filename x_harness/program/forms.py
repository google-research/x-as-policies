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
"""The six code forms a program can be written in, and the interpreters that run the five structured ones.

    freeform   class Program with set_task / get_action / update_step (the contract itself; the default)
    coro       Program.run is a generator that yields the actions
    rules      an ordered rule table (teleo-reactive): the first rule whose predicate holds acts
    bt         a behavior tree of predefined nodes, ticked once per action
    pddl       operators with preconditions and effects; a planner picks the operator that acts
    rekep      stages with keypoint targets or cost functions, and done / fail predicates

A structured program is still one Python module with `class Program`, plus the form's constant (RULES, TREE,
GOAL and OPERATORS, STAGES). The interpreter of the form exposes the three contract methods, so the runner and
the benchmark see no difference between forms. Every method of a structured program receives `ctx`: the keys of
obs, plus "outcome" (of the action just run; None before the first) and "vision".

    host = ProgramHost(source, form="rules")        # x_harness/program/host.py picks the interpreter

GUIDE[form] is the text that tells a model how to write the form. form_problems(source, form) is the static
check of a source against its form; the interpreter checks types and values when the program is loaded.
"""
import ast
import itertools

import numpy as np

from x_harness.core.errors import ProgramError
from x_harness.program.contract import CONTRACT_TEXT

FORMS = ("freeform", "coro", "rules", "bt", "pddl", "rekep")
ALIASES = {"tr": "rules", "free": "freeform", "python": "freeform"}
IDLE = {"control": "hold", "steps": 1, "note": "interpreter: no action from the program"}
ALWAYS = "always_true"


def _idle(ctx=None):
    action = dict(IDLE)
    if isinstance(ctx, dict) and isinstance(ctx.get("max_hold_steps"), int) and ctx["max_hold_steps"] >= 1:
        action["steps"] = min(action["steps"], ctx["max_hold_steps"])
    return action
# Per structured form with a static check: constants, required Program methods, the interpreter's own methods
# (which no table entry may name).
SPEC = {"coro": ((), ("__init__", "run"), ()),
        "tr": (("RULES",), ("start", "update_beliefs"), ("start", "update_beliefs", "on_rule_timeout")),
        "rekep": (("STAGES",), ("start", "update_keypoints"), ("start", "update_keypoints"))}

GUIDE = {
    "freeform": CONTRACT_TEXT,
    "coro": """Write one Python module that defines `class Program` with

    def __init__(self, instruction, ctx):    # called once, before the first action
    def run(self, ctx):                      # a generator: `ctx = yield action` for every action

`run` yields one action dict at a time and receives the new ctx (obs keys, plus "outcome" and "vision") as the
value of the yield. When `run` returns, the robot holds still until the episode ends.""",
    "rules": """Write one Python module that defines RULES and `class Program`.

    RULES = [(name, predicate, act, max_consecutive), ...]      # a literal list, most important rule first

Before every action the first rule whose predicate holds runs its act. `predicate` and `act` name Program
methods taking (self, ctx); a predicate returns a bool and changes nothing, an act returns an action dict. The
last rule's predicate must be "always_true". A rule that has acted max_consecutive times in a row is skipped
(Program.on_rule_timeout(name, ctx) is called when defined). Program also defines start(self, instruction, ctx),
called once, and update_beliefs(self, ctx), called after every action: keep all state changes there.""",
    "bt": """Write one Python module that defines `class Program` and TREE, a behavior tree built from the predefined
nodes (do not import or define them):

    Sequence(*children)         ticks children in order every tick; stops at the first that is not SUCCESS
    MemorySequence(*children)   like Sequence, but resumes at the child that was RUNNING
    Fallback(*children)         stops at the first child that is not FAILURE
    Retry(child, max_attempts)  re-ticks a failed child
    Timeout(child, actions)     FAILURE once the child has been RUNNING for `actions` ticks
    Condition(predicate)        SUCCESS when Program.<predicate>(ctx) is true
    Action(act, done_if, fail_if=None, actions=N)   returns Program.<act>(ctx) until done_if holds

Names are Program methods taking (self, ctx). Program also defines start(self, instruction, ctx), called once,
and observe(self, ctx), called after every action. The tree is ticked once per action.""",
    "pddl": """Write one Python module that defines GOAL, OPERATORS and `class Program`.

    GOAL = ["on_target", ...]                               # predicate strings that must all hold
    OPERATORS = [{"name": ..., "pre": [...], "add": [...], "del": [...], "cost": 1.0, "act": "method",
                  "max_actions": 4}, ...]

Before every action Program.get_predicates(ctx) returns the predicates that hold now; a planner finds the
cheapest operator sequence to GOAL and the first operator's act (a Program method taking (self, ctx)) returns the
action. An operator that has acted max_actions times without changing the predicates is penalized
(Program.on_operator_stalled(name, ctx) is called when defined). Program also defines start(self, instruction,
ctx), called once, and observe(self, ctx), called after every action.""",
    "rekep": """Write one Python module that defines STAGES and `class Program`.

    STAGES = [{"name": ..., "mode": "move" | "pick" | "place" | "push" | "move_both" | "gripper" | "hold" | "policy",
               "done": "method", "actions": N, "on_timeout": stage name or "END",
               optional "fail": "method" with "on_fail": stage name}, ...]      # a literal list

Stages run in order; a stage ends when its `done` predicate holds. Modes move / pick / place need exactly one of
"target" (a method returning [x, y, z]) and "cost" (a method returning a number to minimize over candidate
points); push needs "target" and "target_end"; move_both needs "left" and "right" dicts each with "target" (and
optional angles / "gripper"); gripper needs "value"; hold needs "steps"; policy needs "instruction" (str or None
where the benchmark allows it) and "steps". Optional keys: "yaw_deg", "pitch_deg", "roll_deg", "gripper" (move,
push), "arm". Predicates, targets and costs take (self, tcp, keypoints) or, for a cost, (self, point, keypoints),
and change nothing. Program defines start(self, instruction, ctx), called once, and update_keypoints(self, ctx),
which returns {name: [x, y, z]} before every action.""",
}


def canonical(form):
    """The form's name in FORMS (aliases resolved), or ValueError."""
    name = ALIASES.get(str(form).lower(), str(form).lower())
    if name not in FORMS:
        raise ValueError(f"unknown form {form!r}; one of {', '.join(FORMS)}")
    return name


def context(obs, outcome, vision):
    """ctx: the keys of obs, plus "outcome" (of the action just run; None before the first) and "vision"."""
    return {**obs, "outcome": outcome, "vision": vision}


def program_class(namespace, methods):
    cls = namespace.get("Program")
    if not isinstance(cls, type) or not all(callable(getattr(cls, m, None)) for m in methods):
        raise ValueError(f"the program must define class Program with the methods {', '.join(methods)}")
    return cls


def _is_method(cls, name, reserved):
    return isinstance(name, str) and name not in reserved and callable(getattr(cls, name, None))


# ---- the static check of a source against its form ----
def _self_attr(node):
    """'x' for self.x, for self.x[...] (any depth), else None."""
    while isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _number(node):
    return isinstance(node, ast.Constant) and type(node.value) in (int, float)


def _counters(cls):
    out = set()
    for node in ast.walk(cls):
        if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub)) and _number(node.value):
            name = _self_attr(node.target)
            if name and isinstance(node.target, ast.Attribute):
                out.add(name)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute):
            name = _self_attr(node.targets[0])
            v = node.value
            if (name and isinstance(v, ast.BinOp) and isinstance(v.op, (ast.Add, ast.Sub))
                    and {_self_attr(v.left) if isinstance(v.left, ast.Attribute) else None,
                         _self_attr(v.right) if isinstance(v.right, ast.Attribute) else None} & {name}
                    and (_number(v.left) or _number(v.right))):
                out.add(name)
    return out


def _assigned(fn):
    out = []
    for node in ast.walk(fn):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            targets = [node.target]
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            targets = [node.optional_vars]
        elif isinstance(node, ast.NamedExpr):
            targets = [node.target]
        for t in targets:
            for sub in ast.walk(t):
                name = _self_attr(sub) if isinstance(sub, (ast.Attribute, ast.Subscript)) else None
                if name:
                    out.append((name, getattr(sub, "lineno", node.lineno)))
    return out


def _self_calls(fn):
    return {n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"}


def _reads(fn):
    return [(n.attr, n.lineno) for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "self" and isinstance(n.ctx, ast.Load)]


def _own_nodes(fn):
    """The nodes of fn's body, not descending into nested functions, lambdas or classes."""
    todo = list(fn.body)
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))


def _named(structure, values):
    """(kind, method name) pairs that the literal constants name; malformed entries are left to the interpreter."""
    out = []
    if structure == "tr" and isinstance(values["RULES"], list):
        for r in values["RULES"]:
            if isinstance(r, tuple) and len(r) == 4:
                out += [("predicate", r[1])] * (r[1] != ALWAYS) + [("act", r[2])]
    if structure == "rekep" and isinstance(values["STAGES"], list):
        specs = [s for s in values["STAGES"] if isinstance(s, dict)]
        out += [("predicate", d[k]) for d in specs for k in ("target", "target_end", "cost", "done", "fail") if k in d]
        for d in specs:
            if d.get("mode") == "move_both":
                for arm in ("left", "right"):
                    if isinstance(d.get(arm), dict) and "target" in d[arm]:
                        out.append(("predicate", d[arm]["target"]))
    return out


def structure_findings(source, structure):
    """The rule violations of a program source for a structure of SPEC, as strings; [] when it passes."""
    constants, required, reserved = SPEC[structure]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    findings, values, named = [], {}, []
    for c in constants:
        binds = [s for s in tree.body if isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value is not None
                 and [getattr(t, "id", None) for t in (s.targets if isinstance(s, ast.Assign) else [s.target])] == [c]]
        refs = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == c]
        if len(binds) != 1 or len(refs) != 1:
            findings.append(f"{c} must be bound exactly once, at module level, as {c} = ..., and nothing else in the program "
                            "may refer to it (the interpreter reads it)")
            continue
        try:
            values[c] = ast.literal_eval(binds[0].value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            findings.append(f"line {binds[0].lineno}: {c} must be a literal (no names, calls or expressions in it)")
    if len(values) == len(constants):
        named = _named(structure, values)
    classes = [s for s in tree.body if isinstance(s, ast.ClassDef) and s.name == "Program"]
    if len(classes) != 1:
        return findings + ["define class Program once, at module level"]
    cls = classes[0]
    methods = {s.name: s for s in cls.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))}
    findings += [f"Program must define {m}" for m in required if m not in methods]
    run = methods.get("run")
    if structure == "coro" and run and not any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _own_nodes(run)):
        findings.append(f"line {run.lineno}: Program.run must be a generator function (its own body must contain yield)")
    for kind, n in sorted(set((k, str(v)) for k, v in named)):
        if n in reserved or n not in methods:
            findings.append(f"{kind} {n!r} must be a method defined in Program"
                            + (f" (not {', '.join(reserved)})" if reserved else ""))
    counters = _counters(cls)
    roots = {str(v) for k, v in named if k == "predicate"} - set(reserved)
    for p in sorted(roots & set(methods)):
        seen, todo = {p}, [p]
        while todo:
            fn = methods[todo.pop()]
            where = "" if fn.name == p else f" (in {fn.name})"
            findings += [f"line {line}: predicate {p!r} assigns self.{attr}{where}" for attr, line in _assigned(fn)]
            findings += [f"line {line}: predicate {p!r} reads the counter self.{attr}{where}"
                         for attr, line in _reads(fn) if attr in counters]
            for callee in _self_calls(fn):
                if callee in methods and callee not in seen:
                    seen.add(callee)
                    todo.append(callee)
    return sorted(set(findings), key=findings.index)


def form_problems(source, form):
    """[problems] of a source for a structured form; [] when it passes or the form has no static rules (bt and
    pddl are checked when the program is loaded)."""
    key = {"rules": "tr"}.get(canonical(form), canonical(form))
    return structure_findings(source, key) if key in SPEC else []


# ---- coro: Program.run is a generator that yields the actions ----
class CoroProgram:
    def __init__(self, namespace):
        self.cls = program_class(namespace, ("run",))
        self.program, self.gen, self.ctx, self.started, self.finished, self.actions = None, None, None, False, False, 0

    def set_task(self, instruction, obs, vision):
        self.ctx = context(obs, None, vision)
        self.program = self.cls(instruction, self.ctx)
        self.gen = self.program.run(self.ctx)
        if not (callable(getattr(self.gen, "send", None)) and hasattr(self.gen, "gi_frame")):
            raise ValueError("Program.run(self, ctx) must be a generator function (its body must contain yield)")

    def get_action(self):
        if not self.finished:
            try:
                action = self.gen.send(self.ctx) if self.started else next(self.gen)
            except StopIteration:
                self.finished = True
            else:
                self.started = True
                self.actions += 1
                return action
        return _idle(self.ctx)

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)


# ---- rules: RULES is run as a teleo-reactive program ----
RULES_RESERVED = ("start", "update_beliefs", "on_rule_timeout")


def check_rules(rules, cls):
    """Raises ValueError unless rules is a valid RULES for cls, the program's Program."""
    if not isinstance(rules, list) or not rules:
        raise ValueError("RULES is a non-empty list of (name, predicate, act, max_consecutive) tuples")
    names = set()
    for rule in rules:
        if not (isinstance(rule, tuple) and len(rule) == 4):
            raise ValueError(f"each rule is a (name, predicate, act, max_consecutive) tuple, got {rule!r}")
        name, predicate, act, limit = rule
        if not isinstance(name, str) or name in names:
            raise ValueError(f"rule names must be distinct strings, got {name!r}")
        names.add(name)
        if predicate != ALWAYS and not _is_method(cls, predicate, RULES_RESERVED):
            raise ValueError(f"rule {name!r}: predicate {predicate!r} is not a Program method or {ALWAYS!r}")
        if not _is_method(cls, act, RULES_RESERVED):
            raise ValueError(f"rule {name!r}: act {act!r} is not a Program method")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"rule {name!r}: max_consecutive must be an int >= 1, got {limit!r}")
    if rules[-1][1] != ALWAYS:
        raise ValueError(f"the last rule's predicate must be {ALWAYS!r}")


class RulesProgram:
    def __init__(self, namespace):
        self.cls = program_class(namespace, ("start", "update_beliefs"))
        self.rules = namespace.get("RULES")
        check_rules(self.rules, self.cls)
        self.program, self.ctx, self.last, self.run, self.timeouts = None, None, None, 0, 0

    def set_task(self, instruction, obs, vision):
        self.program, self.ctx = self.cls(), context(obs, None, vision)
        self.program.start(instruction, self.ctx)
        self.program.update_beliefs(self.ctx)

    def timed_out(self, name):
        self.timeouts += 1
        hook = getattr(self.program, "on_rule_timeout", None)
        if callable(hook):
            hook(name, self.ctx)

    def get_action(self):
        for i, (name, predicate, act, limit) in enumerate(self.rules):
            if predicate != ALWAYS and not bool(getattr(self.program, predicate)(self.ctx)):
                continue
            if name == self.last and self.run >= limit:
                self.timed_out(name)
                if i < len(self.rules) - 1:
                    continue  # fall through to the next applicable rule
                self.run = 0
            self.run = self.run + 1 if name == self.last else 1
            self.last = name
            return getattr(self.program, act)(self.ctx)
        raise AssertionError("unreachable: the last rule always applies")

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)
        self.program.update_beliefs(self.ctx)


# ---- bt: TREE, built from the node classes below, is ticked once per action ----
SUCCESS, FAILURE, RUNNING = "SUCCESS", "FAILURE", "RUNNING"
BT_RESERVED = ("start", "observe")


class Sequence:
    """Ticks its children in order, from the first one, on every tick; returns the first status that is
    not SUCCESS, or SUCCESS when all succeed. Earlier children are re-checked each tick (preemptive)."""

    def __init__(self, *children):
        self.children = list(children)


class MemorySequence(Sequence):
    """Like Sequence, but while a child is RUNNING the next tick resumes at that child."""


class Fallback(Sequence):
    """Ticks its children in order; returns the first status that is not FAILURE, or FAILURE when all fail."""


class Retry:
    """Re-ticks child in the same tick after a FAILURE, up to max_attempts attempts in all."""

    def __init__(self, child, max_attempts):
        self.child, self.max_attempts = child, max_attempts


class Timeout:
    """FAILURE once child has been RUNNING for actions consecutive ticks; otherwise child's status."""

    def __init__(self, child, actions):
        self.child, self.actions = child, actions


class Condition:
    """SUCCESS when Program.<predicate>(ctx) is true, else FAILURE."""

    def __init__(self, predicate):
        self.predicate = predicate


class Action:
    """SUCCESS (no action) when done_if is true; FAILURE when fail_if is true, or after actions consecutive
    actions without done_if; otherwise returns Program.<act>(ctx) as the action and is RUNNING."""

    def __init__(self, act, done_if=None, fail_if=None, actions=None):
        self.act, self.done_if, self.fail_if, self.actions = act, done_if, fail_if, actions


BT_NODES = (Sequence, MemorySequence, Fallback, Retry, Timeout, Condition, Action)
_BT_INTS = {Retry: ("max_attempts",), Timeout: ("actions",), Action: ("actions",)}
_BT_NAMES = {Condition: ("predicate",), Action: ("act", "done_if", "fail_if")}


def check_tree(node, cls):
    """Raises ValueError unless node is a tree of the node classes above over methods of cls."""
    kind = type(node).__name__
    if not isinstance(node, (Sequence, Retry, Timeout, Condition, Action)):
        raise ValueError(f"TREE may contain only the predefined nodes, got {kind}")
    for field in _BT_INTS.get(type(node), ()):
        if type(getattr(node, field)) is not int or getattr(node, field) < 1:
            raise ValueError(f"{kind}: {field} is required and must be an int >= 1")
    for field in _BT_NAMES.get(type(node), ()):
        if not (field == "fail_if" and node.fail_if is None) and not _is_method(cls, getattr(node, field),
                                                                                BT_RESERVED):
            raise ValueError(f"{kind}: {field} must name a Program method, got {getattr(node, field)!r}")
    if isinstance(node, Sequence) and not node.children:
        raise ValueError(f"{kind} needs at least one child")
    for child in node.children if isinstance(node, Sequence) else [node.child] if hasattr(node, "child") else []:
        check_tree(child, cls)


class BTProgram:
    def __init__(self, namespace):
        self.cls = program_class(namespace, ("start", "observe"))
        self.tree = namespace.get("TREE")
        check_tree(self.tree, self.cls)
        self.program, self.ctx, self.action = None, None, None
        self.mem, self.prev, self.ticks, self.root, self.root_ends, self.timeouts = {}, {}, 0, None, 0, 0

    def set_task(self, instruction, obs, vision):
        self.program, self.ctx = self.cls(), context(obs, None, vision)
        self.program.start(instruction, self.ctx)
        self.program.observe(self.ctx)

    def tick(self, node):
        m = self.mem.setdefault(id(node), self.prev.get(id(node), {"n": 0}))  # per-node counter, see get_action
        if isinstance(node, Sequence):  # also MemorySequence and Fallback; m["n"] = child to resume at
            proceed = FAILURE if isinstance(node, Fallback) else SUCCESS
            for i in range(m["n"] if isinstance(node, MemorySequence) else 0, len(node.children)):
                status = self.tick(node.children[i])
                if status != proceed:
                    m["n"] = i if status == RUNNING else 0
                    return status
            m["n"] = 0
            return proceed
        if isinstance(node, Retry):  # m["n"] = failed attempts so far
            status = self.tick(node.child)
            while status == FAILURE and m["n"] + 1 < node.max_attempts:
                m["n"], status = m["n"] + 1, self.tick(node.child)
            m["n"] = m["n"] if status == RUNNING else 0
            return status
        if isinstance(node, Timeout):  # m["n"] = consecutive RUNNING ticks
            status = FAILURE if m["n"] >= node.actions else self.tick(node.child)
            self.timeouts += m["n"] >= node.actions
            m["n"] = m["n"] + 1 if status == RUNNING else 0
            return status
        if isinstance(node, Condition):
            return SUCCESS if getattr(self.program, node.predicate)(self.ctx) else FAILURE
        done = bool(getattr(self.program, node.done_if)(self.ctx))  # Action; m["n"] = consecutive actions returned
        failed = not done and node.fail_if is not None and bool(getattr(self.program, node.fail_if)(self.ctx))
        if done or failed or m["n"] >= node.actions:
            m["n"], self.timeouts = 0, self.timeouts + (not (done or failed))
            return SUCCESS if done else FAILURE
        action = getattr(self.program, node.act)(self.ctx)
        if not isinstance(action, dict):
            raise ValueError(f"act {node.act!r} must return an action dict, got {type(action).__name__}")
        m["n"], self.action = m["n"] + 1, action
        return RUNNING

    def get_action(self):
        # A node that was not ticked in the previous tick starts again from a zero counter.
        self.ticks, self.prev, self.mem, self.action = self.ticks + 1, self.mem, {}, None
        self.root = self.tick(self.tree)  # sets self.action when an Action runs
        if self.root == RUNNING:
            return self.action
        self.root_ends += 1
        return _idle(self.ctx)

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)
        self.program.observe(self.ctx)


# ---- pddl: a planner over GOAL and OPERATORS picks the operator whose act runs ----
PDDL_RESERVED = ("start", "observe", "get_predicates", "on_operator_stalled")
PDDL_KEYS = {"name", "pre", "add", "del", "cost", "act", "max_actions"}
MAX_STATES, STALL_PENALTY = 20000, 100.0  # states expanded per plan; cost added to a stalled operator until S changes


def atoms(value, what):
    if not isinstance(value, (list, tuple, set, frozenset)) or not all(isinstance(a, str) for a in value):
        raise ValueError(f"{what} must be a list or set of predicate strings, got {value!r}")
    return frozenset(value)


def check_domain(goal, operators, cls):
    """Raises ValueError unless goal and operators are a valid GOAL and OPERATORS for cls, the program's Program;
    returns the operators with frozenset atoms."""
    if not (atoms(goal, "GOAL") and isinstance(operators, list) and operators):
        raise ValueError("GOAL and OPERATORS must be non-empty lists")
    ops = []
    for op in operators:
        if not (isinstance(op, dict) and set(op) == PDDL_KEYS
                and isinstance(op["name"], str) and op["name"] not in [o["name"] for o in ops]
                and type(op["cost"]) in (int, float) and op["cost"] > 0 and type(op["max_actions"]) is int
                and op["max_actions"] >= 1 and _is_method(cls, op["act"], PDDL_RESERVED)):
            raise ValueError("each operator is {'name': <distinct str>, 'pre': [...], 'add': [...], 'del': [...], "
                             f"'cost': <number > 0>, 'act': <Program method>, 'max_actions': <int >= 1>}}, got {op!r}")
        ops.append({**op, **{k: atoms(op[k], f"operator {op['name']!r} {k}") for k in ("pre", "add", "del")}})
    return ops


class PDDLProgram:
    def __init__(self, namespace):
        self.cls = program_class(namespace, PDDL_RESERVED[:3])
        self.goal_set = atoms(namespace.get("GOAL"), "GOAL")
        self.ops = check_domain(namespace.get("GOAL"), namespace.get("OPERATORS"), self.cls)
        self.program, self.ctx = None, None
        self.state, self.penalty, self.op, self.run, self.replans, self.stalls, self.noplan = None, {}, None, 0, 0, 0, 0

    def set_task(self, instruction, obs, vision):
        self.program, self.ctx = self.cls(), context(obs, None, vision)
        self.program.start(instruction, self.ctx)
        self.program.observe(self.ctx)

    def refresh(self):  # recomputes S; a change clears all penalties and the current operator run
        state = atoms(self.program.get_predicates(self.ctx), "get_predicates(ctx)")
        if state != self.state:
            self.state, self.penalty, self.run = state, {}, 0
        return state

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
        state = self.refresh()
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
            return _idle(self.ctx)
        return getattr(self.program, op["act"])(self.ctx)

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)
        self.program.observe(self.ctx)


# ---- rekep: STAGES and keypoints are run as keypoint-constrained stages ----
REKEP_RESERVED = ("start", "update_keypoints")
ARMS = ("left", "right")
ANGLES = {"yaw_deg": (-360.0, 360.0), "pitch_deg": (-180.0, 180.0), "roll_deg": (-180.0, 180.0)}
BOTH_FIELDS = ({"target"}, {"gripper", *ANGLES})
# Per mode: the keys it needs and may also have.
MODES = {"move": (set(), {"target", "cost", "gripper", *ANGLES}), "pick": (set(), {"target", "cost", *ANGLES}),
         "place": (set(), {"target", "cost", *ANGLES}), "push": ({"target", "target_end"}, {"gripper", *ANGLES}),
         "move_both": ({"left", "right"}, set()),
         "gripper": ({"value"}, set()), "hold": ({"steps"}, set()), "policy": ({"instruction", "steps"}, set())}
INSTRUCTION_MAX_CHARS = 400
POINT_MODES = ("move", "pick", "place")  # exactly one of target and cost
SCHEMA = ("a stage dict has 'name' (distinct str), 'mode', 'done', 'actions' (int >= 1), 'on_timeout' (stage name), "
          "optional 'fail' with 'on_fail' (stage name) and optional 'arm' (str); done and fail name Program methods; "
          "modes 'move', 'pick' and 'place' need exactly one of 'target' and 'cost' (Program methods) and may have "
          "'yaw_deg' (in [-360, 360]), 'pitch_deg' and 'roll_deg' (in [-180, 180]), and 'move' also 'gripper' (in "
          "[-1, 1]); mode 'push' needs 'target' and 'target_end' (Program methods) and may have the angles and "
          "'gripper'; mode 'move_both' needs 'left' and 'right', each a dict with 'target' (a Program method) and "
          "optionally the angles and 'gripper'; mode 'gripper' needs 'value' (in [-1, 1]), mode 'hold' needs 'steps' "
          "(int >= 1) and mode 'policy' needs 'instruction' (None or str of 1 to 400 characters) and 'steps' "
          "(int >= 1), and nothing else")
# Cost stages: first minimum on a coarse grid around the TCP and each keypoint, then on a fine grid.
COARSE_XY, COARSE_Z, FINE = np.arange(-3, 4) * 0.03, np.arange(0, 7) * 0.03, np.arange(-3, 4) * 0.01


def _in_range(stage, key, lo, hi):
    return key not in stage or (type(stage[key]) in (int, float) and lo <= stage[key] <= hi)


def check_stages(stages, cls):
    names = [s.get("name") if isinstance(s, dict) else None for s in stages] if isinstance(stages, list) else []
    if not (names and all(isinstance(n, str) for n in names) and len(set(names)) == len(names)):
        raise ValueError(f"STAGES is a non-empty list; {SCHEMA}")
    for s in stages:
        need, may = MODES.get(s.get("mode"), (set(), set()))
        need = {"name", "mode", "done", "actions", "on_timeout"} | need
        subs = [s[a] for a in ARMS if a in s] if s.get("mode") == "move_both" else []
        instr = s.get("instruction")
        instr_ok = instr is None or (type(instr) is str and instr.strip() != "" and len(instr) <= INSTRUCTION_MAX_CHARS)
        if not (s.get("mode") in MODES and need <= set(s) <= need | may | {"fail", "on_fail", "arm"}
                and (s["mode"] not in POINT_MODES or ("target" in s) != ("cost" in s))
                and ("fail" in s) == ("on_fail" in s)
                and isinstance(s.get("arm", ""), str)
                and all(isinstance(d, dict) and BOTH_FIELDS[0] <= set(d) <= BOTH_FIELDS[0] | BOTH_FIELDS[1]
                        for d in subs)
                and all(_is_method(cls, d[k], REKEP_RESERVED)
                        for d in [s, *subs] for k in ("target", "target_end", "cost", "done", "fail") if k in d)
                and all(s[k] in names + ["END"] for k in ("on_timeout", "on_fail") if k in s)
                and type(s["actions"]) is int and s["actions"] >= 1
                and type(s.get("steps", 1)) is int and s.get("steps", 1) >= 1
                and (s["mode"] != "policy" or instr_ok)
                and all(_in_range(d, "gripper", -1, 1) and _in_range(d, "value", -1, 1)
                        and all(_in_range(d, k, lo, hi) for k, (lo, hi) in ANGLES.items()) for d in [s, *subs])):
            raise ValueError(f"stage {s['name']!r} is malformed ({SCHEMA}): {s!r}")


def _tcp_copy(tcp):
    """A copy of ctx["tcp"] the program may not change in place: "xyz" as a float array, at the top level (one arm)
    and one level down (a dict per arm)."""
    out = {}
    for key, value in tcp.items():
        if key == "xyz":
            out[key] = np.asarray(value, dtype=float).reshape(3).copy()
        elif isinstance(value, dict):
            out[key] = _tcp_copy(value)
        else:
            out[key] = value
    return out


class RekepProgram:
    """Every commanded point is clipped into obs["xyz_bounds"] ((lo, hi) per axis) when the benchmark gives it."""

    def __init__(self, namespace):
        self.cls = program_class(namespace, REKEP_RESERVED)
        self.stages = namespace.get("STAGES")
        check_stages(self.stages, self.cls)
        self.names, self.program, self.ctx = [s["name"] for s in self.stages] + ["END"], None, None
        self.i, self.count, self.path, self.moves = 0, 0, [self.names[0]], {"done": 0, "fail": 0, "timeout": 0}

    def set_task(self, instruction, obs, vision):
        bad = sorted({s["mode"] for s in self.stages} - set(obs.get("controls", MODES)))
        if bad:
            raise ValueError(f"stage modes {bad} are not controls of this robot ({', '.join(obs['controls'])})")
        self.program, self.ctx = self.cls(), context(obs, None, vision)
        self.program.start(instruction, self.ctx)

    def go(self, i, why):
        self.i, self.count, self.moves[why], self.path = i, 0, self.moves[why] + 1, (self.path + [self.names[i]])[-20:]

    def clip(self, p):
        bounds = self.ctx.get("xyz_bounds")
        if bounds is None:
            return np.array([float(v) for v in p])
        return np.array([min(max(float(v), lo), hi) for v, (lo, hi) in zip(p, bounds)])

    def point(self, s, key, kp):
        """The stage's point for key "target" or "target_end" (a method's return value) or "cost" (grid search)."""
        fn = getattr(self.program, s[key])
        tcp = _tcp_copy(self.ctx["tcp"])
        if key != "cost":
            p = np.asarray(fn(tcp, {k: v.copy() for k, v in kp.items()}), dtype=float).reshape(-1)
            if p.shape == (3,) and np.all(np.isfinite(p)):
                return self.clip(p)
            raise ValueError(f"{key} {s[key]!r} must return a finite [x, y, z]")
        if "xyz" in tcp:
            here = tcp
        else:
            arm = s.get("arm")
            if not isinstance(tcp.get(arm), dict) or "xyz" not in tcp[arm]:
                raise ProgramError(f"cost stage {s['name']!r} needs 'arm' naming one of {sorted(tcp)} for bimanual tcp")
            here = tcp[arm]
        p, vals = None, None
        for xy, z, bases in ((COARSE_XY, COARSE_Z, [here["xyz"], *(kp[k] for k in sorted(kp, key=str))]),
                             (FINE, FINE, None)):
            cands = [self.clip((b[0] + i, b[1] + j, b[2] + k)) for b in bases or [p]
                     for i, j, k in itertools.product(xy, xy, z)]
            vals = np.nan_to_num([float(fn(c.copy(), {k: v.copy() for k, v in kp.items()})) for c in cands],
                                 nan=np.inf, posinf=np.inf, neginf=np.inf)
            p = cands[int(np.argmin(vals))]
        if np.isfinite(vals.min()):
            return p
        raise ValueError(f"cost {s['cost']!r} is not finite at any candidate point")

    def holds(self, name, kp):
        return bool(name and getattr(self.program, name)(_tcp_copy(self.ctx["tcp"]),
                                                         {k: v.copy() for k, v in kp.items()}))

    def get_action(self):
        kp = {k: np.asarray(v, dtype=float).reshape(3) for k, v in self.program.update_keypoints(self.ctx).items()}
        s = None
        for first in (True, False):  # skip the done stages, then at most one fail or timeout move, and skip again
            while self.i < len(self.stages) and self.holds(self.stages[self.i]["done"], kp):
                self.go(self.i + 1, "done")
            s = self.stages[self.i] if self.i < len(self.stages) else None
            why = first and s and ("fail" if self.holds(s.get("fail"), kp) else "timeout" * (self.count >= s["actions"]))
            if why:
                self.go(self.names.index(s["on_" + why]), why)
        if s is None:
            return _idle(self.ctx)
        self.count += 1
        mode = s["mode"]
        action = {"control": mode, "note": f"stage {s['name']}"[:300]}
        if "arm" in s:
            action["arm"] = s["arm"]
        if mode == "hold":
            return {**action, "steps": s["steps"]}
        if mode == "policy":
            return {**action, "instruction": s["instruction"], "steps": s["steps"]}
        if mode == "gripper":
            return {**action, "value": float(s["value"])}
        if mode == "move_both":
            return {
                "control": "move_both", "note": action["note"],
                **{a: {
                    "xyz": [round(float(v), 4) for v in self.point(s[a], "target", kp)],
                    **{k: float(s[a][k]) for k in ("gripper", *ANGLES) if k in s[a]},
                } for a in ARMS},
            }
        action["xyz"] = [round(float(v), 4) for v in self.point(s, "target" if "target" in s else "cost", kp)]
        if mode == "push":
            action["xyz_end"] = [round(float(v), 4) for v in self.point(s, "target_end", kp)]
        action.update({k: float(s[k]) for k in ("gripper", *ANGLES) if k in s})
        return action

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)


INTERPRETERS = {"coro": CoroProgram, "rules": RulesProgram, "bt": BTProgram, "pddl": PDDLProgram,
                "rekep": RekepProgram}


def predefined(form):
    """The names a program of this form finds already defined when its module-level code runs."""
    return {node.__name__: node for node in BT_NODES} if canonical(form) == "bt" else {}


def build(form, namespace):
    """The object the runner calls: Program() for freeform, else the form's interpreter over the namespace."""
    name = canonical(form)
    if name == "freeform":
        return namespace["Program"]()
    return INTERPRETERS[name](namespace)

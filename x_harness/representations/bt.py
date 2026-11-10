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


# ---- R-CELL: program.py's TREE, built from the node classes below, is ticked once per action ----
SUCCESS, FAILURE, RUNNING = "SUCCESS", "FAILURE", "RUNNING"
RESERVED = ("start", "observe")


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


NODES = (Sequence, MemorySequence, Fallback, Retry, Timeout, Condition, Action)
PREDEFINED.update({node.__name__: node for node in NODES})


def check_tree(node, cls):
    """Raises ValueError unless node is a tree of the node classes above over methods of cls."""
    method = lambda name: isinstance(name, str) and name not in RESERVED and callable(getattr(cls, name, None))
    kind = type(node).__name__
    if not isinstance(node, (Sequence, Retry, Timeout, Condition, Action)):
        raise ValueError(f"TREE may contain only the predefined nodes, got {kind}")
    for field in {Retry: ("max_attempts",), Timeout: ("actions",), Action: ("actions",)}.get(type(node), ()):
        if type(getattr(node, field)) is not int or getattr(node, field) < 1:
            raise ValueError(f"{kind}: {field} is required and must be an int >= 1")
    for field in {Condition: ("predicate",), Action: ("act", "done_if", "fail_if")}.get(type(node), ()):
        if not (field == "fail_if" and node.fail_if is None) and not method(getattr(node, field)):
            raise ValueError(f"{kind}: {field} must name a Program method, got {getattr(node, field)!r}")
    if isinstance(node, Sequence) and not node.children:
        raise ValueError(f"{kind} needs at least one child")
    for child in node.children if isinstance(node, Sequence) else [node.child] if hasattr(node, "child") else []:
        check_tree(child, cls)


class Program:
    """What the evaluation loop calls."""

    def __init__(self):
        namespace = load()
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
        return dict(IDLE)

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)
        self.program.observe(self.ctx)

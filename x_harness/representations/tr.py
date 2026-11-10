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


# ---- R-CELL: program.py's RULES are run as a teleo-reactive program ----
ALWAYS = "always_true"
RESERVED = ("start", "update_beliefs", "on_rule_timeout")


def check_rules(rules, cls):
    """Raises ValueError unless rules is a valid RULES for cls, program.py's Program."""
    method = lambda name: isinstance(name, str) and name not in RESERVED and callable(getattr(cls, name, None))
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
        if predicate != ALWAYS and not method(predicate):
            raise ValueError(f"rule {name!r}: predicate {predicate!r} is not a Program method or {ALWAYS!r}")
        if not method(act):
            raise ValueError(f"rule {name!r}: act {act!r} is not a Program method")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"rule {name!r}: max_consecutive must be an int >= 1, got {limit!r}")
    if rules[-1][1] != ALWAYS:
        raise ValueError(f"the last rule's predicate must be {ALWAYS!r}")


class Program:
    """What the evaluation loop calls."""

    def __init__(self):
        namespace = load()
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

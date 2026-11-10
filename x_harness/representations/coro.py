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


# ---- R-CELL: program.py's Program.run is a generator that yields the actions ----


class Program:
    """What the evaluation loop calls."""

    def __init__(self):
        self.cls = program_class(load(), ("run",))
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
        return dict(IDLE)

    def update_step(self, outcome, obs, vision):
        self.ctx = context(obs, outcome, vision)

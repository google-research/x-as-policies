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

"""Static checks of a program.py for the E8 interpreters (interp/, as E7-A's): scripts/robodojo/r3/r3b_structure.py
without the BT and PDDL structures, and with ReKep's target_end (push stages) named as a predicate.

The interpreters check types and values when Program() is made, so the check runs in the simulator report those.
This module checks what only the source shows:
- class Program is defined once, at module level, with the methods its interpreter calls;
- each structure constant (TR: RULES; ReKep: STAGES) is bound exactly once, at module level, and nothing else in
  program.py refers to it; both are literals (ast.literal_eval);
- every method the structure names is defined in Program's own body and is not one of the interpreter's methods;
- Coro: Program defines __init__ and run, and run's own body contains yield;
- TR, ReKep: a predicate, and every Program method it calls through self.<method>(...), transitively, assigns to no
  self attribute and reads no counter (a self attribute some Program method changes by a numeric constant).
  Predicates are TR rule predicates and ReKep target / target_end / cost / done / fail (on rt also the target of
  a move_both stage's "left" and "right" dicts).
"""
import argparse
import ast
import sys
from pathlib import Path

STRUCTURES = ("coro", "tr", "rekep")
# Per structure: constants, required Program methods, the interpreter's methods (named by no structure entry).
SPEC = {"coro": ((), ("__init__", "run"), ()),
        "tr": (("RULES",), ("start", "update_beliefs"), ("start", "update_beliefs", "on_rule_timeout")),
        "rekep": (("STAGES",), ("start", "update_keypoints"), ("start", "update_keypoints"))}
ALWAYS = "always_true"


# ---- e4 graph-check helpers (avo_vla/evolution/graph_check.py), unchanged ----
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


# ---- e5 structure check, adapted ----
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
        # a stage, and the per-arm dicts of an rt move_both stage ("left", "right"), which name their own targets
        specs = [d for s in values["STAGES"] if isinstance(s, dict)
                 for d in [s] + [s[a] for a in ("left", "right") if isinstance(s.get(a), dict)]]
        out += [("predicate", d[k]) for d in specs for k in ("target", "target_end", "cost", "done", "fail") if k in d]
    return out


def structure_findings(source, structure):
    """The rule violations of a program.py source for an E8 structure, as strings; [] when it passes."""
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
            findings.append(f"{c} must be bound exactly once, at module level, as {c} = ..., and nothing else in program.py "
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



# ---- Standalone program execution sandbox & AST safety verifier ----
import importlib.util
import signal
import threading
import time
import traceback
import uuid
from typing import Any, Callable


class ProgramError(RuntimeError):
    """Raised when a candidate policy program violates static safety or runtime limits."""


PROGRAM_CALL_TIMEOUT_S = 60.0
PROGRAM_SECONDS_PER_EPISODE = 900.0

_BANNED_MODULES = frozenset({
    "signal", "threading", "_thread", "multiprocessing", "subprocess", "concurrent",
    "asyncio", "ctypes", "socket",
})


class _ProgramTimeout(BaseException):
    """Raised by SIGALRM; inherits BaseException so `except Exception` cannot swallow it."""


def static_problems(source: str) -> list[str]:
    """Verify AST safety before importing a candidate program."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"syntax error: {error}"]
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                names = ["bare except"]
            else:
                elts = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
                names = [
                    ast.unparse(t)
                    for t in elts
                    if ast.unparse(t).split(".")[-1] in ("BaseException", "KeyboardInterrupt", "SystemExit")
                ]
            for n in names:
                problems.append(f"line {node.lineno}: {n} is not allowed; catch Exception instead")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                problems.append(f"line {node.lineno}: relative imports are not allowed")
                continue
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for module in modules:
                top = module.split(".")[0]
                if top in _BANNED_MODULES:
                    problems.append(f"line {node.lineno}: import of {module} is not allowed")
                elif top != "numpy" and (top not in sys.stdlib_module_names or top.startswith("_")):
                    problems.append(
                        f"line {node.lineno}: import of {module} is not allowed; only numpy and the standard library"
                    )
    return problems


def call_program(fn: Callable[..., Any], *args: Any, timeout_s: float = PROGRAM_CALL_TIMEOUT_S) -> Any:
    """Execute one candidate method call under wall-clock SIGALRM timeout."""
    name = getattr(fn, "__name__", "call")
    use_alarm = threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGALRM")
    armed = use_alarm

    def _expire(signum, frame):
        if armed:
            raise _ProgramTimeout()

    previous = None
    if use_alarm:
        previous = signal.signal(signal.SIGALRM, _expire)
        signal.setitimer(signal.ITIMER_REAL, timeout_s, 0.5)
    started = time.monotonic()
    failure: ProgramError | None = None
    result = None
    try:
        try:
            result = fn(*args)
        finally:
            armed = False
        if use_alarm and time.monotonic() - started > timeout_s:
            failure = ProgramError(f"{name} exceeded {timeout_s:g}s")
    except _ProgramTimeout:
        failure = ProgramError(f"{name} exceeded {timeout_s:g}s")
    except ProgramError as error:
        failure = error
    except (Exception, SystemExit) as error:
        detail = "".join(traceback.format_exception(type(error), error, error.__traceback__)[-6:])
        failure = ProgramError(f"{name} raised {type(error).__name__}: {error}\n{detail}")
    finally:
        armed = False
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    if failure is not None:
        raise failure
    return result


def load_program(path: Path) -> Any:
    """Verify AST safety, import candidate module in an isolated namespace, and instantiate Program()."""
    problems = static_problems(Path(path).read_text(encoding="utf-8"))
    if problems:
        raise ProgramError("program refused before import: " + "; ".join(problems))
    name = f"xharness_program_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProgramError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        call_program(spec.loader.exec_module, module)
        if not isinstance(getattr(module, "Program", None), type):
            raise ProgramError("the module defines no class Program")
        return call_program(module.Program)
    finally:
        sys.modules.pop(name, None)

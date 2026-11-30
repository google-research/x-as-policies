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
"""Loading and calling policy code: a static audit of the source, a guarded namespace, and a deadline on every call.

    host = ProgramHost(source)                 # AuditError when the audit refuses the source
    program = host.new()                       # a fresh instance in a fresh namespace
    host.call("set_task", instruction, obs, vision)
    action = host.call("get_action")

What this is and is not. The audit and the guarded builtins keep model-written code to computation on what it is
handed: no imports outside an allowlist, no file / network / process access by name, no dunder or private
attribute access, no bare except. Every call runs under a wall-clock deadline. This is a check against accidents
and careless code, not an operating-system sandbox: run code you do not trust in a container or a throwaway VM.

Deadlines. On the main thread of the process a call that overruns is interrupted (a repeating interval timer, so a
`finally` block cannot outlast it for long). On any other thread signals are not available: the call runs in a
helper thread, the host stops waiting at the deadline and refuses every later call, but the overrunning call
itself cannot be stopped and keeps its thread until it returns.

Any failure of the program is a ProgramError that names the program's own line. InfrastructureError passes through
unchanged, so a perception server that is down is not blamed on the program.
"""
import ast
import builtins
import hashlib
import os
import signal
import threading
import time
from dataclasses import dataclass

from x_harness.core.errors import InfrastructureError, ProgramError
from x_harness.program import forms
from x_harness.program.contract import METHODS

DEFAULT_IMPORTS = ("math", "numpy", "collections", "itertools", "functools", "statistics", "dataclasses", "typing",
                   "enum", "bisect", "heapq", "re", "copy", "json", "random", "operator", "string", "fractions")
BANNED_NAMES = frozenset((
    "open", "exec", "eval", "compile", "__import__", "input", "getattr", "setattr", "delattr", "globals", "locals",
    "vars", "breakpoint", "exit", "quit", "help", "memoryview", "object"))
BANNED_ATTRS = frozenset((
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt", "fromfile", "tofile", "memmap",
    "open_memmap", "DataSource", "fromregex", "npyio", "ctypeslib", "f2py", "testing", "distutils", "dump", "dumps",
    "os", "sys", "subprocess", "socket", "builtins", "ctypes", "pickle", "shutil", "pathlib", "importlib", "urllib",
    "requests", "torch", "system", "popen", "environ", "func_globals", "gi_frame", "f_globals"))
BANNED_EXCEPT = ("BaseException", "KeyboardInterrupt", "SystemExit", "GeneratorExit")
SAFE_BUILTINS = (
    "abs", "all", "any", "bool", "bytes", "callable", "chr", "classmethod", "complex", "dict", "divmod", "enumerate",
    "filter", "float", "frozenset", "hasattr", "hash", "int", "isinstance", "issubclass", "iter", "len", "list", "map",
    "max", "min", "next", "ord", "pow", "property", "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "staticmethod", "str", "sum", "super", "tuple", "type", "zip", "True", "False", "None", "NotImplemented",
    "ArithmeticError", "AssertionError", "AttributeError", "Exception", "FloatingPointError", "IndexError", "KeyError",
    "LookupError", "NotImplementedError", "OverflowError", "RuntimeError", "StopIteration", "TypeError", "ValueError",
    "ZeroDivisionError")
CALL_DEADLINE_S = {"load": 10.0, "set_task": 60.0, "get_action": 60.0, "update_step": 60.0}
EPISODE_BUDGET_S = 900.0        # the program's own seconds in one episode (reset_stats starts a new count)
JSON_SAFE = ("dumps", "loads")  # json.dumps / json.loads are computation, unlike numpy's or pickle's dump


@dataclass(frozen=True)
class AuditLimits:
    """Size limits of a program source; None turns one off. The literal limits stop a program from carrying
    memorized coordinates or frames; a benchmark that evolves code on few recordings sets them."""

    source_max: int = 200_000
    num_const_max: int = None       # numeric literals in the whole program
    table_max: int = None           # numeric literals inside one list / tuple / set / dict literal
    str_max: int = None             # characters of one string literal (docstrings excepted)
    str_total_max: int = None


class AuditError(ValueError):
    """A program source the static audit refuses."""


class _Deadline(BaseException):
    pass


def _dunder(name):
    return name.startswith("__") and name.endswith("__")


def audit_source(source, *, methods=METHODS, allowed_imports=DEFAULT_IMPORTS, limits=AuditLimits(),
                 require_program=True):
    """[problems] of a program source (empty: it may be loaded). methods: {name: positional parameters, self
    included} that class Program must define, or None when a structured form checks the class itself."""
    if not isinstance(source, str) or "\x00" in source:
        return ["source must be text"]
    if limits.source_max is not None and len(source) > limits.source_max:
        return [f"source has {len(source)} characters (limit {limits.source_max})"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    bad, nums, strs = [], 0, 0
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(
                    first.value.value, str):
                docs.add(id(first.value))
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
            if node.level:
                bad.append(f"line {line}: relative import")
            names += [f"{node.module}.{a.name}" for a in node.names]
        else:
            names = []
        for name in names:
            parts = name.split(".")
            if parts[0] not in allowed_imports:
                bad.append(f"line {line}: import of {parts[0]!r} (allowed: {', '.join(allowed_imports)})")
            elif any((p in BANNED_ATTRS and not (parts[0] == "json" and p in JSON_SAFE)) or p.startswith("_")
                     for p in parts[1:]):
                bad.append(f"line {line}: import of {name!r}")
        if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or (_dunder(node.id) and node.id != "__name__")):
            bad.append(f"line {line}: name {node.id!r} is not available to a program")
        elif isinstance(node, ast.Attribute):
            json_call = isinstance(node.value, ast.Name) and node.value.id == "json" and node.attr in JSON_SAFE
            if _dunder(node.attr):
                bad.append(f"line {line}: dunder attribute .{node.attr}")
            elif node.attr in BANNED_ATTRS and not json_call:
                bad.append(f"line {line}: attribute .{node.attr} (file / process / network access)")
            elif node.attr.startswith("_") and not (isinstance(node.value, ast.Name) and node.value.id == "self"):
                bad.append(f"line {line}: private attribute .{node.attr} of another object")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                bad.append(f"line {line}: bare except (catch Exception instead)")
            else:
                for t in node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]:
                    if ast.unparse(t).split(".")[-1] in BANNED_EXCEPT:
                        bad.append(f"line {line}: except {ast.unparse(t)} (catch Exception instead)")
        elif isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bytes):
                bad.append(f"line {line}: bytes literal")
            elif isinstance(v, (int, float, complex)) and not isinstance(v, bool):
                nums += 1
            elif isinstance(v, str) and id(node) not in docs:
                strs += len(v)
                if limits.str_max is not None and len(v) > limits.str_max:
                    bad.append(f"line {line}: string literal of {len(v)} characters (limit {limits.str_max})")
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)) and limits.table_max is not None:
            n = sum(isinstance(c, ast.Constant) and isinstance(c.value, (int, float, complex))
                    and not isinstance(c.value, bool) for c in ast.walk(node))
            if n > limits.table_max:
                bad.append(f"line {line}: literal table with {n} numbers (limit {limits.table_max}); a program may "
                           "not carry memorized coordinates")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            bad.append(f"line {line}: async code")
    if limits.num_const_max is not None and nums > limits.num_const_max:
        bad.append(f"{nums} numeric literals (limit {limits.num_const_max})")
    if limits.str_total_max is not None and strs > limits.str_total_max:
        bad.append(f"{strs} characters of string literals (limit {limits.str_total_max})")
    if not require_program:
        return bad
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Program"]
    if len(classes) != 1:
        return bad + ["the source must define exactly one top-level class Program"]
    if methods is None:
        return bad
    defined = {f.name: f for f in classes[0].body if isinstance(f, ast.FunctionDef)}
    for name, argc in methods.items():
        f = defined.get(name)
        if f is None:
            bad.append(f"Program.{name} is missing")
        elif (len(f.args.posonlyargs) + len(f.args.args) != argc or f.args.vararg or f.args.kwarg
              or f.args.kwonlyargs):
            bad.append(f"Program.{name} must take exactly {argc} positional parameters (self included)")
    init = defined.get("__init__")
    if init is not None and len(init.args.args) - len(init.args.defaults) > 1:
        bad.append("Program() must be constructible without arguments")
    return bad


def _program_builtins(allowed_imports):
    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in allowed_imports:
            raise ImportError(f"import of {name!r} is not available to a program")
        return builtins.__import__(name, globals, locals, fromlist, level)
    out = {k: getattr(builtins, k) for k in SAFE_BUILTINS}
    out.update(__import__=guarded_import, __build_class__=builtins.__build_class__, print=lambda *a, **k: None)
    return out


_MAIN_DEADLINE = None           # monotonic timestamp of the enclosing main-thread deadline, or None


def _with_deadline(fn, seconds):
    """fn() under a wall-clock deadline; _Deadline when it overruns. See the module text for the two cases."""
    if seconds is None:
        return fn()
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer"):
        global _MAIN_DEADLINE
        now = time.monotonic()
        outer = _MAIN_DEADLINE
        target = now + float(seconds)
        effective = min(target, outer) if outer is not None else target
        rem = effective - now
        if rem <= 0:
            raise _Deadline()

        def on_alarm(signum, frame):
            raise _Deadline()

        old = signal.signal(signal.SIGALRM, on_alarm)
        _MAIN_DEADLINE = effective
        signal.setitimer(signal.ITIMER_REAL, rem, 0.5)
        try:
            return fn()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
            _MAIN_DEADLINE = outer
            if outer is not None:
                signal.setitimer(signal.ITIMER_REAL, max(0.01, outer - time.monotonic()), 0.5)
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001  (re-raised in the calling thread)
            box["error"] = exc
    worker = threading.Thread(target=run, daemon=True, name="x-harness-program-call")
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise _Deadline()
    if "error" in box:
        raise box["error"]
    return box["value"]


def load_module(source, *, name="module.py", allowed_imports=DEFAULT_IMPORTS, limits=AuditLimits(),
                deadline_s=CALL_DEADLINE_S["load"]):
    """The namespace of an audited helper module that is not a program (a tool bank): the same audit and guarded
    builtins as policy code, without the class Program requirement. AuditError when the audit refuses the source,
    ProgramError when its top level fails or overruns deadline_s."""
    problems = audit_source(source, allowed_imports=allowed_imports, limits=limits, require_program=False)
    if problems:
        raise AuditError("; ".join(problems[:12]))
    try:
        code = builtins.compile(source, name, "exec", dont_inherit=True)
    except SyntaxError as exc:
        raise AuditError(f"syntax error: {exc}") from exc
    scope = {"__builtins__": _program_builtins(allowed_imports), "__name__": "module"}
    try:
        _with_deadline(lambda: builtins.exec(code, scope), deadline_s)
    except _Deadline:
        raise ProgramError(f"{name}: no return within {deadline_s:g} s") from None
    except (InfrastructureError, ProgramError):
        raise
    except Exception as exc:  # noqa: BLE001  (every other failure is the module's)
        raise ProgramError(f"{name}: {type(exc).__name__}: {exc}") from exc
    return scope


def call_guarded(what, fn, deadline_s):
    """fn() under a deadline, with every failure but an InfrastructureError turned into a ProgramError."""
    try:
        return _with_deadline(fn, deadline_s)
    except _Deadline:
        raise ProgramError(f"{what}: no return within {deadline_s:g} s") from None
    except (InfrastructureError, ProgramError):
        raise
    except Exception as exc:  # noqa: BLE001
        raise ProgramError(f"{what}: {type(exc).__name__}: {exc}") from exc


class ProgramHost:
    """An audited program source and its live instance.

    form: "freeform" (class Program with the three contract methods) or a structured form of forms.FORMS; then the
    source is checked against the form's rules and the instance is the form's interpreter over it. new() builds a
    fresh instance in a fresh namespace, so no state survives. call(name, *args) runs one method under its deadline.
    """

    def __init__(self, source, *, form="freeform", deadlines=None, name="program.py", allowed_imports=DEFAULT_IMPORTS,
                 limits=AuditLimits(), methods=None, episode_budget_s=EPISODE_BUDGET_S):
        self.form = forms.canonical(form)
        freeform = self.form == "freeform"
        problems = audit_source(source, methods=(dict(METHODS, **(methods or {})) if freeform else None),
                                allowed_imports=allowed_imports, limits=limits)
        if not problems and not freeform:
            problems = forms.form_problems(source, self.form)
        if problems:
            raise AuditError("; ".join(problems[:12]))
        self.source, self.name, self.allowed_imports = source, name, tuple(allowed_imports)
        self.sha256 = hashlib.sha256(source.encode()).hexdigest()
        self.deadlines = dict(CALL_DEADLINE_S, **(deadlines or {}))
        self.episode_budget_s = episode_budget_s
        try:
            self.code = builtins.compile(source, name, "exec", dont_inherit=True)
        except SyntaxError as exc:              # what ast.parse accepts and the compiler refuses
            raise AuditError(f"syntax error: {exc}") from exc
        self.seconds, self.instances, self.program, self.stuck = {}, 0, None, None

    @classmethod
    def from_file(cls, path, **kw):
        with builtins.open(path, encoding="utf-8") as f:
            return cls(f.read(), name=os.path.basename(str(path)), **kw)

    def _guard(self, what, fn):
        if self.stuck:
            raise ProgramError(f"{what}: refused, an earlier call ({self.stuck}) never returned")
        spent = sum(sum(v) for v in self.seconds.values())
        if self.episode_budget_s is not None and spent > self.episode_budget_s:
            raise ProgramError(f"{what}: the program used {spent:.0f} s of its {self.episode_budget_s:.0f} s budget")
        limit = self.deadlines.get(what, self.deadlines.get("get_action"))
        t0 = time.perf_counter()
        try:
            return _with_deadline(fn, limit)
        except _Deadline:
            if threading.current_thread() is not threading.main_thread():
                self.stuck = what
            raise ProgramError(f"{what}: no return within {limit:g} s") from None
        except (InfrastructureError, ProgramError):
            raise
        except Exception as exc:  # noqa: BLE001  (every other failure is the program's)
            raise ProgramError(f"{what}: {type(exc).__name__}: {exc}{self._where(exc)}") from exc
        finally:
            self.seconds.setdefault(what, []).append(time.perf_counter() - t0)

    def _where(self, exc):
        """The program's own line an exception passed through last (for logs and for the author's feedback)."""
        line, tb = None, exc.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == self.name:
                line = tb.tb_lineno
            tb = tb.tb_next
        return "" if line is None else f" ({self.name} line {line})"

    def new(self):
        def build():
            scope = {"__builtins__": _program_builtins(self.allowed_imports), "__name__": "program"}
            scope.update(forms.predefined(self.form))
            builtins.exec(self.code, scope)
            return forms.build(self.form, scope)
        self.program = self._guard("load", build)
        self.instances += 1
        return self.program

    def call(self, name, *args):
        if self.program is None:
            self.new()
        method = builtins.getattr(self.program, name)
        return self._guard(name, lambda: method(*args))

    def reset_stats(self):
        self.seconds = {}

    def latency(self):
        out = {}
        for name, vals in self.seconds.items():
            v = sorted(vals)
            out[name] = {"n": len(v), "median_ms": round(1e3 * v[len(v) // 2], 3),
                         "p95_ms": round(1e3 * v[min(len(v) - 1, int(0.95 * len(v)))], 3),
                         "max_ms": round(1e3 * v[-1], 3), "total_ms": round(1e3 * sum(v), 3)}
        return out

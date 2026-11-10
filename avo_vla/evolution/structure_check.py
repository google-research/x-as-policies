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

"""Static checks of a program.py for the e5-X interpreters (the benchmark evaluation protocol, e5 registration).

The interpreters (avo_vla/representations/{coro,tr,bt,pddl,rekep}_tracker.py) check types and values when they
are constructed, so the preflight reports those. This module checks what only the source shows:
- class Program is defined once, at module level, with the methods its interpreter calls;
- each structure constant (TR: RULES; BT: TREE; PDDL: GOAL and OPERATORS; ReKep: STAGES) is bound exactly once,
  at module level, and nothing else in program.py refers to it; RULES, GOAL, OPERATORS and STAGES are literals
  (ast.literal_eval); TREE is made of calls to the bt.py constructors (imported with from .bt import ...) and
  literals, and program.py does not define or rebind those constructor names;
- every method the structure names is defined in Program's own body and is not one of the interpreter's methods;
- Coro: Program defines __init__ and run, and run's own body contains yield;
- TR, BT, PDDL, ReKep: a predicate, and every Program method it calls through self.<method>(...), transitively,
  assigns to no self attribute and reads no counter, both as defined by e4's graph check (avo_vla/evolution/graph_check.py,
  whose helpers are imported). Predicates are TR rule predicates, BT Condition / done_if / fail_if, PDDL
  get_predicates, and ReKep target / cost / done / fail.
Used as the synthesis check before the preflight (synthesize_trackers.py --structure) and by
review_trackers.py --structure.
"""
import argparse
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e4"))
from graph_check import _assigned, _counters, _reads, _self_calls  # noqa: E402

STRUCTURES = ("coro", "tr", "bt", "pddl", "rekep")
# Per structure: constants, required Program methods, the interpreter's methods (named by no structure entry).
SPEC = {"coro": ((), ("__init__", "run"), ()),
        "tr": (("RULES",), ("start", "update_beliefs"), ("start", "update_beliefs", "on_rule_timeout")),
        "bt": (("TREE",), ("start", "observe"), ("start", "observe")),
        "pddl": (("GOAL", "OPERATORS"), ("start", "observe", "get_predicates"),
                 ("start", "observe", "get_predicates", "on_operator_stalled")),
        "rekep": (("STAGES",), ("start", "update_keypoints"), ("start", "update_keypoints"))}
BT_NODES = ("Sequence", "MemorySequence", "Fallback", "Retry", "Timeout", "Condition", "Action")
BT_FIELDS = {"Condition": ("predicate",), "Action": ("act", "done_if", "fail_if", "chunks")}
ALWAYS = "always_true"


def _own_nodes(fn):
    """The nodes of fn's body, not descending into nested functions, lambdas or classes."""
    todo = list(fn.body)
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))


def _bt_imports(tree):
    """{local name: bt.py constructor} for module-level from .bt import ... statements."""
    out = {}
    for s in tree.body:
        if isinstance(s, ast.ImportFrom) and s.module == "bt" and s.level == 1:
            for a in s.names:
                out.update({n: n for n in BT_NODES} if a.name == "*" else {a.asname or a.name: a.name})
    return {k: v for k, v in out.items() if v in BT_NODES}


def _tree(node, imports, findings, named):
    """Checks a TREE expression; adds (kind, method name) pairs to named."""
    if not isinstance(node, ast.Call):
        try:
            ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            findings.append(f"line {node.lineno}: TREE may contain only bt.py constructor calls and literals (children are "
                            "positional arguments, as in Sequence(a, b), not a list)")
        return
    kind = imports.get(node.func.id) if isinstance(node.func, ast.Name) else None
    if kind is None:
        findings.append(f"line {node.lineno}: TREE may call only the bt.py constructors, imported with from .bt import ...")
        return
    if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
        findings.append(f"line {node.lineno}: no *args or **kwargs in TREE")
        return
    values = dict(zip(BT_FIELDS.get(kind, ()), node.args), **{k.arg: k.value for k in node.keywords})
    for field in ("predicate", "done_if", "fail_if", "act"):
        v = values.get(field)
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            named.append(("act" if field == "act" else "predicate", v.value))
    for child in [*node.args, *(k.value for k in node.keywords)]:
        _tree(child, imports, findings, named)


def _named(structure, values):
    """(kind, method name) pairs that the literal constants name; malformed entries are left to the interpreter."""
    out = []
    if structure == "tr" and isinstance(values["RULES"], list):
        for r in values["RULES"]:
            if isinstance(r, tuple) and len(r) == 4:
                out += [("predicate", r[1])] * (r[1] != ALWAYS) + [("act", r[2])]
    if structure == "pddl" and isinstance(values["OPERATORS"], list):
        out += [("act", op["act"]) for op in values["OPERATORS"] if isinstance(op, dict) and "act" in op]
    if structure == "rekep" and isinstance(values["STAGES"], list):
        out += [("predicate", s[k]) for s in values["STAGES"] if isinstance(s, dict)
                for k in ("target", "cost", "done", "fail") if k in s]
    return out


def structure_findings(source, structure):
    """The rule violations of a program.py source for an e5-X structure, as strings; [] when it passes."""
    constants, required, reserved = SPEC[structure]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    findings, values, named = [], {}, []
    imports = _bt_imports(tree) if structure == "bt" else {}
    for c in constants:
        binds = [s for s in tree.body if isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value is not None
                 and [getattr(t, "id", None) for t in (s.targets if isinstance(s, ast.Assign) else [s.target])] == [c]]
        refs = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == c]
        if len(binds) != 1 or len(refs) != 1:
            findings.append(f"{c} must be bound exactly once, at module level, as {c} = ..., and nothing else in program.py "
                            "may refer to it (the interpreter reads it)")
            continue
        if structure == "bt":
            _tree(binds[0].value, imports, findings, named)
            continue
        try:
            values[c] = ast.literal_eval(binds[0].value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            findings.append(f"line {binds[0].lineno}: {c} must be a literal (no names, calls or expressions in it)")
    if structure == "bt":
        rebound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in imports and not isinstance(n.ctx, ast.Load)}
        rebound |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in BT_NODES}
        findings += [f"program.py must not define or rebind {n}; import the bt.py nodes with from .bt import ..."
                     for n in sorted(rebound)]
    elif len(values) == len(constants):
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
    # get_predicates is required (and reserved) rather than named by a constant, but it is a predicate.
    roots = ({str(v) for k, v in named if k == "predicate"} - set(reserved)) | ({"get_predicates"} if structure == "pddl" else set())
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", choices=STRUCTURES, required=True)
    p.add_argument("program", nargs="+", help="program.py files")
    args = p.parse_args()
    bad = 0
    for path in args.program:
        findings = structure_findings(Path(path).read_text(), args.structure)
        bad += bool(findings)
        print(path, "ok" if not findings else "\n  " + "\n  ".join(findings))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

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

"""Static checks of a program.py for the e4 graph interpreter (factor B; the kinematic guard specification 4.2).

The interpreter (avo_vla/representations/graph_tracker.py) checks the graph's structure and reachability
when it is constructed, so the preflight reports those. This module checks what only the source shows:
- GRAPH is bound once, at module level, to a literal (ast.literal_eval), and class Program is defined
  at module level with the methods start and observe;
- every act and predicate GRAPH names is a method defined in Program's own body;
- a predicate, and every Program method it calls through self.<method>(...), transitively, assigns to no
  self attribute (self.x = / self.x += / self.x[...] = / del self.x) and reads no counter: a self attribute
  that some Program method changes by a numeric constant (self.x += 1, self.x -= 2, self.x = self.x + 1).
  The counter rule catches constant increments only.
Used as the synthesis check before the preflight (synthesize_trackers.py --graph) and by
review_trackers.py --graph.
"""
import ast

RESERVED = ("start", "observe")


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


def graph_findings(source):
    """The rule violations of a program.py source, as strings; [] when it passes."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    binds = [s for s in tree.body if isinstance(s, (ast.Assign, ast.AnnAssign))
             and any(isinstance(t, ast.Name) and t.id == "GRAPH" for t in (s.targets if isinstance(s, ast.Assign) else [s.target]))]
    others = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "GRAPH" and not isinstance(n.ctx, ast.Load)]
    if len(binds) != 1 or len(others) != 1:
        return ["GRAPH must be bound exactly once, at module level"]
    try:
        graph = ast.literal_eval(binds[0].value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return [f"line {binds[0].lineno}: GRAPH must be a literal dict (no names, calls or expressions)"]
    classes = [s for s in tree.body if isinstance(s, ast.ClassDef) and s.name == "Program"]
    if len(classes) != 1:
        return ["define class Program once, at module level"]
    cls = classes[0]
    methods = {s.name: s for s in cls.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))}
    findings = [f"Program must define {m}" for m in RESERVED if m not in methods]
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    if not isinstance(nodes, dict):
        return findings + ["GRAPH is {'start': <node name>, 'nodes': {<name>: <node>, ...}}"]
    acts, predicates = set(), set()
    for name, node in nodes.items():
        if not isinstance(node, dict):
            continue
        if "act" in node:
            acts.add(node["act"])
        for kind in ("on_success", "on_failure"):
            for edge in node.get(kind) or []:
                if isinstance(edge, dict) and "if" in edge:
                    predicates.add(edge["if"])
    for kind, names in (("act", acts), ("predicate", predicates)):
        for n in sorted(map(str, names)):
            if n in RESERVED or n not in methods:
                findings.append(f"{kind} {n!r} must be a method defined in Program (not start or observe)")
    counters = _counters(cls)
    for p in sorted(n for n in map(str, predicates) if n in methods and n not in RESERVED):
        seen, todo = {p}, [p]
        while todo:
            fn = methods[todo.pop()]
            for attr, line in _assigned(fn):
                findings.append(f"line {line}: predicate {p!r} assigns self.{attr}" + ("" if fn.name == p else f" (in {fn.name})"))
            for attr, line in _reads(fn):
                if attr in counters:
                    findings.append(f"line {line}: predicate {p!r} reads the counter self.{attr}" + ("" if fn.name == p else f" (in {fn.name})"))
            for callee in _self_calls(fn):
                if callee in methods and callee not in seen:
                    seen.add(callee)
                    todo.append(callee)
    return sorted(set(findings), key=findings.index)

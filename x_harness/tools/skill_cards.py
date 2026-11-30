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

"""Skill cards: helper functions and short lessons that accepted policy code contributes to other tasks.

A program may define, at its top level,

    EXPORT_SKILLS = {"function_name": "when and how to use it"}     at most MAX_EXPORTS top-level functions
    SKILL_NOTE = "..."                                               at most MAX_NOTE_CHARS characters

extract(source) reads them without running the program. An exported function is taken with what it needs from the
file (other top-level functions, literal constants, imports of math and numpy; annotations dropped) and is refused
when it needs anything else: classes, names bound by anything but a literal, the Program, other modules, open /
exec / eval, dunder attributes, a bare except. A literal constant travels with the function as its own copy. So a
card is self-contained and task-agnostic.

SkillCardLibrary keeps the cards of one benchmark in a JSON file. A card is added only with evidence from training
episodes (add_from_program refuses any other split), and prompt_text(task) shows a task the cards that OTHER tasks
contributed, as source text for the model that writes its policy code. Cards are shown, not imported: the program
the model writes stays one self-contained file.
"""
import ast
import builtins
import copy
import hashlib
import json
import os
import re
import symtable
from pathlib import Path

from x_harness.core.errors import SplitViolation
from x_harness.program.host import BANNED_ATTRS, BANNED_NAMES

SCHEMA = 1
ALLOWED_IMPORTS = ("math", "numpy")
BLOCKED_BUILTINS = BANNED_NAMES | frozenset({"copyright", "credits", "license"})
ATTR_BUILTINS = ("hasattr",)              # allowed with a literal public attribute name only; getattr is blocked
BLOCKED_EXCEPT = ("BaseException", "KeyboardInterrupt", "SystemExit", "GeneratorExit")
RESERVED = frozenset({"EXPORT_SKILLS", "SKILL_NOTE", "Program"})
MAX_EXPORTS = 6
MAX_SNIPPET_CHARS = 6000
MAX_USAGE_CHARS = 300
MAX_NOTE_CHARS = 800
MAX_PROMPT_CHARS = 20000
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,47}$")
CONTRIBUTE_TEXT = (
    "CONTRIBUTING (optional): your program may define EXPORT_SKILLS = {\"function_name\": \"when and how to use "
    f"it\"}} naming up to {MAX_EXPORTS} of its top-level functions that would help other tasks, and/or SKILL_NOTE = "
    f"\"...\" (at most {MAX_NOTE_CHARS} characters) with a lesson that transfers to other tasks. An exported function "
    "must be self-contained and task-agnostic: it may use builtins, this file's other top-level functions and literal "
    "constants, and math and numpy; not classes, module state or the Program; it takes what it needs (vision, obs, "
    "detections, ...) as arguments. Exporting nothing is fine.")


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _literal(node):
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False


def _top_value(tree, name):
    """(value, None) for the last top-level `name = <literal>`, (None, None) when absent, (None, reason) otherwise."""
    found = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            found = node.value
        elif (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name
              and node.value is not None):
            found = node.value
    if found is None:
        return None, None
    if not _literal(found):
        return None, f"{name} must be a literal"
    return ast.literal_eval(found), None


def _import_ok(node, alias):
    if isinstance(node, ast.Import):
        parts = alias.name.split(".")
        return (parts[0] in ALLOWED_IMPORTS
                and not any(p in BANNED_ATTRS or p.startswith("_") for p in parts[1:]))
    if node.level or not node.module or alias.name == "*":
        return False
    parts = node.module.split(".") + [alias.name]
    return (parts[0] in ALLOWED_IMPORTS
            and not any(p in BANNED_ATTRS or p.startswith("_") for p in parts[1:]))


def _index(tree):
    """Top-level bindings: functions, literal constants, imports (alias -> (node, alias, ok)), and the names that are
    bound more than once or by anything else (ambiguous: a function may not depend on them)."""
    funcs, consts, imports, count, other = {}, {}, {}, {}, set()
    for node in tree.body:
        names = []
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = node
            names = [node.name]
        elif isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
            other.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                alias = a.asname or a.name.split(".")[0]
                names.append(alias)
                imports[alias] = (node, a, _import_ok(node, a))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                names += [n.id for n in ast.walk(t) if isinstance(n, ast.Name)]
            if (len(targets) == 1 and isinstance(targets[0], ast.Name) and node.value is not None
                    and _literal(node.value)):
                consts[targets[0].id] = node
            else:
                other.update(names)
        else:
            for n in ast.walk(node):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    names.append(n.id)
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.append(n.name)
                elif isinstance(n, (ast.Import, ast.ImportFrom)):
                    names += [a.asname or a.name.split(".")[0] for a in n.names]
            other.update(names)
        for n in names:
            count[n] = count.get(n, 0) + 1
    ambiguous = {n for n, c in count.items() if c > 1} | (other & set(count))
    return funcs, consts, imports, ambiguous


class _Strip(ast.NodeTransformer):
    """Drops annotations (they would need names the snippet does not carry)."""

    def visit_arg(self, node):
        node.annotation = None
        return node

    def visit_FunctionDef(self, node):
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_AnnAssign(self, node):
        if node.value is None:
            return ast.Pass()
        return ast.Assign(targets=[node.target], value=node.value)


def _stripped(node):
    out = _Strip().visit(copy.deepcopy(node))
    return ast.fix_missing_locations(out)


def _free_globals(fn):
    """Names a top-level function reads from module scope (its defaults included), by symtable."""
    table = symtable.symtable(ast.unparse(fn), "<export>", "exec")
    names = {s.get_name() for s in table.get_symbols() if s.is_referenced()} - {fn.name}
    stack = list(table.get_children())
    while stack:
        t = stack.pop()
        names.update(s.get_name() for s in t.get_symbols() if s.is_global() and s.is_referenced())
        stack.extend(t.get_children())
    return names


def _except_names(handler):
    t = handler.type
    elts = t.elts if isinstance(t, ast.Tuple) else [t]
    return [e.id if isinstance(e, ast.Name) else e.attr if isinstance(e, ast.Attribute) else "?" for e in elts]


def _function_problems(fn):
    out = []
    if fn.decorator_list:
        out.append("has decorators")
    for n in ast.walk(fn):
        if isinstance(n, (ast.Global, ast.Nonlocal)) and n is not fn and isinstance(n, ast.Global):
            out.append("uses a global statement")
        elif isinstance(n, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            out.append("is async")
        elif isinstance(n, ast.Attribute) and (n.attr.startswith("__") or n.attr in BANNED_ATTRS):
            out.append(f"uses the attribute {n.attr}")
        elif isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            out.append(f"uses the private attribute {n.attr}")
        elif isinstance(n, ast.Constant) and isinstance(n.value, bytes):
            out.append("uses a bytes literal")
        elif isinstance(n, ast.Name) and n.id.startswith("__"):
            out.append(f"uses {n.id}")
        elif isinstance(n, ast.ExceptHandler):
            if n.type is None:
                out.append("has a bare except")
            else:
                out += [f"catches {e}" for e in _except_names(n) if e in BLOCKED_EXCEPT]
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if not _import_ok(n, a):
                    mod = a.name if isinstance(n, ast.Import) else f"{'.' * n.level}{n.module or ''}"
                    out.append(f"imports {mod} (only {', '.join(ALLOWED_IMPORTS)})")
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ATTR_BUILTINS:
            arg = n.args[1] if len(n.args) > 1 else None
            if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str) and not arg.value.startswith("_")):
                out.append(f"{n.func.id} needs a literal public attribute name")
    return out


def _export(tree, index, name, usage):
    """(entry parts, None) for one exported function, or (None, reason)."""
    funcs, consts, imports, ambiguous = index
    if not isinstance(name, str) or not NAME_RE.match(name) or name in RESERVED:
        return None, "export names must be public identifiers (a letter first, at most 48 characters)"
    if not isinstance(usage, str) or not usage.strip():
        return None, "the usage text must be a non-empty string"
    usage = " ".join(usage.split())
    if len(usage) > MAX_USAGE_CHARS:
        return None, f"the usage text is longer than {MAX_USAGE_CHARS} characters"
    if name not in funcs:
        return None, "not a top-level function of this file"
    if name in ambiguous:
        return None, "bound more than once at the top level"
    need_f, need_c, need_i, problems, todo = {name}, set(), set(), [], [name]
    stripped = {}
    while todo:
        f = todo.pop()
        node = stripped[f] = _stripped(funcs[f])
        problems += [f"{f} {p}" for p in _function_problems(node)]
        for g in sorted(_free_globals(node)):
            if g in ambiguous:
                problems.append(f"{f} uses {g}, which is bound more than once at the top level")
            elif g in funcs:
                if g not in need_f:
                    need_f.add(g)
                    todo.append(g)
            elif g in consts:
                need_c.add(g)
            elif g in imports:
                if imports[g][2]:
                    need_i.add(g)
                else:
                    problems.append(f"{f} uses {g}, an import of a module other than {', '.join(ALLOWED_IMPORTS)}")
            elif g in BLOCKED_BUILTINS:
                problems.append(f"{f} uses {g}")
            elif not g.startswith("_") and hasattr(builtins, g):
                pass
            else:
                problems.append(f"{f} uses {g}, which is not a builtin or a top-level function, literal constant or "
                                f"allowed import of this file")
    if problems:
        return None, "; ".join(dict.fromkeys(problems))
    head, consts_src, funcs_src = [], [], []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if (a.asname or a.name.split(".")[0]) in need_i:
                    one = (ast.Import(names=[a]) if isinstance(node, ast.Import)
                           else ast.ImportFrom(module=node.module, names=[a], level=0))
                    head.append(ast.unparse(one))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            t = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(t, ast.Name) and consts.get(t.id) is node and t.id in need_c:
                consts_src.append(f"{t.id} = {ast.unparse(node.value)}")
        elif isinstance(node, ast.FunctionDef) and funcs.get(node.name) is node and node.name in need_f:
            funcs_src.append(ast.unparse(stripped[node.name]))
    code = "\n\n\n".join(p for p in ("\n".join(head), "\n".join(consts_src), "\n\n\n".join(funcs_src)) if p) + "\n"
    if len(code) > MAX_SNIPPET_CHARS:
        return None, f"the function with what it needs is {len(code)} characters (at most {MAX_SNIPPET_CHARS})"
    try:
        compile(code, f"<skill:{name}>", "exec")
    except SyntaxError as e:        # cannot happen for unparsed nodes; kept as a guard
        return None, f"the extracted code does not compile: {e.msg}"
    return {"name": name, "usage": usage, "signature": f"({ast.unparse(stripped[name].args)})", "code": code,
            "code_sha256": sha256_text(code), "helpers": sorted(need_f - {name}), "constants": sorted(need_c),
            "imports": sorted(need_i)}, None


def extract(source):
    """The contribution of one program.py: {"functions": [{name, usage, signature, code, code_sha256, ...}],
    "note": str or None, "rejected": [{"name", "reason"}]}."""
    out = {"functions": [], "note": None, "rejected": []}
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        out["rejected"].append({"name": "*", "reason": f"syntax error: {e.msg}"})
        return out
    exports, why = _top_value(tree, "EXPORT_SKILLS")
    if why:
        out["rejected"].append({"name": "EXPORT_SKILLS", "reason": why})
    elif exports is not None and not isinstance(exports, dict):
        out["rejected"].append({"name": "EXPORT_SKILLS", "reason": "EXPORT_SKILLS must be a dict of function name "
                                                                    "to usage text"})
    elif exports:
        index = _index(tree)
        for i, (name, usage) in enumerate(exports.items()):
            if i >= MAX_EXPORTS:
                out["rejected"].append({"name": str(name), "reason": f"more than {MAX_EXPORTS} exports"})
                continue
            got, why = _export(tree, index, name, usage)
            if got:
                out["functions"].append(got)
            else:
                out["rejected"].append({"name": str(name), "reason": why})
    note, why = _top_value(tree, "SKILL_NOTE")
    if why:
        out["rejected"].append({"name": "SKILL_NOTE", "reason": why})
    elif note is not None:
        text = note.strip() if isinstance(note, str) else None
        if not text:
            out["rejected"].append({"name": "SKILL_NOTE", "reason": "SKILL_NOTE must be a non-empty string"})
        elif len(text) > MAX_NOTE_CHARS:
            out["rejected"].append({"name": "SKILL_NOTE", "reason": f"SKILL_NOTE is longer than {MAX_NOTE_CHARS} "
                                                                    "characters"})
        else:
            out["note"] = text
    return out




class SkillCardLibrary:
    """The skill cards of one benchmark: {"schema", "cards": [...]} in a JSON file (or in memory when path is None).

    A card: {"kind": "function" | "note", "name", "task", "usage" or "text", "signature", "code", "code_sha256",
    "evidence": {"split": "train", "successes", "episodes"}}.
    """

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.cards = []
        if self.path and self.path.is_file():
            data = json.loads(self.path.read_text())
            if data.get("schema") != SCHEMA:
                raise ValueError(f"{self.path}: schema {data.get('schema')!r}, expected {SCHEMA}")
            self.cards = list(data["cards"])

    def save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"schema": SCHEMA, "cards": self.cards}, indent=1) + "\n")
        os.replace(tmp, self.path)

    def add_from_program(self, source, *, task, evidence):
        """Add what a program exports. evidence names where the program was accepted: {"split": "train",
        "successes", "episodes"}; any other split is refused. A card of the same task and name is replaced.
        Returns {"added": [names], "rejected": [{"name", "reason"}]}."""
        if not isinstance(evidence, dict) or evidence.get("split") != "train":
            raise SplitViolation("skill cards are published from training episodes only")
        got = extract(source)
        stamp = {k: evidence.get(k) for k in ("split", "successes", "episodes")}
        added = []
        for f in got["functions"]:
            card = {"kind": "function", "name": f["name"], "task": str(task), "usage": f["usage"],
                    "signature": f["signature"], "code": f["code"], "code_sha256": f["code_sha256"],
                    "evidence": stamp}
            self.cards = [c for c in self.cards if (c["kind"], c["task"], c["name"]) != ("function", str(task),
                                                                                         f["name"])] + [card]
            added.append(f["name"])
        if got["note"]:
            card = {"kind": "note", "name": "note", "task": str(task), "text": got["note"], "evidence": stamp}
            self.cards = [c for c in self.cards if (c["kind"], c["task"]) != ("note", str(task))] + [card]
            added.append("SKILL_NOTE")
        self.save()
        return {"added": added, "rejected": got["rejected"]}

    def cards_for(self, task):
        """The cards a task may see: those contributed by other tasks."""
        return [c for c in self.cards if c["task"] != str(task)]

    def prompt_text(self, task, max_chars=MAX_PROMPT_CHARS):
        """The cards of other tasks as text for the model that writes this task's code ("" when there are none).
        Functions are shown with their source until max_chars is reached, then by signature only."""
        cards = self.cards_for(task)
        if not cards:
            return ""
        lines = ["== SKILL CARDS (from accepted policy code of other tasks; copy or adapt what helps) =="]
        used = 0
        for c in cards:
            if c["kind"] != "function":
                continue
            title = f"# {c['name']}{c['signature']}: {c['usage']}  [from {c['task']}]"
            if used + len(c["code"]) <= max_chars:
                lines += [title, c["code"].rstrip()]
                used += len(c["code"])
            else:
                lines.append(title + "  (source omitted)")
        notes = [c for c in cards if c["kind"] == "note"]
        if notes:
            lines.append("Lessons:")
            lines += [f"- [{c['task']}] {c['text']}" for c in notes]
        return "\n".join(lines)

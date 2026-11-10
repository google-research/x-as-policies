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

"""X-Harness v5 shared bank (Brief 108 G3, cross-task contribution): helpers and skill cards that one model's accepted
programs contribute to that model's other tasks. Portable (RoboDojo and RoboCasa): standard library only at import;
numpy, cv2 and skills are imported only by contributed code, in the validation subprocess and in the programs' runtime.

A bank is a directory, WORK / f"shared_{SHORT[model]}", for exactly one model: bank.json records the model and every
publish and snapshot checks it, so models never mix. Only Dev evidence publishes: the caller passes the Dev run that
made a candidate eligible (split "dev", never the test seed), and nothing here reads a layout, a result or a test run.

Contribution is optional. A program.py may define, at its top level,
  EXPORT_SKILLS = {"fn_name": "when and how to use it"}    at most MAX_EXPORTS top-level functions
  SKILL_NOTE = "..."                                        at most MAX_NOTE_CHARS characters
publish() runs when a candidate is accepted on all Dev layouts, or when r00 scores >= R00_MIN of them with no program
error. It extracts each exported function with what it needs from the file (other top-level functions, literal
constants, imports of math / numpy / cv2 / skills; annotations dropped), refuses anything else (classes, mutable
globals, Program state, other modules, open / exec / eval, dunder attributes, bare excepts, blocked cv2 I/O), runs the
snippet's definitions in a subprocess (isolated interpreter, no file writes, CPU-limited) and publishes the snippets and
the note under an exclusive flock with os.replace. An entry is keyed (source_task, source_lane, kind, name); a later
accepted version from the same lane replaces the earlier one.

snapshot() turns the entries of every other task into one module text (shared_skills.py, deterministic for a given
bank); the caller pins it beside the candidate's program.py (write_snapshot: read-only, never overwritten with other
text), the runtime loads it as sys.modules["shared_skills"] (load_shared_skills / install_from_env, sha256 checked), and
catalog_text() gives the prompt block: the full white-box source of the best MAX_SOURCE_FUNCS functions (within
MAX_SOURCE_CHARS), signatures of the rest, the skill cards, and the two ways to use them: (a) call
shared_skills.<name> as it is, or (b) copy its source into program.py and adapt it to the task (and optionally export
the improved, more general version again).

  python3 v5_shared_bank.py               selftest (stdlib; the numpy / cv2 cases where those are installed)
  python3 v5_shared_bank.py show DIR      a bank's entries
"""
import ast
import builtins
import copy
import fcntl
import hashlib
import json
import os
import pprint
import re
import subprocess
import sys
import symtable
import tempfile
import time
import types
from pathlib import Path

BANK_FILE, LOCK_FILE, EVENTS_FILE = "bank.json", "bank.lock", "events.jsonl"
SNAPSHOT_NAME = "shared_skills.py"
MODULE_NAME = "shared_skills"
ENV_PATH, ENV_SHA = "XH_SHARED_SKILLS_PATH", "XH_SHARED_SKILLS_SHA"
SCHEMA = 1
ALLOWED_IMPORTS = ("math", "numpy", "cv2", "skills")
BLOCKED_CV2 = ("imread", "imwrite", "VideoCapture", "VideoWriter", "imshow", "waitKey", "namedWindow")  # v5_vision's
BLOCKED_BUILTINS = frozenset({"open", "exec", "eval", "compile", "input", "breakpoint", "globals", "locals", "vars",
                              "exit", "quit", "help", "setattr", "delattr", "memoryview", "copyright", "credits",
                              "license"})
ATTR_BUILTINS = ("getattr", "hasattr")    # allowed with a literal public attribute name only
BLOCKED_EXCEPT = ("BaseException", "KeyboardInterrupt", "SystemExit", "GeneratorExit")
RESERVED = frozenset({"SNAPSHOT", "CATALOG", "NOTES", "LOAD_ERRORS", "EXPORT_SKILLS", "SKILL_NOTE"})
MAX_EXPORTS = 6
MAX_SNIPPET_CHARS = 6000
MAX_USAGE_CHARS = 300
MAX_NOTE_CHARS = 800
MAX_SNAPSHOT_FUNCS = 24
MAX_SNAPSHOT_NOTES = 12
MAX_SOURCE_FUNCS = 10        # functions whose full source the prompt shows (best Dev score first)
MAX_SOURCE_CHARS = 20000     # their total source; the rest are listed by signature
MAX_CATALOG_CHARS = 36000
DEV_N = 20
R00_MIN = 10
TRIGGERS = ("accepted", "r00_floor")
VALIDATE_TIMEOUT_S = 90
VALIDATE_CPU_S = 60
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,47}$")
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")      # models, tasks, lanes

CONTRIBUTE_TEXT = (
    "CONTRIBUTING (optional): your program.py may define EXPORT_SKILLS = {\"function_name\": \"when and how to use "
    f"it\"}} naming up to {MAX_EXPORTS} of its top-level functions that would help other tasks, and/or SKILL_NOTE = "
    f"\"...\" (at most {MAX_NOTE_CHARS} characters) with a lesson that transfers to other tasks. If this program is "
    f"accepted on all Dev layouts (or the first program scores >= {R00_MIN}/{DEV_N} there with no program error), "
    "they are shared with this model's other tasks. An exported function must be self-contained and task-agnostic: it "
    "may use builtins, this file's other top-level functions and literal constants, and math, numpy, cv2 and skills "
    "(imported at the top of the file or inside the function); not shared_skills, classes, module state or the "
    "Program; it takes what it needs (vision, obs, arm, detections, ...) as arguments. A function forked from "
    "shared_skills or skills and improved here may be exported too, under a clear name and in its more general form. "
    "Exporting nothing is fine.")


class Refused(ValueError):
    """A publish or snapshot that the bank's rules do not allow."""


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def safe_tag(tag):
    return re.sub(r"\W", "_", tag)


# ---- extraction (static; nothing here runs the program) ----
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
        return alias.name in ALLOWED_IMPORTS
    return (node.level == 0 and node.module in ALLOWED_IMPORTS and alias.name != "*"
            and alias.name not in BLOCKED_CV2 and not alias.name.startswith("_"))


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
        elif isinstance(n, ast.Attribute) and (n.attr.startswith("__") or n.attr in BLOCKED_CV2):
            out.append(f"uses the attribute {n.attr}")
        elif isinstance(n, ast.Name) and (n.id.startswith("__") or n.id in BLOCKED_CV2):
            out.append(f"uses {n.id}")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in BLOCKED_CV2:
            out.append(f"uses the string {n.value!r} (a blocked cv2 name)")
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
        compile(code, f"<shared:{name}>", "exec")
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


# ---- the validation subprocess ----
def default_skills_path():
    p = Path(__file__).resolve().with_name("v5_skill_lib.py")
    return str(p) if p.exists() else None


def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (VALIDATE_CPU_S, VALIDATE_CPU_S))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))      # no file writes


def _run_child(mode, payload, python=None, timeout=VALIDATE_TIMEOUT_S):
    env = {k: v for k, v in os.environ.items() if k not in (ENV_PATH, ENV_SHA)}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="v5bank_") as tmp:
        try:
            p = subprocess.run([python or sys.executable, "-I", "-B", str(Path(__file__).resolve()), mode],
                               input=json.dumps(payload), capture_output=True, text=True, timeout=timeout, cwd=tmp,
                               env=env, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return {"error": f"validation timed out after {timeout} s"}
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        tail = (p.stderr.strip().splitlines() or ["no output"])[-1]
        return {"error": f"validation exited {p.returncode}: {tail[:300]}"}
    return json.loads(lines[-1])


def validate_snippets(functions, python=None, skills_path=None):
    """{name: {"ok": bool, "reason": str}}: each snippet's definitions run in a fresh namespace of an isolated
    interpreter (skills loaded from skills_path), and its name must then be a function."""
    req = {"snippets": [{"name": f["name"], "code": f["code"]} for f in functions],
           "skills_path": skills_path or default_skills_path()}
    got = _run_child("--validate", req, python)
    if "error" in got:
        return {f["name"]: {"ok": False, "reason": got["error"]} for f in functions}
    return {r["name"]: r for r in got["results"]}


def _install_skills(path):
    if not path:
        return
    mod = types.ModuleType("skills")
    mod.__file__ = path
    exec(compile(Path(path).read_bytes(), path, "exec"), mod.__dict__)
    sys.modules["skills"] = mod


def _child(mode):
    req = json.loads(sys.stdin.read())
    _install_skills(req.get("skills_path"))
    if mode == "--validate":
        out = []
        for s in req["snippets"]:
            try:
                ns = {"__name__": "shared_skill_check", "__builtins__": builtins}
                exec(compile(s["code"], f"<shared:{s['name']}>", "exec"), ns)
                if not isinstance(ns.get(s["name"]), types.FunctionType):
                    raise TypeError(f"{s['name']} is not a function after its definitions ran")
                out.append({"name": s["name"], "ok": True})
            except Exception as e:
                out.append({"name": s["name"], "ok": False, "reason": f"{type(e).__name__}: {e}"[:300]})
        print(json.dumps({"results": out}))
    else:
        mod = types.ModuleType(MODULE_NAME)
        exec(compile(req["text"], SNAPSHOT_NAME, "exec"), mod.__dict__)
        bad = [n for n in mod.__all__ if not callable(getattr(mod, n, None))]
        print(json.dumps({"ok": not bad and not mod.LOAD_ERRORS, "names": list(mod.__all__),
                          "load_errors": dict(mod.LOAD_ERRORS), "not_callable": bad}))


# ---- the bank ----
class _Locked:
    def __init__(self, bank_dir, exclusive):
        self.dir, self.mode = Path(bank_dir), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH

    def __enter__(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.dir / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(self.fd, self.mode)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)


def _fsync_dir(d):
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write(path, text, mode=0o644):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def read_bank(bank_dir):
    """(bank dict or None, sha256 of bank.json or None), under a shared lock."""
    with _Locked(bank_dir, False):
        p = Path(bank_dir) / BANK_FILE
        if not p.exists():
            return None, None
        data = p.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _entry_key(e):
    return (e["source_task"], e["source_lane"], e["kind"], e["name"])


def check_dev(trigger, dev, test_seed=None, dev_n=DEV_N):
    """Refuses evidence that is not a full Dev run meeting the trigger's bar."""
    if trigger not in TRIGGERS:
        raise Refused(f"trigger must be one of {TRIGGERS}, got {trigger!r}")
    if not isinstance(dev, dict) or dev.get("split") != "dev":
        raise Refused("only Dev evidence publishes (dev['split'] must be 'dev')")
    if test_seed is not None and dev.get("seed") == test_seed:
        raise Refused("the evidence's seed is the test seed")
    k, n, e = dev.get("successes"), dev.get("n"), dev.get("program_errors")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (k, n, e)) or k > n:
        raise Refused(f"bad Dev evidence {k!r}/{n!r} with {e!r} program errors")
    if n != dev_n:
        raise Refused(f"not a full Dev run ({n} of {dev_n} layouts)")
    if trigger == "r00_floor" and (k < R00_MIN or e != 0):
        raise Refused(f"r00 needs >= {R00_MIN}/{dev_n} with no program error, got {k}/{n} with {e}")


def publish(bank_dir, model, source_task, source_lane, source_round, program_path, trigger, dev, *, test_seed=None,
            dev_n=DEV_N, job=None, python=None, skills_path=None, validate=True):
    """Extracts, validates and publishes one eligible program's contribution. Returns {"published", "unchanged",
    "superseded" (entry ids), "rejected" ([{name, reason}]), "program_sha256"}; raises Refused for evidence or a
    bank the rules do not allow."""
    bank_dir = Path(bank_dir)
    for what, v in (("model", model), ("source_task", source_task), ("source_lane", source_lane)):
        if not isinstance(v, str) or not TAG_RE.match(v):
            raise Refused(f"bad {what} {v!r}")
    check_dev(trigger, dev, test_seed, dev_n)
    source = Path(program_path).read_text()
    got = extract(source)
    funcs, rejected = got["functions"], list(got["rejected"])
    if validate and funcs:
        res = validate_snippets(funcs, python=python, skills_path=skills_path)
        keep = []
        for f in funcs:
            r = res.get(f["name"]) or {"reason": "no result"}
            if r.get("ok"):
                keep.append(f)
            else:
                rejected.append({"name": f["name"], "reason": f"validation: {r.get('reason')}"})
        funcs = keep
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    evidence = {k: dev.get(k) for k in ("successes", "n", "program_errors", "seed")}
    base = {"model": model, "source_task": source_task, "source_lane": source_lane, "source_round": int(source_round),
            "program_sha256": sha256_text(source), "trigger": trigger, "dev": evidence, "published": now, "job": job}
    new = []
    for f in funcs:
        new.append(dict(base, kind="function", name=f["name"], usage=f["usage"], signature=f["signature"],
                        code=f["code"], code_sha256=f["code_sha256"]))
    if got["note"]:
        new.append(dict(base, kind="note", name="SKILL_NOTE", note=got["note"], code_sha256=sha256_text(got["note"])))
    for e in new:
        e["id"] = f"{source_task}/{source_lane}/r{int(source_round):02d}/{e['name']}/{e['code_sha256'][:12]}"
    out = {"published": [], "unchanged": [], "superseded": [], "rejected": rejected,
           "program_sha256": base["program_sha256"]}
    with _Locked(bank_dir, True):
        p = bank_dir / BANK_FILE
        bank = json.loads(p.read_text()) if p.exists() else {"schema": SCHEMA, "model": model, "entries": []}
        if bank.get("model") != model:
            raise Refused(f"bank {bank_dir} belongs to {bank.get('model')!r}, not {model!r}")
        entries = bank["entries"]
        for e in new:
            old = [x for x in entries if _entry_key(x) == _entry_key(e)]
            if old and old[0]["code_sha256"] == e["code_sha256"] and old[0].get("usage") == e.get("usage"):
                out["unchanged"].append(old[0]["id"])
                continue
            for x in old:
                entries.remove(x)
                out["superseded"].append(x["id"])
            entries.append(e)
            out["published"].append(e["id"])
        if out["published"]:
            entries.sort(key=_entry_key)
            _atomic_write(p, json.dumps(bank, indent=1, sort_keys=True) + "\n")
        with open(bank_dir / EVENTS_FILE, "a") as f:
            f.write(json.dumps(dict(out, op="publish", t=now, model=model, source_task=source_task,
                                    source_lane=source_lane, source_round=int(source_round), trigger=trigger,
                                    dev=evidence, job=job), sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return out


# ---- snapshots ----
def _rank(e):
    d = e.get("dev") or {}
    return (-(d.get("successes") or 0) / max(1, d.get("n") or 1), e["source_task"], e["source_lane"], e["name"])


def select(bank, model, task):
    """The function and note entries a snapshot for `task` carries: every other task's, best Dev score first."""
    if bank is None:
        return [], []
    if bank.get("model") != model:
        raise Refused(f"the bank belongs to {bank.get('model')!r}, not {model!r}")
    others = [e for e in bank["entries"] if e["source_task"] != task]
    mixed = [e["id"] for e in others if e.get("model") != model]
    if mixed:
        raise Refused(f"entries of another model in {model!r}'s bank: {mixed[:3]}")
    funcs = sorted((e for e in others if e["kind"] == "function"), key=_rank)[:MAX_SNAPSHOT_FUNCS]
    notes = sorted((e for e in others if e["kind"] == "note"), key=_rank)[:MAX_SNAPSHOT_NOTES]
    return funcs, notes


def _public_names(funcs):
    def dup(names):
        return {n for n in names if names.count(n) > 1}
    names = [e["name"] for e in funcs]
    d = dup(names)
    names = [f"{n}__{safe_tag(e['source_task'])}" if n in d else n for n, e in zip(names, funcs)]
    d = dup(names)
    return [f"{n}__{safe_tag(e['source_lane'])}" if n in d else n for n, e in zip(names, funcs)]


def _meta(model, task, bank_sha, funcs, notes):
    pick = ("source_task", "source_lane", "source_round", "dev", "id")
    fs = [dict({k: e[k] for k in pick}, public=n, name=e["name"], signature=e["signature"], usage=e["usage"],
               code=e["code"]) for n, e in zip(_public_names(funcs), funcs)]
    ns = [dict({k: e[k] for k in pick}, note=e["note"]) for e in notes]
    shown, used = [], 0
    for f in fs:                      # funcs are best-first: the source budget goes to the best ones
        if len(shown) < MAX_SOURCE_FUNCS and used + len(f["code"]) <= MAX_SOURCE_CHARS:
            shown.append(f["public"])
            used += len(f["code"])
    return {"model": model, "task": task, "bank_sha256": bank_sha, "functions": fs, "notes": ns,
            "entries": [e["id"] for e in funcs + notes], "source_shown": shown}


def _dev_str(d):
    return f"Dev {d.get('successes')}/{d.get('n')}"


USE_TEXT = (
    "SHARED SKILLS (optional, `import shared_skills`): functions that this model's programs for other tasks "
    "contributed after passing on those tasks' Dev layouts; none was checked on this task. Use them, and the skills "
    "library, in either of two ways, or not at all:\n"
    "  (a) direct reuse: call shared_skills.<name>(...) or skills.<name>(...) as they are when their defaults fit;\n"
    "  (b) white-box fork: copy a function's source below (or a skill's steps from SKILLS REFERENCE) into your "
    "program.py and adapt its angles, thresholds, offsets or control logic to this task's geometry; a copy needs only "
    "the imports and constants at the top of its source (and its helpers, which are included).\n"
    "An adapted version that generalizes can be exported again through EXPORT_SKILLS (CONTRIBUTING below).")


def _origin(f):
    return f"[from {f['source_task']} {f['source_lane']} r{f['source_round']:02d}, {_dev_str(f['dev'])}]"


def catalog_text(meta):
    """The prompt block: the two ways to use shared code, the full source of meta["source_shown"] (best Dev score
    first), the signatures of the other functions, the skill cards and the contribution rules."""
    lines = [USE_TEXT]
    shown = [f for f in meta["functions"] if f["public"] in meta["source_shown"]]
    rest = [f for f in meta["functions"] if f["public"] not in meta["source_shown"]]
    if shown:
        lines.append(f"FULL SOURCE of the top {len(shown)} (best Dev score first):")
    for f in shown:
        alias = "" if f["public"] == f["name"] else f" (defined below as {f['name']})"
        lines.append(f"--- shared_skills.{f['public']}{f['signature']}  {_origin(f)}{alias}\nusage: {f['usage']}\n"
                     f"```python\n{f['code']}```")
    if rest:
        lines.append("SIGNATURES (source not shown, prompt budget):")
    for f in rest:
        lines.append(f"  shared_skills.{f['public']}{f['signature']}  {_origin(f)}: {f['usage']}")
    if not meta["functions"]:
        lines.append("  (no shared functions yet)")
    lines.append("SKILL CARDS from other tasks (lessons, not rules):")
    for c in meta["notes"]:
        lines.append(f"  [{c['source_task']} {c['source_lane']} r{c['source_round']:02d}, {_dev_str(c['dev'])}] "
                     + " ".join(c["note"].split()))
    if not meta["notes"]:
        lines.append("  (none yet)")
    lines.append(CONTRIBUTE_TEXT)
    return "\n".join(lines)


_LOADER = '''

def _unavailable(public, why):
    def fn(*args, **kwargs):
        raise RuntimeError("shared_skills." + public + " could not be loaded here: " + why)
    fn.__name__ = public
    return fn


def _load():
    import builtins
    funcs, errors = {}, {}
    for public, name, code in _SOURCES:
        try:
            ns = {"__name__": "shared_skills." + public, "__builtins__": builtins}
            exec(compile(code, "<shared_skills." + public + ">", "exec"), ns)
            funcs[public] = ns[name]
        except Exception as e:
            errors[public] = type(e).__name__ + ": " + str(e)
            funcs[public] = _unavailable(public, errors[public])
    return funcs, errors


_FUNCS, LOAD_ERRORS = _load()
globals().update(_FUNCS)
__all__ = [public for public, _, _ in _SOURCES]
'''


def module_text(meta, funcs):
    """The snapshot module: metadata, the catalog, the notes and each function's snippet, every snippet run in its
    own namespace at import (a snippet that cannot load here becomes a function that raises when called)."""
    sources = [(f["public"], e["name"], e["code"]) for f, e in zip(meta["functions"], funcs)]
    head = {k: meta[k] for k in ("model", "task", "bank_sha256", "entries")}
    catalog = [{k: v for k, v in f.items() if k != "code"} for f in meta["functions"]]
    doc = (f'"""shared_skills for task {meta["task"]!r}, model {meta["model"]!r}: an immutable snapshot of the '
           f'model\'s '
           f'shared bank (entries from other tasks only; v5_shared_bank.py). Functions:\n'
           + "".join(f"  {f['public']}{f['signature']}\n" for f in meta["functions"]) + '"""\n')
    return (doc + f"SNAPSHOT = {pprint.pformat(head, width=116, sort_dicts=True)}\n"
            f"CATALOG = {pprint.pformat(catalog, width=116, sort_dicts=True)}\n"
            f"NOTES = {pprint.pformat(meta['notes'], width=116, sort_dicts=True)}\n"
            f"_SOURCES = {pprint.pformat(sources, width=116)}\n" + _LOADER)


def snapshot(bank_dir, model, task, *, python=None, skills_path=None, validate=True):
    """(module text, meta) of the snapshot for `task`: entries of every other task, within MAX_SNAPSHOT_FUNCS,
    MAX_SNAPSHOT_NOTES and MAX_CATALOG_CHARS of catalog; with validate, entries whose snippet does not load in
    `python` are dropped (meta["dropped"]). Deterministic for a given bank.json."""
    if not isinstance(task, str) or not TAG_RE.match(task):
        raise Refused(f"bad task {task!r}")
    bank, bank_sha = read_bank(bank_dir)
    funcs, notes = select(bank, model, task)
    dropped = []
    while True:
        meta = _meta(model, task, bank_sha, funcs, notes)
        if len(catalog_text(meta)) > MAX_CATALOG_CHARS and (funcs or notes):
            gone = funcs.pop() if len(funcs) >= len(notes) else notes.pop()
            dropped.append({"id": gone["id"], "reason": "catalog budget"})
            continue
        text = module_text(meta, funcs)
        if not validate or not funcs:
            break
        r = _run_child("--validate-module", {"text": text, "skills_path": skills_path or default_skills_path()},
                       python)
        if r.get("ok"):
            break
        bad = set(r.get("load_errors") or {}) | set(r.get("not_callable") or [])
        if not bad:
            raise Refused(f"the snapshot module does not load: {r.get('error') or r}")
        keep = []
        for f, e in zip(meta["functions"], funcs):
            if f["public"] in bad:
                dropped.append({"id": e["id"], "reason": (r.get("load_errors") or {}).get(f["public"], "not callable")})
            else:
                keep.append(e)
        funcs = keep
    meta["dropped"] = dropped
    meta["sha256"] = sha256_text(text)
    meta["catalog_sha256"] = sha256_text(catalog_text(meta))
    return text, meta


def write_snapshot(path, text):
    """Writes a snapshot read-only and returns its sha256; an existing file must hold the same text."""
    path = Path(path)
    if path.exists():
        old = path.read_text()
        if old != text:
            raise Refused(f"{path} holds another snapshot (sha256 {sha256_text(old)[:12]}); snapshots are immutable")
        return sha256_text(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, text, 0o444)
    return sha256_text(text)


def load_shared_skills(path, sha256=None):
    """Loads a snapshot as sys.modules["shared_skills"] (a fresh module on every call, so no state carries over
    between programs); with sha256, the file must match it."""
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if sha256 is not None and got != sha256:
        raise RuntimeError(f"{path}: sha256 {got[:12]} is not the pinned {sha256[:12]}")
    mod = types.ModuleType(MODULE_NAME)
    mod.__file__ = str(path)
    exec(compile(data, str(path), "exec"), mod.__dict__)
    mod._v5_sha256 = got
    sys.modules[MODULE_NAME] = mod
    return mod


def install_from_env(environ=None):
    """The runtime's step before a program loads: XH_SHARED_SKILLS_PATH (with XH_SHARED_SKILLS_SHA, required) is
    loaded; without a path, `import shared_skills` raises ImportError (sys.modules entry None)."""
    env = os.environ if environ is None else environ
    path = env.get(ENV_PATH, "")
    if not path:
        sys.modules[MODULE_NAME] = None
        return None
    sha = env.get(ENV_SHA, "")
    if not sha:
        raise RuntimeError(f"{ENV_PATH} is set without {ENV_SHA}")
    return load_shared_skills(path, sha)


def show(bank_dir):
    bank, sha = read_bank(bank_dir)
    if bank is None:
        print(f"{bank_dir}: empty")
        return
    print(f"{bank_dir}: model {bank['model']}, {len(bank['entries'])} entries, sha256 {sha[:12]}")
    for e in bank["entries"]:
        print(f"  {e['kind']:8s} {e['id']}  {_dev_str(e['dev'])} {e['trigger']}  {e.get('signature', '')}")


# ---- selftest ----
_PROG_A = '''
import math
import numpy as np
from math import hypot as _hyp
import os

STEP_M = 0.01
CFG = {"tries": 3}
EXPORT_SKILLS = {"ring_points": "points on a circle around a center; use for search spirals",
                 "dist_xy": "planar distance between two arm states"}
SKILL_NOTE = "  Grasp from the side of the longer axis.  "


def _ring(k: int, r: float) -> list:
    return [(r * math.cos(2 * math.pi * i / k), r * math.sin(2 * math.pi * i / k)) for i in range(k)]


def ring_points(center, radius=STEP_M, k=CFG["tries"]):
    """Ring of k points."""
    out: list = []
    for dx, dy in _ring(k, radius):
        out.append((center[0] + dx, center[1] + dy))
    return out


def dist_xy(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def uses_np(xs):
    return float(np.mean(xs))


class Program:
    def get_action(self, obs):
        return ring_points((0, 0))
'''


def _prog(body, exports, note=None):
    src = body + f"\nEXPORT_SKILLS = {exports!r}\n"
    return src + (f"SKILL_NOTE = {note!r}\n" if note is not None else "")


def _selftest():
    import importlib.util
    n = 0
    got = extract(_PROG_A)
    names = [f["name"] for f in got["functions"]]
    assert names == ["ring_points", "dist_xy"] and not got["rejected"], got
    rp = got["functions"][0]
    assert rp["helpers"] == ["_ring"] and rp["constants"] == ["CFG", "STEP_M"] and rp["imports"] == ["math"], rp
    assert "class Program" not in rp["code"] and "import os" not in rp["code"] and "numpy" not in rp["code"], rp["code"]
    assert "-> list" not in rp["code"] and "k: int" not in rp["code"] and "out = []" in rp["code"], rp["code"]
    assert rp["signature"] == "(center, radius=STEP_M, k=CFG['tries'])", rp["signature"]
    assert got["note"] == "Grasp from the side of the longer axis.", got["note"]
    ns = {}
    exec(rp["code"], ns)
    pts = ns["ring_points"]((1.0, 2.0), 0.5, 4)
    assert len(pts) == 4 and abs(pts[0][0] - 1.5) < 1e-12 and abs(pts[1][1] - 2.5) < 1e-12, pts
    n += 8
    base = "import math\nimport os\nimport skills\nimport numpy as np\nCACHE = []\nX = math.pi * 2\n"
    bad = {
        "uses_os": "def f(p):\n    return os.path.join(p)\n",
        "uses_open": "def f(p):\n    return open(p).read()\n",
        "uses_eval": "def f(s):\n    return eval(s)\n",
        "uses_class": "class K:\n    pass\n\n\ndef f():\n    return K()\n",
        "uses_nonliteral": "def f():\n    return X\n",
        "uses_undefined": "def f():\n    return vision.detect(1, 'a')\n",
        "uses_global": "def f():\n    global Y\n    Y = 1\n",
        "uses_dunder": "def f(x):\n    return x.__class__\n",
        "uses_getattr": "def f(x, n):\n    return getattr(x, n)\n",
        "uses_dunder_getattr": "def f(x):\n    return getattr(x, '__dict__')\n",
        "bare_except": "def f():\n    try:\n        return 1\n    except:\n        return 0\n",
        "base_except": ("def f():\n    try:\n        return 1\n    except (ValueError, BaseException):\n"
                        "        return 0\n"),
        "decorated": "def d(g):\n    return g\n\n\n@d\ndef f():\n    return 1\n",
        "async_fn": "async def f():\n    return 1\n",
        "inner_import": "def f():\n    import subprocess\n    return subprocess\n",
        "shared_import": "def f():\n    import shared_skills\n    return shared_skills\n",
        "imread": "def f():\n    import cv2\n    return cv2.imread('a')\n",
        "imread_str": "def f(c):\n    return getattr(c, 'imshow')\n",
        "redefined": "def f():\n    return 1\n\n\ndef f():\n    return 2\n",
        "dep_redefined": "def g():\n    return 1\n\n\ng = 3\n\n\ndef f():\n    return g\n",
        "not_function": "f = 3\n",
        "dunder_name": "def f():\n    return __builtins__\n",
    }
    for case, body in bad.items():
        r = extract(_prog(base + body, {"f": "use it"}))
        assert not r["functions"] and r["rejected"] and r["rejected"][0]["name"] == "f", (case, r)
        n += 1
    ok_cases = {
        "skills_and_np": ("def f(vision, obs, dets):\n"
                          "    return skills.som_ask_vlm(vision, obs, dets, 'q'), np.zeros(2)\n"),
        "inner_cv2": "def f(img):\n    import cv2\n    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)\n",
        "getattr_literal": "def f(x):\n    return getattr(x, 'shape', None)\n",
        "nested_free": ("def f(xs):\n    k = 2\n    def g(v):\n        return v * k\n"
                        "    return [g(v) for v in xs if v]\n"),
        "except_ok": "def f():\n    try:\n        return 1\n    except (ValueError, TypeError):\n        return 0\n",
        "recursive": "def f(n):\n    return 1 if n <= 1 else n * f(n - 1)\n",
        "mutable_literal_const": "def f():\n    CACHE.append(1)\n    return len(CACHE)\n",
    }
    for case, body in ok_cases.items():
        r = extract(_prog(base + body, {"f": "use it"}))
        assert [x["name"] for x in r["functions"]] == ["f"] and not r["rejected"], (case, r)
        n += 1
    r = extract(_prog(base + "def f():\n    return 1\n", {"f": "x" * (MAX_USAGE_CHARS + 1)}))
    assert not r["functions"] and "usage" in r["rejected"][0]["reason"], r
    r = extract(_prog(base + "def _f():\n    return 1\n", {"_f": "private"}))
    assert not r["functions"] and "public" in r["rejected"][0]["reason"], r
    many = "".join(f"def f{i}():\n    return {i}\n\n\n" for i in range(MAX_EXPORTS + 2))
    r = extract(_prog(many, {f"f{i}": "u" for i in range(MAX_EXPORTS + 2)}))
    assert len(r["functions"]) == MAX_EXPORTS and len(r["rejected"]) == 2, r
    r = extract("EXPORT_SKILLS = ['f']\ndef f():\n    return 1\n")
    assert not r["functions"] and "dict" in r["rejected"][0]["reason"], r
    r = extract("EXPORT_SKILLS = dict(f='u')\nSKILL_NOTE = 'x' * 900\n")
    assert [x["name"] for x in r["rejected"]] == ["EXPORT_SKILLS", "SKILL_NOTE"], r
    r = extract(f"SKILL_NOTE = {'y' * (MAX_NOTE_CHARS + 1)!r}\n")
    assert r["note"] is None and "longer" in r["rejected"][0]["reason"], r
    r = extract("SKILL_NOTE = 3\n")
    assert r["note"] is None and r["rejected"], r
    r = extract("class Program:\n    pass\n")
    assert r == {"functions": [], "note": None, "rejected": []}, r
    n += 8

    have_np = importlib.util.find_spec("numpy") is not None
    have_cv2 = importlib.util.find_spec("cv2") is not None
    dev = {"split": "dev", "successes": 14, "n": DEV_N, "program_errors": 0, "seed": 1000}
    with tempfile.TemporaryDirectory(prefix="v5bank_st_") as tmp:
        tmp = Path(tmp)
        bank = tmp / "shared_gem"
        pa = tmp / "a.py"
        pa.write_text(_PROG_A)
        # refusals: test evidence, short runs, r00 bar, bad trigger
        for d, trig in ((dict(dev, split="test"), "accepted"), (dict(dev, seed=7), "accepted"),
                        (dict(dev, n=8), "accepted"), (dict(dev, successes=9), "r00_floor"),
                        (dict(dev, program_errors=1), "r00_floor"), (dev, "promoted"),
                        (dict(dev, successes=21), "accepted")):
            try:
                publish(bank, "gem", "task_a", "r0_geo", 0, pa, trig, d, test_seed=7, validate=False)
            except Refused:
                n += 1
            else:
                raise AssertionError((d, trig))
        assert not (bank / BANK_FILE).exists()
        r = publish(bank, "gem", "task_a", "r0_geo", 0, pa, "r00_floor", dev, test_seed=7, job="st")
        assert len(r["published"]) == 3 and not r["rejected"] and not r["superseded"], r
        data = json.loads((bank / BANK_FILE).read_text())
        assert data["model"] == "gem" and len(data["entries"]) == 3 and \
            all(e["model"] == "gem" for e in data["entries"])
        assert {e["kind"] for e in data["entries"]} == {"function", "note"}
        r = publish(bank, "gem", "task_a", "r0_geo", 0, pa, "r00_floor", dev, test_seed=7)
        assert not r["published"] and len(r["unchanged"]) == 3, r
        n += 3
        # a later accepted version of one function supersedes it; the others stay
        pa2 = tmp / "a2.py"
        pa2.write_text(_PROG_A.replace("return math.hypot(a[\"x\"] - b[\"x\"], a[\"y\"] - b[\"y\"])",
                                       "return math.hypot(a['x'] - b['x'], a['y'] - b['y']) + 0.0"))
        r = publish(bank, "gem", "task_a", "r0_geo", 3, pa2, "accepted", dict(dev, successes=17), test_seed=7)
        assert len(r["published"]) == 1 and len(r["superseded"]) == 1 and "dist_xy" in r["published"][0], r
        n += 1
        # model isolation
        try:
            publish(bank, "gpt", "task_b", "r0_geo", 0, pa, "accepted", dev, validate=False)
        except Refused:
            n += 1
        else:
            raise AssertionError("cross-model publish")
        try:
            snapshot(bank, "gpt", "task_b", validate=False)
        except Refused:
            n += 1
        else:
            raise AssertionError("cross-model snapshot")
        # validation: a snippet whose import is missing here fails in the subprocess
        pv = tmp / "v.py"
        pv.write_text(_prog("import numpy as np\nimport math\n\n\ndef mean2(xs):\n    return float(np.mean(xs))\n\n\n"
                            "def loop():\n    while True:\n        pass\n\n\nZ = 1\n\n\ndef ok1():\n    return Z\n",
                            {"mean2": "mean of a list", "ok1": "returns 1"}))
        r = publish(bank, "gem", "task_c", "r0_hybrid", 2, pv, "accepted", dev)
        pub = [i.split("/")[3] for i in r["published"]]
        if have_np:
            assert pub == ["mean2", "ok1"], r
        else:
            assert pub == ["ok1"] and r["rejected"][0]["name"] == "mean2" and \
                "validation" in r["rejected"][0]["reason"], r
        n += 1
        # snapshots: other tasks only, collisions renamed, deterministic, empty module valid
        pd = tmp / "d.py"
        pd.write_text(_prog("import math\n\n\ndef dist_xy(p, q):\n    return abs(p - q)\n", {"dist_xy": "1-D distance"},
                            "Check the wrist view before closing."))
        publish(bank, "gem", "task_d", "r0_geo", 1, pd, "accepted", dict(dev, successes=20))
        text_b, meta_b = snapshot(bank, "gem", "task_b")
        text_b2, meta_b2 = snapshot(bank, "gem", "task_b")
        assert text_b == text_b2 and meta_b["sha256"] == meta_b2["sha256"] == sha256_text(text_b)
        pubs = [f["public"] for f in meta_b["functions"]]
        assert "dist_xy__task_a" in pubs and "dist_xy__task_d" in pubs and "ring_points" in pubs, pubs
        assert pubs[0] == "dist_xy__task_d", pubs        # 20/20 ranks first
        text_a, meta_a = snapshot(bank, "gem", "task_a")
        assert all(f["source_task"] != "task_a" for f in meta_a["functions"] + meta_a["notes"]), meta_a
        assert [f["public"] for f in meta_a["functions"]][0] == "dist_xy", meta_a
        cat = catalog_text(meta_b)
        assert "shared_skills.ring_points(center, radius=STEP_M, k=CFG['tries'])" in cat and "SKILL CARDS" in cat
        assert "Grasp from the side" in cat and "Check the wrist view" in cat and cat.endswith(CONTRIBUTE_TEXT)
        assert len(cat) <= MAX_CATALOG_CHARS
        # white-box: both ways of use are stated, and each function's full source is in the block, best first
        assert "(a) direct reuse" in cat and "(b) white-box fork" in cat and "skills.<name>(...)" in cat, cat[:600]
        assert meta_b["source_shown"] == pubs, (meta_b["source_shown"], pubs)
        top = meta_b["functions"][0]
        assert f"--- shared_skills.dist_xy__task_d(p, q)" in cat and "(defined below as dist_xy)" in cat
        assert f"```python\n{top['code']}```" in cat and "def dist_xy(p, q):\n    return abs(p - q)" in cat
        rp_code = [f for f in meta_b["functions"] if f["public"] == "ring_points"][0]["code"]
        assert f"```python\n{rp_code}```" in cat and "def _ring(k, r):" in cat and "STEP_M = 0.01" in cat
        assert cat.index("dist_xy__task_d(p, q)") < cat.index("ring_points(center"), "best Dev score first"
        ns_b = {}
        exec(text_b, ns_b)
        assert all("code" not in f for f in ns_b["CATALOG"]) and len(ns_b["_SOURCES"]) == len(pubs)
        n += 7
        empty_bank = tmp / "shared_gpt"
        text_e, meta_e = snapshot(empty_bank, "gpt", "task_a")
        assert not meta_e["functions"] and not meta_e["notes"] and "(none yet)" in catalog_text(meta_e)
        assert "(no shared functions yet)" in catalog_text(meta_e) and "FULL SOURCE" not in catalog_text(meta_e)
        # source budget: at most MAX_SOURCE_FUNCS functions and MAX_SOURCE_CHARS of source, best first; the rest by
        # signature only (their code not in the block, still importable)
        wide = tmp / "shared_wide"
        for i in range(12):
            pw = tmp / f"w{i}.py"
            pw.write_text(_prog(f"def w{i}(x, gain={i}):\n    return x * gain + {i}\n", {f"w{i}": f"scales by {i}"}))
            publish(wide, "gem", f"task_w{i:02d}", "r0_geo", 1, pw, "accepted", dict(dev, successes=20 - i),
                    validate=False)
        _, meta_w = snapshot(wide, "gem", "task_x", validate=False)
        cat_w = catalog_text(meta_w)
        assert meta_w["source_shown"] == [f"w{i}" for i in range(MAX_SOURCE_FUNCS)], meta_w["source_shown"]
        assert "def w9(x, gain=9):" in cat_w and "def w10(" not in cat_w and "def w11(" not in cat_w
        assert "SIGNATURES (source not shown" in cat_w and "  shared_skills.w11(x, gain=11)  [from task_w11" in cat_w
        assert cat_w.index("def w0(") < cat_w.index("def w9(") < cat_w.index("shared_skills.w10(")
        big = tmp / "shared_big"
        pad = "x" * (MAX_SNIPPET_CHARS - 600)
        for i in range(5):
            pb = tmp / f"b{i}.py"
            body = (f"def b{i}(x):\n    {pad!r}\n    return x\n" if i < 4 else "def b4(x):\n    return -x\n")
            pb.write_text(_prog(body, {f"b{i}": "u"}))
            publish(big, "gem", f"task_b{i}", "r0_geo", 1, pb, "accepted", dict(dev, successes=20 - i), validate=False)
        _, meta_g = snapshot(big, "gem", "task_x", validate=False)
        used = sum(len(f["code"]) for f in meta_g["functions"] if f["public"] in meta_g["source_shown"])
        assert meta_g["source_shown"] == ["b0", "b1", "b2", "b4"] and used <= MAX_SOURCE_CHARS, meta_g["source_shown"]
        assert len(catalog_text(meta_g)) <= MAX_CATALOG_CHARS
        n += 6
        # pinning and loading
        sp = tmp / "cand" / SNAPSHOT_NAME
        sha = write_snapshot(sp, text_b)
        assert write_snapshot(sp, text_b) == sha and not os.access(sp, os.W_OK) or os.geteuid() == 0
        try:
            write_snapshot(sp, text_a)
        except Refused:
            n += 1
        else:
            raise AssertionError("snapshot overwritten")
        _install_skills(default_skills_path())
        mod = install_from_env({ENV_PATH: str(sp), ENV_SHA: sha})
        import shared_skills
        assert shared_skills is mod and shared_skills._v5_sha256 == sha
        assert shared_skills.ring_points((0, 0), 1.0, 2)[0] == (1.0, 0.0)
        assert shared_skills.dist_xy__task_d(3, 1) == 2 and shared_skills.SNAPSHOT["task"] == "task_b"
        assert sorted(shared_skills.__all__) == sorted(pubs) and not shared_skills.LOAD_ERRORS
        mod2 = install_from_env({ENV_PATH: str(sp), ENV_SHA: sha})
        assert mod2 is not mod and sys.modules[MODULE_NAME] is mod2
        n += 3
        for env in ({ENV_PATH: str(sp), ENV_SHA: "0" * 64}, {ENV_PATH: str(sp)}):
            try:
                install_from_env(env)
            except RuntimeError:
                n += 1
            else:
                raise AssertionError(env)
        install_from_env({})
        try:
            import shared_skills as _gone  # noqa: F401
        except ImportError:
            n += 1
        else:
            raise AssertionError("shared_skills importable without a path")
        se = tmp / "e" / SNAPSHOT_NAME
        install_from_env({ENV_PATH: str(se), ENV_SHA: write_snapshot(se, text_e)})
        assert sys.modules[MODULE_NAME].__all__ == []
        # a snippet that cannot load where the snapshot is imported becomes a function that raises
        fake = {"functions": [{"public": "needs_mod", "signature": "()"}], "model": "gem", "task": "t",
                "bank_sha256": None, "entries": [], "notes": []}
        txt = module_text(fake, [{"name": "needs_mod",
                                  "code": "import no_such_mod_v5\n\n\ndef needs_mod():\n    return 1\n"}])
        m = types.ModuleType("x")
        exec(txt, m.__dict__)
        assert "needs_mod" in m.LOAD_ERRORS
        try:
            m.needs_mod()
        except RuntimeError:
            n += 1
        # concurrent publishers (separate processes) lose no update
        kids = []
        for i in range(6):
            pi = tmp / f"p{i}.py"
            pi.write_text(_prog(f"def h{i}(x):\n    return x + {i}\n", {f"h{i}": f"adds {i}"}))
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    publish(bank, "gem", f"task_p{i}", "r0_geo", 1, pi, "accepted", dev, validate=False)
                    code = 0
                finally:
                    os._exit(code)
            kids.append(pid)
        assert all(os.waitpid(k, 0)[1] == 0 for k in kids)
        data = json.loads((bank / BANK_FILE).read_text())
        assert {f"task_p{i}" for i in range(6)} <= {e["source_task"] for e in data["entries"]}
        events = (bank / EVENTS_FILE).read_text().splitlines()
        assert all(json.loads(ln)["op"] == "publish" for ln in events) and len(events) == 11, len(events)
        n += 2
        if have_np and have_cv2:
            pc = tmp / "c.py"
            pc.write_text(_prog("import cv2\nimport numpy as np\nimport skills\n\n\ndef gray_box(img, box):\n"
                                "    r0, c0, r1, c1 = [int(v) for v in box]\n"
                                "    g = cv2.cvtColor(np.ascontiguousarray(img[r0:r1, c0:c1]), cv2.COLOR_RGB2GRAY)\n"
                                "    return float(g.mean()), skills.fold_yaw(170, 0)\n",
                                {"gray_box": "mean gray in a box"}))
            r = publish(bank, "gem", "task_cv", "r0_geo", 1, pc, "accepted", dev)
            assert r["published"] and not r["rejected"], r
            text_cv, meta_cv = snapshot(bank, "gem", "task_zz")
            assert not meta_cv["dropped"], meta_cv["dropped"]
            spc = tmp / "cv" / SNAPSHOT_NAME
            mod = install_from_env({ENV_PATH: str(spc), ENV_SHA: write_snapshot(spc, text_cv)})
            import numpy as np
            v, yaw = mod.gray_box(np.full((8, 8, 3), 100, np.uint8), [0, 0, 4, 4])
            assert abs(v - 100) < 1e-6, v
            n += 2
    sys.modules.pop(MODULE_NAME, None)
    print(json.dumps({"v5_shared_bank_checks": n, "numpy": have_np, "cv2": have_cv2}))
    return n


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--validate", "--validate-module"):
        _child(sys.argv[1])
    elif len(sys.argv) > 2 and sys.argv[1] == "show":
        show(sys.argv[2])
    else:
        _selftest()


def selftest():
    src = 'def clamp_xy(x, y):\n    return max(-0.5, min(0.5, x)), max(-0.5, min(0.5, y))\n'
    src += 'EXPORT_SKILLS = {"clamp_xy": "clamp workspace coordinates"}\n'
    got = extract(src)
    assert len(got['functions']) == 1 and got['functions'][0]['name'] == 'clamp_xy'
    return 0

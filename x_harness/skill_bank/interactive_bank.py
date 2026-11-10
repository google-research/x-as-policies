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

"""X-Harness v7 interactive skill bank (Brief 115 module A; 115b): v5_shared_bank's rules (read-only import, unchanged)
plus interactive closed-loop skills, a Dev-provenance audit of the v6 bank it is seeded from, task-relevant retrieval and
the shared_skills.py v7 hands to every tier.

Entries (bank.json {"schema": 2, "model", "entries", "seed"}): v5's fields, plus "origin" ("v6_seed" | "v7") and kind
"function" (stateless, EXPORT_SKILLS), "agent_function" (interactive, EXPORT_AGENT_SKILLS: a generator `def fn(ctx, ...)`
over v7_agent_runtime.Ctx) or "note" (SKILL_NOTE).

  seed_from_v6(v6_bank_dir, bank_dir, model, dev_n, r00_min): copies the v6 bank.json and events.jsonl read-only into
      bank_dir/v6_seed/, audits every entry (audit_entry: v5's triggers and full-Dev evidence, no key mentioning test,
      the code re-extracts under v5's rules with its sha256, a matching publish event) and writes bank.json from the
      entries that pass; the report goes to bank_dir/seed_audit.json.
  tools_problems(source): AST rules for a whole agent_tools.py of at most MAX_TOOLS_CHARS (v5's per-function rules on
      every function and method; top level: imports of ALLOWED_IMPORTS_V7 (v5's plus re), literal constants,
      functions, classes, a docstring).
  extract_tools(source): v5's EXPORT_SKILLS extraction plus EXPORT_AGENT_SKILLS (v5's closure rules with
      ALLOWED_IMPORTS_V7 and MAX_AGENT_CODE_CHARS, at most MAX_AGENT_EXPORTS; the function must take ctx first and be
      a generator) and AGENT_SKILL_EXAMPLES (literal kwargs for the dry run). Rejections are STRUCTURAL or BANK_SKIP.
  candidate_problems(res): splits a validate_tools result into problems that block a task candidate and notices that
      only keep an export out of the bank (115f).
  validate_tools(source, kind): an isolated interpreter (CPU and file-size limits) loads agent_tools.py with geo, lib and
      agent_skill injected, re-checks each export alone, and dry-runs each interactive export against MockCtx(kind).
  publish_tools(...): promoted tools (trigger "promoted": strictly better Dev) publish their exports with Dev evidence.
  snapshot_for_task(bank_dir, model, task, query): BM25 over (instruction + initial labels + task name) against (name,
      usage, signature, docstrings, identifiers, note), blended with Dev quality, other tasks only; MAX_SNAPSHOT_FUNCS
      listed with at most PER_SOURCE_LIST per source task, MAX_SOURCE_FUNCS with full source with at most
      PER_SOURCE_FULL per source task. Interactive entries are taken first (RESERVE_AGENT_LIST listed,
      RESERVE_AGENT_SOURCE with source); at most MAX_V6_SEED_SOURCE v6_seed entries show their source (Brief 115d).
  shared_module_text(base_text, meta, funcs, tools_src, ...): the v7 shared_skills.py: the cell's v6 snapshot verbatim
      first (the warm-start program keeps its names), then geo, v7 (the runtime), agent_skill, ctx_now, SkillProgram,
      lib (the retrieved functions), tools (agent_tools.py), PLAYBOOK, LIB_CATALOG, V7_META.
"""
import ast
import builtins
import hashlib
import importlib.util
import inspect
import json
import math
import os
import pprint
import re
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = 2
TRIGGERS_V7 = ("promoted",)
MAX_SNAPSHOT_FUNCS = 40
MAX_SNAPSHOT_NOTES = 12
MAX_SOURCE_FUNCS = 14
MAX_SOURCE_CHARS = 28000
PER_SOURCE_FULL = 2
PER_SOURCE_LIST = 6
RESERVE_AGENT_LIST = 20
RESERVE_AGENT_SOURCE = 8
MAX_V6_SEED_SOURCE = 6
MAX_CATALOG_CHARS = 48000
W_REL, W_QUALITY = 0.7, 0.3
BM25_K1, BM25_B = 1.2, 0.75
MAX_TOOLS_CHARS = 80000          # 115f (was 40000)
MAX_AGENT_EXPORTS = 12           # 115f (was 6)
MAX_AGENT_CODE_CHARS = 24000     # 115f: an interactive export with what it needs (v5's MAX_SNIPPET_CHARS is 6000)
DRY_RUN_ACTIONS = 200
VALIDATE_TIMEOUT_S = 120
VALIDATE_CPU_S = 90
DRY_RUN_FAIL = ("NameError", "AttributeError", "TypeError", "SyntaxError", "ImportError", "NotImplementedError",
                "UnboundLocalError", "RecursionError")
SEED_DIR, AUDIT_FILE = "v6_seed", "seed_audit.json"
_STOP = frozenset("a an and are as at be by for from in into is it of on or the to with this that its".split())


def _load_v5():
    """v5_shared_bank (read-only): XHV7_V5_BANK, else a deployment copy next to this file, else the repo's RD copy."""
    for p in (os.environ.get("XHV7_V5_BANK"), HERE / "base_bank.py"):
        if p and Path(p).is_file():
            name = "xhv7_v5_shared_bank"
            if name in sys.modules:
                return sys.modules[name]
            spec = importlib.util.spec_from_file_location(name, str(p))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("v5_shared_bank.py not found (set XHV7_V5_BANK)")


V5 = _load_v5()
Refused = V5.Refused
sha256_text = V5.sha256_text
ALLOWED_IMPORTS_V7 = V5.ALLOWED_IMPORTS + ("re",)     # 115f: agent_tools.py and interactive exports may use re


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- the v6 seed audit ----
def _keys_mention_test(obj, path=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "test" in str(k).lower():
                out.append(f"{path}{k}")
            out += _keys_mention_test(v, f"{path}{k}.")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _keys_mention_test(v, f"{path}{i}.")
    return out


def audit_entry(e, model, dev_n, r00_min, events_by_id=None, test_seed=None):
    """Problems (empty: the entry is Dev-only evidence under v5's rules) of one v6 bank entry."""
    p = []
    need = ("id", "kind", "name", "model", "source_task", "source_lane", "source_round", "trigger", "dev",
            "code_sha256", "program_sha256")
    miss = [k for k in need if k not in e]
    if miss:
        return [f"missing {miss}"]
    if e["model"] != model:
        p.append(f"model {e['model']!r}")
    if e["trigger"] not in V5.TRIGGERS:
        p.append(f"trigger {e['trigger']!r}")
    d = e["dev"]
    if not isinstance(d, dict) or set(d) != {"successes", "n", "program_errors", "seed"}:
        p.append(f"dev keys {sorted(d) if isinstance(d, dict) else d!r}")
    else:
        k, n, err = d["successes"], d["n"], d["program_errors"]
        if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (k, n, err)) or k > n:
            p.append(f"dev evidence {k!r}/{n!r} ({err!r} errors)")
        elif n != dev_n:
            p.append(f"not a full Dev run ({n} of {dev_n})")
        elif e["trigger"] == "r00_floor" and (k < r00_min or err != 0):
            p.append(f"r00_floor below the floor ({k}/{n}, {err} errors)")
        if test_seed is not None and d.get("seed") == test_seed:
            p.append("evidence seed is the test seed")
    bad = _keys_mention_test(e)
    if bad:
        p.append(f"keys mention test: {bad[:4]}")
    if e["kind"] == "function":
        code = e.get("code") or ""
        if sha256_text(code) != e["code_sha256"]:
            p.append("code_sha256 does not match the code")
        got = V5.extract(code + f"\nEXPORT_SKILLS = {{{e['name']!r}: {e.get('usage') or 'x'!r}}}\n")
        if not got["functions"]:
            p.append("code fails v5's rules: " + "; ".join(r["reason"] for r in got["rejected"])[:200])
    elif e["kind"] == "note":
        if sha256_text(e.get("note") or "") != e["code_sha256"]:
            p.append("note sha256 does not match")
    else:
        p.append(f"kind {e['kind']!r}")
    want = f"{e['source_task']}/{e['source_lane']}/r{int(e['source_round']):02d}/{e['name']}/{e['code_sha256'][:12]}"
    if e["id"] != want:
        p.append(f"id {e['id']!r} is not {want!r}")
    if events_by_id is not None:
        ev = events_by_id.get(e["id"])
        if ev is None:
            p.append("no publish event names it")
        elif ev.get("dev") != d:
            p.append("its publish event carries other Dev evidence")
    return p


def _events_by_id(events_path):
    out = {}
    if not Path(events_path).exists():
        return None
    for line in Path(events_path).read_text().splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("op") == "publish":
            for i in ev.get("published") or []:
                out[i] = ev
    return out


def seed_from_v6(v6_bank_dir, bank_dir, model, dev_n, r00_min, test_seed=None):
    """Copies the v6 bank read-only and writes the v7 bank from its audited entries. Returns the audit report."""
    src, bank_dir = Path(v6_bank_dir), Path(bank_dir)
    seed = bank_dir / SEED_DIR
    seed.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in (V5.BANK_FILE, V5.EVENTS_FILE):
        data = (src / name).read_bytes() if (src / name).exists() else None
        if data is None:
            continue
        dst = seed / name
        if dst.exists():
            if dst.read_bytes() != data:
                raise Refused(f"{dst} holds another copy; seeds are immutable")
        else:
            V5._atomic_write(dst, data.decode(), 0o444)
        copied[name] = hashlib.sha256(data).hexdigest()
    if V5.BANK_FILE not in copied:
        raise Refused(f"no {V5.BANK_FILE} in {src}")
    v6 = json.loads((seed / V5.BANK_FILE).read_text())
    if v6.get("model") != model:
        raise Refused(f"the v6 bank belongs to {v6.get('model')!r}, not {model!r}")
    events = _events_by_id(seed / V5.EVENTS_FILE)
    kept, rejected = [], []
    for e in v6.get("entries") or []:
        probs = audit_entry(e, model, dev_n, r00_min, events, test_seed)
        if probs:
            rejected.append({"id": e.get("id"), "problems": probs})
        else:
            kept.append(dict(e, origin="v6_seed"))
    report = {"source": str(src), "copied_sha256": copied, "entries": len(v6.get("entries") or []),
              "kept": len(kept), "rejected": rejected, "events_checked": events is not None, "dev_n": dev_n,
              "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    bank = {"schema": SCHEMA, "model": model, "entries": sorted(kept, key=_key),
            "seed": {"bank_sha256": copied[V5.BANK_FILE], "kept": len(kept), "rejected": len(rejected)}}
    with V5._Locked(bank_dir, True):
        p = bank_dir / V5.BANK_FILE
        if p.exists():
            raise Refused(f"{p} exists; seed once")
        V5._atomic_write(p, json.dumps(bank, indent=1, sort_keys=True) + "\n")
    V5._atomic_write(bank_dir / AUDIT_FILE, json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def _key(e):
    return (e["source_task"], e["source_lane"], e["kind"], e["name"])


def read_bank(bank_dir):
    return V5.read_bank(bank_dir)


# ---- agent_tools.py: rules and extraction ----
def _import_ok_v7(node, alias):
    """V5._import_ok over ALLOWED_IMPORTS_V7."""
    if isinstance(node, ast.Import):
        return alias.name in ALLOWED_IMPORTS_V7
    return (node.level == 0 and node.module in ALLOWED_IMPORTS_V7 and alias.name != "*"
            and alias.name not in V5.BLOCKED_CV2 and not alias.name.startswith("_"))


def _function_problems_v7(fn):
    """V5._function_problems with v7's import rule (ALLOWED_IMPORTS_V7)."""
    out = [p for p in V5._function_problems(fn) if not p.startswith("imports ")]
    for n in ast.walk(fn):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if not _import_ok_v7(n, a):
                    mod = a.name if isinstance(n, ast.Import) else f"{'.' * n.level}{n.module or ''}"
                    out.append(f"imports {mod} (only {', '.join(ALLOWED_IMPORTS_V7)})")
    return list(dict.fromkeys(out))


def _index_v7(tree):
    """V5._index with each import's ok flag under v7's import rule."""
    funcs, consts, imports, ambiguous = V5._index(tree)
    return funcs, consts, {k: (n, a, _import_ok_v7(n, a)) for k, (n, a, _) in imports.items()}, ambiguous


def _agent_export(tree, index, name, usage):
    """V5._export for an interactive export: v7's import rule and MAX_AGENT_CODE_CHARS. (entry parts, None) or
    (None, reason); every reason only keeps the export out of the bank."""
    funcs, consts, imports, ambiguous = index
    if not isinstance(name, str) or not V5.NAME_RE.match(name) or name in V5.RESERVED:
        return None, "export names must be public identifiers (a letter first, at most 48 characters)"
    if not isinstance(usage, str) or not usage.strip():
        return None, "the usage text must be a non-empty string"
    usage = " ".join(usage.split())
    if len(usage) > V5.MAX_USAGE_CHARS:
        return None, f"the usage text is longer than {V5.MAX_USAGE_CHARS} characters"
    if name not in funcs:
        return None, "not a top-level function of this file"
    if name in ambiguous:
        return None, "bound more than once at the top level"
    need_f, need_c, need_i, problems, todo = {name}, set(), set(), [], [name]
    stripped = {}
    while todo:
        f = todo.pop()
        node = stripped[f] = V5._stripped(funcs[f])
        problems += [f"{f} {p}" for p in _function_problems_v7(node)]
        for g in sorted(V5._free_globals(node)):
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
                    problems.append(f"{f} uses {g}, an import of a module other than {', '.join(ALLOWED_IMPORTS_V7)}")
            elif g in V5.BLOCKED_BUILTINS:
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
    if len(code) > MAX_AGENT_CODE_CHARS:
        return None, f"the function with what it needs is {len(code)} characters (at most {MAX_AGENT_CODE_CHARS})"
    try:
        compile(code, f"<agent:{name}>", "exec")
    except SyntaxError as e:        # cannot happen for unparsed nodes; kept as a guard
        return None, f"the extracted code does not compile: {e.msg}"
    return {"name": name, "usage": usage, "signature": f"({ast.unparse(stripped[name].args)})", "code": code,
            "code_sha256": sha256_text(code), "helpers": sorted(need_f - {name}), "constants": sorted(need_c),
            "imports": sorted(need_i)}, None


def tools_problems(source):
    """Problems of a whole agent_tools.py (empty: it may load)."""
    if len(source) > MAX_TOOLS_CHARS:
        return [f"agent_tools.py is {len(source)} characters (at most {MAX_TOOLS_CHARS})"]
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"syntax error line {e.lineno}: {e.msg}"]
    out = []
    for i, node in enumerate(tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out += [f"line {node.lineno}: imports {a.name} (only {', '.join(ALLOWED_IMPORTS_V7)})"
                    for a in node.names if not _import_ok_v7(node, a)]
        elif isinstance(node, ast.FunctionDef):
            out += [f"{node.name} {x}" for x in _function_problems_v7(V5._stripped(node))]
        elif isinstance(node, ast.ClassDef):
            if node.decorator_list or node.keywords:
                out.append(f"class {node.name}: decorators / keywords")
            for b in node.body:
                if isinstance(b, ast.FunctionDef):
                    out += [f"{node.name}.{b.name} {x}" for x in _function_problems_v7(V5._stripped(b))]
                elif not (isinstance(b, (ast.Assign, ast.AnnAssign, ast.Pass)) or
                          (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))):
                    out.append(f"class {node.name}: line {b.lineno} is not a method, constant or docstring")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            if node.value is not None and not V5._literal(node.value):
                out.append(f"line {node.lineno}: top-level assignments must be literals")
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            pass
        else:
            out.append(f"line {node.lineno}: only imports, literal constants, functions and classes at the top level")
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in V5.BLOCKED_BUILTINS:
            out.append(f"uses {n.id}")
    return list(dict.fromkeys(out))


def _is_generator(fn_node):
    for n in ast.walk(fn_node):
        if isinstance(n, (ast.Yield, ast.YieldFrom)):
            return True
    return False


STRUCTURAL, BANK_SKIP = "structural", "bank_skip"


def extract_tools(source):
    """{"functions" (stateless, v5 extract), "agent_functions", "note", "examples", "rejected"} of agent_tools.py.
    Each rejected {"name", "reason", "kind"}: kind STRUCTURAL (an authoring error in EXPORT_AGENT_SKILLS /
    AGENT_SKILL_EXAMPLES the model repairs: not a literal dict, a name that is not a top-level function, ctx not the
    first parameter, not a generator) or BANK_SKIP (the export only stays out of the bank: more than MAX_AGENT_EXPORTS,
    the closure rules or MAX_AGENT_CODE_CHARS, and every rejection of v5's stateless extract)."""
    got = V5.extract(source)
    out = {"functions": got["functions"], "agent_functions": [], "note": got["note"], "examples": {},
           "rejected": [dict(r, kind=BANK_SKIP) for r in got["rejected"]]}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out

    def reject(name, reason, kind):
        out["rejected"].append({"name": str(name), "reason": reason, "kind": kind})

    exports, why = V5._top_value(tree, "EXPORT_AGENT_SKILLS")
    examples, why2 = V5._top_value(tree, "AGENT_SKILL_EXAMPLES")
    if why:
        reject("EXPORT_AGENT_SKILLS", why, STRUCTURAL)
    elif exports is not None and not isinstance(exports, dict):
        reject("EXPORT_AGENT_SKILLS", "EXPORT_AGENT_SKILLS must be a dict of function name to usage text", STRUCTURAL)
    if why2:
        reject("AGENT_SKILL_EXAMPLES", why2, STRUCTURAL)
    elif examples is not None and not isinstance(examples, dict):
        reject("AGENT_SKILL_EXAMPLES", "AGENT_SKILL_EXAMPLES must be a dict of function name to literal kwargs",
               STRUCTURAL)
    if not isinstance(examples, dict):
        examples = {}
    if not isinstance(exports, dict):
        return out
    index = _index_v7(tree)
    n_ok = 0                # exports past the structural checks (the cap counts these only)
    for name, usage in exports.items():
        fn = index[0].get(name) if isinstance(name, str) else None
        if fn is None:
            reject(name, "not a top-level function", STRUCTURAL)
            continue
        if not fn.args.args or fn.args.args[0].arg != "ctx":
            reject(name, "an interactive skill takes ctx as its first parameter", STRUCTURAL)
            continue
        if not _is_generator(fn):
            reject(name, "an interactive skill is a generator (yield from ctx.act)", STRUCTURAL)
            continue
        n_ok += 1
        if n_ok > MAX_AGENT_EXPORTS:
            reject(name, f"more than {MAX_AGENT_EXPORTS} agent exports (not published)", BANK_SKIP)
            continue
        part, why = _agent_export(tree, index, name, usage)
        if part is None:
            reject(name, f"{why} (not published)", BANK_SKIP)
            continue
        ex = examples.get(name, {})
        out["agent_functions"].append(dict(part, example=ex if isinstance(ex, dict) else {}))
    out["examples"] = examples
    return out


def candidate_problems(res):
    """(blocking, notices) of a validate_tools result for a task candidate (115f). blocking, for the model to repair:
    the rules, a validation that did not run, loading agent_tools.py, STRUCTURAL rejections and interactive exports
    whose dry run failed. notices: BANK_SKIP rejections and stateless exports whose standalone re-check failed; they
    only keep that export out of the cross-task bank and never discard the candidate."""
    blocking = list(res.get("problems") or [])
    if res.get("load_error"):
        blocking.append(f"loading agent_tools.py failed: {res['load_error']}")
    blocking += [f"{n}: {r.get('reason')}" for n, r in (res.get("agent_functions") or {}).items() if not r.get("ok")]
    notices = [f"{n}: {r.get('reason')} (not published)" for n, r in (res.get("functions") or {}).items()
               if not r.get("ok")]
    for r in res.get("rejected") or []:
        (blocking if r.get("kind") == STRUCTURAL else notices).append(f"{r.get('name')}: {r.get('reason')}")
    return blocking, notices


# ---- the validation subprocess ----
def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (VALIDATE_CPU_S, VALIDATE_CPU_S))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def validate_tools(source, kind, python=None, skills_path=None, timeout=VALIDATE_TIMEOUT_S):
    """{"ok", "load_error", "problems", "functions": {name: {ok, reason}}, "agent_functions": {name: {ok, dry_run,
    actions, reason}}} of agent_tools.py, checked in an isolated interpreter."""
    probs = tools_problems(source)
    if probs:
        return {"ok": False, "problems": probs, "load_error": None, "functions": {}, "agent_functions": {}}
    got = extract_tools(source)
    req = {"source": source, "kind": kind, "skills_path": skills_path or V5.default_skills_path(),
           "here": str(HERE),
           "functions": [{"name": f["name"], "code": f["code"]} for f in got["functions"]],
           "agent_functions": [{"name": f["name"], "code": f["code"], "example": f["example"]}
                               for f in got["agent_functions"]]}
    env = {k: v for k, v in os.environ.items() if k not in (V5.ENV_PATH, V5.ENV_SHA)}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="v7bank_") as tmp:
        try:
            p = subprocess.run([python or sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--validate-tools"],
                               input=json.dumps(req), capture_output=True, text=True, timeout=timeout, cwd=tmp,
                               env=env, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return {"ok": False, "problems": [f"validation timed out after {timeout} s"], "load_error": None,
                    "functions": {}, "agent_functions": {}}
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        tail = (p.stderr.strip().splitlines() or ["no output"])[-1]
        return {"ok": False, "problems": [f"validation exited {p.returncode}: {tail[:300]}"], "load_error": None,
                "functions": {}, "agent_functions": {}}
    res = json.loads(lines[-1])
    res["rejected"] = got["rejected"]
    return res


def _load_file_module(name, path, extra=None):
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(Path(path).read_text(), str(path), "exec"), mod.__dict__)
    if extra:
        mod.__dict__.update(extra)
    return mod


def _child():
    req = json.loads(sys.stdin.read())
    here = Path(req["here"])
    V5._install_skills(req.get("skills_path"))
    geo = _load_file_module("v7_geo_check", here.parent / "primitives" / "active_geometry.py")
    rt = _load_file_module("v7_runtime_check", here.parent / "primitives" / "agent_runtime.py")
    rt.geo = geo
    out = {"ok": True, "load_error": None, "problems": [], "functions": {}, "agent_functions": {}}
    try:
        tools = types.ModuleType("agent_tools")
        tools.__dict__.update(geo=geo, lib=types.SimpleNamespace(), agent_skill=rt.agent_skill,
                              SkillProgram=rt.SkillProgram)
        exec(compile(req["source"], "agent_tools.py", "exec"), tools.__dict__)
    except Exception as e:   # noqa: BLE001 - reported
        out.update(ok=False, load_error=f"{type(e).__name__}: {e}"[:500])
        print(json.dumps(out))
        return
    for f in req["functions"]:
        try:
            ns = {"__name__": "v7_check", "__builtins__": builtins}
            exec(compile(f["code"], f"<shared:{f['name']}>", "exec"), ns)
            if not isinstance(ns.get(f["name"]), types.FunctionType):
                raise TypeError("not a function after its definitions ran")
            out["functions"][f["name"]] = {"ok": True}
        except Exception as e:   # noqa: BLE001
            out["functions"][f["name"]] = {"ok": False, "reason": f"{type(e).__name__}: {e}"[:300]}
    for f in req["agent_functions"]:
        r = {"ok": False, "dry_run": None, "actions": 0, "reason": None}
        try:
            ns = {"__name__": "v7_check", "__builtins__": builtins}
            exec(compile(f["code"], f"<agent:{f['name']}>", "exec"), ns)
            fn = ns.get(f["name"])
            if not inspect.isgeneratorfunction(fn):
                raise TypeError("not a generator function after its definitions ran")
            try:
                inspect.signature(fn).bind(None, **f["example"])
            except TypeError as e:
                raise TypeError(f"AGENT_SKILL_EXAMPLES[{f['name']!r}] does not fit its signature: {e}") from None
            world = rt.MockCtx(req["kind"])
            plan = rt.SkillPlan(fn, (), dict(f["example"]), make_ctx=lambda o, v, w=world: w)
            res = rt.drive(plan, world.execute, world.obs(), world.vision, max_actions=DRY_RUN_ACTIONS)
            r["actions"] = res["actions"]
            if res["status"] == "error":
                last = str(res["result"]).strip().splitlines()[-1] if res["result"] else ""
                name = last.split(":")[0].split(".")[-1]
                r["dry_run"] = f"raised {last[:200]}"
                r["ok"] = name not in DRY_RUN_FAIL and "yielded" not in last
                if not r["ok"]:
                    r["reason"] = f"dry run: {last[:300]}"
            else:
                r["dry_run"] = f"{res['status']} after {res['actions']} actions"
                r["ok"] = True
        except Exception as e:   # noqa: BLE001 - the mock world's refusal of an action, or a definition error
            r["reason"] = f"{type(e).__name__}: {e}"[:300]
        out["agent_functions"][f["name"]] = r
    out["ok"] = out["load_error"] is None
    print(json.dumps(out))


# ---- publishing promoted tools ----
def check_dev_v7(dev, dev_n, test_seeds=()):
    if not isinstance(dev, dict) or dev.get("split") != "dev":
        raise Refused("only Dev evidence publishes (dev['split'] must be 'dev')")
    k, n, e = dev.get("successes"), dev.get("n"), dev.get("program_errors")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (k, n, e)) or k > n:
        raise Refused(f"bad Dev evidence {k!r}/{n!r} with {e!r} program errors")
    if n != dev_n:
        raise Refused(f"not a full Dev run ({n} of {dev_n})")
    seeds = dev.get("seeds") or []
    if set(map(str, seeds)) & set(map(str, test_seeds)):
        raise Refused("the evidence includes a test seed")


def publish_tools(bank_dir, model, task, lane, rnd, tools_src, dev, *, dev_n, kind, test_seeds=(), job=None,
                  python=None, skills_path=None):
    """Publishes the exports of a promoted agent_tools.py. Returns {"published", "unchanged", "superseded",
    "rejected"}."""
    for what, v in (("model", model), ("task", task), ("lane", lane)):
        if not isinstance(v, str) or not V5.TAG_RE.match(v):
            raise Refused(f"bad {what} {v!r}")
    check_dev_v7(dev, dev_n, test_seeds)
    got = extract_tools(tools_src)
    res = validate_tools(tools_src, kind, python=python, skills_path=skills_path)
    rejected = list(got["rejected"])
    if not res.get("ok"):
        raise Refused(f"agent_tools.py does not validate: {res.get('problems') or res.get('load_error')}")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    evidence = {k: dev.get(k) for k in ("successes", "n", "program_errors", "seed")}
    base = {"model": model, "source_task": task, "source_lane": lane, "source_round": int(rnd), "origin": "v7",
            "program_sha256": sha256_text(tools_src), "trigger": "promoted", "dev": evidence, "published": now,
            "job": job}
    new = []
    for f in got["functions"]:
        r = res["functions"].get(f["name"]) or {}
        if r.get("ok"):
            new.append(dict(base, kind="function", name=f["name"], usage=f["usage"], signature=f["signature"],
                            code=f["code"], code_sha256=f["code_sha256"]))
        else:
            rejected.append({"name": f["name"], "reason": f"validation: {r.get('reason')}"})
    for f in got["agent_functions"]:
        r = res["agent_functions"].get(f["name"]) or {}
        if r.get("ok") and r.get("dry_run"):
            new.append(dict(base, kind="agent_function", name=f["name"], usage=f["usage"], signature=f["signature"],
                            code=f["code"], code_sha256=f["code_sha256"], example=f["example"],
                            dry_run=r["dry_run"]))
        else:
            rejected.append({"name": f["name"], "reason": f"validation: {r.get('reason') or 'no dry run'}"})
    if got["note"]:
        new.append(dict(base, kind="note", name="SKILL_NOTE", note=got["note"], code_sha256=sha256_text(got["note"])))
    for e in new:
        e["id"] = f"{task}/{lane}/r{int(rnd):02d}/{e['name']}/{e['code_sha256'][:12]}"
    out = {"published": [], "unchanged": [], "superseded": [], "rejected": rejected}
    bank_dir = Path(bank_dir)
    with V5._Locked(bank_dir, True):
        p = bank_dir / V5.BANK_FILE
        bank = json.loads(p.read_text()) if p.exists() else {"schema": SCHEMA, "model": model, "entries": []}
        if bank.get("model") != model:
            raise Refused(f"bank {bank_dir} belongs to {bank.get('model')!r}")
        entries = bank["entries"]
        for e in new:
            old = [x for x in entries if _key(x) == _key(e)]
            if old and old[0]["code_sha256"] == e["code_sha256"] and old[0].get("usage") == e.get("usage"):
                out["unchanged"].append(old[0]["id"])
                continue
            for x in old:
                entries.remove(x)
                out["superseded"].append(x["id"])
            entries.append(e)
            out["published"].append(e["id"])
        if out["published"]:
            entries.sort(key=_key)
            V5._atomic_write(p, json.dumps(bank, indent=1, sort_keys=True) + "\n")
        with open(bank_dir / V5.EVENTS_FILE, "a") as f:
            f.write(json.dumps(dict(out, op="publish", t=now, model=model, source_task=task, source_lane=lane,
                                    source_round=int(rnd), trigger="promoted", dev=evidence, job=job),
                               sort_keys=True) + "\n")
    return out


# ---- retrieval ----
def tokens(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    out = []
    for t in re.findall(r"[a-z]+|\d+", text.lower()):
        if len(t) < 2 or t in _STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(t) > len(suf) + 2 and t.endswith(suf):
                t = t[:-len(suf)]
                break
        out.append(t)
    return out


def entry_text(e):
    parts = [e.get("name", ""), e.get("usage", ""), e.get("signature", ""), e.get("note", "")]
    code = e.get("code") or ""
    try:
        tree = ast.parse(code)
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                parts.append(n.name)
                parts.append(ast.get_docstring(n) or "")
            elif isinstance(n, ast.Name):
                parts.append(n.id)
            elif isinstance(n, ast.Attribute):
                parts.append(n.attr)
            elif isinstance(n, ast.arg):
                parts.append(n.arg)
    except SyntaxError:
        pass
    return " ".join(parts)


def bm25_scores(query_tokens, docs_tokens):
    N = len(docs_tokens)
    if not N:
        return []
    avg = sum(len(d) for d in docs_tokens) / N or 1.0
    df = {}
    for d in docs_tokens:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    q = list(dict.fromkeys(query_tokens))
    out = []
    for d in docs_tokens:
        tf = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1.0 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (BM25_K1 + 1) / (tf[t] + BM25_K1 * (1 - BM25_B + BM25_B * len(d) / avg))
        out.append(s)
    return out


def _quality(e):
    d = e.get("dev") or {}
    return (d.get("successes") or 0) / max(1, d.get("n") or 1)


def rank_entries(entries, query):
    """[(score, rel, quality, entry)] best first: W_REL * BM25 / max BM25 + W_QUALITY * Dev success rate."""
    if not entries:
        return []
    bm = bm25_scores(tokens(query), [tokens(entry_text(e)) for e in entries])
    top = max(bm) if bm else 0.0
    rows = []
    for s, e in zip(bm, entries):
        rel = s / top if top > 0 else 0.0
        q = _quality(e)
        rows.append((W_REL * rel + W_QUALITY * q, rel, q, e))
    rows.sort(key=lambda r: (-r[0], r[3]["id"]))
    return rows


def select_for_task(bank, model, task, query):
    """(funcs, notes, shown_ids, scores) for a task: other tasks' entries only. Interactive entries come first (up to
    RESERVE_AGENT_LIST listed, RESERVE_AGENT_SOURCE with source) so the larger stateless v6 seed cannot crowd them out,
    and at most MAX_V6_SEED_SOURCE v6_seed entries show their source."""
    if bank is None:
        return [], [], [], {}
    if bank.get("model") != model:
        raise Refused(f"the bank belongs to {bank.get('model')!r}, not {model!r}")
    others = [e for e in bank["entries"] if e["source_task"] != task]
    fr = rank_entries([e for e in others if e["kind"] in ("function", "agent_function")], query)
    nr = rank_entries([e for e in others if e["kind"] == "note"], query)
    funcs, per, ids = [], {}, set()

    def take(rows, cap):
        for row in rows:
            if len(funcs) >= cap:
                break
            e = row[3]
            if e["id"] in ids or per.get(e["source_task"], 0) >= PER_SOURCE_LIST:
                continue
            per[e["source_task"]] = per.get(e["source_task"], 0) + 1
            ids.add(e["id"])
            funcs.append(e)

    take([r for r in fr if r[3]["kind"] == "agent_function"], min(RESERVE_AGENT_LIST, MAX_SNAPSHOT_FUNCS))
    reserved = list(funcs)
    take(fr, MAX_SNAPSHOT_FUNCS)
    shown, full_per, used, seeded = [], {}, 0, 0

    def show(e):
        nonlocal used, seeded
        if e["id"] in shown or len(shown) >= MAX_SOURCE_FUNCS:
            return
        if full_per.get(e["source_task"], 0) >= PER_SOURCE_FULL or used + len(e["code"]) > MAX_SOURCE_CHARS:
            return
        if e.get("origin") == "v6_seed":
            if seeded >= MAX_V6_SEED_SOURCE:
                return
            seeded += 1
        full_per[e["source_task"]] = full_per.get(e["source_task"], 0) + 1
        used += len(e["code"])
        shown.append(e["id"])

    for e in reserved:
        if len(shown) >= RESERVE_AGENT_SOURCE:
            break
        show(e)
    for row in fr:
        if row[3]["id"] in ids:
            show(row[3])
    scores = {r[3]["id"]: {"score": round(r[0], 4), "rel": round(r[1], 4), "quality": round(r[2], 4)}
              for r in fr + nr}
    return funcs, [r[3] for r in nr[:MAX_SNAPSHOT_NOTES]], shown, scores


LIB_USE_TEXT = (
    "SHARED LIBRARY (shared_skills.lib.<name>; retrieved for this task from other tasks' Dev-verified programs, none "
    "checked on this task). Stateless functions are called directly; INTERACTIVE ones are generators over ctx: in a "
    "REPL cell run(shared.agent_skill(shared.lib.<name>, ...)), inside another interactive skill "
    "`res = yield from shared.lib.<name>(ctx, ...)`, in a Program through shared.SkillProgram. Fork any of them by "
    "copying the source into agent_tools.py.")


def catalog_text(meta):
    lines = [LIB_USE_TEXT]
    shown = [f for f in meta["functions"] if f["id"] in meta["source_shown"]]
    rest = [f for f in meta["functions"] if f["id"] not in meta["source_shown"]]
    for f in shown:
        tag = "INTERACTIVE " if f["kind"] == "agent_function" else ""
        lines.append(f"--- {tag}lib.{f['public']}{f['signature']}  [from {f['source_task']}, Dev "
                     f"{f['dev'].get('successes')}/{f['dev'].get('n')}]\nusage: {f['usage']}\n```python\n{f['code']}```")
    if rest:
        lines.append("SIGNATURES (source not shown):")
    for f in rest:
        tag = "INTERACTIVE " if f["kind"] == "agent_function" else ""
        lines.append(f"  {tag}lib.{f['public']}{f['signature']}  [from {f['source_task']}]: {f['usage']}")
    if not meta["functions"]:
        lines.append("  (none)")
    lines.append("SKILL CARDS (lessons from other tasks, not rules):")
    for c in meta["notes"]:
        lines.append(f"  [{c['source_task']}] " + " ".join(c["note"].split()))
    if not meta["notes"]:
        lines.append("  (none)")
    return "\n".join(lines)


def snapshot_for_task(bank_dir, model, task, query):
    """meta of the retrieval for task (functions with public names and code, notes, source_shown, scores)."""
    if not isinstance(task, str) or not V5.TAG_RE.match(task):
        raise Refused(f"bad task {task!r}")
    bank, bank_sha = read_bank(bank_dir)
    funcs, notes, shown, scores = select_for_task(bank, model, task, query)
    while True:
        publics = V5._public_names(funcs)
        meta = {"model": model, "task": task, "bank_sha256": bank_sha, "query": str(query)[:2000],
                "functions": [dict({k: e[k] for k in ("id", "kind", "name", "signature", "usage", "code",
                                                      "source_task", "dev")}, public=p)
                              for p, e in zip(publics, funcs)],
                "notes": [{k: e[k] for k in ("id", "note", "source_task", "dev")} for e in notes],
                "source_shown": [i for i in shown if any(e["id"] == i for e in funcs)],
                "scores": {e["id"]: scores.get(e["id"]) for e in funcs + notes}}
        if len(catalog_text(meta)) <= MAX_CATALOG_CHARS or not (funcs or notes):
            break
        if len(funcs) >= len(notes):
            funcs.pop()
        else:
            notes.pop()
    meta["catalog_sha256"] = sha256_text(catalog_text(meta))
    return meta


# ---- the v7 shared_skills.py ----
_V7_LOADER = r'''
import types as _types
import builtins as _builtins
import linecache as _linecache


def _v7_compile(src, name):
    """compile(src, name), with src registered in linecache under name (mtime None: checkcache keeps it), so
    inspect.getsource and tracebacks show the exec-loaded code."""
    _linecache.cache[name] = (len(src), None, src.splitlines(True), name)
    return compile(src, name, "exec")


_V6_NAMES = []
if _V6_BASE:
    _g = {}
    exec(_v7_compile(_V6_BASE, "<shared_skills.v6>"), globals())
    _V6_NAMES = list(globals().get("__all__") or [])


def _v7_module(name, src, extra=None):
    m = _types.ModuleType(name)
    m.__file__ = "<" + name + ">"
    exec(_v7_compile(src, m.__file__), m.__dict__)
    if extra:
        m.__dict__.update(extra)
    return m


geo = _v7_module("shared_skills.geo", _GEO_SRC)
v7 = _v7_module("shared_skills.v7", _RUNTIME_SRC, {"geo": geo})
agent_skill, ctx_now, SkillProgram = v7.agent_skill, v7.ctx_now, v7.SkillProgram
lib = _types.SimpleNamespace()
LIB_ERRORS = {}
for _public, _name, _code in _LIB_SOURCES:
    try:
        _ns = {"__name__": "shared_skills.lib." + _public, "__builtins__": _builtins}
        exec(_v7_compile(_code, "<shared_skills.lib." + _public + ">"), _ns)
        setattr(lib, _public, _ns[_name])
    except Exception as _e:
        LIB_ERRORS[_public] = type(_e).__name__ + ": " + str(_e)
TOOLS_SOURCE = _TOOLS_SRC
tools, TOOLS_ERROR = None, None
if _TOOLS_SRC:
    try:
        tools = _types.ModuleType("agent_tools")
        tools.__file__ = "<agent_tools.py>"
        tools.__dict__.update(geo=geo, lib=lib, agent_skill=agent_skill, SkillProgram=SkillProgram)
        exec(_v7_compile(_TOOLS_SRC, "<agent_tools.py>"), tools.__dict__)
    except Exception as _e:
        tools, TOOLS_ERROR = None, type(_e).__name__ + ": " + str(_e)
PLAYBOOK = str(getattr(tools, "AGENT_PLAYBOOK", "") or "")
__all__ = list(dict.fromkeys(_V6_NAMES + ["agent_skill", "ctx_now", "SkillProgram"]))
'''


def shared_module_text(base_text, meta, tools_src, geo_src=None, runtime_src=None):
    """The v7 shared_skills.py (deterministic for its inputs)."""
    geo_src = geo_src if geo_src is not None else (HERE.parent / "primitives" / "active_geometry.py").read_text()
    runtime_src = runtime_src if runtime_src is not None else (HERE.parent / "primitives" / "agent_runtime.py").read_text()
    sources = [(f["public"], f["name"], f["code"]) for f in meta["functions"]]
    head = {"task": meta["task"], "model": meta["model"], "bank_sha256": meta["bank_sha256"],
            "entries": [f["id"] for f in meta["functions"]] + [n["id"] for n in meta["notes"]],
            "base_sha256": sha256_text(base_text or ""), "tools_sha256": sha256_text(tools_src or ""),
            "geo_sha256": sha256_text(geo_src), "runtime_sha256": sha256_text(runtime_src)}
    doc = (f'"""v7 shared_skills for task {meta["task"]!r} (v7_interactive_bank.shared_module_text): the cell\'s v6 '
           f'snapshot, then geo, v7, agent_skill, ctx_now, SkillProgram, lib ({len(sources)} retrieved functions), '
           f'tools (agent_tools.py), TOOLS_SOURCE, PLAYBOOK, LIB_CATALOG."""\n')
    return (doc + f"V7_META = {pprint.pformat(head, width=116, sort_dicts=True)}\n"
            f"LIB_CATALOG = {catalog_text(meta)!r}\n"
            f"_V6_BASE = {(base_text or '')!r}\n"
            f"_GEO_SRC = {geo_src!r}\n"
            f"_RUNTIME_SRC = {runtime_src!r}\n"
            f"_TOOLS_SRC = {(tools_src or '')!r}\n"
            f"_LIB_SOURCES = {pprint.pformat(sources, width=116)}\n" + _V7_LOADER)


def write_shared_module(path, text):
    """Writes the module read-only (an existing file must hold the same text); returns its sha256."""
    return V5.write_snapshot(path, text)


if __name__ == "__main__" and sys.argv[1:] == ["--validate-tools"]:
    _child()

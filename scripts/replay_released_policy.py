#!/usr/bin/env python3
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
"""Browse, verify (SHA-256), dry-run, and replay released X-Harness evolved policies.

Works with either a local downloaded/staged Hugging Face dataset directory (--local-dir, pure stdlib + numpy)
or directly from a Hugging Face dataset repository (--hf-repo or XHARNESS_HF_REPO, lazily importing
huggingface_hub).

Examples:
    # Browse runnable LIBERO programs directly from Hugging Face Hub (or --local-dir ./x-as-policies)
    python scripts/replay_released_policy.py --hf-repo yuxianglai117/x-as-policies \\
        --list --benchmark libero --task libero_10_t1 --runnable-only

    # Verify SHA-256, syntax, contract, and print runnable commands on CPU (no simulator required)
    python scripts/replay_released_policy.py --local-dir ./x-as-policies \\
        --program-id <program_id> --dry-run

    # Replay a released policy on a live simulator (test split requires --allow-test)
    python scripts/replay_released_policy.py --local-dir ./x-as-policies \\
        --program-id <program_id> --split test --allow-test --seeds 0,1,2 --html-replay replay.html
"""
import argparse
import ast
import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from x_harness.benchmarks import STATUS_SPEC, STATUS_VERIFIED, check_requirements, get_spec, make_benchmark  # noqa: E402
from x_harness.core.errors import InfrastructureError, ProgramError, SplitViolation  # noqa: E402
from x_harness.harness.replay import export_replay  # noqa: E402
from x_harness.harness.runner import evaluate  # noqa: E402
from x_harness.program.host import AuditError, ProgramHost  # noqa: E402

HF_REPO_ENV = "XHARNESS_HF_REPO"
RUNNABLE_INTERFACE = "harness_program_v1"
VALID_FORMS = ("freeform", "coro", "rules", "bt", "pddl", "rekep")
SETTING_TO_FORM = {
    "template_coroutine": "coro",
    "template_rules": "rules",
    "template_behavior_tree": "bt",
    "template_pddl": "pddl",
    "template_rekep": "rekep",
}

BENCHMARK_ENV_HINTS = {
    "robomme": ("ROBOMME_POLICY_ROOT", "XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL"),
    "libero": ("XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL"),
    "maniskill": ("XHARNESS_PERCEPTION_URL",),
    "robotwin": ("ROBOTWIN_ROOT", "XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL"),
    "robocasa": ("XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL"),
    "simpler": ("XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL"),
    "vlabench": ("VLABENCH_ROOT", "XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL"),
    "robodojo": (),
    "mock": (),
}

POLICY_SERVER_HINTS = {
    "robomme": "Start the MME-VLA sub-goal WebSocket server from your RoboMME checkout and pass --policy-url ws://127.0.0.1:8000",
    "libero": "Start an OpenPI WebSocket policy server (ws://127.0.0.1:8000) and pass --policy-url ws://127.0.0.1:8000",
    "maniskill": None,
    "robotwin": (
        "Start the bundled HTTP server: python -m x_harness.benchmarks.robotwin.vla_server "
        "--checkpoint <ckpt> --tokenizer <tok> --port 8000 (or an HTTP POST /act server matching robotwin/primitives.py)"
    ),
    "robocasa": (
        "Start the bundled HTTP server: python -m x_harness.benchmarks.robocasa.vla_server "
        "--checkpoint <ckpt> --tokenizer <tok> --port 8000 (or an HTTP POST /act server matching robocasa/primitives.py)"
    ),
    "simpler": (
        "Start an HTTP POST /act server matching x_harness/benchmarks/simpler/vla.py "
        "and pass --policy-url http://127.0.0.1:8000"
    ),
    "vlabench": (
        "Start an HTTP POST /act server matching x_harness/benchmarks/vlabench/primitives.py "
        "and pass --policy-url http://127.0.0.1:8000"
    ),
    "mock": None,
}


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _is_not_found_error(exc):
    if isinstance(exc, FileNotFoundError):
        return True
    if type(exc).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError", "LocalEntryNotFoundError"):
        return True
    resp = getattr(exc, "response", None)
    return resp is not None and getattr(resp, "status_code", None) == 404


def _lazy_hf_download(repo_id, rel_path, revision=None):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise InfrastructureError(
            "Downloading from --hf-repo requires huggingface_hub. "
            "Install it with `pip install huggingface_hub`, or download the dataset locally and pass --local-dir."
        ) from exc
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset", revision=revision))
    except Exception as exc:  # noqa: BLE001
        if _is_not_found_error(exc):
            raise FileNotFoundError(
                f"Artifact {rel_path!r} not found in Hugging Face dataset repo {repo_id!r}: {exc}"
            ) from exc
        raise InfrastructureError(
            f"Failed downloading {rel_path!r} from Hugging Face dataset repo {repo_id!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def resolve_artifact(local_dir, hf_repo, rel_path, revision=None):
    """Return a local Path to rel_path from --local-dir or Hugging Face Hub cache."""
    if local_dir:
        path = Path(local_dir) / rel_path
        if not path.is_file():
            raise FileNotFoundError(f"Artifact file not found under --local-dir: {path}")
        return path
    if hf_repo:
        return _lazy_hf_download(hf_repo, rel_path, revision=revision)
    raise ValueError(
        f"Provide --local-dir <path> or --hf-repo yuxianglai117/x-as-policies (or set {HF_REPO_ENV})."
    )


def load_program_manifest(local_dir, hf_repo, revision=None):
    """Load programs/manifest.json from the local or remote dataset."""
    path = resolve_artifact(local_dir, hf_repo, "programs/manifest.json", revision=revision)
    doc = json.loads(path.read_text(encoding="utf-8"))
    programs = doc.get("programs") if isinstance(doc, dict) else doc
    if not isinstance(programs, list):
        raise ValueError(f"Invalid programs/manifest.json format at {path}")
    return programs


def _entry_model(entry):
    return str(entry.get("vlm_model") or entry.get("model") or "")


def _entry_sr(entry):
    val = entry.get("success_rate")
    if val is None:
        val = entry.get("reported_sr")
    return None if val is None else float(val)


def _entry_interface(entry):
    return str(entry.get("interface_version") or RUNNABLE_INTERFACE)


def infer_form(entry):
    """Infer the ProgramHost code form from a manifest entry (explicit form field, template_* setting, or freeform)."""
    explicit = str(entry.get("form") or "").strip().lower()
    if explicit in VALID_FORMS:
        return explicit
    setting = str(entry.get("setting") or "").strip().lower()
    return SETTING_TO_FORM.get(setting, "freeform")


def _known_tasks_cache():
    cache = {}

    def get(benchmark):
        if benchmark not in cache:
            try:
                cache[benchmark] = set(make_benchmark(benchmark).tasks())
            except KeyError:
                cache[benchmark] = None
        return cache[benchmark]

    return get


def classify_runnable(entry, task_lookup=None):
    """Return (runnable: bool, reason: str) for a manifest entry against shipped x_harness adapters."""
    iface = _entry_interface(entry)
    if iface != RUNNABLE_INTERFACE:
        if iface == "skill_program_v1":
            return False, f"archival interface {iface} (requires external skill-pool runtime)"
        if iface == "legacy_robomme_tracker":
            return False, f"archival interface {iface} (early tracker interface, not class Program)"
        return False, f"archival/non-standard interface {iface} (not {RUNNABLE_INTERFACE})"

    if str(entry.get("setting") or "").strip().lower() == "context_rehearsal":
        return False, "archival RoboMME GRAPH state-machine format (not ProgramHost)"
    if str(entry.get("study") or "").strip().lower() == "tool_bank_evolution":
        return False, "composed tool-bank wrapper (requires BankedHost / external composition)"

    bm = str(entry.get("benchmark") or "")
    try:
        spec = get_spec(bm)
    except KeyError:
        return False, f"benchmark {bm!r} is not registered in x_harness"

    if spec.status == STATUS_SPEC:
        return False, "external stack specification only (see docs/benchmarks.md#robodojo)"

    task = str(entry.get("task") or "")
    tasks = task_lookup(bm) if task_lookup is not None else set(make_benchmark(bm).tasks())
    if tasks is not None and task not in tasks:
        if bm == "robomme" and task in ("PatternLock", "RouteStick"):
            return False, "RoboMME stick task not adapted in shipped robomme/env.py"
        return False, f"task {task!r} is not in shipped {bm} task table"

    form = infer_form(entry)
    if spec.status == STATUS_VERIFIED:
        return True, "ready (CPU)" if form == "freeform" else f"ready (CPU, form={form})"
    return True, "adapter ready" if form == "freeform" else f"adapter ready (form={form})"


def filter_programs(programs, *, program_id=None, benchmark=None, task=None, model=None, study=None,
                    tier=None, interface=None, condition=None, runnable_only=False):
    """Filter manifest entries by exact or case-insensitive CLI fields."""
    lookup = _known_tasks_cache()
    out = []
    for entry in programs:
        if program_id and entry.get("program_id") != program_id:
            continue
        if benchmark and str(entry.get("benchmark", "")).lower() != benchmark.lower():
            continue
        if task and str(entry.get("task", "")) != task:
            continue
        if model and _entry_model(entry).lower() != model.lower():
            continue
        if study and str(entry.get("study", "")).lower() != study.lower():
            continue
        if tier and str(entry.get("tier", "")).lower() != tier.lower():
            continue
        if interface and _entry_interface(entry).lower() != interface.lower():
            continue
        if condition and str(entry.get("condition", "")).lower() != condition.lower():
            continue
        if runnable_only:
            ok, _ = classify_runnable(entry, lookup)
            if not ok:
                continue
        out.append(entry)
    return out


def _fmt_sr(sr):
    return "n/a" if sr is None else f"{100.0 * sr:5.1f}%"


def print_program_table(entries, *, limit=50):
    lookup = _known_tasks_cache()
    total = len(entries)
    shown = entries if (limit <= 0 or len(entries) <= limit) else entries[:limit]
    headers = ("program_id", "benchmark", "task", "model", "tier", "interface", "reported_sr", "runnable")
    rows = []
    for e in shown:
        ok, _ = classify_runnable(e, lookup)
        rows.append((
            str(e.get("program_id", "")),
            str(e.get("benchmark", "")),
            str(e.get("task", "")),
            _entry_model(e),
            str(e.get("tier", "")),
            _entry_interface(e),
            _fmt_sr(_entry_sr(e)),
            "yes" if ok else "no",
        ))
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(f"Matching released programs: {total}" + (f" (showing first {len(shown)}; use --limit 0 for all)" if len(shown) < total else ""))
    if not rows:
        return
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for r in rows:
        print(fmt.format(*r))


def check_program_source(source, form="freeform"):
    """Parse Python AST and validate source with the real ProgramHost audit and instantiation for `form`."""
    ast.parse(source)
    try:
        host = ProgramHost(source, form=form)
        host.new()
    except (AuditError, ProgramError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if form == "freeform":
        return True, "valid ProgramHost (freeform: set_task, get_action, update_step)"
    return True, f"valid ProgramHost (form={form})"


def _parse_seeds(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and not part.startswith("-"):
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError("empty --seeds specification")
    return out


def _dry_run_commands(entry, program_path, args, form="freeform"):
    bm = entry["benchmark"]
    task = entry["task"]
    spec = get_spec(bm)
    cond = args.condition or entry.get("condition") or "std"
    cmds = {}
    pol_hint = POLICY_SERVER_HINTS.get(bm)
    if pol_hint:
        cmds["policy_server"] = pol_hint
    if bm != "mock":
        cmds["perception_server"] = "python scripts/serve_perception.py --port 8765  # export XHARNESS_PERCEPTION_URL=http://127.0.0.1:8765"
    src_flag = (f"--local-dir {shlex.quote(str(args.local_dir))}" if args.local_dir
                else f"--hf-repo {shlex.quote(str(args.hf_repo))}")
    cond_flag = f" --condition {shlex.quote(cond)}" if bm == "libero" and cond else ""
    cli_cond_flag = f" --option condition={shlex.quote(cond)}" if bm == "libero" and cond else ""
    form_flag = f" --form {shlex.quote(form)}" if form and form != "freeform" else ""
    split_flags = "--split test --allow-test" if args.split == "test" else "--split train"
    seed_list = args.seeds or ",".join(str(s) for s in (spec.test_seeds[:3] if args.split == "test" else spec.train_seeds[:3]))
    cmds["replay_script"] = (
        f"python scripts/replay_released_policy.py {src_flag} --program-id {shlex.quote(entry['program_id'])}"
        f"{form_flag}{cond_flag} {split_flags} --seeds {seed_list} --html-replay replay.html"
    )
    cmds["xharness_cli"] = (
        f"xharness run --benchmark {bm} --task {shlex.quote(task)} --program {shlex.quote(str(program_path))}"
        f"{form_flag}{cli_cond_flag} {split_flags} --seeds {seed_list} --replay replay.html"
    )
    return cmds


def build_parser():
    p = argparse.ArgumentParser(
        prog="replay_released_policy.py",
        description="Browse, SHA-256 verify, dry-run, and replay released X-Harness evolved policies.",
    )
    src = p.add_argument_group("dataset source")
    src.add_argument("--local-dir", help="Local downloaded or staged HF dataset directory (stdlib + numpy only).")
    src.add_argument("--hf-repo", default=os.environ.get(HF_REPO_ENV),
                     help=f"Hugging Face dataset repo id, e.g. yuxianglai117/x-as-policies (or set {HF_REPO_ENV}; requires huggingface_hub).")
    src.add_argument("--revision", default=None, help="Optional HF dataset git revision/branch/tag.")

    sel = p.add_argument_group("selection and filtering")
    sel.add_argument("--list", action="store_true", help="List matching released programs and exit.")
    sel.add_argument("--program-id", help="Exact program_id from programs/manifest.json.")
    sel.add_argument("--benchmark", help="Benchmark name (robomme, libero, maniskill, robotwin, robocasa, robodojo, simpler, vlabench, mock).")
    sel.add_argument("--task", help="Canonical task name.")
    sel.add_argument("--model", help="VLM model name filter (matches vlm_model in manifest).")
    sel.add_argument("--study", help="Study name filter (e.g., reference_recipe, policy_code_forms).")
    sel.add_argument("--tier", choices=("offline", "semi_online", "full_online"), help="Runtime tier filter.")
    sel.add_argument("--interface", help="Interface version filter (e.g., harness_program_v1).")
    sel.add_argument("--condition", help="LIBERO-PRO condition (std, object, swap, lan, task).")
    sel.add_argument("--runnable-only", action="store_true", help="With --list, show only programs runnable by shipped adapters.")
    sel.add_argument("--limit", type=int, default=50, help="Max rows printed by --list (0 = all).")

    exe = p.add_argument_group("execution and verification")
    exe.add_argument("--dry-run", action="store_true",
                     help="Verify SHA-256, ProgramHost AST/form audit, and benchmark/task lookup on CPU without running a simulator.")
    exe.add_argument("--form", choices=VALID_FORMS, default=None,
                     help="Override ProgramHost code form (default: auto-detected from manifest setting; freeform, coro, rules, bt, pddl, rekep).")
    exe.add_argument("--split", choices=("train", "test"), default="train", help="Evaluation split (default: train).")
    exe.add_argument("--allow-test", action="store_true", help="Explicitly authorize --split test (required by split guard).")
    exe.add_argument("--seeds", help="Comma-separated seeds or ranges (e.g. 0,1,2 or 0-4). Defaults to benchmark split seeds.")
    exe.add_argument("--policy-url", default=None, help="Policy server URL (ws:// or http://), or 'none' to disable.")
    exe.add_argument("--perception-url", default=None, help="Perception server URL (http://127.0.0.1:8765).")
    exe.add_argument("--test-log", default=None, help="Path for test-split access log.")
    exe.add_argument("--out-json", default=None, help="Write JSON evaluation report to this path.")
    exe.add_argument("--html-replay", default=None, help="Write self-contained HTML replay viewer to this path.")
    exe.add_argument("--json", action="store_true", help="Emit JSON output to stdout.")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.local_dir and not args.hf_repo:
        print(f"error: specify --local-dir <path> or --hf-repo yuxianglai117/x-as-policies (or set {HF_REPO_ENV})", file=sys.stderr)
        return 2

    try:
        programs = load_program_manifest(args.local_dir, args.hf_repo, revision=args.revision)
    except (FileNotFoundError, ValueError, InfrastructureError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.list:
        matches = filter_programs(
            programs, program_id=args.program_id, benchmark=args.benchmark, task=args.task,
            model=args.model, study=args.study, tier=args.tier, interface=args.interface,
            condition=args.condition, runnable_only=args.runnable_only,
        )
        if args.json:
            lookup = _known_tasks_cache()
            payload = [
                dict(e, runnable=classify_runnable(e, lookup)[0], runnable_note=classify_runnable(e, lookup)[1])
                for e in (matches if args.limit <= 0 else matches[:args.limit])
            ]
            print(json.dumps({"total": len(matches), "shown": len(payload), "programs": payload}, indent=2))
        else:
            print_program_table(matches, limit=args.limit)
        return 0

    if not args.program_id and not (args.benchmark and args.task):
        print("error: select a policy with --program-id <id> OR --benchmark <bm> --task <task> (or pass --list)", file=sys.stderr)
        return 2

    matches = filter_programs(
        programs, program_id=args.program_id, benchmark=args.benchmark, task=args.task,
        model=args.model, study=args.study, tier=args.tier, interface=args.interface,
        condition=args.condition,
    )
    if not matches:
        print("error: no released program matched the given filters (try --list to browse).", file=sys.stderr)
        return 1
    if len(matches) > 1:
        print(f"error: {len(matches)} released programs matched; narrow with --program-id, --model, --study, --tier, or --condition:", file=sys.stderr)
        print_program_table(matches, limit=15)
        return 1

    entry = matches[0]
    rel_path = entry["rel_path"]
    try:
        prog_path = resolve_artifact(args.local_dir, args.hf_repo, rel_path, revision=args.revision)
    except (FileNotFoundError, InfrastructureError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # 1. Fail-closed SHA-256 verification
    raw_bytes = prog_path.read_bytes()
    actual_sha = _sha256_bytes(raw_bytes)
    expected_sha = str(entry.get("sha256") or "")
    if expected_sha and actual_sha != expected_sha:
        print(
            f"INTEGRITY ERROR: SHA-256 mismatch for {entry['program_id']} ({rel_path})\n"
            f"  expected: {expected_sha}\n"
            f"  actual  : {actual_sha}",
            file=sys.stderr,
        )
        return 2

    source = raw_bytes.decode("utf-8")

    # 2. Interface & benchmark preflight check
    runnable, reason = classify_runnable(entry)
    bm = entry["benchmark"]
    task = entry["task"]
    iface = _entry_interface(entry)
    if not runnable:
        msg = {
            "program_id": entry["program_id"],
            "benchmark": bm,
            "task": task,
            "interface_version": iface,
            "sha256_ok": True,
            "runnable": False,
            "reason": reason,
        }
        if bm == "robodojo":
            msg["next_step"] = (
                "RoboDojo uses an external Isaac Sim evaluation stack (STATUS_SPEC). "
                "See docs/benchmarks.md#robodojo and x_harness/benchmarks/robodojo/env.py to bind ProgramHost "
                "inside your RoboDojo checkout."
            )
        if args.json:
            print(json.dumps(msg, indent=2))
        else:
            print(f"Program {entry['program_id']} ({bm} / {task}) verified SHA-256 OK, but cannot be replayed directly here:")
            print(f"  Reason: {reason}")
            if "next_step" in msg:
                print(f"  Guide : {msg['next_step']}")
        return 3

    # 3. Syntax & ProgramHost audit / form check
    form = args.form or infer_form(entry)
    try:
        ast_ok, ast_note = check_program_source(source, form=form)
    except SyntaxError as exc:
        print(f"SYNTAX ERROR in {entry['program_id']} ({rel_path}): {exc}", file=sys.stderr)
        return 2
    if not ast_ok:
        print(f"CONTRACT ERROR in {entry['program_id']} ({rel_path}, form={form}): {ast_note}", file=sys.stderr)
        return 3

    spec = get_spec(bm)
    req = check_requirements(bm)
    reported_sr = _entry_sr(entry)

    # 4. Dry-run mode (CPU-only)
    if args.dry_run:
        cmds = _dry_run_commands(entry, prog_path, args, form=form)
        payload = {
            "mode": "dry_run",
            "program_id": entry["program_id"],
            "rel_path": rel_path,
            "local_path": str(prog_path),
            "sha256": actual_sha,
            "sha256_ok": True,
            "ast_ok": True,
            "form": form,
            "contract_check": ast_note,
            "benchmark": bm,
            "task": task,
            "condition": args.condition or entry.get("condition") or "std",
            "vlm_model": _entry_model(entry),
            "vla_policy": entry.get("vla_policy"),
            "study": entry.get("study"),
            "tier": entry.get("tier"),
            "reported_sr": reported_sr,
            "benchmark_status": spec.status,
            "requirements": req,
            "env_vars": list(BENCHMARK_ENV_HINTS.get(bm, ())),
            "train_seeds": list(spec.train_seeds),
            "test_seeds": list(spec.test_seeds),
            "commands": cmds,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"DRY RUN OK: {entry['program_id']} ({bm} / {task})")
            print(f"  File       : {prog_path}")
            print(f"  SHA-256    : {actual_sha[:16]}... (verified)")
            print(f"  Form       : {form}")
            print(f"  AST / API  : {ast_note}")
            print(f"  Metadata   : model={_entry_model(entry)} | vla={entry.get('vla_policy')} | study={entry.get('study')} | reported_sr={_fmt_sr(reported_sr)}")
            print(f"  Benchmark  : {spec.display_name} [{spec.status}] (shipped {spec.shipped_tasks}/{spec.paper_tasks or spec.shipped_tasks} tasks)")
            state = "ready" if req["ok"] else ("missing " + ", ".join(req["missing"]) if req["missing"] else "setup required")
            print(f"  Local env  : {state}" + (f" — {req['setup']}" if not req["ok"] and req["setup"] else ""))
            if payload["env_vars"]:
                print(f"  Env vars   : {', '.join(payload['env_vars'])}")
            print("  Commands   :")
            for k, v in cmds.items():
                print(f"    [{k}] {v}")
        return 0

    # 5. Live execution mode
    if not req["ok"]:
        print(
            f"error: benchmark {bm!r} requirements are not satisfied on this machine "
            f"(missing: {', '.join(req['missing']) or 'external setup'}). {req['setup']}",
            file=sys.stderr,
        )
        return 1

    bench_kwargs = {"allow_test": bool(args.allow_test)}
    if args.test_log:
        bench_kwargs["test_log"] = args.test_log
    if args.policy_url is not None:
        bench_kwargs["policy"] = None if args.policy_url.lower() == "none" else args.policy_url
    if args.perception_url is not None:
        bench_kwargs["perception"] = args.perception_url
    if bm == "libero":
        cond = args.condition or entry.get("condition") or "std"
        if cond in ("std", "object", "swap", "lan", "task"):
            bench_kwargs["condition"] = cond

    if entry.get("tier") and entry.get("tier") != "offline":
        print(
            f"warning: manifest entry tier is {entry['tier']!r}, but live replay evaluates "
            "the frozen program at tier='offline'",
            file=sys.stderr,
        )

    benchmark = None
    try:
        benchmark = make_benchmark(bm, **bench_kwargs)
        seeds = _parse_seeds(args.seeds) if args.seeds else benchmark.seeds(args.split)
        report = evaluate(
            benchmark, source, task, seeds, split=args.split, tier="offline", form=form,
            trace=bool(args.html_replay),
        )
    except SplitViolation as exc:
        print(f"SPLIT GUARD: {exc}", file=sys.stderr)
        return 2
    except (InfrastructureError, ProgramError, AuditError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if benchmark is not None:
            benchmark.close()

    replay_written = None
    if args.html_replay:
        replay_written = str(export_replay(report, args.html_replay, benchmark=bm, task=task))

    clean_episodes = [{k: v for k, v in r.items() if k not in ("diagnostics", "trace")} for r in report["episodes"]]
    summary = {
        "program_id": entry["program_id"],
        "sha256": actual_sha,
        "form": form,
        "benchmark": bm,
        "task": task,
        "split": args.split,
        "seeds": seeds,
        "live_successes": report["successes"],
        "live_n": report["n"],
        "live_sr": report["rate"],
        "reported_sr": reported_sr,
        "delta_sr": None if reported_sr is None else round(report["rate"] - reported_sr, 6),
        "html_replay": replay_written,
        "episodes": clean_episodes,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(f"REPLAY COMPLETE: {entry['program_id']} ({bm} / {task}, split={args.split})")
        for ep in clean_episodes:
            line = f"  seed {ep['seed']:<5} {ep['status']:<14} steps {ep['steps']:>4}/{ep['budget']:<4}"
            if ep.get("program_error"):
                line += f"  error={ep['program_error'][:80]}"
            print(line)
        delta_txt = "" if summary["delta_sr"] is None else f" (delta {100.0 * summary['delta_sr']:+.1f} pp)"
        print(f"  Live SR    : {report['successes']}/{report['n']} ({100.0 * report['rate']:.1f}%)")
        print(f"  Reported SR: {_fmt_sr(reported_sr)}{delta_txt}")
        if replay_written:
            print(f"  HTML replay: {replay_written}")
        if args.out_json:
            print(f"  JSON report: {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

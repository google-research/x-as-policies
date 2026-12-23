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
"""The xharness command line.

    xharness list                                   the benchmarks and their status
    xharness doctor [benchmark ...]                 what this machine can run, and what is missing
    xharness wizard                                 guided setup: preflight check, harness recipe, and commands
    xharness run --program <file> [--replay out.html] run policy code (optionally export HTML replay)
    xharness evolve --benchmark mock --task ...     evolve policy code on training seeds and freeze it
    xharness freeze --program <file> ...            score a program on training seeds and record it in FROZEN.json
    xharness monitor [root_dir] [--port 8770]       live web monitor for runs, evolution rounds & replays
    xharness serve-mcp [--transport stdio|http]     stateless MCP JSON-RPC 2.0 server for coding agents
    xharness serve-policy --policy mock             serve a Python policy over HTTP (POST /act)
    xharness serve-perception ...                   start the perception server (needs the perception extra)

Examples that need nothing but numpy:

    xharness run --program programs/mock/pick_cube/reference.py
    xharness run --program programs/mock/button_unmask_swap/reference.py --split test --allow-test

Exit status: 0 when the command ran (whatever the success rate), 1 on an error (a missing simulator, a refused
program, a split violation), 2 on a usage error.
"""
import argparse
import importlib
import importlib.util
import json
import os
import shlex
import sys
import time

import numpy as np

import x_harness
from x_harness.benchmarks import check_requirements, get_spec, list_specs, make_benchmark
from x_harness.core.errors import InfrastructureError, ProgramError, SplitViolation
from x_harness.harness import rescue as R
from x_harness.harness.evolution import EvolutionLoop, SelectionGate, freeze_file, load_frozen
from x_harness.harness.replay import export_replay
from x_harness.harness.runner import TIERS, evaluate, recommend_tier
from x_harness.program.host import AuditError

OPTIONAL = (("websockets", "OpenPI websocket policy servers (extra: ws)"),
            ("msgpack", "OpenPI websocket policy servers (extra: ws)"),
            ("zmq", "the Real YAM hardware bridge (extra: yam)"),
            ("google.auth", "Gemini on Vertex AI with application default credentials (extra: vertex)"),
            ("requests", "Gemini on Vertex AI HTTP transport (extra: vertex)"),
            ("torch", "the perception server (extra: perception)"),
            ("transformers", "the perception server (extra: perception)"),
            ("PIL", "image I/O for the perception server (extra: perception)"),
            ("huggingface_hub", "on-demand Hugging Face dataset access (extra: artifacts)"),
            ("pyarrow", "scanning released Parquet rollout shards (extra: artifacts)"))
ENV_VARS = ("XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL", "XHARNESS_VLM_MODEL", "XHARNESS_VLM_PROVIDER",
            "XHARNESS_VLM_EFFORT")
BENCHMARK_ENV_VARS = {
    "robomme": "ROBOMME_POLICY_ROOT",
    "robotwin": "ROBOTWIN_ROOT",
    "vlabench": "VLABENCH_ROOT",
}
BENCHMARK_ENV_PLACEHOLDERS = {
    "ROBOMME_POLICY_ROOT": "/path/to/robomme_policy_learning",
    "ROBOTWIN_ROOT": "/path/to/RoboTwin",
    "VLABENCH_ROOT": "/path/to/VLABench",
}
_WS_BENCHMARKS = frozenset({"libero", "robomme"})
_ISOLATED_SIM_BENCHMARKS = frozenset({"libero", "robocasa", "robotwin", "simpler", "vlabench"})


def _found(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _seeds(text):
    """"1000,1001" or "1000-1004" or a mix -> [ints]."""
    out = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part[1:]:
            lo, hi = part.split("-", 1) if not part.startswith("-") else (part, part)
            lo_i, hi_i = int(lo), int(hi)
            if hi_i < lo_i:
                raise ValueError(f"empty seed range: {part!r} (start {lo_i} > end {hi_i})")
            out += list(range(lo_i, hi_i + 1))
        elif part:
            out.append(int(part))
    if not out:
        raise ValueError(f"no seeds parsed from {text!r}")
    return out


def _options(pairs):
    """["condition=swap", "image_size=64"] -> {"condition": "swap", "image_size": 64}."""
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--option takes key=value, got {pair!r}")
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def _vlm(args):
    """The model of a command. --vlm-provider scripted --vlm-model replies.json answers from a JSON list of
    replies instead of a model: the way to try `evolve` and the online tiers without a key."""
    from x_harness.harness.vlm import CachedVLM, ScriptedVLM, make_vlm
    if args.vlm_provider == "scripted":
        if not args.vlm_model:
            raise SystemExit("--vlm-provider scripted needs --vlm-model <a JSON file with a list of replies>")
        with open(args.vlm_model, encoding="utf-8") as f:
            vlm = ScriptedVLM(json.load(f), model=os.path.basename(args.vlm_model))
    else:
        vlm_kw = {"effort": getattr(args, "vlm_effort", None)}
        if getattr(args, "vlm_max_tokens", None) is not None:
            vlm_kw["max_tokens"] = args.vlm_max_tokens
        if getattr(args, "vlm_base_url", None):
            vlm_kw["base_url"] = args.vlm_base_url
        vlm = make_vlm(args.vlm_provider or "auto", model=args.vlm_model, **vlm_kw)
    return CachedVLM(vlm, args.cache) if getattr(args, "cache", None) else vlm


def _benchmark(args, name):
    options = _options(args.option)
    if args.policy is not None:
        options["policy"] = None if args.policy == "none" else args.policy
    if getattr(args, "allow_test", False):
        options.update(allow_test=True, test_log=args.test_log)
    return make_benchmark(name, **options)


# ---------------------------------------------------------------- commands
def cmd_list(args):
    specs = list_specs()
    if args.json:
        print(json.dumps([{"name": s.name, "display_name": s.display_name, "robot": s.robot, "engine": s.engine,
                           "status": s.status, "shipped_tasks": s.shipped_tasks, "paper_tasks": s.paper_tasks,
                           "controls": list(s.controls), "cameras": list(s.cameras), "depth": s.depth,
                           "example_tasks": list(s.example_tasks)} for s in specs], indent=2))
        return 0
    print(f"{'benchmark':<10} {'status':<36} {'tasks here / paper':<19} robot")
    for s in specs:
        paper = str(s.paper_tasks) if s.paper_tasks else "-"
        print(f"{s.name:<10} {s.status:<36} {f'{s.shipped_tasks} / {paper}':<19} {s.robot}")
    print("\nRun `xharness doctor <benchmark>` for what a benchmark needs on this machine.")
    return 0


def doctor_fixes(row):
    """Actionable copy-pasteable fixes for a benchmark doctor row (empty list when ready)."""
    name = row["name"]
    missing = set(row.get("missing") or ())
    fixes = []
    if name in ("maniskill", "robomme") and missing & {"mani_skill", "mplib", "gymnasium"}:
        fixes.append("pip install mani_skill mplib")
    if name in _WS_BENCHMARKS and (not _found("websockets") or not _found("msgpack")):
        fixes.append('pip install -e ".[ws]"')
    if name == "real_yam" and missing & {"zmq", "websockets", "msgpack"}:
        fixes.append('pip install -e ".[yam]"')
    for var, info in (row.get("env") or {}).items():
        if not info.get("exists"):
            fixes.append(f"export {var}={BENCHMARK_ENV_PLACEHOLDERS.get(var, '/path/to/checkout')}")
    if name in _ISOLATED_SIM_BENCHMARKS and not row["ok"]:
        fixes.append("See docs/benchmarks.md#full-environment-setup for isolated simulator install")
    if name == "robodojo":
        fixes.append("Specification-only here — see docs/benchmarks.md#robodojo and x_harness/benchmarks/robodojo/env.py")
    return fixes


def doctor_row(name):
    row = check_requirements(name)
    var = BENCHMARK_ENV_VARS.get(row["name"])
    if var:
        val = os.environ.get(var)
        exists = bool(val and os.path.isdir(val))
        status = "ok" if exists else ("not a directory" if val else "not set")
        row["env"] = {var: {"set": bool(val), "exists": exists, "status": status}}
    fixes = doctor_fixes(row)
    if fixes:
        row["fixes"] = fixes
    return row


def doctor_report(names=None):
    target = list(names) if names else [s.name for s in list_specs()]
    return {
        "x_harness": x_harness.__version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "optional": {m: _found(m) for m, _ in OPTIONAL},
        "environment": {v: bool(os.environ.get(v)) for v in ENV_VARS},
        "benchmarks": [doctor_row(n) for n in target],
    }


def cmd_doctor(args):
    report = doctor_report(args.benchmarks or None)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"x_harness {report['x_harness']}, Python {report['python']}, numpy {report['numpy']}")
    print("Optional packages:")
    for module, what in OPTIONAL:
        print(f"  {'found  ' if report['optional'][module] else 'missing'} {module:<16} {what}")
    print("Environment: " + ", ".join(f"{v} {'set' if report['environment'][v] else 'not set'}" for v in ENV_VARS))
    print("Benchmarks:")
    for row in report["benchmarks"]:
        state = "ready" if row["ok"] else ("needs " + ", ".join(row["missing"]) if row["missing"] else "not runnable")
        print(f"  {row['name']:<10} {row['status']:<36} {state}")
        for var, info in (row.get("env") or {}).items():
            print(f"             env {var}: {info['status']}")
        if not row["ok"] and row["setup"]:
            print(f"             {row['setup']}")
        for fix in row.get("fixes") or ():
            print(f"             fix: {fix}")
    return 0


def cmd_run(args):
    if args.tier != "full_online" and not args.program:
        raise SystemExit("run needs --program unless --tier full_online")
    source, manifest = load_frozen(args.program) if args.program else (None, None)
    form = args.form or (manifest or {}).get("form")
    name = args.benchmark or (manifest or {}).get("benchmark")
    task = args.task or (manifest or {}).get("task")
    if not name or not task:
        raise SystemExit("--benchmark and --task are needed (a frozen program's FROZEN.json names both)")
    benchmark = _benchmark(args, name)
    seeds = _seeds(args.seeds) if args.seeds else benchmark.seeds(args.split)
    vlm = _vlm(args) if args.tier != "offline" else None
    rescue_options = {"mode": args.rescue_mode} if args.tier == "semi_online" else None
    if rescue_options is not None and name in R.PRESETS:
        rescue_options["thresholds"] = R.PRESETS[name]
    if args.tier != "offline":
        extra_rescue = {}
        if getattr(args, "vlm_effort", None):
            extra_rescue["effort"] = args.vlm_effort
        if getattr(args, "rescue_max_turns", None) is not None:
            extra_rescue["max_turns"] = args.rescue_max_turns
        if getattr(args, "rescue_episode_s", None) is not None:
            extra_rescue["episode_s"] = args.rescue_episode_s
        if extra_rescue:
            rescue_options = dict(rescue_options or {}, **extra_rescue)
    sft_writer = None
    if getattr(args, "export_sft", None):
        if args.split == "test":
            raise SplitViolation("refusing to export test-split trajectories with --export-sft")
        from x_harness.harness.sft import SFTWriter
        sft_writer = SFTWriter(args.export_sft, include_images=not getattr(args, "sft_no_images", False))
    try:
        report = evaluate(benchmark, None if args.tier == "full_online" else source, task, seeds, split=args.split,
                          tier=args.tier, form=form or "freeform", vlm=vlm, rescue_options=rescue_options,
                          trace=bool(args.replay), sft_writer=sft_writer)
    finally:
        benchmark.close()
    replay_path = None
    if args.replay:
        replay_path = str(export_replay(report, args.replay, benchmark=name, task=task))
    rows = [{k: v for k, v in r.items() if k not in ("diagnostics", "trace")} for r in report["episodes"]]
    payload = dict(
        report, episodes=rows, benchmark=name, task=task, program=args.program,
        split=args.split, tier=args.tier, created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    if replay_path:
        payload["replay"] = replay_path
    if getattr(args, "out", None):
        out_abs = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        tmp = f"{out_abs}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
            f.write("\n")
        os.replace(tmp, out_abs)
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0
    tag = f", program {args.program}" if (args.program and args.tier != "full_online") else ""
    print(f"{name} / {task}, {args.split} split, {args.tier} tier{tag}")
    for r in report["episodes"]:
        line = f"  seed {r['seed']:<5} {r['status']:<16} steps {r['steps']:>4}/{r['budget']:<4}"
        if r.get("vlm_calls"):
            line += f" model calls {r['vlm_calls']}"
        if r.get("program_error"):
            line += f"  {r['program_error'][:90]}"
        print(line)
    print(f"success {report['successes']}/{report['n']} ({100 * report['rate']:.1f}%)")
    if getattr(args, "out", None):
        print(f"report written to {args.out}")
    if replay_path:
        print(f"replay written to {replay_path}")
    return 0


def cmd_evolve(args):
    benchmark = _benchmark(args, args.benchmark)
    initial = None
    if args.initial:
        with open(args.initial, encoding="utf-8") as f:
            initial = f.read()
    skill_library = None
    if getattr(args, "skill_library", None):
        from x_harness.tools.skill_cards import SkillCardLibrary
        skill_library = SkillCardLibrary(args.skill_library)
    sft_writer = None
    if getattr(args, "export_sft", None):
        from x_harness.harness.sft import SFTWriter
        sft_writer = SFTWriter(args.export_sft, include_images=not getattr(args, "sft_no_images", False))
    try:
        loop = EvolutionLoop(benchmark, args.task, _vlm(args), seeds=_seeds(args.seeds) if args.seeds else None,
                             rounds=args.rounds, form=args.form or "freeform", out=args.out, start=args.start,
                             gate=SelectionGate(args.max_regressions, ungated=args.ungated),
                             skill_library=skill_library,
                             effort=getattr(args, "vlm_effort", None),
                             multimodal=not getattr(args, "text_only", False), sft_writer=sft_writer, log=print)
        result = loop.run(initial)
    finally:
        benchmark.close()
    final = result["manifest"]["scores"]["final"]
    print(f"frozen {args.out}: {final['successes']}/{final['n']} training episodes, started from {result['start']}, "
          f"verdicts {result['manifest']['verdicts']}")
    return 0


def cmd_freeze(args):
    benchmark = _benchmark(args, args.benchmark)
    try:
        entry = freeze_file(args.program, benchmark, args.task, form=args.form or "freeform", author=args.author,
                            seeds=_seeds(args.seeds) if args.seeds else None)
    finally:
        benchmark.close()
    final = entry["scores"]["final"]
    print(f"frozen {args.program}: {final['successes']}/{final['n']} training episodes, sha256 {entry['sha256'][:12]}")
    return 0


def _starter_source(bench, task, spec, vla):
    """Build a contract-valid starter Program source for the selected benchmark and regime."""
    use_policy = (vla != "none") and ("policy" in spec.controls)
    if bench == "real_yam":
        if use_policy:
            return (
                f'"""Starter X-Harness policy program ({bench} / {task})."""\n\n\n'
                'class Program:\n'
                '    def set_task(self, instruction, obs, vision):\n'
                '        prompts = obs.get("valid_prompts") or []\n'
                '        self.subgoal = prompts[0] if prompts else None\n'
                '        self.step_count = 0\n\n'
                '    def get_action(self):\n'
                '        self.step_count += 1\n'
                '        if self.step_count > 12 or not self.subgoal:\n'
                '            return {"control": "done"}\n'
                '        return {"control": "policy", "subgoal": self.subgoal, "steps": 15}\n\n'
                '    def update_step(self, outcome, obs, vision):\n'
                '        self.last_outcome = outcome\n'
            )
        return (
            f'"""Starter X-Harness policy program ({bench} / {task})."""\n\n\n'
            'class Program:\n'
            '    def set_task(self, instruction, obs, vision):\n'
            '        self.step_count = 0\n\n'
            '    def get_action(self):\n'
            '        self.step_count += 1\n'
            '        if self.step_count > 4:\n'
            '            return {"control": "done"}\n'
            '        return {"control": "hold", "steps": 1}\n\n'
            '    def update_step(self, outcome, obs, vision):\n'
            '        self.last_outcome = outcome\n'
        )
    if bench == "robodojo":
        act = '{"control": "policy", "steps": 10}' if use_policy else '{"control": "hold", "steps": 1}'
        return (
            f'"""Starter X-Harness policy program ({bench} / {task})."""\n\n\n'
            'class Program:\n'
            '    def set_task(self, instruction, obs, vision):\n'
            '        self.instruction = instruction\n'
            '        self.step_count = 0\n\n'
            '    def get_action(self):\n'
            '        self.step_count += 1\n'
            f'        return {act}\n\n'
            '    def update_step(self, outcome, obs, vision):\n'
            '        self.last_outcome = outcome\n'
        )
    action_line = (
        '{"control": "policy", "instruction": self.instruction, "steps": 4}'
        if use_policy else '{"control": "hold", "steps": 1}'
    )
    note = "" if use_policy else "        # replace with vision.get_scene_graph(...) + 3D primitives\n"
    return (
        f'"""Starter X-Harness policy program ({bench} / {task})."""\n\n\n'
        'class Program:\n'
        '    def set_task(self, instruction, obs, vision):\n'
        '        self.instruction = instruction\n'
        '        self.step_count = 0\n\n'
        '    def get_action(self):\n'
        '        self.step_count += 1\n'
        '        if self.step_count > 12:\n'
        '            return {"control": "done"}\n'
        f'{note}        return {action_line}\n\n'
        '    def update_step(self, outcome, obs, vision):\n'
        '        self.last_outcome = outcome\n'
    )


def _known_tasks(bench):
    try:
        mod = importlib.import_module(f"x_harness.benchmarks.{bench}.tasks")
        tasks = getattr(mod, "TASKS", None)
        if isinstance(tasks, dict):
            return list(tasks.keys())
    except ImportError:
        pass
    return []


def _ask_choice(prompt, choices, default):
    lookup = {str(c).lower(): c for c in choices}
    shown = "/".join(f"[{c}]" if c == default else c for c in choices)
    while True:
        try:
            raw = input(f"{prompt} ({shown}): ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("xharness wizard: cancelled")
        if not raw:
            return default
        hit = lookup.get(raw.lower())
        if hit is not None:
            return hit
        print(f"  please choose one of: {', '.join(choices)}")


def cmd_wizard(args):
    specs = list_specs()
    bench_names = [s.name for s in specs]
    interactive = not args.non_interactive and sys.stdin.isatty()

    bench = args.benchmark
    if not bench:
        bench = _ask_choice("1. Benchmark", bench_names, "mock") if interactive else "mock"
    if bench not in bench_names:
        raise ValueError(f"unknown benchmark {bench!r}; choose from {', '.join(bench_names)}")
    spec = get_spec(bench)
    preflight = check_requirements(bench)
    known = _known_tasks(bench)

    default_task = spec.example_tasks[0] if spec.example_tasks else (known[0] if known else "<task>")
    task = args.task
    if not task:
        if interactive and spec.example_tasks:
            task = _ask_choice("2. Task", list(spec.example_tasks), default_task)
        else:
            task = default_task
    elif known and task not in known:
        lookup = {k.lower(): k for k in known}
        if task.lower() in lookup:
            task = lookup[task.lower()]
        else:
            sample = ", ".join(known[:6]) + ("..." if len(known) > 6 else "")
            raise ValueError(f"unknown task {task!r} for benchmark {bench!r}; known tasks include: {sample}")

    vla = args.vla
    if not vla:
        if "policy" not in spec.controls:
            vla = "none"
        else:
            vla = _ask_choice("3. Base policy regime (in_dist / shift / none)", ("in_dist", "shift", "none"), "shift") if interactive else "shift"
    elif "policy" not in spec.controls and vla != "none":
        vla = "none"

    vlm_tier = args.vlm
    if not vlm_tier:
        vlm_tier = _ask_choice("4. VLM coder (frontier / lighter)", ("frontier", "lighter"), "frontier") if interactive else "frontier"

    budget = args.tier
    explicit_tier = budget in ("offline", "semi_online")
    if not explicit_tier:
        budget = _ask_choice("5. Test-time budget (offline / semi_online)", ("offline", "semi_online"), "semi_online") if interactive else "semi_online"

    has_accurate_depth = bool(spec.depth and not str(spec.depth).strip().lower().startswith("none"))
    use_semi = (budget == "semi_online" and vla != "in_dist")
    rec = recommend_tier(
        has_policy=(vla != "none"),
        in_distribution=(vla == "in_dist"),
        needs_memory_or_logic=(vla != "in_dist"),
        accurate_depth=has_accurate_depth,
        train_episodes=0 if vla == "in_dist" else 10,
        offline_success=0.6 if use_semi else 0.95,
        vlm_at_test_time=use_semi,
    )
    form = "freeform" if vlm_tier == "frontier" else "bt"
    tier = rec["tier"]
    effort_hint = "high" if vlm_tier == "frontier" else "medium"
    starter = args.write_starter
    if starter:
        target = os.path.abspath(starter)
        if os.path.exists(target):
            raise ValueError(f"starter file already exists and will not be overwritten: {starter}")
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(_starter_source(bench, task, spec, vla))

    seed_flag = f" --seeds {spec.train_seeds[0]}" if spec.train_seeds else ""
    policy_flag = " --policy none" if (vla == "none" and "policy" in spec.controls) else ""
    tier_flag = " --tier semi_online --vlm-model <model-id>" if tier == "semi_online" else ""
    if bench == "real_yam":
        prog_ref = shlex.quote(starter) if starter else "<program.py>"
        commands = {
            "preflight": f"xharness doctor {bench}",
            "run_with_replay": (f"python -m x_harness.benchmarks.real_yam.run --task {shlex.quote(task)} "
                                f"--program {prog_ref} --profile <profile.json> --replay <episode.npz> --no-policy"),
            "evolve": "See docs/benchmarks.md#real-yam (real-robot dry run and safety gates)",
        }
    elif bench == "robodojo":
        commands = {
            "preflight": f"xharness doctor {bench}",
            "run_with_replay": "RoboDojo runs inside its external evaluation stack (see docs/benchmarks.md#robodojo)",
            "evolve": "Integrate ProgramHost inside your RoboDojo stack (see x_harness/benchmarks/robodojo/env.py)",
        }
    else:
        if starter:
            run_prog = shlex.quote(starter)
            starter_hint = ""
        elif bench == "mock":
            run_prog = shlex.quote(f"programs/mock/{task}/reference.py")
            starter_hint = ""
        else:
            run_prog = "<program.py>"
            starter_hint = "  # pass --write-starter starter.py to generate one"
        out_path = shlex.quote(f"programs/{bench}/{task}/evolved.py")
        mock_offline_first = (bench == "mock" and not explicit_tier and tier == "semi_online")
        first_tier_flag = "" if mock_offline_first else tier_flag
        commands = {
            "preflight": f"xharness doctor {bench}",
            "run_with_replay": (f"xharness run --benchmark {bench} --task {shlex.quote(task)} "
                                f"--program {run_prog}{policy_flag}{first_tier_flag}{seed_flag} --replay replay.html{starter_hint}"),
            "evolve": (f"xharness evolve --benchmark {bench} --task {shlex.quote(task)} --form {form}{policy_flag} "
                       f"--vlm-model <model-id> --vlm-effort {effort_hint} --rounds {max(4, rec['evolve_rounds']) or 8} "
                       f"--cache replies.jsonl --out {out_path}"),
        }
        if mock_offline_first:
            commands["run_semi_online"] = (f"xharness run --benchmark {bench} --task {shlex.quote(task)} "
                                           f"--program {run_prog}{policy_flag}{tier_flag}{seed_flag} --replay replay.html")
    plan = {
        "benchmark": bench,
        "task": task,
        "preflight": preflight,
        "regime": {"vla": vla, "vlm": vlm_tier, "budget": budget},
        "recommendation": dict(rec, tier=tier, form=form),
        "starter_written": starter,
        "commands": commands,
    }
    if args.json:
        print(json.dumps(plan, indent=2))
        return 0
    state = "ready" if preflight["ok"] else ("needs " + ", ".join(preflight["missing"]) if preflight["missing"] else "setup required")
    print(f"X-Harness setup plan: {bench} / {task}")
    print(f"  Preflight   : {preflight['status']} ({state})")
    if not preflight["ok"] and preflight["setup"]:
        print(f"  Setup hint  : {preflight['setup']}")
    print(f"  Policy use  : {rec['policy_use']}")
    print(f"  Code form   : {form} ({'frontier VLM' if vlm_tier == 'frontier' else 'lighter VLM template lift'})")
    print(f"  Runtime tier: {tier}")
    for line in rec["why"]:
        print(f"    - {line}")
    if starter:
        print(f"  Starter file: {starter}")
    print("\nNext commands:")
    step = 1
    print(f"  {step}. {commands['run_with_replay']}")
    if "run_semi_online" in commands:
        step += 1
        print(f"  {step}. {commands['run_semi_online']}")
    if vla != "in_dist" and bench not in ("real_yam", "robodojo"):
        step += 1
        print(f"  {step}. {commands['evolve']}")
    return 0


def cmd_monitor(args):
    from x_harness.harness import monitor
    token = args.token or os.environ.get(monitor.TOKEN_ENV) or None
    monitor.serve(
        args.root_dir, host=args.host, port=args.port, token=token,
        ready_file=args.ready_file, open_browser=bool(args.open),
        on_ready=lambda h, p, r: print(f"xharness monitor scanning {r} on http://{h}:{p}", flush=True),
    )
    return 0


def cmd_serve_mcp(args):
    from x_harness.harness import mcp
    if args.transport == "stdio":
        mcp.serve_stdio()
        return 0
    token = args.token or os.environ.get(mcp.TOKEN_ENV) or None
    mcp.serve_http(
        host=args.host, port=args.port, token=token, ready_file=args.ready_file,
        on_ready=lambda h, p: print(f"xharness MCP server on http://{h}:{p}/mcp (GET /health)", file=sys.stderr, flush=True),
    )
    return 0


def cmd_serve_policy(args):
    from x_harness.policies import make_policy
    from x_harness.policies.transports import serve_policy_http
    print(f"serving policy {args.policy!r} on http://{args.host}:{args.port} (POST /act, GET /health)", flush=True)
    try:
        serve_policy_http(make_policy(args.policy), host=args.host, port=args.port)
    except KeyboardInterrupt:
        pass
    return 0


def cmd_serve_perception(args):
    try:
        from x_harness.tools import perception_server
        perception_server.main(args.rest)
    except ImportError as exc:
        raise InfrastructureError(f"the perception server needs the perception extra ({exc})") from exc
    return 0


# ---------------------------------------------------------------- parser
def build_parser():
    parser = argparse.ArgumentParser(prog="xharness", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"x_harness {x_harness.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="the benchmarks and their status")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("doctor", help="what this machine can run, and what is missing")
    p.add_argument("benchmarks", nargs="*", help="benchmark names (default: all)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("wizard", help="guided setup: preflight check, harness recipe, and ready commands")
    p.add_argument("--benchmark", help="benchmark name (default: mock)")
    p.add_argument("--task", help="task name (default: benchmark's first example task)")
    p.add_argument("--vla", choices=("in_dist", "shift", "none"), help="base policy regime")
    p.add_argument("--vlm", choices=("frontier", "lighter"), help="VLM coder strength")
    p.add_argument("--tier", choices=("auto", "offline", "semi_online"), help="test-time runtime budget")
    p.add_argument("--write-starter", metavar="FILE", help="write a new starter Program file to this path")
    p.add_argument("--non-interactive", action="store_true", help="do not prompt; use flags and defaults")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_wizard)

    def common(p):
        p.add_argument("--benchmark", help="a registered benchmark (xharness list)")
        p.add_argument("--task")
        p.add_argument("--form", help="freeform (default), coro, rules, bt, pddl or rekep")
        p.add_argument("--seeds", help="seeds, e.g. 1000,1001 or 1000-1004 (default: all seeds of the split)")
        p.add_argument("--policy", help="the base policy: 'mock', 'none', or the address of a policy server")
        p.add_argument("--option", action="append", metavar="KEY=VALUE",
                       help="a benchmark option, e.g. condition=swap for libero (repeatable)")
        p.add_argument("--vlm-provider", help="openai, local, openrouter, anthropic, gemini, vertex (default: by "
                       "the model id / base URL), or scripted")
        p.add_argument("--vlm-model", help="the model id (default: XHARNESS_VLM_MODEL); with --vlm-provider "
                       "scripted, a JSON file with a list of replies")
        p.add_argument("--vlm-effort", help="reasoning/thinking effort (e.g. low, medium, high; default: "
                       "XHARNESS_VLM_EFFORT)")
        p.add_argument("--vlm-max-tokens", type=int, help="optional output-token cap (default: provider default or "
                       "XHARNESS_VLM_MAX_TOKENS)")
        p.add_argument("--vlm-base-url", help="optional VLM API base URL (overrides OPENAI_BASE_URL / "
                       "OPENROUTER_BASE_URL / ANTHROPIC_BASE_URL or sets a Gemini API base URL)")
        p.add_argument("--cache", help="a reply cache file: a repeated request makes no model call")

    p = sub.add_parser("run", help="run policy code on training or test seeds")
    p.add_argument("--program", help="a program file (required unless --tier full_online; frozen files name "
                   "their benchmark and task)")
    common(p)
    p.add_argument("--split", choices=("train", "test"), default="train")
    p.add_argument("--allow-test", action="store_true", help="needed for --split test; every test episode is logged")
    p.add_argument("--test-log", default="test_access.jsonl", help="the append-only log of test episodes")
    p.add_argument("--tier", choices=TIERS, default="offline")
    p.add_argument("--rescue-mode", choices=R.MODES, default=R.MODES[0], help="semi_online tier only")
    p.add_argument("--rescue-max-turns", type=int, help="override max rescue/online turns per episode")
    p.add_argument("--rescue-episode-s", type=float, help="override rescue/online wall-clock budget (seconds)")
    p.add_argument("--out", metavar="JSON",
                   help="write structured JSON evaluation report atomically to this path")
    p.add_argument("--export-sft", metavar="JSONL",
                   help="append training-split rescue/full_online turns in x_harness.sft.v1 JSONL format")
    p.add_argument("--sft-no-images", action="store_true",
                   help="omit base64 PNG data URIs in --export-sft output (replace with '[image omitted]')")
    p.add_argument("--replay", metavar="HTML",
                   help="export a self-contained HTML replay viewer (overwrites existing file)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("evolve", help="evolve policy code on training seeds and freeze it")
    common(p)
    p.add_argument("--out", required=True, help="where to freeze the result: a new .py file, e.g. "
                   "programs/<benchmark>/<task>/<vlm>.py (its directory's FROZEN.json gets an entry)")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--initial", help="start from this program instead of asking the model for a first draft")
    p.add_argument("--start", choices=("auto", "draft", "wrapper"), default="auto",
                   help="auto: also score the policy-alone wrapper and start from the better one")
    p.add_argument("--max-regressions", type=int, default=2)
    p.add_argument("--ungated", action="store_true", help="accept every candidate that loads (the ablation)")
    p.add_argument("--text-only", action="store_true",
                   help="disable multimodal observation/video context (Study 2 text-only ablation)")
    p.add_argument("--skill-library", metavar="JSON",
                   help="path to a SkillCardLibrary JSON file (reads cross-task cards and saves accepted exports)")
    p.add_argument("--export-sft", metavar="JSONL",
                   help="append evolution prompt/reply rounds in x_harness.sft.v1 JSONL format")
    p.add_argument("--sft-no-images", action="store_true",
                   help="omit base64 PNG data URIs in --export-sft output (replace with '[image omitted]')")
    p.set_defaults(fn=cmd_evolve)

    p = sub.add_parser("freeze", help="score a program on training seeds and record it in FROZEN.json")
    p.add_argument("--program", required=True)
    common(p)
    p.add_argument("--author", default="hand-written", help="who wrote it (a person, or a model's name)")
    p.set_defaults(fn=cmd_freeze)

    p = sub.add_parser("monitor", help="start a local web monitor for runs, evolution rounds & replays")
    p.add_argument("root_dir", nargs="?", default=".", help="directory to scan (default: current directory)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--token", default=None, help="bearer token (required for non-loopback --host; or set "
                   "XHARNESS_MONITOR_TOKEN)")
    p.add_argument("--ready-file", default=None, help="write {host, port, pid, root, token (bool)} JSON when bound")
    p.add_argument("--open", action="store_true", help="open the monitor URL in the default browser")
    p.set_defaults(fn=cmd_monitor)

    p = sub.add_parser("serve-mcp", help="start a stateless MCP JSON-RPC 2.0 server for coding agents")
    p.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--token", default=None, help="bearer token (required for non-loopback --host; or set "
                   "XHARNESS_MCP_TOKEN)")
    p.add_argument("--ready-file", default=None, help="write {host, port, pid, token (bool)} JSON when HTTP port is bound")
    p.set_defaults(fn=cmd_serve_mcp)

    p = sub.add_parser("serve-policy", help="serve a Python policy over HTTP (POST /act)")
    p.add_argument("--policy", default="mock")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve_policy)

    p = sub.add_parser("serve-perception", help="start the perception server (its own options follow)",
                       add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_serve_perception)
    return parser


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "serve-perception":
        args = argparse.Namespace(command="serve-perception", rest=raw[1:], fn=cmd_serve_perception)
    else:
        args = build_parser().parse_args(raw)
        if args.command in ("evolve", "freeze") and not (args.benchmark and args.task):
            raise SystemExit(f"{args.command} needs --benchmark and --task")
    try:
        return args.fn(args)
    except (InfrastructureError, SplitViolation, AuditError, ProgramError, KeyError, ValueError, OSError,
            RuntimeError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"xharness: {type(exc).__name__}: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

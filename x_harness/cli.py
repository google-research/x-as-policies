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
    xharness run --program <file>                   run policy code on training (default) or test seeds
    xharness evolve --benchmark mock --task ...     evolve policy code on training seeds and freeze it
    xharness freeze --program <file> ...            score a program on training seeds and record it in FROZEN.json
    xharness serve-policy --policy mock             serve a Python policy over HTTP (POST /act)
    xharness serve-perception ...                   start the perception server (needs the perception extra)

Examples that need nothing but numpy:

    xharness run --program programs/mock/pick_cube/reference.py
    xharness run --program programs/mock/button_unmask_swap/reference.py --split test --allow-test

Exit status: 0 when the command ran (whatever the success rate), 1 on an error (a missing simulator, a refused
program, a split violation), 2 on a usage error.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

import x_harness
from x_harness.benchmarks import check_requirements, list_specs, make_benchmark
from x_harness.core.errors import InfrastructureError, ProgramError, SplitViolation
from x_harness.harness import rescue as R
from x_harness.harness.evolution import EvolutionLoop, SelectionGate, freeze_file, load_frozen
from x_harness.harness.runner import TIERS, evaluate
from x_harness.program.host import AuditError

OPTIONAL = (("websockets", "OpenPI websocket policy servers (extra: ws)"),
            ("msgpack", "OpenPI websocket policy servers (extra: ws)"),
            ("zmq", "the Real YAM hardware bridge (extra: yam)"),
            ("google.auth", "Gemini on Vertex AI with application default credentials (extra: vertex)"),
            ("torch", "the perception server (extra: perception)"),
            ("transformers", "the perception server (extra: perception)"))
ENV_VARS = ("XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL", "XHARNESS_VLM_MODEL", "XHARNESS_VLM_PROVIDER",
            "XHARNESS_VLM_EFFORT")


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
            out += list(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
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
        vlm = make_vlm(args.vlm_provider or "auto", model=args.vlm_model,
                       effort=getattr(args, "vlm_effort", None))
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


def cmd_doctor(args):
    names = args.benchmarks or [s.name for s in list_specs()]
    report = {"x_harness": x_harness.__version__, "python": sys.version.split()[0], "numpy": np.__version__,
              "optional": {m: _found(m) for m, _ in OPTIONAL},
              "environment": {v: v in os.environ for v in ENV_VARS},
              "benchmarks": [check_requirements(n) for n in names]}
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"x_harness {report['x_harness']}, Python {report['python']}, numpy {report['numpy']}")
    print("Optional packages:")
    for module, what in OPTIONAL:
        print(f"  {'found  ' if report['optional'][module] else 'missing'} {module:<13} {what}")
    print("Environment: " + ", ".join(f"{v} {'set' if report['environment'][v] else 'not set'}" for v in ENV_VARS))
    print("Benchmarks:")
    for row in report["benchmarks"]:
        state = "ready" if row["ok"] else ("needs " + ", ".join(row["missing"]) if row["missing"] else "not runnable")
        print(f"  {row['name']:<10} {row['status']:<36} {state}")
        if not row["ok"] and row["setup"]:
            print(f"             {row['setup']}")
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
    if args.tier != "offline" and getattr(args, "vlm_effort", None):
        rescue_options = dict(rescue_options or {}, effort=args.vlm_effort)
    try:
        report = evaluate(benchmark, None if args.tier == "full_online" else source, task, seeds, split=args.split,
                          tier=args.tier, form=form or "freeform", vlm=vlm, rescue_options=rescue_options)
    finally:
        benchmark.close()
    if args.json:
        rows = [{k: v for k, v in r.items() if k != "diagnostics"} for r in report["episodes"]]
        print(json.dumps(dict(report, episodes=rows, benchmark=name), indent=2, default=str))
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
    return 0


def cmd_evolve(args):
    benchmark = _benchmark(args, args.benchmark)
    initial = None
    if args.initial:
        with open(args.initial, encoding="utf-8") as f:
            initial = f.read()
    try:
        loop = EvolutionLoop(benchmark, args.task, _vlm(args), seeds=_seeds(args.seeds) if args.seeds else None,
                             rounds=args.rounds, form=args.form or "freeform", out=args.out, start=args.start,
                             gate=SelectionGate(args.max_regressions, ungated=args.ungated),
                             effort=getattr(args, "vlm_effort", None), log=print)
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

    def common(p):
        p.add_argument("--benchmark", help="a registered benchmark (xharness list)")
        p.add_argument("--task")
        p.add_argument("--form", help="freeform (default), coro, rules, bt, pddl or rekep")
        p.add_argument("--seeds", help="seeds, e.g. 1000,1001 or 1000-1004 (default: all seeds of the split)")
        p.add_argument("--policy", help="the base policy: 'mock', 'none', or the address of a policy server")
        p.add_argument("--option", action="append", metavar="KEY=VALUE",
                       help="a benchmark option, e.g. condition=swap for libero (repeatable)")
        p.add_argument("--vlm-provider", help="openai, local, anthropic, gemini, vertex (default: by the model "
                       "id), or scripted")
        p.add_argument("--vlm-model", help="the model id (default: XHARNESS_VLM_MODEL); with --vlm-provider "
                       "scripted, a JSON file with a list of replies")
        p.add_argument("--vlm-effort", help="reasoning/thinking effort (e.g. low, medium, high; default: "
                       "XHARNESS_VLM_EFFORT)")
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
    p.set_defaults(fn=cmd_evolve)

    p = sub.add_parser("freeze", help="score a program on training seeds and record it in FROZEN.json")
    p.add_argument("--program", required=True)
    common(p)
    p.add_argument("--author", default="hand-written", help="who wrote it (a person, or a model's name)")
    p.set_defaults(fn=cmd_freeze)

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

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

"""Unified CLI for X-Harness: module registry discovery, closed-loop evaluation, evolution, policy serving, and routing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_all_selftests() -> dict[str, int]:
    from x_harness.compiler import progress_tiebreak, router, rules
    from x_harness.primitives import (
        active_geometry,
        inhand_geometry,
        micro_search,
        obb_motion,
        runtime_ext,
        turn_recovery,
    )
    from x_harness.skill_bank import base_bank, skill_bank
    import x_harness as xh

    suites = [
        ("compiler.router", router.selftest),
        ("compiler.rules", rules.selftest),
        ("compiler.progress_tiebreak", progress_tiebreak.selftest),
        ("primitives.active_geometry", active_geometry.selftest),
        ("primitives.obb_motion", obb_motion.selftest),
        ("primitives.inhand_geometry", inhand_geometry.selftest),
        ("primitives.micro_search", micro_search.selftest),
        ("primitives.runtime_ext", runtime_ext.selftest),
        ("primitives.turn_recovery", turn_recovery.selftest),
        ("skill_bank.base_bank", base_bank.selftest),
        ("skill_bank.skill_bank", skill_bank.selftest),
    ]
    results: dict[str, int] = {}
    for name, fn in suites:
        rc = fn()
        results[name] = 0 if rc is None else int(rc)
        if results[name] != 0:
            raise RuntimeError(f"Self-test failed: {name} (exit {results[name]})")

    # Quick smoke check of the 6 core research registries & MockTabletopEnv pipeline
    summary = xh.run_episodes(benchmark="mock", task="pick_cube", seeds=[0, 1])
    if summary.episodes != 2:
        raise RuntimeError("Core pipeline self-test failed")
    results["core.pipeline_smoke"] = 0
    return results


def _cmd_list(as_json: bool = False) -> int:
    import x_harness as xh

    payload = {
        "policies": xh.list_policies(),
        "tools": sorted(xh.get_registered_tool_names()),
        "representations": xh.list_representations(),
        "agents": xh.list_agents(),
        "optimizers": xh.list_optimizers(),
        "routers": xh.list_routers(),
        "benchmarks": xh.list_benchmarks(),
    }
    if as_json:
        print(json.dumps(payload, indent=2))
        return 0
    print("=== Registered X-Harness Research Components ===")
    print("Policies (pi)        :", ", ".join(p["name"] for p in payload["policies"]))
    print("Embodied Tools (T)   :", ", ".join(payload["tools"]))
    print("Structures (X)       :", ", ".join(r["name"] for r in payload["representations"]))
    print("Optimizers (E)       :", ", ".join(o["name"] for o in payload["optimizers"]))
    print("Routers (G)          :", ", ".join(g["name"] for g in payload["routers"]))
    print("Benchmarks (B)       :")
    for b in payload["benchmarks"]:
        status = "ready" if b["installed"] else f"missing {','.join(b['missing_packages'])}"
        print(f"  - {b['name']:10s} ({b['display_name']}) [{status}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selftest", action="store_true", help="Run all offline X-Harness module & core SDK self-tests")
    sub = p.add_subparsers(dest="command")

    l_sub = sub.add_parser("list", help="List all registered policies, tools, representations X, optimizers, routers, and benchmarks")
    l_sub.add_argument("--json", action="store_true")

    b_sub = sub.add_parser("benchmarks", help="List supported X-Harness benchmark packages and installation status")
    b_sub.add_argument("--json", action="store_true")

    run_sub = sub.add_parser("run", help="Run closed-loop episodes on a benchmark task")
    run_sub.add_argument("--benchmark", default="mock")
    run_sub.add_argument("--task", default="pick_cube")
    run_sub.add_argument("--policy", default="mock_reaching")
    run_sub.add_argument("--agent", default="native_policy", help="Agent name (e.g., native_policy, online_vlm)")
    run_sub.add_argument("--episodes", type=int, default=3)

    ev_sub = sub.add_parser("evolve", help="Run offline residual self-improvement demo on development seeds")
    ev_sub.add_argument("--benchmark", default="mock")
    ev_sub.add_argument("--task", default="button_unmask_swap")
    ev_sub.add_argument("--rounds", type=int, default=1)

    sp_sub = sub.add_parser("serve-policy", help="Serve any registered BasePolicy over HTTP (POST /act, GET /health)")
    sp_sub.add_argument("--policy", default="mock_reaching")
    sp_sub.add_argument("--host", default="127.0.0.1")
    sp_sub.add_argument("--port", type=int, default=8000)

    r_sub = sub.add_parser("route", help="Run the 3-way X-Adaptive runtime gate on a cells manifest")
    r_sub.add_argument("--manifest", type=Path, required=True)
    r_sub.add_argument("--out", type=Path, default=Path("runs/router_out"))
    r_sub.add_argument("--tau", type=float, default=0.90)
    r_sub.add_argument("--stage1", action="store_true")

    args = p.parse_args(argv)
    if args.selftest:
        res = run_all_selftests()
        print(json.dumps({"status": "ok", "suites": res}, indent=2))
        return 0
    if args.command == "list":
        return _cmd_list(as_json=args.json)
    if args.command == "benchmarks":
        import x_harness as xh

        benches = xh.list_benchmarks()
        if args.json:
            print(json.dumps({"benchmarks": [b["name"] for b in benches], "details": benches}, indent=2))
        else:
            for b in benches:
                print(f"{b['name']:10s} - {b['display_name']} ({'installed' if b['installed'] else 'not installed'})")
        return 0
    if args.command == "run":
        import x_harness as xh

        summary = xh.run_episodes(
            benchmark=args.benchmark,
            task=args.task,
            policy=args.policy,
            agent=args.agent,
            seeds=list(range(args.episodes)),
        )
        print(json.dumps(summary.to_dict(), indent=2))
        return 0
    if args.command == "evolve":
        import importlib.util

        ex_path = ROOT / "examples" / "03_research_new_x_and_evolve.py"
        spec = importlib.util.spec_from_file_location("_xh_evolve_demo", ex_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return int(mod.main())
    if args.command == "serve-policy":
        import x_harness as xh

        print(f"Serving policy {args.policy!r} at http://{args.host}:{args.port} ...")
        xh.serve_policy_http(args.policy, host=args.host, port=args.port, background=False)
        return 0
    if args.command == "route":
        from x_harness.compiler import router

        argv_r = ["--manifest", str(args.manifest), "--out", str(args.out), "--tau", str(args.tau)]
        if args.stage1:
            argv_r.append("--stage1")
        return router.main(argv_r)

    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

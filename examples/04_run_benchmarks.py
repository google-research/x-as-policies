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

"""Example 04 — Multi-Benchmark Environment Doctor & Unified Simulator Launcher.

Inspect installation status, robot embodiments, camera frames, and example tasks across
all 9 registered environments (`mock` + 8 real physics benchmarks), or launch episodes
on any installed simulator!

Usage::

    # 1. Inspect all benchmarks & dependency status
    python3 examples/04_run_benchmarks.py --doctor

    # 2. Run episodes on the built-in 3D simulator (or any installed benchmark)
    python3 examples/04_run_benchmarks.py --benchmark mock --task pick_cube --episodes 4
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import x_harness as xh


def print_doctor_table() -> None:
    rows = xh.list_benchmarks()
    print("=" * 96)
    print(" X-Harness Benchmark Environment Doctor (`mock` + 8 Embodied Manipulation Suites)")
    print("=" * 96)
    for info in rows:
        badge = "READY" if info["installed"] else "MISSING DEPS"
        print(f"[{badge:12s}] {info['name']:11s} | {info['display_name']} ({info['simulator_engine']})")
        print(f"               Embodiment : {info['embodiment']}")
        print(f"               Example IDs: {', '.join(info['example_tasks'][:3])}")
        if not info["installed"]:
            print(f"               Install    : {info['install_hint']}  (missing: {', '.join(info['missing_packages'])})")
        print("-" * 96)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--doctor", action="store_true", help="Check simulator dependencies and print setup guide")
    parser.add_argument("--benchmark", default="mock", help="Benchmark name (e.g., mock, maniskill, libero, robocasa)")
    parser.add_argument("--task", default="", help="Task ID (defaults to the benchmark's first example task)")
    parser.add_argument("--policy", default="mock_reaching", help="Registered policy name or 'http' / 'websocket'")
    parser.add_argument("--policy-url", default="", help="Optional HTTP/WebSocket URL when --policy is http/websocket")
    parser.add_argument("--episodes", type=int, default=3, help="Number of evaluation episodes")
    args = parser.parse_args(argv)

    if args.doctor:
        print_doctor_table()
        return 0

    info = xh.check_benchmark_env(args.benchmark)
    if not info["installed"]:
        print(f"[Environment Doctor] Simulator '{args.benchmark}' ({info['display_name']}) is not installed yet.")
        print(f"  Missing Python packages : {', '.join(info['missing_packages'])}")
        print(f"  One-line setup hint     : {info['install_hint']}")
        print("  See `docs/benchmarks.md` for full camera, action-frame, and asset instructions.")
        return 0

    policy = (
        xh.make_policy(args.policy, url=args.policy_url)
        if args.policy_url
        else xh.make_policy(args.policy)
    )
    bench = xh.make_benchmark(args.benchmark)
    task = args.task or bench.list_tasks()[0]
    seeds = list(range(args.episodes))
    summary = xh.run_episodes(benchmark=bench, task=task, policy=policy, seeds=seeds)
    print(summary.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

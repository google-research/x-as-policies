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

"""Paired statistics of the benchmark evaluation protocol §6 from a yx_final.py JSON (pairs_seed7).

For each pair A:B: the difference of the task-mean success rates over paired episodes (percentage points),
a paired bootstrap 95% CI (10,000 resamples, episodes resampled within each task), and the per-task sign
test (tasks where A > B vs A < B, ties dropped, two-sided exact). Within a task each paired episode
contributes +1 (A only), -1 (B only) or 0, so resampling episodes is a multinomial draw on those counts.

With --suites, each pair is also reported per RoboMME suite (4 tasks each; the sign test then has at most
4 tasks and cannot go below p = 0.125).

Each (pair, subset) draws from its own random stream (label_rng), so its CI does not depend on the order of
the pairs, on the other pairs' data or on --suites.

Usage: python scripts/pair_bootstrap.py final_<ts>.json [--resamples 10000] [--seed 0] [--md out.md] [--suites]
"""
import argparse
import json
import zlib
from math import comb

import numpy as np

SUITES = {
    "Counting": ["BinFill", "PickXtimes", "SwingXtimes", "StopCube"],
    "Persistent": ["ButtonUnmask", "VideoUnmask", "VideoUnmaskSwap", "ButtonUnmaskSwap"],
    "Referential": ["PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder"],
    "Behavior": ["MoveCube", "InsertPeg", "PatternLock", "RouteStick"],
}


def sign_test(wins, losses):
    n = wins + losses
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)


def label_rng(seed, label):
    """A random stream determined by (seed, label) alone."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(zlib.crc32(label.encode()),)))


def pair_stats(tasks, resamples, rng):
    """tasks: [{"task", "pairs", "a", "b", "a_only", "b_only"}, ...] -> dict of statistics.

    yx_final.py appends a pooled "ALL" row to each pair's task list; it is not a task and is dropped.
    """
    tasks = [t for t in tasks if t["pairs"] and t.get("task") != "ALL"]
    diff = np.mean([(t["a_only"] - t["b_only"]) / t["pairs"] for t in tasks]) * 100
    draws = np.zeros(resamples)
    for t in tasks:
        n = t["pairs"]
        p = np.array([t["a_only"], t["b_only"], n - t["a_only"] - t["b_only"]]) / n
        k = rng.multinomial(n, p, size=resamples)
        draws += (k[:, 0] - k[:, 1]) / n
    draws = draws / len(tasks) * 100
    lo, hi = np.percentile(draws, [2.5, 97.5])
    wins = sum(t["a"] > t["b"] for t in tasks)
    losses = sum(t["a"] < t["b"] for t in tasks)
    return {"tasks": len(tasks), "pairs": sum(t["pairs"] for t in tasks), "diff_pp": round(float(diff), 2),
            "ci95": [round(float(lo), 2), round(float(hi), 2)], "task_wins": wins, "task_losses": losses,
            "p_sign": round(sign_test(wins, losses), 4)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("final_json")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--md", default=None)
    p.add_argument("--suites", action="store_true")
    a = p.parse_args(argv)
    pairs = json.load(open(a.final_json))["pairs_seed7"]
    pairs = pairs.items() if isinstance(pairs, dict) else pairs
    lines = ["| A:B | subset | tasks | pairs | A − B (pp) | 95% CI | tasks A>B / A<B | sign p |",
             "|---|---|---|---|---|---|---|---|"]
    out = {}
    for name, tasks in pairs:
        subsets = [("all", tasks)]
        if a.suites:
            subsets += [(suite, [t for t in tasks if t.get("task") in members]) for suite, members in SUITES.items()]
        for subset, rows in subsets:
            if not any(r["pairs"] and r.get("task") != "ALL" for r in rows):
                continue
            s = out[name if subset == "all" else f"{name}/{subset}"] = pair_stats(
                rows, a.resamples, label_rng(a.seed, f"{name}/{subset}"))
            lines.append(f"| {name} | {subset} | {s['tasks']} | {s['pairs']} | {s['diff_pp']:+.2f} "
                         f"| [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] | {s['task_wins']}/{s['task_losses']} | {s['p_sign']} |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    return out


if __name__ == "__main__":
    main()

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
"""Paired statistics for comparing two harness designs on the same episodes.

Two designs A and B are run on the same tasks and seeds. Within a task each paired episode contributes +1 (only A
succeeds), -1 (only B succeeds) or 0. The reported difference is the mean over tasks of the per-task difference of
success rates, in percentage points. Its 95% confidence interval is a two-level paired bootstrap: tasks are kept,
and the paired episodes are resampled within each task (a multinomial draw on the three counts). The sign test
counts the tasks where A beats B against the tasks where B beats A (ties dropped, two-sided, exact). holm() adjusts
a family of p-values for multiple comparisons.

A task row is {"task", "pairs", "a", "b", "a_only", "b_only"}: the number of paired episodes, the successes of A
and of B, and the discordant counts. pairs_from_records builds the rows from per-episode successes.

    python -m x_harness.core.stats pairs.json [--groups groups.json] [--md out.md]

pairs.json is {"A:B": [task rows]}; groups.json maps a group name to task names and adds one row per group.
"""
import argparse
import json
import zlib
from math import comb

import numpy as np


def sign_test(wins, losses):
    """Two-sided exact sign test p-value for `wins` against `losses` (ties left out)."""
    n = wins + losses
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)


def label_rng(seed, label):
    """A random stream determined by (seed, label) alone, so one comparison's interval does not depend on which
    other comparisons are computed, or in what order."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(zlib.crc32(label.encode()),)))


def pair_stats(tasks, resamples=10000, rng=None):
    """Statistics of one comparison from its task rows (rows named "ALL" and rows without pairs are dropped)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    tasks = [t for t in tasks if t["pairs"] and t.get("task") != "ALL"]
    if not tasks:
        raise ValueError("no task with paired episodes")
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


def pairs_from_records(a, b):
    """Task rows from two results {task: {seed: success}} of the same episodes; only episodes both have are paired."""
    rows = []
    for task in sorted(set(a) & set(b)):
        seeds = sorted(set(a[task]) & set(b[task]), key=str)
        sa, sb = [bool(a[task][s]) for s in seeds], [bool(b[task][s]) for s in seeds]
        rows.append({"task": task, "pairs": len(seeds), "a": sum(sa), "b": sum(sb),
                     "a_only": sum(x and not y for x, y in zip(sa, sb)),
                     "b_only": sum(y and not x for x, y in zip(sa, sb))})
    return rows


def holm(p_values, alpha=0.05):
    """Holm's step-down correction: [(adjusted p, significant at alpha)] in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return [(round(p, 6), p <= alpha) for p in adjusted]


def paired_table(pairs, groups=None, resamples=10000, seed=0):
    """{"A:B": stats, "A:B/<group>": stats, ...} for comparisons {"A:B": [task rows]} and groups {name: [tasks]}.
    Raises ValueError if two rows would have the same output key."""
    items = pairs.items() if isinstance(pairs, dict) else pairs
    out = {}
    for name, tasks in items:
        subsets = [(name, tasks)]
        if groups:
            subsets += [(f"{name}/{g}", [t for t in tasks if t.get("task") in members])
                        for g, members in groups.items()]
        for key, rows in subsets:
            if not any(r["pairs"] and r.get("task") != "ALL" for r in rows):
                continue
            if key in out:
                raise ValueError(f"duplicate comparison key: {key!r}")
            label = f"{name}/all" if key == name else key
            out[key] = pair_stats(rows, resamples, label_rng(seed, label))
    return out


def markdown(table):
    lines = ["| A:B | subset | tasks | pairs | A - B (pp) | 95% CI | tasks A>B / A<B | sign p |",
             "|---|---|---|---|---|---|---|---|"]
    for key, s in table.items():
        name, _, subset = key.partition("/")
        if subset == "all":
            subset = "all (group)"
        lines.append(f"| {name} | {subset or 'all'} | {s['tasks']} | {s['pairs']} | {s['diff_pp']:+.2f} "
                     f"| [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] | {s['task_wins']}/{s['task_losses']} "
                     f"| {s['p_sign']} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pairs_json")
    p.add_argument("--groups", help="JSON file {group: [task, ...]}")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--md", help="also write the table to this file")
    a = p.parse_args(argv)
    with open(a.pairs_json) as f:
        pairs = json.load(f)
    groups = None
    if a.groups:
        with open(a.groups) as f:
            groups = json.load(f)
    table = paired_table(pairs, groups, a.resamples, a.seed)
    text = markdown(table)
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text + "\n")
    return table


if __name__ == "__main__":
    main()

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

"""Pool RoboMME results per arm, task and policy seed, and pair arms episode by episode.

Each --arm NAME=GLOB reads one kind of file:
  - run_official_eval_subset.py reports (seed from their args; "error" episodes are errors),
  - main.py summary.json files (seed from each episode; only finished runs count, plus interrupted
    runs listed in <output_dir>/partial_runs.jsonl (pack_enqueue.py convert); merged by episode
    so that chunked runs add up; candidate_error, a tracker that raised, is a failure; other
    statuses besides success/failure are errors),
  - run_direct_eval.py reports (no policy seed, shown as "-"; infra_error episodes are errors).
Files are read oldest first (by mtime) and the first result of an episode stands (protocol §5.1
reruns only infra errors): an error is replaced by a later result, and a later result of an episode
that already has one, a duplicate from a split or an overlapping run, is ignored and listed in the
notes. A report is rewritten after every episode, so its mtime is when its last episode finished;
for the direct-action duplicates of the final test run, the copy in the newer file was among its
report's last two episodes and finished after the other copy, so mtime order was finishing order
(the benchmark evaluation protocol, change log 2026-09-26). Errors are listed and left out of every count. A task's rate pools its seeds; an arm's average is the
mean over tasks, as in the RoboMME tables. --pair A:B pairs episodes with the same task, seed and id
and reports the discordant counts with a two-sided exact McNemar p-value.
An arm may read several globs joined with "|", and "@7" (or "@0,7") keeps only those policy seeds;
dropped seeds are listed in the notes.

Usage: python scripts/aggregate_test.py --arm 'pi05=runs/w1/test_official_pi05/official_*.json'
       --arm 'I0b=runs/w1/test_harness/I0b/*/summary.json' --pair I0b:pi05
       [--published published.json] [--json out.json]
--published is {"ARM": {"TASK": percent}}; printed next to the arm's rates.
"""
import argparse
import glob
import json
from math import comb
from pathlib import Path


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def partial_runs(path):
    """Interrupted main.py runs whose recorded episodes count: listed in <output_dir>/partial_runs.jsonl
    by scripts/cluster/pack_enqueue.py convert, which queued their other episodes as chunks."""
    listing = Path(path).parent.parent / "partial_runs.jsonl"
    if not listing.exists():
        return set()
    return {Path(json.loads(line)["summary"]).resolve() for line in listing.read_text().splitlines() if line.strip()}


def record(episodes, e, v):
    """The first result of an episode stands; an error stands only until a result arrives.
    Returns True when v is a result dropped as a duplicate."""
    if episodes.get(e, "error") == "error":
        episodes[e] = v
        return False
    return v != "error"


def load(pattern, seeds=None):
    """{task: {seed: {episode: True | False | "error"}}} and notes on skipped files.
    pattern may join several globs with "|"; seeds, if given, keeps only those policy seeds."""
    out, notes, harness = {}, [], {}
    paths = {p for g in pattern.split("|") for p in glob.glob(g)}
    for path in sorted(paths, key=lambda p: Path(p).stat().st_mtime):
        report = json.loads(Path(path).read_text())
        if "episode_results" in report:
            harness.setdefault(report["task"], []).append((path, report))
        elif "settings" in report:
            task = report["settings"]["task"]
            episodes = out.setdefault(task, {}).setdefault("-", {})
            for e, r in report["results"].items():
                if record(episodes, int(e), "error" if r["status"] == "infra_error" else bool(r["success"])):
                    notes.append(f"{task} ep {e}: later result in {path} ignored (first result stands)")
        else:
            for task, results in report["results"].items():
                seed = str(report["args"]["seed"])
                episodes = out.setdefault(task, {}).setdefault(seed, {})
                for e, v in results.items():
                    if record(episodes, int(e), v):
                        notes.append(f"{task} seed {seed} ep {e}: later result in {path} ignored (first result stands)")
    for task, runs in harness.items():
        for path, s in runs:  # oldest first, so the first run of an episode and seed stands
            if Path(path).resolve() in partial_runs(path):
                notes.append(f"{task}: {len(s['episode_results'])} episodes from interrupted run {path}")
            elif s.get("status") not in ("completed", "completed_with_invalid"):
                notes.append(f"{task}: skipped {path} (status {s.get('status')}, {len(s['episode_results'])} episodes)")
                continue
            for r in s["episode_results"]:
                episodes = out.setdefault(task, {}).setdefault(str(r["policy_seed"]), {})
                # A tracker that raises has failed the episode itself (protocol §5.1), unlike infra errors.
                if record(episodes, r["episode_id"],
                          r["success"] if r["status"] in ("success", "failure", "candidate_error") else "error"):
                    notes.append(f"{task} seed {r['policy_seed']} ep {r['episode_id']}: later result in {path} "
                                 "ignored (first result stands)")
                if r["status"] == "candidate_error":
                    notes.append(f"{task} seed {r['policy_seed']} ep {r['episode_id']}: candidate_error scored 0 "
                                 f"({str(r.get('termination_reason'))[:120]})")
    if seeds is not None:
        for task in list(out):
            dropped = {s: len(eps) for s, eps in out[task].items() if s not in seeds}
            if dropped:
                notes.append(f"{task}: left out seeds {dropped} (episodes per seed)")
            out[task] = {s: eps for s, eps in out[task].items() if s in seeds}
            if not out[task]:
                del out[task]
    return out, notes


def arm_rows(data, published):
    rows = []
    for task in sorted(data):
        per_seed = {seed: (sum(v is True for v in eps.values()), sum(v != "error" for v in eps.values()))
                    for seed, eps in sorted(data[task].items())}
        s, n = sum(x for x, _ in per_seed.values()), sum(y for _, y in per_seed.values())
        errors = {seed: sorted(e for e, v in eps.items() if v == "error") for seed, eps in data[task].items()}
        rows.append({"task": task, "per_seed": per_seed, "successes": s, "n": n,
                     "pct": round(100 * s / n, 2) if n else None, "published_pct": published.get(task),
                     "errors": {k: v for k, v in errors.items() if v}})
    return rows


def pair(a, b):
    rows, tot = [], [0, 0, 0, 0, 0]
    for task in sorted(set(a) & set(b)):
        pairs = [(a[task][seed][e], b[task][seed][e]) for seed in sorted(set(a[task]) & set(b[task]))
                 for e in sorted(set(a[task][seed]) & set(b[task][seed]))
                 if "error" not in (a[task][seed][e], b[task][seed][e])]
        x, y = sum(p for p, _ in pairs), sum(q for _, q in pairs)
        only_a, only_b = sum(p and not q for p, q in pairs), sum(q and not p for p, q in pairs)
        rows.append({"task": task, "pairs": len(pairs), "a": x, "b": y, "a_only": only_a, "b_only": only_b,
                     "p_mcnemar": round(mcnemar_exact(only_a, only_b), 4)})
        tot = [t + v for t, v in zip(tot, (len(pairs), x, y, only_a, only_b))]
    rows.append({"task": "ALL", "pairs": tot[0], "a": tot[1], "b": tot[2], "a_only": tot[3], "b_only": tot[4],
                 "p_mcnemar": round(mcnemar_exact(tot[3], tot[4]), 4)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, help="NAME=GLOB[|GLOB...][@SEED,SEED...]")
    p.add_argument("--pair", action="append", default=[], help="A:B")
    p.add_argument("--published")
    p.add_argument("--json")
    a = p.parse_args()
    published = json.loads(Path(a.published).read_text()) if a.published else {}
    arms, report = {}, {"arms": {}, "pairs": {}, "notes": {}}
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        pattern, _, seeds = rest.partition("@")
        arms[name], report["notes"][name] = load(pattern, set(seeds.split(",")) if seeds else None)
        rows = arm_rows(arms[name], published.get(name, {}))
        pcts = [r["pct"] for r in rows if r["pct"] is not None]
        report["arms"][name] = {"rows": rows, "tasks": len(pcts), "avg_pct": round(sum(pcts) / len(pcts), 2) if pcts else None}
        print(f"## {name}  ({len(pcts)} tasks, average {report['arms'][name]['avg_pct']}%)")
        for r in rows:
            seeds = " ".join(f"s{k}:{x}/{n}" for k, (x, n) in r["per_seed"].items())
            print(f"{r['task']:18s} {r['successes']:4d}/{r['n']:<4d} {r['pct'] if r['pct'] is not None else '-':>6}%  [{seeds}]"
                  + (f"  paper {r['published_pct']}%" if r["published_pct"] is not None else "")
                  + (f"  errors {r['errors']}" if r["errors"] else ""))
        for note in report["notes"][name]:
            print("note:", note)
    for spec in a.pair:
        x, y = spec.split(":")
        report["pairs"][spec] = rows = pair(arms[x], arms[y])
        print(f"## {x} vs {y} (paired by task, seed, episode)")
        for r in rows:
            print(f"{r['task']:18s} n={r['pairs']:4d}  {x} {r['a']:4d}  {y} {r['b']:4d}  discordant {r['a_only']}/{r['b_only']}"
                  f"  p={r['p_mcnemar']}")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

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
"""Render the documentation's paper tables from results/paper_tables.json, so numbers are never typed twice.

    python scripts/render_tables.py              # print the blocks
    python scripts/render_tables.py --write      # rewrite blocks across README.md, docs/benchmarks.md, docs/results.md
    python scripts/render_tables.py --check      # exit 1 when any rendered block differs from its source

Each block sits between <!-- NAME:begin --> and <!-- NAME:end --> in its target document:
  scale      -> README.md
  benchmarks -> docs/benchmarks.md
  table1     -> docs/results.md
  table2     -> docs/results.md
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "paper_tables.json"
README = ROOT / "README.md"
BLOCKS = ("scale", "benchmarks", "table1", "table2")
TARGETS = {
    "scale": ROOT / "README.md",
    "benchmarks": ROOT / "docs" / "benchmarks.md",
    "table1": ROOT / "docs" / "results.md",
    "table2": ROOT / "docs" / "results.md",
}


def num(value):
    return "–" if value is None else f"{value:.1f}"


def gain(value):
    return "–" if value is None else (f"+{value:.1f}" if value >= 0 else f"−{abs(value):.1f}")


def cell(row, key, mark=None):
    text = num(row[key]) + (mark or "")
    return f"**{text}**" if row["best"] == key else text


def render_scale(data):
    s = data["scale"]
    return (f"{s['rollouts']} rollouts · {s['settings']} settings · {s['benchmarks']} simulation benchmarks · "
            f"{s['tasks']} tasks · {s['cloud_vlms']} cloud VLMs and {s['local_vlms']} local ones · "
            f"{s['policy_checkpoints']} VLA / WAM checkpoints")


def render_table1(data):
    t = data["table1"]
    lines = ["| | Observed problem | Tested alternatives | Conditional harness choice | Measured effect |",
             "|---|---|---|---|---|"]
    group = None
    for row in t["rows"]:
        if row["group"] != group:
            group = row["group"]
            lines.append(f"| | *{group}* | | | |")
        lines.append(f"| **{row['id']}** | {row['problem']} | {row['alternatives']} | {row['choice']} | "
                     f"{row['effect']} |")
    return "\n".join(lines + ["", t["caption"]])


def render_table2(data):
    t = data["table2"]
    lines = [f"*{t['top_title']}*", "",
             "| Benchmark (tasks) | What it tests | VLA | VLA alone: Official | VLA alone: Rerun | Flash | Sonnet | "
             "Opus | Gain |", "|---|---|---|---|---|---|---|---|---|"]
    for row in t["top"]:
        official = num(row["official"]) + (row["official_mark"] or "") if row["official"] is not None else "–"
        lines.append(f"| {row['benchmark']} | {row['tests']} | {row['vla']}{row['vla_mark'] or ''} | {official} | "
                     f"{num(row['rerun'])} | {cell(row, 'flash')} | {cell(row, 'sonnet')} | {cell(row, 'opus')} | "
                     f"{gain(row['gain'])} |")
    lines += ["", f"*{t['bottom_title']}*", "",
              "| Setting | What it tests | VLA | VLA alone: Official | Offline | Semi-online | Full-online | Gain |",
              "|---|---|---|---|---|---|---|---|"]
    for row in t["bottom"]:
        lines.append(f"| {row['setting']} | {row['tests']} | {row['vla']}{row['vla_mark']} | {num(row['official'])} | "
                     f"{cell(row, 'offline')} | {cell(row, 'semi_online', row['semi_online_mark'])} | "
                     f"{cell(row, 'full_online')} | {gain(row['gain'])} |")
    lines += ["", t["caption"], ""] + [f"{mark} {text}" + "  " for mark, text in t["footnotes"].items()]
    lines[-1] = lines[-1].rstrip()
    return "\n".join(lines)


def render_benchmarks(data=None):
    """The benchmark table, from the specs the code itself uses (xharness list prints the same)."""
    sys.path.insert(0, str(ROOT))
    from x_harness.benchmarks import list_specs
    lines = ["| Benchmark | Robot | Simulator | Tasks here / in the paper | Train / test seeds | Status |",
             "|---|---|---|---|---|---|"]
    for s in list_specs():
        paper = str(s.paper_tasks) if s.paper_tasks else "–"
        seeds = f"{len(s.train_seeds)} / {len(s.test_seeds)}" if s.train_seeds or s.test_seeds else "by recording"
        lines.append(f"| `{s.name}` {s.display_name} | {s.robot} | {s.engine} | {s.shipped_tasks} / {paper} | "
                     f"{seeds} | {s.status} |")
    return "\n".join(lines)


RENDER = {"scale": render_scale, "benchmarks": render_benchmarks, "table1": render_table1, "table2": render_table2}


def blocks(data=None):
    data = data or json.loads(DATA.read_text(encoding="utf-8"))
    return {name: RENDER[name](data) for name in BLOCKS}


def split(text, name):
    """(before, block, after) of document text around a block's markers."""
    begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError(f"document needs exactly one {begin} and one {end}")
    head, rest = text.split(begin)
    block, tail = rest.split(end)
    return head + begin, block.strip("\n"), end + tail


def main(argv):
    rendered = blocks()
    if not argv:
        for name in BLOCKS:
            print(f"<!-- {name}:begin -->\n{rendered[name]}\n<!-- {name}:end -->\n")
        return 0
    texts = {path: path.read_text(encoding="utf-8") for path in set(TARGETS.values())}
    stale = []
    for name in BLOCKS:
        path = TARGETS[name]
        head, block, tail = split(texts[path], name)
        if block != rendered[name]:
            stale.append(name)
            texts[path] = f"{head}\n{rendered[name]}\n{tail}"
    if argv[0] == "--write":
        for path, text in texts.items():
            path.write_text(text, encoding="utf-8")
        print("tables: " + (f"rewrote {stale}" if stale else "already current"))
        return 0
    if argv[0] == "--check":
        print("tables: " + (f"blocks differ from source: {stale}" if stale else "current"))
        return 1 if stale else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

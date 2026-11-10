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

"""Evaluation ledger rendered from stored reports, so every success count the search agent
sees comes from rollout records rather than from its own notes."""
import json
import re
from pathlib import Path

from avo_vla.evolution.evaluation import summarize

NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%|(?<![\w./])\d+/\d+(?![\w/])")


def _pct(successes, valid):
    return f"{100 * successes / valid:.1f}%" if valid else "n/a"


def _span(values):
    values = sorted(values)
    if len(values) > 2 and values == list(range(values[0], values[-1] + 1)):
        return f"{values[0]}-{values[-1]}"
    return ",".join(map(str, values))


def ledger_entries(root):
    """(time, line) per evaluation report, offline score and comparison verdict, oldest first."""
    entries = []
    for meta_path in Path(root).glob("candidates/*/candidate.json"):
        meta = json.loads(meta_path.read_text())
        cid, hypothesis = meta["id"], (meta.get("hypothesis") or "")[:100]
        for report_path in meta_path.parent.glob("evaluation_*.json"):
            report = json.loads(report_path.read_text())
            records, protocol = report.get("records", []), report.get("protocol", {})
            expected = len(protocol.get("episodes", [])) * len(protocol.get("seeds", []))
            m = summarize(records, expected or None)
            failed = [[r["episode_id"], r["policy_seed"]] for r in records
                      if r.get("status") in ("success", "failure") and not r.get("success")]
            shown = json.dumps(failed) if len(failed) <= 12 else f"{len(failed)} pairs (use read_trace)"
            line = (f"[eval] {cid} ({meta.get('status')}; parent {meta.get('parent')}) "
                    f"episodes {_span(protocol.get('episodes', []))} x seeds {_span(protocol.get('seeds', []))}: "
                    f"{m['successes']}/{m['valid_episodes']} success ({_pct(m['successes'], m['valid_episodes'])}), "
                    f"{m['errors']} errors, {'complete' if m['complete'] else 'incomplete'}; failed (episode, seed): {shown}; "
                    f"hypothesis: {hypothesis!r}")
            entries.append((report_path.stat().st_mtime, line))
        for report_path in meta_path.parent.glob("offline_*.json"):
            s = json.loads(report_path.read_text())["summary"]
            points = (f"points within 5px {100 * s['point_within_5px']:.1f}% of {s['points_scored']}"
                      if s.get("points_scored") else "no points scored")
            line = (f"[offline] {cid} {s['task']} train episodes {s['episode_ids']} x phases {_span(s['phases'])} "
                    f"({s['decisions']} decisions): phrase {100 * s['phrase_accuracy']:.1f}%, "
                    f"acceptable {100 * s['acceptable_rate']:.1f}%, color/ordinal-free acceptable {100 * s['kind_acceptable_rate']:.1f}%, "
                    f"{points}, {s['errors']} crashed replays; hypothesis: {hypothesis!r}")
            entries.append((report_path.stat().st_mtime, line))
        verdict = meta.get("verdict")
        if verdict and verdict.get("parent_metrics"):
            p, c = verdict["parent_metrics"], verdict["candidate_metrics"]
            line = (f"[compare] {cid} vs parent {meta.get('parent')}: accepted {verdict['accepted']} ({verdict['reason']}); "
                    f"parent {p['successes']}/{p['valid_episodes']} ({_pct(p['successes'], p['valid_episodes'])}), "
                    f"candidate {c['successes']}/{c['valid_episodes']} ({_pct(c['successes'], c['valid_episodes'])}); "
                    f"gains {len(verdict['gains'])}, regressions {len(verdict['regressions'])}, P(better) {verdict['p_better']:.3f}")
            entries.append(((meta_path.parent / "candidate.json").stat().st_mtime, line))
    return sorted(entries)


def evaluation_ledger(root, max_lines=40):
    lines = [line for _, line in ledger_entries(root)]
    if not lines:
        return "No evaluations yet."
    omitted = len(lines) - max_lines
    head = [f"({omitted} earlier entries omitted; use search_experiments)"] if omitted > 0 else []
    return "\n".join(head + lines[-max_lines:])


def unlisted_numbers(text, ledger):
    """Percentages and fractions in agent notes that the ledger does not contain."""
    known = set(NUMBER.findall(ledger))
    return sorted({n for n in NUMBER.findall(text) if n not in known})

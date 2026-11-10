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

"""X-Adaptive 3-way runtime router G*(M, B) over development-split empirical validation.

Per (model, benchmark_unit) cell, selects the first branch that holds on development episodes only:
  1. VLA-P0    SR_dev(VLA-P0) > SR_dev(C(8)), or SR_dev(VLA-P0) == 1.0
  2. C(8)      SR_dev(C(8)) >= tau (default tau = 0.90)
  3. C-Online  otherwise

Benchmarks without a standalone VLA-P0 arm use branches 2 and 3 only.
Stage 1 reads development summaries only and writes `selection.json` before Stage 2 evaluates held-out test records.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SEEDS = list(range(20))
VALID = ("ok", "program_error")
TAU = 0.90
EPS = 1e-9
ARMS = ("VLA-P0", "C(8)", "C-Online")
DEFAULT_MODELS = ("gemini-2.5-flash", "claude-sonnet-4-20250514", "claude-opus-4-20250514")


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sha_text(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def branch(vla, c8, tau=TAU):
    """Select runtime arm from development success rates `vla` and `c8` (`vla` is None when unavailable)."""
    if vla is not None and (vla > c8 + EPS or vla >= 1.0 - EPS):
        return "VLA-P0"
    return "C(8)" if c8 >= tau - EPS else "C-Online"


def episodes(directory, seeds=SEEDS):
    return {s: e for s in seeds if (e := read(Path(directory) / f"s{s}.json")) is not None}


def score(eps, sha=None, where=None, seeds=SEEDS):
    if sha is not None:
        bad = [s for s, e in eps.items() if e.get("status") in VALID and e.get("program_sha256") not in (None, sha)]
        if bad:
            raise ValueError(f"Mismatched program_sha256 at {where}: {bad}")
    valid = [s for s in seeds if s in eps and eps[s]["status"] in VALID]
    succ = sum(eps[s]["status"] == "ok" and bool(eps[s].get("success")) for s in valid)
    return {
        "successes": succ,
        "valid": len(valid),
        "missing": len(seeds) - len(valid),
        "rate": succ / len(valid) if valid else None,
    }


def pool(xs):
    s, v = sum(x["successes"] for x in xs), sum(x["valid"] for x in xs)
    rates = [x["rate"] for x in xs if x["rate"] is not None]
    return {
        "cells": len(xs),
        "successes": s,
        "valid": v,
        "missing": sum(x["missing"] for x in xs),
        "rate": s / v if v else None,
        "mean_cell_rate": sum(rates) / len(rates) if rates else None,
    }


def route_manifest(cells, tau=TAU):
    """Stage 1 (dev-only selection) + Stage 2 (test pooling) over a list of cell records.

    Each cell dict carries:
      {"bench", "family", "model", "unit", "sr_dev_vla" (float|None), "sr_dev_c8" (float),
       "has_vla" (bool, default sr_dev_vla is not None), "no_dev" (optional bool),
       "tests" (optional dict mapping arm -> {"successes", "valid", "missing", "rate"})}
    """
    selection, problems = {}, []
    for c in cells:
        cid = f"{c['bench']}|{c['model']}|{c['unit']}"
        has_vla = bool(c.get("has_vla", c.get("sr_dev_vla") is not None))
        row = {
            "bench": c["bench"],
            "model": c["model"],
            "unit": c["unit"],
            "sr_dev_c8": c.get("sr_dev_c8"),
            "sr_dev_vla": c.get("sr_dev_vla"),
        }
        if c.get("no_dev"):
            row["branch"], row["rule"] = "VLA-P0", "no_dev_fallback"
        elif row["sr_dev_c8"] is None:
            row["branch"], row["rule"] = None, "missing_c8_dev"
            problems.append({"cell": cid, "problem": row["rule"]})
        elif has_vla and row["sr_dev_vla"] is None:
            row["branch"], row["rule"] = None, "missing_vla_dev"
            problems.append({"cell": cid, "problem": row["rule"]})
        else:
            row["branch"] = branch(row["sr_dev_vla"] if has_vla else None, row["sr_dev_c8"], tau=tau)
            row["rule"] = "gate"
        selection[cid] = row

    rows = []
    for c in cells:
        cid = f"{c['bench']}|{c['model']}|{c['unit']}"
        sel = selection[cid]
        if sel["branch"] is None or not c.get("tests"):
            continue
        t = c["tests"]
        arms = [a for a in ARMS if a in t and t[a] is not None and t[a].get("rate") is not None]
        if sel["branch"] not in arms:
            problems.append({"cell": cid, "problem": "selected_arm_test_missing"})
            continue
        best = max(arms, key=lambda a: (t[a]["rate"], t[a]["successes"]))
        rows.append({
            "bench": c["bench"],
            "family": c.get("family", c["bench"]),
            "groups": c.get("groups", ["all"]),
            "model": c["model"],
            "unit": c["unit"],
            "branch": sel["branch"],
            "sr_dev_vla": sel["sr_dev_vla"],
            "sr_dev_c8": sel["sr_dev_c8"],
            "tests": {a: t[a] for a in arms},
            "gate": t[sel["branch"]],
            "oracle": t[best],
            "oracle_arm": best,
        })

    summary = {}
    models = sorted({r["model"] for r in rows})
    for fam in sorted({r["family"] for r in rows}):
        for g in sorted({g for r in rows if r["family"] == fam for g in r["groups"]}):
            mine = [r for r in rows if r["family"] == fam and g in r["groups"]]
            for m in models + ["pooled"]:
                rs = [r for r in mine if m in ("pooled", r["model"])]
                if not rs:
                    continue
                arms = [a for a in ARMS if all(a in r["tests"] for r in rs)]
                summary[f"{fam}|{g}|{m}"] = {
                    **{a: pool([r["tests"][a] for r in rs]) for a in arms},
                    "X-Adaptive": pool([r["gate"] for r in rs]),
                    "oracle": pool([r["oracle"] for r in rs]),
                    "branches": dict(Counter(r["branch"] for r in rs)),
                }
    return selection, rows, summary, problems


def selftest():
    cases = [
        ((1.0, 1.0), "VLA-P0"),
        ((0.5, 0.5), "C-Online"),
        ((0.9, 0.9), "C(8)"),
        ((0.95, 0.9), "VLA-P0"),
        ((None, 0.95), "C(8)"),
        ((None, 0.5), "C-Online"),
        ((0.2, 0.1), "VLA-P0"),
        ((0.0, 0.0), "C-Online"),
        ((0.8, 1.0), "C(8)"),
        ((1.0, 0.4), "VLA-P0"),
    ]
    for (v, c), want in cases:
        got = branch(v, c)
        assert got == want, (v, c, got, want)
    sc = score({0: {"status": "ok", "success": True}, 1: {"status": "program_error"}, 2: {"status": "infra"}})
    assert sc == {"successes": 1, "valid": 2, "missing": 18, "rate": 0.5}, sc
    cells = [
        {
            "bench": "rc",
            "family": "RoboCasa",
            "model": DEFAULT_MODELS[0],
            "unit": "PnPCounterToCab",
            "sr_dev_vla": 0.6,
            "sr_dev_c8": 0.95,
            "tests": {
                "VLA-P0": {"successes": 10, "valid": 20, "missing": 0, "rate": 0.5},
                "C(8)": {"successes": 18, "valid": 20, "missing": 0, "rate": 0.9},
                "C-Online": {"successes": 17, "valid": 20, "missing": 0, "rate": 0.85},
            },
        }
    ]
    sel, rows, summ, probs = route_manifest(cells)
    assert not probs and rows[0]["branch"] == "C(8)" and summ["RoboCasa|all|pooled"]["X-Adaptive"]["rate"] == 0.9
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, help="JSON file containing a list of cell records")
    p.add_argument("--out", type=Path, default=Path("runs/router_out"))
    p.add_argument("--tau", type=float, default=TAU)
    p.add_argument("--stage1", action="store_true", help="Write dev-only selection.json and stop")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args(argv)
    if args.selftest:
        rc = selftest()
        print("router selftest ok")
        return rc
    if not args.manifest:
        p.error("--manifest is required unless --selftest is set")
    cells = json.loads(args.manifest.read_text(encoding="utf-8"))
    sel, rows, summary, problems = route_manifest(cells, tau=args.tau)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(
        json.dumps({"tau": args.tau, "cells": sel, "problems": problems}, indent=2), encoding="utf-8"
    )
    if args.stage1:
        return 0
    (args.out / "gate.json").write_text(
        json.dumps({"tau": args.tau, "rows": rows, "summary": summary, "problems": problems}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

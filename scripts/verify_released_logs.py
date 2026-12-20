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
"""Offline CPU verifier and query tool for released X-Harness rollout logs.

Requires zero simulator installations. Supports both Parquet shards (lazily importing pyarrow with a clear
install hint) and .jsonl.gz / .jsonl / .json logs (pure standard library). Works with either a local
directory (--local-dir) or a Hugging Face dataset repo (--hf-repo or XHARNESS_HF_REPO, lazily importing
huggingface_hub).

Examples:
    # Verify SHA256SUMS.txt / MANIFEST.json and print benchmark summary reconciled against results/paper_tables.json
    python scripts/verify_released_logs.py --local-dir ./x-as-policies --check-integrity --summary

    # Query cell summaries and sample episodes directly from Hugging Face Hub or a local directory
    python scripts/verify_released_logs.py --hf-repo yuxianglai117/x-as-policies \\
        --query --benchmark libero --task libero_10_t1 --model claude-opus-5.5 --limit 10
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_TABLES_PATH = ROOT / "results" / "paper_tables.json"
HF_REPO_ENV = "XHARNESS_HF_REPO"
BENCHMARK_ORDER = ("robomme", "libero", "maniskill", "robotwin", "robocasa", "robodojo", "simpler", "vlabench")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lazy_pyarrow_parquet():
    try:
        import pyarrow.parquet as pq
        return pq
    except ImportError:
        return None


def _lazy_hf_download(repo_id, rel_path, revision=None):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Fetching from --hf-repo requires huggingface_hub (`pip install huggingface_hub`), "
            "or download the dataset locally and pass --local-dir."
        ) from exc
    return Path(hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset", revision=revision))


def _is_not_found_error(exc):
    if isinstance(exc, FileNotFoundError):
        return True
    if type(exc).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError", "LocalEntryNotFoundError"):
        return True
    resp = getattr(exc, "response", None)
    return resp is not None and getattr(resp, "status_code", None) == 404


def _resolve_optional(local_dir, hf_repo, rel_path, revision=None):
    if local_dir:
        p = Path(local_dir) / rel_path
        return p if p.is_file() else None
    if hf_repo:
        try:
            return _lazy_hf_download(hf_repo, rel_path, revision=revision)
        except (RuntimeError, ImportError):
            raise
        except Exception as exc:  # noqa: BLE001
            if _is_not_found_error(exc):
                return None
            raise RuntimeError(
                f"Failed fetching {rel_path!r} from Hugging Face repo {hf_repo!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    return None


def _read_records(path, *, columns=None, limit=None):
    """Read row dicts from .parquet (lazy pyarrow), .jsonl.gz, .jsonl, or .json."""
    name = path.name.lower()
    if name.endswith(".parquet"):
        pq = _lazy_pyarrow_parquet()
        if pq is None:
            raise ImportError(
                f"Reading Parquet file {path.name} requires pyarrow (`pip install pyarrow`). "
                "JSON and .jsonl.gz files work with the Python standard library alone."
            )
        tbl = pq.read_table(path, columns=columns)
        if limit is not None and tbl.num_rows > limit:
            tbl = tbl.slice(0, limit)
        return tbl.to_pylist()
    if name.endswith(".jsonl.gz") or name.endswith(".jsonl"):
        opener = gzip.open if name.endswith(".gz") else open
        rows = []
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
        return rows
    if name.endswith(".json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, list):
            rows = doc
        elif isinstance(doc, dict):
            for key in ("episodes", "cells", "rows", "records"):
                if isinstance(doc.get(key), list):
                    rows = doc[key]
                    break
            else:
                rows = [doc]
        else:
            rows = []
        return rows[:limit] if limit is not None else rows
    raise ValueError(f"Unsupported log file extension: {path}")


def _count_records(path):
    """Fast row count (uses Parquet metadata when pyarrow is available)."""
    name = path.name.lower()
    if name.endswith(".parquet"):
        pq = _lazy_pyarrow_parquet()
        if pq is None:
            return None
        return pq.read_metadata(path).num_rows
    return len(_read_records(path))


def check_integrity(local_dir):
    """Verify SHA256SUMS.txt and/or MANIFEST.json checksums inside local_dir."""
    base = Path(local_dir)
    if not base.is_dir():
        return {"ok": False, "error": f"--local-dir does not exist: {base}", "checked": 0, "failures": []}

    sha_file = base / "SHA256SUMS.txt"
    manifest_file = base / "MANIFEST.json"
    entries = []
    source = None
    if sha_file.is_file():
        source = "SHA256SUMS.txt"
        for line_no, raw in enumerate(sha_file.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                return {"ok": False, "source": source, "error": f"malformed line {line_no}", "checked": 0, "failures": []}
            digest, rel = parts[0], parts[1].lstrip("*").strip()
            entries.append((rel, digest))
    elif manifest_file.is_file():
        source = "MANIFEST.json"
        doc = json.loads(manifest_file.read_text(encoding="utf-8"))
        for item in doc.get("files", []):
            if "rel_path" in item and "sha256" in item:
                entries.append((item["rel_path"], item["sha256"]))
    else:
        return {"ok": False, "error": "neither SHA256SUMS.txt nor MANIFEST.json found", "checked": 0, "failures": []}

    failures = []
    for rel, expected in entries:
        fp = base / rel
        if not fp.is_file():
            failures.append({"rel_path": rel, "error": "missing"})
            continue
        actual = _sha256_file(fp)
        if actual != expected:
            failures.append({"rel_path": rel, "error": "sha256_mismatch", "expected": expected, "actual": actual})

    return {
        "ok": len(failures) == 0 and len(entries) > 0,
        "source": source,
        "checked": len(entries),
        "failure_count": len(failures),
        "failures": failures[:20],
    }


def _discover_episode_files(local_dir, hf_repo, revision=None):
    """Map benchmark -> Path of episode shard (.parquet, .jsonl.gz, .jsonl, or .json)."""
    found = {}
    if local_dir:
        ep_dir = Path(local_dir) / "logs" / "episodes"
        if ep_dir.is_dir():
            for p in sorted(ep_dir.iterdir()):
                if not p.is_file():
                    continue
                low = p.name.lower()
                if not low.startswith("episodes_"):
                    continue
                for ext in (".parquet", ".jsonl.gz", ".jsonl", ".json"):
                    if low.endswith(ext):
                        bm = p.name[len("episodes_"):-len(ext)].lower()
                        # Prefer json/jsonl.gz if pyarrow is absent, else parquet first
                        if bm not in found or (ext == ".parquet" and _lazy_pyarrow_parquet() is not None):
                            found[bm] = p
                        break
    elif hf_repo:
        for bm in BENCHMARK_ORDER:
            p = _resolve_optional(None, hf_repo, f"logs/episodes/episodes_{bm}.parquet", revision=revision)
            if p is not None:
                found[bm] = p
    return found


def build_summary(local_dir, hf_repo, revision=None):
    """Aggregate episodes, cells, programs, and reconcile against results/paper_tables.json."""
    paper_tables = json.loads(PAPER_TABLES_PATH.read_text(encoding="utf-8")) if PAPER_TABLES_PATH.is_file() else {}
    recon_p = _resolve_optional(local_dir, hf_repo, "logs/reconciliation.json", revision=revision)
    recon = json.loads(recon_p.read_text(encoding="utf-8")) if recon_p else None

    cells_json_p = _resolve_optional(local_dir, hf_repo, "logs/cells_summary.json", revision=revision)
    cells_pq_p = _resolve_optional(local_dir, hf_repo, "logs/cells_summary.parquet", revision=revision)
    cells_count = None
    cells_by_bm = Counter()
    if cells_json_p is not None:
        crows = _read_records(cells_json_p)
        cells_count = len(crows)
        for r in crows:
            if r.get("benchmark"):
                cells_by_bm[r["benchmark"]] += 1
    elif cells_pq_p is not None and _lazy_pyarrow_parquet() is not None:
        crows = _read_records(cells_pq_p, columns=["benchmark"])
        cells_count = len(crows)
        for r in crows:
            if r.get("benchmark"):
                cells_by_bm[r["benchmark"]] += 1
    elif recon:
        cells_count = recon.get("staged", {}).get("cells_summary_rows")

    prog_manifest_p = _resolve_optional(local_dir, hf_repo, "programs/manifest.json", revision=revision)
    prog_count = None
    progs_by_bm = {}
    if prog_manifest_p is not None:
        pdoc = json.loads(prog_manifest_p.read_text(encoding="utf-8"))
        prog_count = pdoc.get("count", len(pdoc.get("programs", [])))
        progs_by_bm = pdoc.get("by_benchmark") or dict(Counter(r["benchmark"] for r in pdoc.get("programs", [])))

    ep_files = _discover_episode_files(local_dir, hf_repo, revision=revision)
    ep_by_bm = {}
    ep_source = "episode_files"
    pyarrow_note = None
    total_episodes = 0
    for bm, p in sorted(ep_files.items()):
        cnt = _count_records(p)
        if cnt is None:
            pyarrow_note = (
                "pyarrow is not installed; episode counts below come from logs/reconciliation.json. "
                "Install pyarrow (`pip install pyarrow`) to scan Parquet episode rows directly."
            )
            ep_by_bm = {}
            break
        ep_by_bm[bm] = cnt
        total_episodes += cnt

    if not ep_by_bm and recon:
        ep_source = "reconciliation.json"
        for bm, info in recon.get("by_benchmark", {}).items():
            ep_by_bm[bm] = int(info.get("staged_total_episodes", 0))
        total_episodes = sum(ep_by_bm.values())

    # Reconcile against results/paper_tables.json and logs/reconciliation.json
    scale = paper_tables.get("scale", {})
    recon_total = recon.get("staged", {}).get("total_episode_records") if recon else None
    fig11_cells = recon.get("paper", {}).get("fig11_cells") if recon else None
    cells_ok = None
    if cells_count is not None:
        if fig11_cells is not None:
            cells_ok = cells_count == int(fig11_cells)
        elif scale.get("settings") is not None:
            raw_s = str(scale["settings"]).replace(",", "").strip()
            if raw_s.endswith("+") and raw_s[:-1].isdigit():
                cells_ok = cells_count >= int(raw_s[:-1])
            elif raw_s.isdigit():
                cells_ok = cells_count == int(raw_s)
    reconcil_checks = {
        "paper_scale_settings": scale.get("settings"),
        "paper_fig11_cells": fig11_cells,
        "paper_scale_benchmarks": scale.get("benchmarks"),
        "paper_scale_tasks": scale.get("tasks"),
        "paper_table5_core_rollouts": recon.get("paper", {}).get("table5_conservative_core_rollouts") if recon else None,
        "cells_match_paper_settings": cells_ok,
        "episodes_match_reconciliation": (
            None if (recon_total is None or ep_source != "episode_files") else (total_episodes == recon_total)
        ),
    }

    ordered_bms = [b for b in BENCHMARK_ORDER if b in ep_by_bm or b in cells_by_bm or b in progs_by_bm]
    for b in sorted(set(ep_by_bm) | set(cells_by_bm) | set(progs_by_bm)):
        if b not in ordered_bms:
            ordered_bms.append(b)

    per_benchmark = {}
    for bm in ordered_bms:
        r_bm = (recon or {}).get("by_benchmark", {}).get(bm, {})
        per_benchmark[bm] = {
            "episodes": ep_by_bm.get(bm, 0),
            "table5_core_rollouts": r_bm.get("paper_table5_core_rollouts"),
            "cells": cells_by_bm.get(bm, r_bm.get("paper_fig11_cells")),
            "programs": progs_by_bm.get(bm, r_bm.get("staged_unique_programs", 0)),
        }

    return {
        "total_episodes": total_episodes,
        "episode_count_source": ep_source,
        "total_cells": cells_count,
        "total_programs": prog_count,
        "per_benchmark": per_benchmark,
        "reconciliation": reconcil_checks,
        "note": pyarrow_note,
    }


def _row_matches(row, *, benchmark=None, task=None, model=None, study=None, split=None):
    if benchmark and str(row.get("benchmark", "")).lower() != benchmark.lower():
        return False
    if task:
        rt = str(row.get("task", ""))
        if rt != task and rt.split("/")[-1] != task:
            return False
    if model:
        rm = str(row.get("vlm_model") or row.get("model") or "")
        if rm.lower() != model.lower():
            return False
    if study:
        rs = str(row.get("study") or row.get("batch") or "")
        if rs.lower() != study.lower():
            return False
    if split and str(row.get("split", "")).lower() != split.lower():
        return False
    return True


def run_query(local_dir, hf_repo, *, benchmark=None, task=None, model=None, study=None, split=None,
              limit=10, revision=None):
    """Query matching cell summaries and sample episode rows."""
    cells_matches = []
    cells_json_p = _resolve_optional(local_dir, hf_repo, "logs/cells_summary.json", revision=revision)
    cells_pq_p = _resolve_optional(local_dir, hf_repo, "logs/cells_summary.parquet", revision=revision)
    if cells_json_p is not None:
        for r in _read_records(cells_json_p):
            if _row_matches(r, benchmark=benchmark, task=task, model=model, study=study):
                cells_matches.append(r)
    elif cells_pq_p is not None and _lazy_pyarrow_parquet() is not None:
        for r in _read_records(cells_pq_p):
            if _row_matches(r, benchmark=benchmark, task=task, model=model, study=study):
                cells_matches.append(r)

    ep_files = _discover_episode_files(local_dir, hf_repo, revision=revision)
    bm_key = benchmark.lower() if benchmark else None
    target_bms = [bm_key] if (bm_key and bm_key in ep_files) else (
        [] if bm_key else sorted(ep_files)
    )
    ep_matches = []
    ep_total_matched = 0
    ep_note = None
    for bm in target_bms:
        p = ep_files[bm]
        try:
            rows = _read_records(p)
        except ImportError as exc:
            ep_note = str(exc)
            break
        for r in rows:
            if _row_matches(r, benchmark=benchmark, task=task, model=model, study=study, split=split):
                ep_total_matched += 1
                if limit <= 0 or len(ep_matches) < limit:
                    ep_matches.append(r)

    return {
        "filters": {k: v for k, v in dict(benchmark=benchmark, task=task, model=model, study=study, split=split).items() if v},
        "cells_total": len(cells_matches),
        "cells": cells_matches[:limit] if limit > 0 else cells_matches,
        "episodes_total": ep_total_matched,
        "episodes": ep_matches,
        "note": ep_note,
    }


_OFFLINE_8R = "Offline (program after 8 practice rounds)"
_TABLE2_VLM_COLS = (
    ("flash", "gemini-3.8-flash"),
    ("sonnet", "claude-sonnet-5.5"),
    ("opus", "claude-opus-5.5"),
)


def _table2_slice_specs():
    """Exact documented mappings from logs/cells_summary.json slices to results/paper_tables.json Table 2 rows."""
    return [
        ("LIBERO, standard (40)", "pi0.5", _TABLE2_VLM_COLS,
         lambda c, v: (c.get("benchmark") == "libero" and c.get("batch_id") == 1
                       and c.get("setting") == _OFFLINE_8R
                       and str(c.get("slice") or "").startswith("LIBERO standard")
                       and c.get("vlm_model") == v)),
        ("LIBERO-PRO (40 x 4 shifts)", "pi0.5", _TABLE2_VLM_COLS,
         lambda c, v: (c.get("benchmark") == "libero" and c.get("batch_id") == 1
                       and c.get("setting") == _OFFLINE_8R
                       and str(c.get("slice") or "").startswith("LIBERO-PRO")
                       and c.get("vlm_model") == v)),
        ("RoboCasa365, fixed base (37)", "pi0.5", _TABLE2_VLM_COLS,
         lambda c, v: (c.get("benchmark") == "robocasa" and c.get("batch_id") == 1
                       and c.get("setting") == _OFFLINE_8R and c.get("vla_policy") == "pi0.5-robocasa"
                       and c.get("vlm_model") == v)),
        ("RoboCasa365, mobile base (13)", "pi0.5", _TABLE2_VLM_COLS,
         lambda c, v: (c.get("benchmark") == "robocasa" and c.get("batch_id") == 8
                       and c.get("setting") == _OFFLINE_8R and c.get("vla_policy") == "pi0.5-robocasa"
                       and c.get("vlm_model") == v)),
        ("RoboDojo (42)", "pi0.5", _TABLE2_VLM_COLS,
         lambda c, v: (c.get("benchmark") == "robodojo" and c.get("batch_id") == 1
                       and c.get("setting") == _OFFLINE_8R and c.get("vla_policy") == "pi0.5-robodojo"
                       and c.get("vlm_model") == v)),
        ("RoboDojo (42)", "DM0.5", _TABLE2_VLM_COLS,
         lambda c, v: (c.get("benchmark") == "robodojo" and c.get("batch_id") == 5
                       and c.get("setting") == _OFFLINE_8R and c.get("vla_policy") == "dm0.5"
                       and c.get("vlm_model") == v)),
        ("VLABench (49)", "pi0.5", _TABLE2_VLM_COLS,
         lambda c, v: (c.get("benchmark") == "vlabench" and c.get("batch_id") == 7
                       and c.get("setting") == _OFFLINE_8R and c.get("vlm_model") == v)),
        ("SimplerEnv (6)", "pi0", (("rerun", "claude-opus-5.5"),) + _TABLE2_VLM_COLS,
         lambda c, v, col=None: (
             c.get("benchmark") == "simpler" and c.get("batch_id") == 9
             and c.get("setting") == ("VLA alone" if col == "rerun" else _OFFLINE_8R)
             and c.get("vlm_model") == v)),
        ("ManiSkill3 (14)", "none", _TABLE2_VLM_COLS,
         lambda c, v: (c.get("benchmark") == "maniskill" and c.get("batch_id") == 1
                       and c.get("setting") == _OFFLINE_8R and c.get("vlm_model") == v)),
    ]


def verify_tables(local_dir, hf_repo, revision=None, *, tol_pp=0.1, paper_tables_path=PAPER_TABLES_PATH):
    """Recompute Table 2 success rates from logs/cells_summary.json and compare against results/paper_tables.json."""
    pt_path = Path(paper_tables_path)
    if not pt_path.is_file():
        return {"ok": False, "error": f"paper tables file not found: {pt_path}",
                "matched": 0, "mismatched": 0, "unmapped": [], "checks": []}
    paper_tables = json.loads(pt_path.read_text(encoding="utf-8"))
    cells_json_p = _resolve_optional(local_dir, hf_repo, "logs/cells_summary.json", revision=revision)
    cells_pq_p = _resolve_optional(local_dir, hf_repo, "logs/cells_summary.parquet", revision=revision)
    source = None
    if cells_json_p is not None:
        cells = _read_records(cells_json_p)
        source = "logs/cells_summary.json"
    elif cells_pq_p is not None and _lazy_pyarrow_parquet() is not None:
        cells = _read_records(cells_pq_p)
        source = "logs/cells_summary.parquet"
    else:
        return {"ok": False, "error": "logs/cells_summary.json not found (and pyarrow unavailable for Parquet)",
                "matched": 0, "mismatched": 0, "unmapped": [], "checks": []}

    top_rows = {(r["benchmark"], r["vla"]): r for r in paper_tables.get("table2", {}).get("top", [])}
    checks = []
    mapped_keys = set()
    for bm_label, vla_label, cols, pred in _table2_slice_specs():
        row = top_rows.get((bm_label, vla_label))
        if row is None:
            continue
        mapped_keys.add((bm_label, vla_label))
        for col, vlm_name in cols:
            expected = row.get(col)
            if expected is None:
                continue
            sub = [c for c in cells if (pred(c, vlm_name, col) if col == "rerun" else pred(c, vlm_name))]
            succ = sum(int(c.get("successes") or 0) for c in sub)
            eps = sum(int(c.get("episodes") or 0) for c in sub)
            if eps == 0:
                continue
            computed = round(100.0 * succ / eps, 1)
            diff = round(computed - float(expected), 2)
            checks.append({
                "benchmark": bm_label,
                "vla": vla_label,
                "column": col,
                "cells": len(sub),
                "successes": succ,
                "episodes": eps,
                "computed_sr": computed,
                "paper_sr": float(expected),
                "diff_pp": diff,
                "ok": abs(diff) <= tol_pp + 1e-9,
            })

    unmapped = []
    unmapped_reasons = {
        ("RoboMME (16)", "MME-VLA"): "16-task total includes 2 stick tasks beyond the 14 gripper cells in cells_summary; see logs/study_tables/study5_where_harness_helps.parquet",
        ("RoboTwin 2.0 (50)", "pi0.5"): "cells_summary batch 1 holds an earlier RoboTwin snapshot; final Table 2 numbers live in logs/study_tables/study5_where_harness_helps.parquet",
    }
    for row in paper_tables.get("table2", {}).get("top", []):
        key = (row["benchmark"], row["vla"])
        if key not in mapped_keys:
            unmapped.append({"section": "table2.top", "row": f"{row['benchmark']} ({row['vla']})",
                             "reason": unmapped_reasons.get(key, "no exact slice mapping in cells_summary.json")})
    for row in paper_tables.get("table2", {}).get("bottom", []):
        unmapped.append({"section": "table2.bottom", "row": f"{row['setting']} ({row['vla']})",
                         "reason": "stronger-VLA / pool / multi-turn tier aggregates live in logs/study_tables/study7_*.parquet (requires pyarrow)"})

    matched = sum(1 for c in checks if c["ok"])
    mismatched = sum(1 for c in checks if not c["ok"])
    return {
        "ok": mismatched == 0 and matched > 0,
        "source": source,
        "tolerance_pp": tol_pp,
        "matched": matched,
        "mismatched": mismatched,
        "unmapped_count": len(unmapped),
        "checks": checks,
        "unmapped": unmapped,
    }


def _print_summary(summary):
    print("Released Rollout Log Summary")
    print(f"  Total episodes : {summary['total_episodes']:,} (source: {summary['episode_count_source']})")
    if summary["total_cells"] is not None:
        print(f"  Total cells    : {summary['total_cells']:,}")
    if summary["total_programs"] is not None:
        print(f"  Total programs : {summary['total_programs']:,}")
    rec = summary["reconciliation"]
    if rec.get("paper_table5_core_rollouts"):
        print(f"  Paper Table 5  : {rec['paper_table5_core_rollouts']:,} conservative core rollouts "
              f"({rec.get('paper_scale_benchmarks')} benchmarks, {rec.get('paper_scale_tasks')} tasks, "
              f"{rec.get('paper_scale_settings')} settings)")
    if rec.get("cells_match_paper_settings") is not None:
        print(f"  Cells == paper : {'OK' if rec['cells_match_paper_settings'] else 'MISMATCH'}")
    if rec.get("episodes_match_reconciliation") is not None:
        print(f"  Recon match    : {'OK' if rec['episodes_match_reconciliation'] else 'MISMATCH'}")
    elif summary.get("episode_count_source") != "episode_files":
        print("  Recon match    : SKIPPED (install pyarrow to count Parquet rows directly)")
    if summary.get("note"):
        print(f"  Note           : {summary['note']}")
    print()
    print(f"  {'benchmark':<12} {'episodes':>10} {'table5_core':>12} {'cells':>7} {'programs':>9}")
    print(f"  {'-' * 12} {'-' * 10} {'-' * 12} {'-' * 7} {'-' * 9}")
    for bm, info in summary["per_benchmark"].items():
        t5 = f"{info['table5_core_rollouts']:,}" if info["table5_core_rollouts"] is not None else "n/a"
        ce = f"{info['cells']:,}" if info["cells"] is not None else "n/a"
        pr = f"{info['programs']:,}" if info["programs"] is not None else "n/a"
        print(f"  {bm:<12} {info['episodes']:>10,} {t5:>12} {ce:>7} {pr:>9}")


def _print_table_verification(vt):
    status = "PASS" if vt["ok"] else "FAIL"
    print(f"Table 2 SR Verification ({vt.get('source', 'none')}): {status} "
          f"({vt['matched']} matched, {vt['mismatched']} mismatched, {vt.get('unmapped_count', 0)} unmapped rows)")
    if vt.get("error"):
        print(f"  Error: {vt['error']}")
    if vt["checks"]:
        print(f"  {'row':<32} {'vla':<7} {'col':<7} {'computed':>8} {'paper':>7} {'diff':>7} {'episodes':>10}  status")
        print(f"  {'-' * 32} {'-' * 7} {'-' * 7} {'-' * 8} {'-' * 7} {'-' * 7} {'-' * 10}  ------")
        for c in vt["checks"]:
            tag = "OK" if c["ok"] else "MISMATCH"
            ep_s = f"{c['successes']}/{c['episodes']}"
            print(f"  {c['benchmark']:<32} {c['vla']:<7} {c['column']:<7} {c['computed_sr']:>7.1f}% "
                  f"{c['paper_sr']:>6.1f}% {c['diff_pp']:>+6.1f} {ep_s:>10}  {tag}")
    if vt.get("unmapped"):
        print("  Unmapped Table 2 rows (not directly aggregated from cells_summary.json):")
        for u in vt["unmapped"]:
            print(f"    - [{u['section']}] {u['row']}: {u['reason']}")


def _print_query(res):
    print(f"Query filters: {res['filters'] or '(all)'}")
    print(f"Matching cells: {res['cells_total']} (showing {len(res['cells'])})")
    for c in res["cells"]:
        sr = c.get("success_rate")
        sr_s = "n/a" if sr is None else f"{100.0 * float(sr):.1f}%"
        n_ep = c.get("episodes")
        if n_ep is None:
            n_ep = c.get("n_episodes") if c.get("n_episodes") is not None else c.get("n")
        print(f"  [cell] {c.get('benchmark')} | {c.get('task')} | model={c.get('vlm_model')} | "
              f"setting={c.get('setting') or c.get('arm')} | n={n_ep} | sr={sr_s}")
    if res.get("note"):
        print(f"Episode note: {res['note']}")
    else:
        print(f"Matching episodes: {res['episodes_total']} (showing {len(res['episodes'])})")
        for e in res["episodes"]:
            print(f"  [ep] {e.get('episode_id')} | {e.get('benchmark')} | {e.get('task')} | "
                  f"split={e.get('split')} | seed={e.get('seed')} | model={e.get('vlm_model')} | "
                  f"study={e.get('study')} | ok={e.get('success')} | steps={e.get('steps')}")


def build_parser():
    p = argparse.ArgumentParser(
        prog="verify_released_logs.py",
        description="Verify checksums, summarize, and query released X-Harness rollout logs on CPU.",
    )
    p.add_argument("--local-dir", help="Local downloaded or staged HF dataset directory.")
    p.add_argument("--hf-repo", default=os.environ.get(HF_REPO_ENV),
                   help=f"Hugging Face dataset repo id, e.g. yuxianglai117/x-as-policies (or set {HF_REPO_ENV}; requires huggingface_hub).")
    p.add_argument("--revision", default=None, help="Optional HF dataset git revision.")
    p.add_argument("--check-integrity", action="store_true",
                   help="Verify SHA256SUMS.txt / MANIFEST.json checksums under --local-dir.")
    p.add_argument("--summary", action="store_true",
                   help="Print per-benchmark summary reconciled against results/paper_tables.json (default).")
    p.add_argument("--verify-tables", action="store_true",
                   help="Recompute Table 2 success rates from logs/cells_summary.json and compare against results/paper_tables.json.")
    p.add_argument("--query", action="store_true", help="Query matching cell summaries and episode rows.")
    p.add_argument("--benchmark", help="Filter by benchmark name.")
    p.add_argument("--task", help="Filter by task name.")
    p.add_argument("--model", help="Filter by VLM model name.")
    p.add_argument("--study", help="Filter by study or batch name.")
    p.add_argument("--split", choices=("train", "test"), help="Filter episodes by split.")
    p.add_argument("--limit", type=int, default=10, help="Max rows returned by --query (default: 10).")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.local_dir and not args.hf_repo:
        print(f"error: specify --local-dir <path> or --hf-repo yuxianglai117/x-as-policies (or set {HF_REPO_ENV})", file=sys.stderr)
        return 2
    if args.local_dir and not Path(args.local_dir).is_dir():
        print(f"error: --local-dir is not an existing directory: {args.local_dir}", file=sys.stderr)
        return 2

    want_summary = args.summary or (not args.check_integrity and not args.query and not args.verify_tables)
    out = {}
    exit_code = 0

    try:
        if args.check_integrity:
            if not args.local_dir:
                print("error: --check-integrity requires --local-dir", file=sys.stderr)
                return 2
            integ = check_integrity(args.local_dir)
            out["integrity"] = integ
            if not integ["ok"]:
                exit_code = 2
            if not args.json:
                status = "PASS" if integ["ok"] else "FAIL"
                print(f"Integrity check ({integ.get('source', 'none')}): {status} "
                      f"({integ['checked']:,} files checked, {integ.get('failure_count', 0)} failures)")
                if integ.get("error"):
                    print(f"  Error: {integ['error']}")
                for fail in integ.get("failures", [])[:10]:
                    print(f"  FAIL {fail['rel_path']}: {fail['error']}")

        if want_summary:
            summary = build_summary(args.local_dir, args.hf_repo, revision=args.revision)
            out["summary"] = summary
            if not args.json:
                if args.check_integrity:
                    print()
                _print_summary(summary)

        if args.verify_tables:
            vt = verify_tables(args.local_dir, args.hf_repo, revision=args.revision)
            out["table_verification"] = vt
            if not vt["ok"]:
                exit_code = 2
            if not args.json:
                if args.check_integrity or want_summary:
                    print()
                _print_table_verification(vt)

        if args.query:
            qres = run_query(
                args.local_dir, args.hf_repo, benchmark=args.benchmark, task=args.task,
                model=args.model, study=args.study, split=args.split, limit=args.limit,
                revision=args.revision,
            )
            out["query"] = qres
            if not args.json:
                if args.check_integrity or want_summary or args.verify_tables:
                    print()
                _print_query(qres)
    except (RuntimeError, ImportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(out, indent=2, default=str))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

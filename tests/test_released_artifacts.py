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
"""Tests for scripts/replay_released_policy.py, scripts/verify_released_logs.py, and expanded task tables."""
import gzip
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path

import pytest

from x_harness.benchmarks import get_spec, make_benchmark

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_dataset(base, *, with_parquet=False):
    """Create a minimal clean-room dataset matching the Hugging Face release layout."""
    prog_dir = base / "programs"
    log_dir = base / "logs"
    ep_dir = log_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # 1. Runnable mock program (copied from shipped reference)
    mock_src = (ROOT / "programs" / "mock" / "button_unmask_swap" / "reference.py").read_text(encoding="utf-8")
    mock_rel = "programs/mock/reference_recipe/claude-opus-5.5/button_unmask_swap_00000001.py"
    mock_fp = base / mock_rel
    mock_fp.parent.mkdir(parents=True, exist_ok=True)
    mock_fp.write_text(mock_src, encoding="utf-8")

    # 2. Runnable LIBERO program (valid class Program on an expanded task: libero_object_t0)
    lb_src = (
        "# Copyright 2026 Google LLC\n"
        "# Licensed under the Apache License, Version 2.0.\n"
        "class Program:\n"
        "    def set_task(self, instruction, obs, vision):\n"
        "        self.instruction = instruction\n"
        "    def get_action(self):\n"
        "        return {'control': 'policy', 'instruction': self.instruction, 'steps': 25}\n"
        "    def update_step(self, outcome, obs, vision):\n"
        "        pass\n"
    )
    lb_rel = "programs/libero/reference_recipe/claude-opus-5.5/libero_object_t0_00000002.py"
    lb_fp = base / lb_rel
    lb_fp.parent.mkdir(parents=True, exist_ok=True)
    lb_fp.write_text(lb_src, encoding="utf-8")

    # 3. Archival legacy RoboMME tracker program
    leg_rel = "programs/robomme/context_perception/gemini-3.8-flash/BinFill_00000003.py"
    leg_fp = base / leg_rel
    leg_fp.parent.mkdir(parents=True, exist_ok=True)
    leg_fp.write_text("class LegacyTracker:\n    pass\n", encoding="utf-8")

    # 4. RoboDojo STATUS_SPEC program
    rd_rel = "programs/robodojo/reference_recipe/claude-opus-5.5/align_blocks_00000004.py"
    rd_fp = base / rd_rel
    rd_fp.parent.mkdir(parents=True, exist_ok=True)
    rd_fp.write_text(lb_src, encoding="utf-8")

    # 5. Unadapted RoboMME stick task program
    stick_rel = "programs/robomme/reference_recipe/claude-opus-5.5/PatternLock_00000005.py"
    stick_fp = base / stick_rel
    stick_fp.parent.mkdir(parents=True, exist_ok=True)
    stick_fp.write_text(lb_src, encoding="utf-8")

    manifest_entries = [
        {
            "program_id": "prog_mock_000000000001",
            "rel_path": mock_rel,
            "sha256": _sha256_file(mock_fp),
            "benchmark": "mock",
            "benchmark_display": "Mock tabletop",
            "task": "button_unmask_swap",
            "condition": "std",
            "study": "reference_recipe",
            "setting": "offline",
            "vlm_model": "claude-opus-5.5",
            "vla_policy": "mock",
            "tier": "offline",
            "round": 1,
            "split_evaluated": "test",
            "success_rate": 1.0,
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_libero_000000000002",
            "rel_path": lb_rel,
            "sha256": _sha256_file(lb_fp),
            "benchmark": "libero",
            "benchmark_display": "LIBERO / LIBERO-PRO",
            "task": "libero_object_t0",
            "condition": "swap",
            "study": "reference_recipe",
            "setting": "offline_evolved_8rounds",
            "vlm_model": "claude-opus-5.5",
            "vla_policy": "pi0.5-libero",
            "tier": "offline",
            "round": 8,
            "split_evaluated": "test",
            "success_rate": 0.95,
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_robomme_000000000003",
            "rel_path": leg_rel,
            "sha256": _sha256_file(leg_fp),
            "benchmark": "robomme",
            "benchmark_display": "RoboMME",
            "task": "BinFill",
            "condition": "std",
            "study": "context_perception",
            "setting": "tracker",
            "vlm_model": "gemini-3.8-flash",
            "vla_policy": "mme-vla-target-subgoal",
            "tier": "offline",
            "round": 0,
            "split_evaluated": "test",
            "success_rate": 0.5,
            "interface_version": "legacy_robomme_tracker",
        },
        {
            "program_id": "prog_robodojo_000000000004",
            "rel_path": rd_rel,
            "sha256": _sha256_file(rd_fp),
            "benchmark": "robodojo",
            "benchmark_display": "RoboDojo",
            "task": "align_blocks",
            "condition": "std",
            "study": "reference_recipe",
            "setting": "offline_evolved_8rounds",
            "vlm_model": "claude-opus-5.5",
            "vla_policy": "pi0.5-robodojo",
            "tier": "offline",
            "round": 8,
            "split_evaluated": "test",
            "success_rate": 0.4,
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_robomme_000000000005",
            "rel_path": stick_rel,
            "sha256": _sha256_file(stick_fp),
            "benchmark": "robomme",
            "benchmark_display": "RoboMME",
            "task": "PatternLock",
            "condition": "std",
            "study": "reference_recipe",
            "setting": "offline_evolved_8rounds",
            "vlm_model": "claude-opus-5.5",
            "vla_policy": "mme-vla-target-subgoal",
            "tier": "offline",
            "round": 8,
            "split_evaluated": "test",
            "success_rate": 0.85,
            "interface_version": "harness_program_v1",
        },
    ]
    (prog_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "count": len(manifest_entries), "programs": manifest_entries}, indent=2),
        encoding="utf-8",
    )

    # Synthetic episode logs (.jsonl.gz + optional .parquet) and cells_summary.json
    ep_rows = [
        {"episode_id": "ep_libero_001", "benchmark": "libero", "task": "libero_object_t0", "split": "test", "seed": 0,
         "vlm_model": "claude-opus-5.5", "study": "reference_recipe", "success": True, "steps": 120},
        {"episode_id": "ep_libero_002", "benchmark": "libero", "task": "libero_object_t0", "split": "test", "seed": 1,
         "vlm_model": "claude-opus-5.5", "study": "reference_recipe", "success": False, "steps": 280},
        {"episode_id": "ep_libero_003", "benchmark": "libero", "task": "libero_10_t1", "split": "train", "seed": 1000,
         "vlm_model": "gemini-3.8-flash", "study": "reference_recipe", "success": True, "steps": 200},
    ]
    with gzip.open(ep_dir / "episodes_libero.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in ep_rows:
            f.write(json.dumps(row) + "\n")

    if with_parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(ep_rows), ep_dir / "episodes_libero.parquet", compression="zstd")

    cells = [
        {"benchmark": "libero", "task": "libero_object_swap/libero_object_t0", "vlm_model": "claude-opus-5.5",
         "arm": "offline", "n": 20, "success_rate": 0.95},
        {"benchmark": "maniskill", "task": "PickCube-v1", "vlm_model": "claude-opus-5.5",
         "arm": "offline", "n": 20, "success_rate": 1.0},
    ]
    (log_dir / "cells_summary.json").write_text(json.dumps({"cells": cells}, indent=2), encoding="utf-8")
    (log_dir / "reconciliation.json").write_text(json.dumps({
        "paper": {"table5_conservative_core_rollouts": 489380},
        "staged": {"total_episode_records": len(ep_rows), "cells_summary_rows": len(cells)},
        "by_benchmark": {"libero": {"staged_total_episodes": len(ep_rows), "paper_table5_core_rollouts": 81082}},
    }, indent=2), encoding="utf-8")

    # Build SHA256SUMS.txt covering every file written so far
    lines = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = str(p.relative_to(base)).replace("\\", "/")
            lines.append(f"{_sha256_file(p)}  {rel}")
    (base / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return base


# ---------------------------------------------------------------- replay_released_policy.py tests
def test_replay_list_dry_run_and_error_handling(tmp_path, capsys):
    ds = _build_synthetic_dataset(tmp_path / "dataset")
    replay = _load_script("replay_released_policy")

    # --list filtering with JSON output
    rc = replay.main(["--local-dir", str(ds), "--list", "--runnable-only", "--json"])
    assert rc == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["total"] == 2
    assert {p["program_id"] for p in listed["programs"]} == {"prog_mock_000000000001", "prog_libero_000000000002"}

    # --dry-run on expanded LIBERO task succeeds on CPU without simulator
    rc = replay.main(["--local-dir", str(ds), "--benchmark", "libero", "--task", "libero_object_t0",
                      "--dry-run", "--json"])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["sha256_ok"] and dry["ast_ok"] and dry["condition"] == "swap"
    assert "--option condition=swap" in dry["commands"]["xharness_cli"]

    # Legacy interface rejected cleanly (exit 3)
    rc = replay.main(["--local-dir", str(ds), "--program-id", "prog_robomme_000000000003", "--dry-run", "--json"])
    assert rc == 3
    leg = json.loads(capsys.readouterr().out)
    assert leg["runnable"] is False and "legacy_robomme_tracker" in leg["reason"]

    # RoboDojo STATUS_SPEC rejected cleanly with integration guide (exit 3)
    rc = replay.main(["--local-dir", str(ds), "--program-id", "prog_robodojo_000000000004", "--dry-run", "--json"])
    assert rc == 3
    rd = json.loads(capsys.readouterr().out)
    assert rd["runnable"] is False and "docs/benchmarks.md#robodojo" in rd["next_step"]

    # Unadapted RoboMME stick task rejected cleanly (exit 3)
    rc = replay.main(["--local-dir", str(ds), "--program-id", "prog_robomme_000000000005", "--dry-run", "--json"])
    assert rc == 3
    st = json.loads(capsys.readouterr().out)
    assert st["runnable"] is False and "stick task" in st["reason"]

    # SHA-256 tampering rejected fail-closed (exit 2)
    tampered = ds / "programs/libero/reference_recipe/claude-opus-5.5/libero_object_t0_00000002.py"
    tampered.write_text(tampered.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    rc = replay.main(["--local-dir", str(ds), "--program-id", "prog_libero_000000000002", "--dry-run"])
    assert rc == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_replay_live_mock_split_guard_and_html_export(tmp_path, capsys):
    ds = _build_synthetic_dataset(tmp_path / "dataset")
    replay = _load_script("replay_released_policy")

    # --split test without --allow-test MUST be refused by SplitGuard
    rc = replay.main(["--local-dir", str(ds), "--program-id", "prog_mock_000000000001",
                      "--split", "test", "--seeds", "0,1"])
    assert rc == 2
    assert "SPLIT GUARD" in capsys.readouterr().err

    # --split test WITH --allow-test runs end-to-end, writes access log, JSON report, and HTML replay
    test_log = tmp_path / "test_access.jsonl"
    out_json = tmp_path / "report.json"
    html_path = tmp_path / "replay.html"
    rc = replay.main([
        "--local-dir", str(ds), "--program-id", "prog_mock_000000000001",
        "--split", "test", "--allow-test", "--seeds", "0,1",
        "--test-log", str(test_log), "--out-json", str(out_json),
        "--html-replay", str(html_path), "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["live_n"] == 2 and payload["live_successes"] == 2 and payload["live_sr"] == 1.0
    assert payload["reported_sr"] == 1.0 and payload["delta_sr"] == 0.0
    assert test_log.is_file() and '"seed": 0' in test_log.read_text(encoding="utf-8")
    assert out_json.is_file() and json.loads(out_json.read_text(encoding="utf-8"))["live_sr"] == 1.0
    assert html_path.is_file() and "data:image/png;base64," in html_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------- verify_released_logs.py tests
def test_verify_released_logs_integrity_summary_and_query(tmp_path, capsys):
    has_pyarrow = importlib.util.find_spec("pyarrow") is not None
    ds = _build_synthetic_dataset(tmp_path / "dataset", with_parquet=has_pyarrow)
    verify = _load_script("verify_released_logs")

    # Full integrity + summary + query in JSON mode
    rc = verify.main([
        "--local-dir", str(ds), "--check-integrity", "--summary", "--query",
        "--benchmark", "libero", "--task", "libero_object_t0", "--model", "claude-opus-5.5",
        "--split", "test", "--limit", "5", "--json",
    ])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["integrity"]["ok"] is True and data["integrity"]["failure_count"] == 0
    assert data["summary"]["total_episodes"] == 3
    assert data["summary"]["total_cells"] == 2
    assert data["summary"]["total_programs"] == 5
    assert data["summary"]["reconciliation"]["episodes_match_reconciliation"] is True
    assert data["query"]["cells_total"] == 1
    assert data["query"]["episodes_total"] == 2

    # Tampering a checksummed file causes --check-integrity to fail with exit code 2
    (ds / "logs/cells_summary.json").write_text('{"cells": []}\n', encoding="utf-8")
    rc = verify.main(["--local-dir", str(ds), "--check-integrity", "--json"])
    assert rc == 2
    bad = json.loads(capsys.readouterr().out)
    assert bad["integrity"]["ok"] is False and bad["integrity"]["failure_count"] == 1


def test_verify_released_logs_fail_fast_and_case_insensitive_benchmark(tmp_path, capsys, monkeypatch):
    import builtins

    ds = _build_synthetic_dataset(tmp_path / "dataset")
    verify = _load_script("verify_released_logs")

    # 1. Nonexistent --local-dir exits 2 loudly (never exit 0 with 0 episodes)
    rc = verify.main(["--local-dir", str(tmp_path / "does_not_exist"), "--summary"])
    assert rc == 2
    assert "not an existing directory" in capsys.readouterr().err

    # 2. Missing huggingface_hub exits 2 loudly (never swallowed by _resolve_optional)
    real_import = builtins.__import__

    def block_hf(name, *a, **k):
        if name.split(".")[0] == "huggingface_hub":
            raise ModuleNotFoundError("No module named 'huggingface_hub'", name="huggingface_hub")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", block_hf)
    rc_hf = verify.main(["--hf-repo", "yuxianglai117/x-as-policies", "--summary"])
    assert rc_hf == 2
    assert "huggingface_hub" in capsys.readouterr().err
    monkeypatch.undo()

    # 3. Case-insensitive --benchmark matches both cells and episodes
    rc_q = verify.main(["--local-dir", str(ds), "--query", "--benchmark", "LIBERO", "--json"])
    assert rc_q == 0
    q = json.loads(capsys.readouterr().out)["query"]
    assert q["cells_total"] == 1 and q["episodes_total"] == 3


def test_replay_server_hints_port_8765_tier_warning_and_infra_error(tmp_path, capsys):
    ds = _build_synthetic_dataset(tmp_path / "dataset")
    replay = _load_script("replay_released_policy")

    # No broken scripts/serve_policy.py hints; perception port standardized to 8765
    for hint in replay.POLICY_SERVER_HINTS.values():
        assert not hint or "serve_policy.py" not in hint
    rc_dry = replay.main(["--local-dir", str(ds), "--program-id", "prog_libero_000000000002", "--dry-run", "--json"])
    assert rc_dry == 0
    dry = json.loads(capsys.readouterr().out)
    assert "8765" in dry["commands"]["perception_server"]
    assert "ws://127.0.0.1:8000" in dry["commands"]["policy_server"]

    # Non-offline tier warns cleanly on live replay
    manifest_p = ds / "programs/manifest.json"
    doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    doc["programs"][0]["tier"] = "semi_online"
    manifest_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    rc_warn = replay.main([
        "--local-dir", str(ds), "--program-id", "prog_mock_000000000001",
        "--split", "train", "--seeds", "1000",
    ])
    err_warn = capsys.readouterr().err
    assert rc_warn == 0 and "tier='offline'" in err_warn

    # InfrastructureError (--policy-url none on a policy-calling program) exits 1 cleanly
    pol_rel = "programs/mock/reference_recipe/claude-opus-5.5/pick_cube_pol.py"
    pol_fp = ds / pol_rel
    pol_fp.write_text(
        "class Program:\n"
        "    def set_task(self, instruction, obs, vision):\n"
        "        self.instruction = instruction\n"
        "    def get_action(self):\n"
        "        return {'control': 'policy', 'instruction': self.instruction, 'steps': 4}\n"
        "    def update_step(self, outcome, obs, vision):\n"
        "        pass\n",
        encoding="utf-8",
    )
    doc["programs"].append({
        "program_id": "prog_mock_policy_err",
        "rel_path": pol_rel,
        "sha256": _sha256_file(pol_fp),
        "benchmark": "mock",
        "task": "pick_cube",
        "vlm_model": "claude-opus-5.5",
        "tier": "offline",
        "interface_version": "harness_program_v1",
    })
    manifest_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    rc_err = replay.main([
        "--local-dir", str(ds), "--program-id", "prog_mock_policy_err",
        "--split", "train", "--seeds", "1000", "--policy-url", "none",
    ])
    err_infra = capsys.readouterr().err
    assert rc_err == 1 and "InfrastructureError" in err_infra


def test_replay_structured_forms_audit_exclusions_and_hf_errors(tmp_path, capsys, monkeypatch):
    import sys
    import types

    ds = _build_synthetic_dataset(tmp_path / "dataset")
    replay = _load_script("replay_released_policy")
    manifest_p = ds / "programs/manifest.json"
    doc = json.loads(manifest_p.read_text(encoding="utf-8"))

    # 1. Structured-form rules program (LIBERO) auto-detects form=rules and emits --form rules
    rules_rel = "programs/libero/policy_code_forms/claude-opus-5.5/libero_object_t0_rules.py"
    rules_fp = ds / rules_rel
    rules_fp.parent.mkdir(parents=True, exist_ok=True)
    rules_fp.write_text(
        "RULES = [('go', 'always_true', 'step_policy', 100)]\n"
        "class Program:\n"
        "    def start(self, instruction, ctx):\n"
        "        self.instruction = instruction\n"
        "    def update_beliefs(self, ctx):\n"
        "        pass\n"
        "    def step_policy(self, ctx):\n"
        "        return {'control': 'policy', 'instruction': self.instruction, 'steps': 8}\n",
        encoding="utf-8",
    )

    # 2. Structured-form coroutine program (mock) executes live with inferred form=coro
    coro_rel = "programs/mock/policy_code_forms/claude-opus-5.5/pick_cube_coro.py"
    coro_fp = ds / coro_rel
    coro_fp.parent.mkdir(parents=True, exist_ok=True)
    coro_fp.write_text(
        "class Program:\n"
        "    def __init__(self, instruction, ctx):\n"
        "        self.instruction = instruction\n"
        "    def run(self, ctx):\n"
        "        while True:\n"
        "            ctx = yield {'control': 'policy', 'instruction': self.instruction, 'steps': 8}\n",
        encoding="utf-8",
    )

    # 3. Archival RoboMME context_rehearsal GRAPH entry
    ctx_rel = "programs/robomme/robomme_context_and_rehearsal/claude-opus-5.5/BinFill_graph.py"
    ctx_fp = ds / ctx_rel
    ctx_fp.parent.mkdir(parents=True, exist_ok=True)
    ctx_fp.write_text("GRAPH = {'start': 'p1', 'nodes': {}}\n", encoding="utf-8")

    # 4. Archival tool_bank_evolution composed wrapper
    tevo_rel = "programs/libero/tool_bank_evolution/claude-opus-5.5/libero_object_t0_tevo.py"
    tevo_fp = ds / tevo_rel
    tevo_fp.parent.mkdir(parents=True, exist_ok=True)
    tevo_fp.write_text(
        "import os\n"
        "class Program:\n"
        "    def set_task(self, instruction, obs, vision):\n"
        "        pass\n"
        "    def get_action(self):\n"
        "        return {'control': 'done'}\n"
        "    def update_step(self, outcome, obs, vision):\n"
        "        pass\n",
        encoding="utf-8",
    )

    # 5. Freeform programs with forbidden imports/builtins (must FAIL --dry-run, never false-pass)
    bad_cases = [
        ("prog_bad_cv2", "import cv2\n", "import of 'cv2'"),
        ("prog_bad_time", "import time\n", "import of 'time'"),
        ("prog_bad_getattr", "", "getattr"),
    ]
    bad_entries = []
    for pid, imp, _ in bad_cases:
        rel = f"programs/robocasa/runtime_tiers_pool/claude-opus-5.5/{pid}.py"
        fp = ds / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        body_call = "        _ = getattr(self, 'x', None)\n" if pid == "prog_bad_getattr" else ""
        fp.write_text(
            f"{imp}"
            "class Program:\n"
            "    def set_task(self, instruction, obs, vision):\n"
            f"{body_call}"
            "        self.instruction = instruction\n"
            "    def get_action(self):\n"
            "        return {'control': 'done'}\n"
            "    def update_step(self, outcome, obs, vision):\n"
            "        pass\n",
            encoding="utf-8",
        )
        bad_entries.append({
            "program_id": pid,
            "rel_path": rel,
            "sha256": _sha256_file(fp),
            "benchmark": "robocasa",
            "task": "OpenDrawer",
            "study": "runtime_tiers_pool",
            "setting": "offline_tier_study",
            "vlm_model": "claude-opus-5.5",
            "tier": "offline",
            "interface_version": "harness_program_v1",
        })

    doc["programs"].extend([
        {
            "program_id": "prog_libero_rules_001",
            "rel_path": rules_rel,
            "sha256": _sha256_file(rules_fp),
            "benchmark": "libero",
            "task": "libero_object_t0",
            "condition": "swap",
            "study": "policy_code_forms",
            "setting": "template_rules",
            "vlm_model": "claude-opus-5.5",
            "tier": "offline",
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_mock_coro_001",
            "rel_path": coro_rel,
            "sha256": _sha256_file(coro_fp),
            "benchmark": "mock",
            "task": "pick_cube",
            "study": "policy_code_forms",
            "setting": "template_coroutine",
            "vlm_model": "claude-opus-5.5",
            "tier": "offline",
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_robomme_ctx_001",
            "rel_path": ctx_rel,
            "sha256": _sha256_file(ctx_fp),
            "benchmark": "robomme",
            "task": "BinFill",
            "study": "robomme_context_and_rehearsal",
            "setting": "context_rehearsal",
            "vlm_model": "claude-opus-5.5",
            "tier": "offline",
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_libero_tevo_001",
            "rel_path": tevo_rel,
            "sha256": _sha256_file(tevo_fp),
            "benchmark": "libero",
            "task": "libero_object_t0",
            "study": "tool_bank_evolution",
            "setting": "shared_tool_bank",
            "vlm_model": "claude-opus-5.5",
            "tier": "offline",
            "interface_version": "harness_program_v1",
        },
        *bad_entries,
    ])
    manifest_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # Structured-form rules dry-run succeeds with auto-detected form=rules and --form rules in commands
    assert replay.infer_form({"setting": "template_rules"}) == "rules"
    assert replay.infer_form({"setting": "template_coroutine"}) == "coro"
    rc = replay.main(["--local-dir", str(ds), "--program-id", "prog_libero_rules_001", "--dry-run", "--json"])
    assert rc == 0
    dry_rules = json.loads(capsys.readouterr().out)
    assert dry_rules["form"] == "rules" and dry_rules["ast_ok"] is True
    assert "--form rules" in dry_rules["commands"]["replay_script"]
    assert "--form rules" in dry_rules["commands"]["xharness_cli"]

    # Structured-form mock coro runs live end-to-end via inferred form=coro
    rc_coro = replay.main([
        "--local-dir", str(ds), "--program-id", "prog_mock_coro_001",
        "--split", "train", "--seeds", "1000", "--json",
    ])
    assert rc_coro == 0
    coro_rep = json.loads(capsys.readouterr().out)
    assert coro_rep["form"] == "coro" and coro_rep["live_successes"] == 1

    # context_rehearsal and tool_bank_evolution are excluded by classify_runnable
    for pid, needle in (("prog_robomme_ctx_001", "GRAPH"), ("prog_libero_tevo_001", "BankedHost")):
        rc_ex = replay.main(["--local-dir", str(ds), "--program-id", pid, "--dry-run", "--json"])
        assert rc_ex == 3
        ex_out = json.loads(capsys.readouterr().out)
        assert ex_out["runnable"] is False and needle in ex_out["reason"]

    # Freeform programs violating ProgramHost audit fail --dry-run (rc=3) with exact audit reason
    for pid, _, expected_msg in bad_cases:
        rc_bad = replay.main(["--local-dir", str(ds), "--program-id", pid, "--dry-run"])
        io = capsys.readouterr()
        assert rc_bad == 3 and "DRY RUN OK" not in io.out
        assert "AuditError" in io.err and expected_msg in io.err

    # _lazy_hf_download wraps 404 -> FileNotFoundError and network/Hub errors -> InfrastructureError
    class EntryNotFoundError(Exception):
        pass

    class FakeHubNetError(Exception):
        pass

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = lambda **kw: (_ for _ in ()).throw(EntryNotFoundError("404 missing"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    with pytest.raises(FileNotFoundError, match="404 missing"):
        replay._lazy_hf_download("org/repo", "programs/manifest.json")
    rc_404 = replay.main(["--hf-repo", "org/repo", "--list"])
    assert rc_404 == 1 and "404 missing" in capsys.readouterr().err

    fake_hub.hf_hub_download = lambda **kw: (_ for _ in ()).throw(FakeHubNetError("connection reset"))
    with pytest.raises(replay.InfrastructureError, match="FakeHubNetError: connection reset"):
        replay._lazy_hf_download("org/repo", "programs/manifest.json")
    rc_net = replay.main(["--hf-repo", "org/repo", "--list"])
    assert rc_net == 1 and "connection reset" in capsys.readouterr().err


# ---------------------------------------------------------------- expanded benchmark task-table checks
def test_expanded_task_tables_are_complete_valid_and_disjoint():
    expected_counts = {
        "libero": 40,
        "maniskill": 14,
        "robocasa": 50,
        "robotwin": 50,
        "robomme": 14,
        "simpler": 6,
        "vlabench": 50,
        "robodojo": 0,
    }
    seen_all_tasks = {}
    for bm, expected in expected_counts.items():
        spec = get_spec(bm)
        mod = importlib.import_module(f"x_harness.benchmarks.{bm}.tasks")
        assert len(mod.TASKS) == expected == spec.shipped_tasks, (bm, len(mod.TASKS), expected)
        assert not (set(spec.train_seeds) & set(spec.test_seeds)), bm
        if expected == 0:
            continue
        bench = make_benchmark(bm)
        for task, info in mod.TASKS.items():
            assert task not in seen_all_tasks, f"task name collision: {task} in {seen_all_tasks[task]} and {bm}"
            seen_all_tasks[task] = bm
            assert "robot" in info and "instruction" in info, (bm, task)
            if hasattr(mod, "SEED_MAP"):
                smap = mod.SEED_MAP[task]
                for s in (*mod.TEST_SEEDS, *mod.TRAIN_SEEDS):
                    assert s in smap, (bm, task, s)
            # Offline describe() works for every shipped task without a simulator
            desc = bench.describe(task)
            assert "Positions are [x, y, z]" in desc, (bm, task)

    # Verify all 5 LIBERO-PRO conditions and RoboCasa 37 fixed + 13 mobile split
    lb = importlib.import_module("x_harness.benchmarks.libero.tasks")
    assert set(lb.CONDITIONS) == {"std", "object", "swap", "lan", "task"}
    for cond in lb.CONDITIONS:
        tbl = lb.tasks_for(cond)
        assert len(tbl) == 40
    assert lb.tasks_for("lan")["libero_object_t0"]["instruction"] != lb.TASKS["libero_object_t0"]["instruction"]
    assert lb.tasks_for("task")["libero_object_t0"]["instruction"] != lb.TASKS["libero_object_t0"]["instruction"]

    rc = importlib.import_module("x_harness.benchmarks.robocasa.tasks")
    mobile = [t for t, v in rc.TASKS.items() if v.get("mobile_base")]
    assert len(mobile) == 13 and len(rc.TASKS) - len(mobile) == 37

    rt = importlib.import_module("x_harness.benchmarks.robotwin.tasks")
    assert len(rt.INSTRUCTIONS) == 50 and len(rt.DEMO_FRAMES) == 50
    for task in rt.TASKS:
        assert all(s in rt.INSTRUCTIONS[task] and rt.INSTRUCTIONS[task][s] for s in (*rt.TEST_SEEDS, *rt.TRAIN_SEEDS))
    for bm in ("libero", "maniskill", "robocasa", "robomme", "robotwin", "simpler", "vlabench"):
        assert len(get_spec(bm).train_seeds) == 10, bm


def test_verify_released_logs_skipped_recon_without_pyarrow_and_verify_tables(tmp_path, capsys, monkeypatch):
    import builtins

    ds = _build_synthetic_dataset(tmp_path / "dataset")
    verify = _load_script("verify_released_logs")

    # 1. Parquet-only episodes without pyarrow -> Recon match: SKIPPED (never self-referential OK)
    ep_dir = ds / "logs" / "episodes"
    (ep_dir / "episodes_libero.jsonl.gz").unlink()
    (ep_dir / "episodes_libero.parquet").write_bytes(b"PAR1fake")

    real_import = builtins.__import__

    def block_pyarrow(name, *a, **k):
        if name.split(".")[0] == "pyarrow":
            raise ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", block_pyarrow)
    rc_skip = verify.main(["--local-dir", str(ds), "--summary"])
    out_skip = capsys.readouterr().out
    assert rc_skip == 0
    assert "SKIPPED (install pyarrow to count Parquet rows directly)" in out_skip
    assert "Recon match    : OK" not in out_skip

    rc_json = verify.main(["--local-dir", str(ds), "--summary", "--json"])
    assert rc_json == 0
    js = json.loads(capsys.readouterr().out)
    assert js["summary"]["reconciliation"]["episodes_match_reconciliation"] is None
    monkeypatch.undo()

    # 2. --verify-tables matches exact Table 2 values (SimplerEnv Opus = 82.5%) and flags mismatches (exit 2)
    simpler_cells = [
        {"benchmark": "simpler", "batch_id": 9, "vlm_model": "claude-opus-5.5", "vla_policy": "pi0-simpler",
         "setting": "Offline (program after 8 practice rounds)", "task": "t1", "successes": 17, "episodes": 20,
         "success_rate": 0.85},
        {"benchmark": "simpler", "batch_id": 9, "vlm_model": "claude-opus-5.5", "vla_policy": "pi0-simpler",
         "setting": "Offline (program after 8 practice rounds)", "task": "t2", "successes": 16, "episodes": 20,
         "success_rate": 0.80},
    ]
    (ds / "logs" / "cells_summary.json").write_text(json.dumps({"cells": simpler_cells}, indent=2), encoding="utf-8")
    rc_ok = verify.main(["--local-dir", str(ds), "--verify-tables", "--json"])
    assert rc_ok == 0
    vt_ok = json.loads(capsys.readouterr().out)["table_verification"]
    assert vt_ok["ok"] is True and vt_ok["matched"] == 1 and vt_ok["mismatched"] == 0
    assert vt_ok["checks"][0]["computed_sr"] == 82.5 and vt_ok["checks"][0]["paper_sr"] == 82.5

    # Perturb successes so computed SR mismatches paper Table 2 -> exit 2
    simpler_cells[0]["successes"] = 10
    (ds / "logs" / "cells_summary.json").write_text(json.dumps({"cells": simpler_cells}, indent=2), encoding="utf-8")
    rc_bad = verify.main(["--local-dir", str(ds), "--verify-tables", "--json"])
    assert rc_bad == 2
    vt_bad = json.loads(capsys.readouterr().out)["table_verification"]
    assert vt_bad["ok"] is False and vt_bad["mismatched"] == 1


def test_replay_new_filters_audit_cells_sr_join_and_semi_online_exec(tmp_path, capsys):
    ds = _build_synthetic_dataset(tmp_path / "dataset")
    replay = _load_script("replay_released_policy")
    manifest_p = ds / "programs" / "manifest.json"
    doc = json.loads(manifest_p.read_text(encoding="utf-8"))

    # Add role fields, null success_rate entries, an ambiguous cell entry, and an audit-failing entry
    doc["programs"][0].update(role="evolved_final", round=1, setting="offline_evolved_8rounds")
    doc["programs"][1].update(role="evolved_final", round=8, setting="offline_evolved_8rounds", success_rate=None)

    snap_rel = "programs/libero/reference_recipe/claude-opus-5.5/libero_object_t0_snap.py"
    snap_fp = ds / snap_rel
    snap_fp.write_text((ds / doc["programs"][1]["rel_path"]).read_text(encoding="utf-8"), encoding="utf-8")

    ambig_rel = "programs/libero/reference_recipe/claude-opus-5.5/libero_10_t1_ambig.py"
    ambig_fp = ds / ambig_rel
    ambig_fp.write_text((ds / doc["programs"][1]["rel_path"]).read_text(encoding="utf-8"), encoding="utf-8")

    bad_rel = "programs/libero/reference_recipe/claude-opus-5.5/libero_10_t1_bad.py"
    bad_fp = ds / bad_rel
    bad_fp.write_text("import cv2\n" + (ds / doc["programs"][1]["rel_path"]).read_text(encoding="utf-8"), encoding="utf-8")

    # Failing mock program that exits with 'done' early so semi_online rescue can take over
    weak_rel = "programs/mock/reference_recipe/claude-opus-5.5/pick_cube_weak.py"
    weak_fp = ds / weak_rel
    weak_fp.write_text(
        "class Program:\n"
        "    def set_task(self, instruction, obs, vision):\n"
        "        self.instruction = instruction\n"
        "    def get_action(self):\n"
        "        return {'control': 'done'}\n"
        "    def update_step(self, outcome, obs, vision):\n"
        "        pass\n",
        encoding="utf-8",
    )

    doc["programs"].extend([
        {
            "program_id": "prog_libero_snap",
            "rel_path": snap_rel,
            "sha256": _sha256_file(snap_fp),
            "benchmark": "libero",
            "task": "libero_object_t0",
            "condition": "swap",
            "study": "reference_recipe",
            "setting": "offline_evolved_8rounds",
            "role": "evolved_tested_snapshot",
            "round": 3,
            "vlm_model": "claude-opus-5.5",
            "vla_policy": "pi0.5-libero",
            "tier": "offline",
            "success_rate": None,
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_libero_ambig",
            "rel_path": ambig_rel,
            "sha256": _sha256_file(ambig_fp),
            "benchmark": "libero",
            "task": "libero_10_t1",
            "condition": "std",
            "study": "reference_recipe",
            "setting": "offline_evolved_8rounds",
            "role": "evolved_final",
            "round": 8,
            "vlm_model": "claude-opus-5.5",
            "vla_policy": "pi0.5-libero",
            "tier": "offline",
            "success_rate": None,
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_libero_bad_audit",
            "rel_path": bad_rel,
            "sha256": _sha256_file(bad_fp),
            "benchmark": "libero",
            "task": "libero_10_t1",
            "condition": "std",
            "study": "reference_recipe",
            "setting": "offline_evolved_8rounds",
            "role": "evolved_final",
            "round": 8,
            "vlm_model": "claude-opus-5.5",
            "vla_policy": "pi0.5-libero",
            "tier": "offline",
            "success_rate": None,
            "interface_version": "harness_program_v1",
        },
        {
            "program_id": "prog_mock_weak",
            "rel_path": weak_rel,
            "sha256": _sha256_file(weak_fp),
            "benchmark": "mock",
            "task": "pick_cube",
            "condition": "std",
            "study": "reference_recipe",
            "setting": "offline_evolved_8rounds",
            "role": "evolved_final",
            "round": 1,
            "vlm_model": "claude-opus-5.5",
            "vla_policy": "mock",
            "tier": "offline",
            "success_rate": 0.0,
            "interface_version": "harness_program_v1",
        },
    ])
    manifest_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # Populate cells_summary.json: 1 unique cell for libero_object_t0/swap, 2 ambiguous cells for libero_10_t1/std
    cells = [
        {"benchmark": "libero", "task": "libero_object_swap/libero_object_t0", "vlm_model": "claude-opus-5.5",
         "vla_policy": "pi0.5-libero", "setting": "Offline (program after 8 practice rounds)", "success_rate": 0.95},
        {"benchmark": "libero", "task": "std/libero_10_t1", "vlm_model": "claude-opus-5.5",
         "vla_policy": "pi0.5-libero", "setting": "Offline (program after 8 practice rounds)", "success_rate": 0.9},
        {"benchmark": "libero", "task": "libero_10_std/libero_10_t1", "vlm_model": "claude-opus-5.5",
         "vla_policy": "pi0.5-libero", "setting": "Offline (program after 8 practice rounds)", "success_rate": 1.0},
    ]
    (ds / "logs" / "cells_summary.json").write_text(json.dumps({"cells": cells}, indent=2), encoding="utf-8")

    # 1. --role, --round, --setting, --vla filters + --audit drops prog_libero_bad_audit
    rc = replay.main([
        "--local-dir", str(ds), "--list", "--benchmark", "libero",
        "--role", "evolved_final", "--round", "8", "--setting", "offline_evolved_8rounds",
        "--vla", "pi0.5-libero", "--runnable-only", "--audit",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "prog_libero_000000000002" in out and "95.0%*" in out
    assert "*from logs/cells_summary.json" in out
    assert "prog_libero_ambig" in out and "n/a" in out          # ambiguous (2 cells) stays n/a
    assert "prog_libero_bad_audit" not in out                   # filtered out by --audit
    assert "prog_libero_snap" not in out                        # filtered out by --role / --round

    # 2. Intermediate snapshot does NOT falsely borrow final 8-round cell SR
    rc_snap = replay.main(["--local-dir", str(ds), "--list", "--program-id", "prog_libero_snap", "--json"])
    assert rc_snap == 0
    snap_js = json.loads(capsys.readouterr().out)["programs"][0]
    assert snap_js["reported_sr"] is None and snap_js["reported_sr_source"] is None

    # 3. --audit without --local-dir exits 2 loudly
    rc_no_dir = replay.main(["--hf-repo", "org/repo", "--list", "--audit"])
    assert rc_no_dir == 2 and "--local-dir" in capsys.readouterr().err

    # 4. --exec-tier semi_online runs live rescue on mock with ScriptedVLM
    replies = tmp_path / "rescue_replies.json"
    replies.write_text(json.dumps([
        "NO",  # predone check rejects premature done -> hands over to rescue
        '{"control": "policy", "instruction": "pick up the red cube", "steps": 8}',
        '{"control": "policy", "instruction": "pick up the red cube", "steps": 8}',
        '{"control": "done"}',
    ]), encoding="utf-8")
    rc_so = replay.main([
        "--local-dir", str(ds), "--program-id", "prog_mock_weak",
        "--exec-tier", "semi_online", "--vlm-provider", "scripted", "--vlm-model", str(replies),
        "--rescue-max-turns", "4", "--split", "train", "--seeds", "1000", "--json",
    ])
    assert rc_so == 0
    so = json.loads(capsys.readouterr().out)
    assert so["exec_tier"] == "semi_online" and so["episodes"][0]["vlm_calls"] >= 1
    assert so["live_successes"] == 1

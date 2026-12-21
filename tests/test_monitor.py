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
"""Tests for the zero-dependency local web monitor, incremental .rounds.json, and `xharness run --out`."""
import json
import os
import threading
import time
import urllib.error
import urllib.request

import pytest

import _programs as P
from x_harness import cli
from x_harness.benchmarks import make_benchmark
from x_harness.harness import monitor as M
from x_harness.harness.evolution import EvolutionLoop
from x_harness.harness.replay import export_replay
from x_harness.harness.runner import evaluate
from x_harness.harness.vlm import ScriptedVLM


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_incremental_rounds_json_written_during_evolution_and_out_validation(tmp_path):
    bench = make_benchmark("mock")
    with pytest.raises(ValueError, match=r"\.py"):
        EvolutionLoop(bench, "button_unmask_swap", ScriptedVLM([]), seeds=[1000], rounds=1,
                      out=str(tmp_path / "bad.txt"))

    out = tmp_path / "evo" / "prog.py"
    rounds_file = tmp_path / "evo" / "prog.rounds.json"
    observed_mid_run = []

    def scripted(_contents, _system):
        # Round 0 must already be persisted on disk before the first revision VLM call finishes.
        if rounds_file.is_file():
            observed_mid_run.append(json.loads(rounds_file.read_text(encoding="utf-8")))
        return P.fenced(P.swap(track=True))

    loop = EvolutionLoop(
        bench, "button_unmask_swap", ScriptedVLM([P.fenced(P.swap(track=False)), scripted]),
        seeds=[1000, 1001], rounds=1, out=str(out), start="draft", multimodal=False,
    )
    loop.run()
    assert observed_mid_run and observed_mid_run[0][0]["round"] == 0
    assert observed_mid_run[0][0]["benchmark"] == "mock" and observed_mid_run[0][0]["task"] == "button_unmask_swap"
    final_rounds = json.loads(rounds_file.read_text(encoding="utf-8"))
    assert len(final_rounds) == 2 and final_rounds[1]["verdict"] == "promoted"


def test_cli_run_out_writes_structured_report_and_monitor_discovers_all_four_kinds(tmp_path, capsys):
    # 1. `xharness run --out --replay` produces both JSON report and custom-title HTML replay
    run_dir = tmp_path / "runs"
    report_path = run_dir / "pick_report.json"
    replay_path = run_dir / "custom_replay.html"
    prog = tmp_path / "pick.py"
    prog.write_text(P.pick(), encoding="utf-8")
    code = cli.main([
        "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(prog),
        "--seeds", "1000,1001", "--out", str(report_path), "--replay", str(replay_path),
    ])
    capsys.readouterr()
    assert code == 0 and report_path.is_file() and replay_path.is_file()
    report_doc = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_doc["benchmark"] == "mock" and report_doc["task"] == "pick_cube"
    assert report_doc["successes"] == 2 and report_doc["n"] == 2 and report_doc["replay"] == str(replay_path)
    assert all("trace" not in ep and "diagnostics" not in ep for ep in report_doc["episodes"])

    # Also write a custom-title replay HTML (does NOT contain default "X-Harness Replay" title string)
    bench = make_benchmark("mock")
    raw_report = evaluate(bench, P.pick(), "pick_cube", [1000], trace=True)
    custom_html = run_dir / "alt_view.html"
    export_replay(raw_report, custom_html, benchmark="mock", task="pick_cube", title="Custom Lab Inspection")
    assert "X-Harness Replay" not in custom_html.read_text(encoding="utf-8")

    # 2. Frozen manifest + sibling .rounds.json
    evo_out = run_dir / "frozen_dir" / "cand.py"
    EvolutionLoop(
        bench, "button_unmask_swap", ScriptedVLM([P.fenced(P.swap(track=False)), P.fenced(P.swap(track=True))]),
        seeds=[1000, 1001], rounds=1, out=str(evo_out), start="draft", multimodal=False,
    ).run()

    # 3. Standalone in-progress .rounds.json (no sibling .py yet)
    live_rounds = run_dir / "live_evo" / "wip.rounds.json"
    live_rounds.parent.mkdir(parents=True)
    live_rounds.write_text(json.dumps([
        {"round": 0, "verdict": "start:draft", "benchmark": "mock", "task": "pick_cube",
         "scores": {"draft": {"successes": 1, "n": 2, "rate": 0.5}}},
    ]), encoding="utf-8")

    # 4. Symlink escaping root and .venv directory must be ignored
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"episodes": [], "successes": 0, "n": 0}), encoding="utf-8")
    os.symlink(outside, run_dir / "escape.json")
    ignored_venv = run_dir / ".venv" / "fake.json"
    ignored_venv.parent.mkdir()
    ignored_venv.write_text(json.dumps({"episodes": [], "successes": 0, "n": 0}), encoding="utf-8")

    snap = M.scan_runs(run_dir)
    kinds = {r["kind"] for r in snap["runs"]}
    assert kinds == {"run", "replay", "frozen", "evolution"}
    names = {r["name"] for r in snap["runs"]}
    assert "Custom Lab Inspection" in names
    assert "escape" not in names and "fake" not in names
    # Replay summary in /api/runs list must not include frame blobs
    for r in snap["runs"]:
        assert "frames" not in r and "episodes" not in r
    # Run report cross-linked its replay_id
    run_rec = next(r for r in snap["runs"] if r["kind"] == "run")
    assert run_rec["replay_id"] in snap["replay_paths"]
    # In-progress evolution marked running
    evo_rec = next(r for r in snap["runs"] if r["kind"] == "evolution")
    assert evo_rec["status"] == "running" and evo_rec["rate"] == 0.5


def test_monitor_http_auth_security_and_fast_sse_shutdown(tmp_path, monkeypatch):
    # Non-loopback host without token is refused
    with pytest.raises(ValueError, match="non-loopback"):
        M.serve(tmp_path, host="0.0.0.0", port=0)

    # Seed one replay HTML
    bench = make_benchmark("mock")
    rep = evaluate(bench, P.pick(), "pick_cube", [1000], trace=True)
    export_replay(rep, tmp_path / "demo.html", benchmark="mock", task="pick_cube")
    ready = tmp_path / "ready.json"
    tok = "tok-local-test"
    parse_calls = []
    orig_extract = M._extract_replay_meta

    def counted_extract(path):
        parse_calls.append(path)
        return orig_extract(path)

    monkeypatch.setattr(M, "_extract_replay_meta", counted_extract)
    srv = M.serve(tmp_path, host="127.0.0.1", port=0, token=tok, ready_file=str(ready), background=True)
    try:
        info = json.loads(ready.read_text(encoding="utf-8"))
        base = f"http://127.0.0.1:{info['port']}"
        assert info["token"] is True

        # Dashboard shell loads; protected API rejects missing / bad token with 401
        st_root, html_bytes = _get(f"{base}/")
        assert st_root == 200 and b"X-Harness Monitor" in html_bytes
        st_unauth, _ = _get(f"{base}/api/runs")
        assert st_unauth == 401
        st_bad, _ = _get(f"{base}/api/runs", headers={"Authorization": "Bearer wrong"})
        assert st_bad == 401

        # Authorized requests return discovered runs, details, and exact replay HTML; cache avoids re-parsing
        auth = {"Authorization": f"Bearer {tok}"}
        st_ok, body = _get(f"{base}/api/runs", headers=auth)
        assert st_ok == 200
        runs_doc = json.loads(body)
        assert runs_doc["count"] == 1
        assert len(parse_calls) == 1
        st_ok2, _ = _get(f"{base}/api/runs", headers=auth)
        assert st_ok2 == 200 and len(parse_calls) == 1
        rid = runs_doc["runs"][0]["id"]

        st_det, det_body = _get(f"{base}/api/run?id={rid}", headers=auth)
        assert st_det == 200 and json.loads(det_body)["benchmark"] == "mock"
        st_rep, rep_body = _get(f"{base}/replay/{rid}", headers=auth)
        assert st_rep == 200 and b'id="replay-data"' in rep_body

        # Unknown / traversal replay IDs return 404
        st_trav, _ = _get(f"{base}/replay/..%2F..%2Fetc%2Fpasswd", headers=auth)
        assert st_trav == 404

        # Open an active SSE stream, verify first update event, then confirm fast shutdown (< 2s)
        sse_got = threading.Event()

        def consume_sse():
            req = urllib.request.Request(f"{base}/api/events", headers=auth)
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    for raw in resp:
                        if raw.startswith(b"event: update"):
                            sse_got.set()
                        if srv.stop_event.is_set():
                            break
            except Exception:  # noqa: BLE001
                pass

        t = threading.Thread(target=consume_sse, daemon=True)
        t.start()
        assert sse_got.wait(timeout=3.0)
        t0 = time.monotonic()
        srv.shutdown()
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0
        t.join(timeout=2.0)
    finally:
        srv.server_close()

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
"""Tests for the zero-dependency stateless MCP JSON-RPC 2.0 server (`xharness serve-mcp`)."""
import http.client
import io
import json
import urllib.error
import urllib.request

import pytest

import _programs as P
import x_harness
from x_harness.harness import mcp as M


def _call_tool(name, arguments=None, req_id=1):
    resp = M.handle_message({
        "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    })
    assert resp is not None and "result" in resp
    res = resp["result"]
    data = json.loads(res["content"][0]["text"])
    return res["isError"], data


def _http_post(url, payload, headers=None):
    raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_mcp_stdio_protocol_notifications_errors_and_stdout_redirect(monkeypatch):
    # Verify stdout printing inside a handler is redirected to stderr and never corrupts JSON-RPC stdout
    orig_ping = M._HANDLERS["list_benchmarks"]

    def noisy(args):
        print("NOISY_STDOUT_SHOULD_GO_TO_STDERR")
        return orig_ping(args)

    monkeypatch.setitem(M._HANDLERS, "list_benchmarks", noisy)
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),  # notification -> silent!
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_benchmarks"}}),
        json.dumps({"jsonrpc": "2.0", "id": 5, "method": "no/such/method"}),
        "{not-json",
    ]
    buf_in = io.StringIO("\n".join(lines) + "\n")
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    monkeypatch.setattr("sys.stderr", buf_err)
    M.serve_stdio(stdin=buf_in, stdout=buf_out)

    out_lines = [json.loads(ln) for ln in buf_out.getvalue().splitlines() if ln.strip()]
    assert len(out_lines) == 6  # notification emitted no response!
    assert out_lines[0]["id"] == 1 and out_lines[0]["result"]["serverInfo"]["version"] == x_harness.__version__
    assert out_lines[1]["id"] == 2 and out_lines[1]["result"] == {}
    tool_names = [t["name"] for t in out_lines[2]["result"]["tools"]]
    assert len(tool_names) == 7 and "evaluate_program" in tool_names
    assert out_lines[3]["id"] == 4 and out_lines[3]["result"]["isError"] is False
    assert "NOISY_STDOUT_SHOULD_GO_TO_STDERR" in buf_err.getvalue()
    assert out_lines[4]["error"]["code"] == -32601
    assert out_lines[5]["error"]["code"] == -32700


def test_mcp_all_seven_tools_and_safety_boundaries(tmp_path):
    # 1. list_benchmarks
    err, bms = _call_tool("list_benchmarks")
    assert not err and any(b["name"] == "mock" for b in bms["benchmarks"])

    # 2. list_tasks (mock + libero with LIBERO-PRO condition)
    err, m_tasks = _call_tool("list_tasks", {"benchmark": "mock"})
    assert not err and m_tasks["count"] == 3
    err, lb_tasks = _call_tool("list_tasks", {"benchmark": "libero", "condition": "swap"})
    assert not err and lb_tasks["count"] == 40 and lb_tasks["condition"] == "swap"

    # 3. recommend_tier with exact keyword-only kwargs
    err, rec = _call_tool("recommend_tier", {
        "has_policy": True, "in_distribution": False, "offline_success": 0.6, "train_episodes": 10,
    })
    assert not err and rec["tier"] == "semi_online" and rec["policy_use"] == "subgoals_and_logic"
    err_bad, bad_rec = _call_tool("recommend_tier", {"base_policy_sr": 0.5})
    assert err_bad and "unknown arguments" in bad_rec["error"]

    # 4. doctor (parity with xharness doctor --json: optional, environment, conditional fixes)
    err, doc = _call_tool("doctor", {"benchmark": "mock"})
    assert not err and doc["benchmarks"][0]["ok"] is True
    assert "optional" in doc and "environment" in doc and "fixes" not in doc["benchmarks"][0]
    err_lb, doc_lb = _call_tool("doctor", {"benchmark": "libero"})
    assert not err_lb and doc_lb["benchmarks"][0]["name"] == "libero" and doc_lb["benchmarks"][0].get("fixes")

    # 5. audit_program: static-only by default (does NOT execute module-level code!)
    side_effect_prog = (
        "BOOM = 1 / 0\n"
        "class Program:\n"
        "    def set_task(self, instruction, obs, vision): pass\n"
        "    def get_action(self): return {'control': 'done'}\n"
        "    def update_step(self, outcome, obs, vision): pass\n"
    )
    err, a_static = _call_tool("audit_program", {"source": side_effect_prog})
    assert not err and a_static["ok"] is True and a_static["instantiated"] is False
    err, a_inst = _call_tool("audit_program", {"source": side_effect_prog, "instantiate": True})
    assert not err and a_inst["ok"] is False and a_inst["instantiated"] is True
    assert any("ZeroDivisionError" in p for p in a_inst["problems"])
    err, a_bad = _call_tool("audit_program", {"source": "import os\n" + P.pick()})
    assert not err and a_bad["ok"] is False

    # 6. evaluate_program: succeeds on train seeds, refuses test seeds / allow_test
    err, ev = _call_tool("evaluate_program", {
        "benchmark": "mock", "task": "pick_cube", "source": P.pick(), "seeds": [1000, 1001],
    })
    assert not err and ev["successes"] == 2 and ev["n"] == 2 and ev["split"] == "train"
    for bad_args in (
        {"benchmark": "mock", "task": "pick_cube", "source": P.pick(), "seeds": [0]},
        {"benchmark": "mock", "task": "pick_cube", "source": P.pick(), "split": "test"},
        {"benchmark": "mock", "task": "pick_cube", "source": P.pick(), "allow_test": True},
        {"benchmark": "mock", "task": "pick_cube", "source": P.pick(), "options": {"allow_test": True}},
        {"benchmark": "mock", "task": "pick_cube", "source": P.pick(), "options": {"bogus": 1}},
        {"benchmark": "mock", "task": "pick_cube", "source": P.pick(), "options": "bad"},
        {"benchmark": "mock", "task": "pick_cube", "source": P.pick(), "seeds": list(range(1000, 1025))},
    ):
        err_t, msg_t = _call_tool("evaluate_program", bad_args)
        assert err_t is True and "error" in msg_t

    # 7. list_released_programs reads programs/manifest.json directly (no scripts/ import)
    manifest_dir = tmp_path / "hf_ds" / "programs"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "manifest.json").write_text(json.dumps({
        "programs": [
            {"program_id": "p1", "benchmark": "libero", "task": "libero_10_t1", "vlm_model": "claude-opus-5.5",
             "role": "evolved_final", "round": 8, "rel_path": "programs/libero/p1.py"},
            {"program_id": "p2", "benchmark": "mock", "task": "pick_cube", "vlm_model": "gemini",
             "role": "evolved_tested_snapshot", "round": 2, "rel_path": "programs/mock/p2.py"},
        ],
    }), encoding="utf-8")
    err, listed = _call_tool("list_released_programs", {
        "local_dir": str(tmp_path / "hf_ds"), "benchmark": "libero", "role": "evolved_final",
    })
    assert not err and listed["total"] == 1 and listed["programs"][0]["program_id"] == "p1"


def test_mcp_http_auth_health_and_notification_204(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="non-loopback"):
        M.serve_http(host="0.0.0.0", port=0)

    ready = tmp_path / "mcp_ready.json"
    tok = "tok-local-test"
    srv = M.serve_http(host="127.0.0.1", port=0, token=tok, ready_file=str(ready), background=True)
    try:
        info = json.loads(ready.read_text(encoding="utf-8"))
        base = f"http://127.0.0.1:{info['port']}"

        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            health = json.loads(r.read())
            assert r.status == 200 and health["ok"] is True and len(health["tools"]) == 7

        st_unauth, _ = _http_post(f"{base}/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert st_unauth == 401
        st_bad, _ = _http_post(f"{base}/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                               headers={"Authorization": "Bearer wrong"})
        assert st_bad == 401

        auth = {"Authorization": f"Bearer {tok}"}
        st_ping, body_ping = _http_post(f"{base}/mcp", {"jsonrpc": "2.0", "id": 9, "method": "ping"}, headers=auth)
        assert st_ping == 200 and json.loads(body_ping) == {"jsonrpc": "2.0", "id": 9, "result": {}}

        st_notif, body_notif = _http_post(f"{base}/mcp", {"jsonrpc": "2.0", "method": "notifications/initialized"},
                                          headers=auth)
        assert st_notif == 204 and body_notif == b""

        # Invalid Content-Length returns 400; oversized Content-Length returns 413
        conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=5)
        try:
            conn.putrequest("POST", "/mcp")
            conn.putheader("Authorization", f"Bearer {tok}")
            conn.putheader("Content-Length", "abc")
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == 400
            resp.read()
        finally:
            conn.close()

        monkeypatch.setattr(M, "MAX_BODY_BYTES", 32)
        st_big, _ = _http_post(f"{base}/mcp", {"jsonrpc": "2.0", "id": 10, "method": "ping", "params": {"pad": "x" * 40}},
                               headers=auth)
        assert st_big == 413
    finally:
        srv.shutdown()
        srv.server_close()

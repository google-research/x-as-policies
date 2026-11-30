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
"""x_harness/policies/transports.py: the HTTP and OpenPI websocket transports and the pinned-numerics helpers."""
import os
import sys
import threading
from types import ModuleType

import numpy as np
import pytest

from x_harness.core.errors import InfrastructureError
from x_harness.policies import transports as T

LOAD, REQUIRE = "--xla_gpu_load_autotune_results_from=", "--xla_gpu_require_complete_aot_autotune_results=true"
DUMP = "--xla_gpu_dump_autotune_results_to="


@pytest.fixture
def recording(tmp_path, monkeypatch):
    """A recorded autotune file, in a clean XLA/JAX process state."""
    monkeypatch.setenv("XLA_FLAGS", "")
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    path = tmp_path / "tune" / "policy.textproto"
    path.parent.mkdir()
    path.write_text('version: 3\nresults { hlo: "a" }\n')
    return path


def test_configure_loads_the_recording_and_requires_it_complete(recording):
    ident = T.configure_xla(recording)
    assert os.environ["XLA_FLAGS"].split() == [f"{LOAD}{recording}", REQUIRE]
    assert ident == T.numerics_id(recording) == T.expected_numerics(recording) and ident != T.UNPINNED
    assert ident.startswith("xla_autotune:") and len(ident) == len("xla_autotune:") + 16
    recording.write_text('version: 3\nresults { hlo: "b" }\n')
    assert T.expected_numerics(recording) != ident              # the id follows the bytes of the recording


def test_configure_refuses_to_run_unpinned(recording, tmp_path):
    with pytest.raises(FileNotFoundError, match="record them first"):
        T.configure_xla(tmp_path / "missing.textproto")
    with pytest.raises(FileNotFoundError):
        T.configure_xla()
    assert os.environ["XLA_FLAGS"] == ""
    assert T.expected_numerics(tmp_path / "missing.textproto") == T.UNPINNED == T.expected_numerics(None)


def test_record_mode_autotunes_freshly_and_reports_unpinned(recording, tmp_path):
    assert T.configure_xla(record=tmp_path / "out.textproto") == T.UNPINNED
    assert os.environ["XLA_FLAGS"].split() == [f"{DUMP}{tmp_path / 'out.textproto'}"]


def test_configure_keeps_other_flags_and_rejects_competing_autotune_settings(recording, monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/tmp/x")
    T.configure_xla(recording)
    assert os.environ["XLA_FLAGS"].split() == ["--xla_dump_to=/tmp/x", f"{LOAD}{recording}", REQUIRE]
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=0")
    with pytest.raises(ValueError, match="autotun"):
        T.configure_xla(recording)


def test_configure_after_jax_import_is_refused(recording, monkeypatch):
    monkeypatch.setitem(sys.modules, "jax", ModuleType("jax"))
    with pytest.raises(RuntimeError, match="before JAX"):
        T.configure_xla(recording)
    assert os.environ["XLA_FLAGS"] == ""


# ---------------------------------------------------------------- HTTP
class Reacher:
    name = "reacher"

    def __init__(self):
        self.seen, self.seeds, self.fail = [], [], False

    def reset(self, seed):
        self.seeds.append(seed)

    def predict(self, obs, instruction):
        if self.fail:
            raise RuntimeError("checkpoint not loaded")
        self.seen.append((instruction, obs["state"].copy(), {k: v.shape for k, v in obs["images"].items()}))
        return np.tile(obs["state"][:3] + 1.0, (4, 1)) if "chunk" in instruction else obs["state"][:3] * 2


def test_http_policy_round_trip_and_faults(monkeypatch):
    policy = Reacher()
    server = T.serve_policy_http(policy, port=0, background=True)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        client = T.HTTPPolicyTransport(url)
        assert client.health() == {"ok": True, "policy": "reacher"}
        client.reset(7)
        image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        one = client.act("push the cube", [0.5, 1.0, 1.5, 9.0], {"front": image})
        assert one.shape == (1, 3) and one.tolist() == [[1.0, 2.0, 3.0]]             # one action becomes one row
        chunk = client.act("chunk", np.array([0.5, 1.0, 1.5]), {"front": image, "wrist": image})
        assert chunk.shape == (4, 3) and chunk[0].tolist() == [1.5, 2.0, 2.5] and client.calls == 2
        assert policy.seeds == [7] and policy.seen[0][0] == "push the cube"
        assert policy.seen[0][1].tolist() == [0.5, 1.0, 1.5, 9.0] and policy.seen[1][2] == {
            "front": (4, 6, 3), "wrist": (4, 6, 3)}
        assert T.unpack_image(T.pack_image(image)).tolist() == image.tolist()
        policy.fail = True
        with pytest.raises(InfrastructureError, match="checkpoint not loaded"):       # never a policy failure
            client.act("push", [0.0, 0.0, 0.0], {})
        with pytest.raises(InfrastructureError):
            client._call("no_such_route", {})
        monkeypatch.setenv(T.URL_ENV, url + "/")
        assert T.HTTPPolicyTransport().url == url                                    # the address from the env
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(InfrastructureError, match="failed"):
        T.HTTPPolicyTransport("http://127.0.0.1:9", timeout=2).health()
    monkeypatch.delenv(T.URL_ENV)
    with pytest.raises(InfrastructureError, match="no policy server"):
        T.HTTPPolicyTransport()


def test_checked_actions():
    good = T.checked_actions({"actions": [[0.0] * 7] * 5}, 7, min_rows=5)
    assert good.shape == (5, 7) and good.dtype == np.float64
    for reply in ({"actions": [[0.0] * 6]}, {"actions": [[float("nan")] * 7]}, {"actions": "x"}, {}, {"actions": []},
                  {"actions": [[0.0] * 7] * 4}):
        with pytest.raises(InfrastructureError):
            T.checked_actions(reply, 7, min_rows=5)


# ---------------------------------------------------------------- OpenPI websocket
def test_msgpack_numpy_encoding_matches_the_openpi_wire_format():
    pytest.importorskip("msgpack")
    import functools

    import msgpack
    pack = functools.partial(msgpack.packb, default=T._pack_array)
    unpack = functools.partial(msgpack.unpackb, object_hook=T._unpack_array)
    value = {"observation/image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3), "state": np.float32(0.5),
             "prompt": "open the drawer", "nested": [np.ones(2)]}
    back = unpack(pack(value))
    assert back["observation/image"].dtype == np.uint8 and back["observation/image"].shape == (2, 2, 3)
    assert back["prompt"] == "open the drawer" and back["state"] == np.float32(0.5) and back["nested"][0].tolist() == [1, 1]
    raw = msgpack.unpackb(pack({"a": np.zeros((1, 2), np.float32)}))["a"]
    assert raw[b"__ndarray__"] is True and raw[b"dtype"] == "<f4" and raw[b"shape"] == [1, 2] and len(raw[b"data"]) == 8
    with pytest.raises(ValueError, match="unsupported dtype"):
        pack({"a": np.array([object()])})
    packb, unpackb = T.msgpack_numpy()                           # whichever implementation is installed agrees
    assert unpackb(packb(value))["observation/image"].tolist() == value["observation/image"].tolist()


@pytest.fixture
def ws_server():
    pytest.importorskip("websockets")
    pytest.importorskip("msgpack")
    import websockets.sync.server as WS
    packb, unpackb = T.msgpack_numpy()
    state = {"requests": [], "mode": "ok"}

    def handler(ws):
        ws.send(packb({"checkpoint": "demo", "action_dim": 7}))
        for raw in ws:
            request = unpackb(raw)
            state["requests"].append(request)
            if state["mode"] == "text":
                ws.send("Traceback: the policy raised")
            elif request.get("reset"):
                ws.send(packb({"reset_finished": True, "seed": request["seed"] if state["mode"] == "ok" else -1}))
            elif "images" in request:
                ws.send(packb({"add_buffer_finished": state["mode"] == "ok"}))
            else:
                ws.send(packb({"actions": np.full((5, 7), 0.25, np.float32), "prompt": request["prompt"]}))

    server = WS.serve(handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield state, f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
    server.shutdown()


def test_websocket_transport_talks_the_openpi_protocol(ws_server):
    state, url = ws_server
    t = T.OpenPIWebSocketTransport(url, timeout=10)
    assert t.metadata == {"checkpoint": "demo", "action_dim": 7}
    reply = t.infer({"observation/image": np.zeros((4, 4, 3), np.uint8), "prompt": "lift the pot"})
    assert reply["actions"].shape == (5, 7) and reply["prompt"] == "lift the pot"
    assert state["requests"][0]["observation/image"].shape == (4, 4, 3)
    assert t.reset(7) == {"reset_finished": True, "seed": 7}
    assert t.add_buffer({"images": [], "states": []}) == {"add_buffer_finished": True}
    state["mode"] = "wrong"
    with pytest.raises(InfrastructureError, match="did not acknowledge the requested seed"):
        t.reset(7)
    with pytest.raises(InfrastructureError, match="history update"):
        t.add_buffer({"images": []})
    state["mode"] = "text"
    with pytest.raises(InfrastructureError, match="the policy raised"):
        t.infer({"prompt": "x"})
    t.close()
    with pytest.raises(InfrastructureError, match="failed"):
        t.infer({"prompt": "x"})
    with pytest.raises(InfrastructureError, match="cannot connect"):
        T.OpenPIWebSocketTransport("ws://127.0.0.1:9", timeout=2)


def test_ws_url_target_preserves_scheme_default_ports_and_paths():
    assert T.ws_url_target("ws://127.0.0.1:8000") == ("ws://127.0.0.1:8000", "127.0.0.1", 8000)
    assert T.ws_url_target("wss://policy.example.com/v1/ws") == ("wss://policy.example.com/v1/ws", "policy.example.com", 443)
    assert T.ws_url_target("ws://policy.example.com/v1") == ("ws://policy.example.com/v1", "policy.example.com", 80)
    assert T.ws_url_target("https://policy.example.com:8443/ws?k=1") == (
        "wss://policy.example.com:8443/ws?k=1", "policy.example.com", 8443)
    with pytest.raises(InfrastructureError, match="invalid WebSocket"):
        T.ws_url_target("ftp://example.com")


def test_http_policy_reset_tolerates_404_stateless_servers():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class StatelessHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            code = 404 if self.path == "/reset" else 500
            body = b'{"error": "not found"}'
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), StatelessHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = T.HTTPPolicyTransport(f"http://127.0.0.1:{srv.server_address[1]}", timeout=5)
        assert client.reset(7) == {"ok": True, "stateless": True}
        with pytest.raises(InfrastructureError, match="500"):
            client.act("lift", [0.0], {})
    finally:
        srv.shutdown()
        srv.server_close()

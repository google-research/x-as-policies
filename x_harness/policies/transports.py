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
"""The two ways this package talks to a base-policy server, and a small server for policies written in Python.

OpenPIWebSocketTransport   the OpenPI websocket protocol (msgpack with numpy arrays): the server sends its metadata
                           on connect, then answers one observation dict with {"actions": (N, D), ...}. Optional
                           acknowledged per-episode reset and history calls for servers that support them.
HTTPPolicyTransport        POST /act {"task", "state", "images": {camera: {"shape", "data"}}} -> {"actions": N x D};
                           GET /health; POST /reset {"seed"}. Images travel as base64 uint8 bytes with their shape.
serve_policy_http          serves any object with predict(obs, instruction) and reset(seed) over that HTTP protocol.

Every transport, server or reply fault raises InfrastructureError, so it can never be scored as a policy failure.
websockets and msgpack are imported only when a websocket transport is built.

Pinned numerics. A JAX policy server autotunes its GPU kernels at the first compile, and near-tied kernels win by
timing noise, so two server processes can return slightly different actions for the same input. Loading one recorded
set of autotune results makes every process choose the same kernels. numerics_id names a recording by its bytes;
configure_xla sets XLA_FLAGS for a server process (call it before JAX is imported); a client can compare the id in
the server's metadata with expected_numerics of the same file.
"""
import base64
import hashlib
import json
import os
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from x_harness.core.errors import InfrastructureError

URL_ENV = "XHARNESS_POLICY_URL"
UNPINNED = "unpinned"


def policy_url(url=None):
    """The server address: the argument, else XHARNESS_POLICY_URL; InfrastructureError when neither is set."""
    value = (url or os.environ.get(URL_ENV) or "").rstrip("/")
    if not value:
        raise InfrastructureError(f"no policy server: pass url=... or set {URL_ENV}")
    return value


def ws_url_target(url):
    """Normalize a WebSocket policy URL -> (ws_url, hostname, port), preserving wss://, paths and default ports."""
    raw = str(url).strip().rstrip("/")
    if "://" not in raw:
        raw = "ws://" + raw
    parsed = urllib.parse.urlparse(raw)
    scheme = {"http": "ws", "https": "wss"}.get(parsed.scheme, parsed.scheme)
    if scheme not in ("ws", "wss") or not parsed.hostname:
        raise InfrastructureError(f"invalid WebSocket policy URL: {url!r}")
    port = parsed.port or (443 if scheme == "wss" else 80)
    ws_url = urllib.parse.urlunparse((scheme, parsed.netloc, parsed.path, parsed.params, parsed.query, ""))
    return ws_url, parsed.hostname, port


# ---------------------------------------------------------------- OpenPI websocket
def _pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def msgpack_numpy():
    """(packb, unpackb) of the OpenPI msgpack-numpy wire format: openpi_client's own when it is installed, otherwise
    the same encoding on plain msgpack (arrays as {__ndarray__, data, dtype, shape})."""
    try:
        from openpi_client import msgpack_numpy as mn
        return mn.packb, mn.unpackb
    except ImportError:
        import functools

        import msgpack
        return (functools.partial(msgpack.packb, default=_pack_array),
                functools.partial(msgpack.unpackb, object_hook=_unpack_array))


class OpenPIWebSocketTransport:
    """One connection to an OpenPI websocket policy server. metadata is the dict the server sent on connect."""

    def __init__(self, url=None, timeout=120.0, connect_timeout=None):
        self.url, self.timeout = policy_url(url), float(timeout)
        try:
            import websockets.sync.client
            self._pack, self._unpack = msgpack_numpy()
            self._connection = websockets.sync.client.connect(
                self.url, compression=None, max_size=None, open_timeout=connect_timeout or self.timeout,
                close_timeout=5, ping_interval=None)
            # connect() is a context manager; entering it by hand keeps the connection open for this object's life
            self.ws = self._connection.__enter__()
            self.metadata = self._receive()
        except InfrastructureError:
            self.close()
            raise
        except Exception as exc:  # noqa: BLE001  (missing package, refused connection, handshake, timeout)
            self.close()
            raise InfrastructureError(f"policy server {self.url}: cannot connect: {type(exc).__name__}: {exc}") from exc

    def _receive(self):
        response = self.ws.recv(timeout=self.timeout)
        if isinstance(response, str):
            raise InfrastructureError(f"policy server {self.url} error: {response[-500:]}")
        result = self._unpack(response)
        if not isinstance(result, dict):
            raise InfrastructureError(f"policy server {self.url}: the reply is not a mapping")
        return result

    def request(self, data):
        try:
            self.ws.send(self._pack(data))
            return self._receive()
        except InfrastructureError:
            raise
        except Exception as exc:  # noqa: BLE001  (closed connection, timeout)
            raise InfrastructureError(f"policy server {self.url} failed: {type(exc).__name__}: {exc}") from exc

    def infer(self, observation):
        """The server's reply to one observation dict; its "actions" are checked by the caller."""
        return self.request(observation)

    def reset(self, seed):
        """Reset the server's per-episode random stream; the server must acknowledge the seed."""
        result = self.request({"reset": True, "seed": int(seed)})
        if result.get("reset_finished") is not True or result.get("seed") != seed:
            raise InfrastructureError(f"policy server {self.url} did not acknowledge the requested seed")
        return result

    def add_buffer(self, buffer):
        """Send a history buffer to a server that keeps one; the server must acknowledge it."""
        result = self.request(buffer)
        if result.get("add_buffer_finished") is not True:
            raise InfrastructureError(f"policy server {self.url} did not acknowledge the history update")
        return result

    def close(self):
        connection, self._connection = getattr(self, "_connection", None), None
        if connection is not None:
            try:
                connection.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass


def checked_actions(reply, dim, min_rows=1, what="policy server"):
    """reply["actions"] as a finite float64 (N, dim) array with N >= min_rows, or InfrastructureError."""
    try:
        actions = np.asarray(reply.get("actions"), dtype=np.float64)
    except (TypeError, ValueError, AttributeError) as exc:
        raise InfrastructureError(f"{what} returned non-numeric actions") from exc
    if actions.ndim != 2 or actions.shape[1] != dim or len(actions) < min_rows or not np.isfinite(actions).all():
        raise InfrastructureError(f"{what} returned actions of shape {actions.shape}, expected (N >= {min_rows}, {dim})")
    return actions


# ---------------------------------------------------------------- HTTP /act
def pack_image(image):
    a = np.ascontiguousarray(image, dtype=np.uint8)
    return {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}


def unpack_image(value):
    return np.frombuffer(base64.b64decode(value["data"]), dtype=np.uint8).reshape(value["shape"]).copy()


class HTTPPolicyTransport:
    """Client of an HTTP policy server (POST /act, GET /health, POST /reset)."""

    def __init__(self, url=None, timeout=30.0):
        self.url, self.timeout = policy_url(url), float(timeout)
        self.calls, self.seconds = 0, 0.0

    def _call(self, route, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(f"{self.url}/{route}", data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:200]
            raise InfrastructureError(f"policy server {self.url}/{route} failed ({exc.code}): {body or exc}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise InfrastructureError(f"policy server {self.url}/{route} failed: {exc}") from exc
        if not isinstance(reply, dict) or "error" in reply:
            raise InfrastructureError(f"policy server {self.url}/{route} error: {reply}")
        return reply

    def health(self):
        return self._call("health")

    def reset(self, seed):
        try:
            return self._call("reset", {"seed": int(seed)})
        except InfrastructureError as exc:
            if isinstance(exc.__cause__, urllib.error.HTTPError) and exc.__cause__.code in (404, 405):
                return {"ok": True, "stateless": True}
            raise

    def act(self, task, state, images):
        """actions (N, D) float64 for an instruction, a state vector and {camera: uint8 (H, W, 3)}."""
        payload = {"task": str(task), "state": [float(v) for v in np.asarray(state, dtype=np.float64).reshape(-1)],
                   "images": {name: pack_image(image) for name, image in images.items()}}
        reply = self._call("act", payload)
        self.calls += 1
        self.seconds += float(reply.get("seconds") or 0.0)
        try:
            actions = np.asarray(reply["actions"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise InfrastructureError(f"policy server {self.url} returned no numeric actions") from exc
        if actions.ndim == 1:
            actions = actions[None]
        if actions.ndim != 2 or not len(actions) or not np.isfinite(actions).all():
            raise InfrastructureError(f"policy server {self.url} returned actions of shape {actions.shape}")
        return actions


def serve_policy_http(policy, host="127.0.0.1", port=8000, background=False):
    """Serve policy over HTTP. policy.predict(obs, instruction) gets obs = {"state": float64 vector, "images":
    {camera: uint8 (H, W, 3)}} and returns (D,) or (N, D) actions; policy.reset(seed) is optional. With
    background=True a daemon thread serves and the bound server is returned (server.shutdown() stops it)."""
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, payload):
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.rstrip("/") in ("", "/health"):
                self._send(200, {"ok": True, "policy": getattr(policy, "name", type(policy).__name__)})
            else:
                self._send(404, {"error": f"unknown route {self.path}"})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                route = self.path.rstrip("/")
                if route == "/reset":
                    with lock:
                        if hasattr(policy, "reset"):
                            policy.reset(int(body.get("seed", 0)))
                    return self._send(200, {"ok": True})
                if route != "/act":
                    return self._send(404, {"error": f"unknown route {self.path}"})
                obs = {"state": np.asarray(body.get("state", []), dtype=np.float64),
                       "images": {name: unpack_image(v) for name, v in (body.get("images") or {}).items()}}
                with lock:
                    actions = np.asarray(policy.predict(obs, str(body.get("task", ""))), dtype=np.float64)
                self._send(200, {"actions": (actions[None] if actions.ndim == 1 else actions).tolist()})
            except Exception as exc:  # noqa: BLE001  (the client reports it as an infrastructure error)
                self._send(200, {"error": f"{type(exc).__name__}: {exc}"})

    server = ThreadingHTTPServer((host, port), Handler)
    if background:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return server


# ---------------------------------------------------------------- pinned numerics
def numerics_id(path):
    """The id of one recorded set of XLA autotune results: a prefix of the sha256 of its bytes."""
    return "xla_autotune:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def expected_numerics(path=None):
    """numerics_id(path) when the recording exists, else "unpinned"."""
    return numerics_id(path) if path and Path(path).is_file() else UNPINNED


def configure_xla(path=None, record=None):
    """Set XLA_FLAGS for this process and return its numerics id. Call before JAX is imported.

    path: a recording to load (every kernel must be in it, so a missing one is a compile error instead of a silent
    fresh autotune). record: a file to write this process's fresh autotune results to (the id is "unpinned")."""
    if "jax" in sys.modules:
        raise RuntimeError("configure the policy numerics before JAX is imported")
    existing = os.environ.get("XLA_FLAGS", "")
    if "autotune" in existing:
        raise ValueError(f"XLA_FLAGS already controls autotuning: {existing}")
    if record:
        flags, ident = [f"--xla_gpu_dump_autotune_results_to={Path(record).resolve()}"], UNPINNED
    else:
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"no recorded XLA autotune results at {path}; record them first (record=...)")
        flags = [f"--xla_gpu_load_autotune_results_from={Path(path).resolve()}",
                 "--xla_gpu_require_complete_aot_autotune_results=true"]
        ident = numerics_id(path)
    os.environ["XLA_FLAGS"] = " ".join([existing, *flags]).strip()
    return ident

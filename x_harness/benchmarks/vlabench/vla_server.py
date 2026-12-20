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
"""Reference HTTP policy server for VLABench (stdlib + NumPy only; no model weights or JAX/torch included).

Matches the exact wire protocol expected by ``x_harness.benchmarks.vlabench.primitives.VLAClient``:
  GET  /health -> {"ok": true, "model": str, "checkpoint": str, "calls": int}
  POST /act    {"task": str, "state": [7 floats],
                "images": {"image"|"second_image"|"wrist_image": {"shape": [H, W, 3], "data": base64 uint8}}}
            -> {"actions": N x 7 float list, "seconds": float}

Plug in your own inference function ``fn(images, state, task) -> (N, 7) array`` via ``serve(fn, ...)`` or:
    python -m x_harness.benchmarks.vlabench.vla_server --callable my_pkg.my_mod:predict --port 8000
    python -m x_harness.benchmarks.vlabench.vla_server --policy mock --port 8000   # wire smoke test
"""
import argparse
import base64
import importlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ACTION_DIM = 7
DEFAULT_CHUNK = 10


def mock_policy(images, state, task):
    """Hold-current-state (10, 7) reference stub for testing VLABench wire connectivity."""
    del images, task
    base = np.zeros((DEFAULT_CHUNK, ACTION_DIM), dtype=np.float64)
    if len(state) >= ACTION_DIM:
        base[:] = np.asarray(state[:ACTION_DIM], dtype=np.float64)
    return base


def load_callable(spec):
    """Resolve 'package.module:attr' into a callable."""
    mod_name, sep, attr = str(spec).partition(":")
    if not sep or not mod_name or not attr:
        raise ValueError(f"callable must be 'module:attribute', got {spec!r}")
    fn = getattr(importlib.import_module(mod_name), attr)
    if not callable(fn):
        raise TypeError(f"{spec!r} is not callable")
    return fn


def _decode_images(raw_images):
    if not isinstance(raw_images, dict) or not raw_images:
        raise ValueError("images must be a non-empty dict of {camera: {'shape': [H, W, 3], 'data': base64}}")
    out = {}
    for name, item in raw_images.items():
        if not isinstance(item, dict) or "shape" not in item or "data" not in item:
            raise ValueError(f"camera {name!r} must have 'shape' and 'data'")
        shape = tuple(int(d) for d in item["shape"])
        arr = np.frombuffer(base64.b64decode(item["data"]), dtype=np.uint8).reshape(shape)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"camera {name!r} must be (H, W, 3) uint8, got {arr.shape}")
        out[name] = arr.copy()
    return out


def _make_handler(model_fn, *, model="custom", checkpoint="custom"):
    lock = threading.Lock()
    state = {"calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": model, "checkpoint": checkpoint, "calls": state["calls"]})
            else:
                self._send(404, {"error": self.path})

        def do_POST(self):
            if self.path != "/act":
                self._send(404, {"error": self.path})
                return
            started = time.monotonic()
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length))
                images = _decode_images(req["images"])
                vec = np.asarray(req["state"], dtype=np.float64).reshape(-1)
                if not np.isfinite(vec).all():
                    raise ValueError("state contains non-finite values")
                task = str(req["task"])
                with lock:
                    raw = model_fn(images, vec, task)
                    state["calls"] += 1
                actions = np.asarray(raw, dtype=np.float64)
                if actions.ndim != 2 or actions.shape[0] < 1 or actions.shape[1] != ACTION_DIM \
                        or not np.isfinite(actions).all():
                    raise ValueError(f"policy returned invalid shape {actions.shape}; expected (N, {ACTION_DIM})")
                self._send(200, {"actions": actions.tolist(), "seconds": round(time.monotonic() - started, 4)})
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, *args):
            pass

    return Handler


def serve(model_fn, *, host="127.0.0.1", port=0, model="custom", checkpoint="custom", ready_file=None,
          background=False):
    """Start the VLABench HTTP policy server. With background=True, serves in a daemon thread and returns it."""
    httpd = ThreadingHTTPServer((host, int(port)), _make_handler(model_fn, model=model, checkpoint=checkpoint))
    actual_port = httpd.server_address[1]
    if ready_file:
        tmp = str(ready_file) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"port": actual_port, "pid": os.getpid(), "model": model}, f)
        os.replace(tmp, ready_file)
    if background:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd
    print(f"VLABench reference VLA server ({model}) listening on http://{host}:{actual_port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description="Reference HTTP POST /act policy server for VLABench.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--policy", choices=("mock",), help="built-in reference stub (wire smoke test)")
    src.add_argument("--callable", metavar="MODULE:FN",
                     help="Python callable fn(images, state, task) -> (N, 7) float array")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--checkpoint", default="custom")
    ap.add_argument("--ready-file", default=None)
    args = ap.parse_args(argv)
    fn = mock_policy if args.policy == "mock" else load_callable(args.callable)
    name = args.model_name or (args.policy or args.callable)
    serve(fn, host=args.host, port=args.port, model=name, checkpoint=args.checkpoint, ready_file=args.ready_file)


if __name__ == "__main__":
    main()

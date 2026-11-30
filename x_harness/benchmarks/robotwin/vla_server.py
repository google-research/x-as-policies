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

"""A policy server for the "policy" control of RoboTwin 2.0: pi0.5 trained on RoboTwin 2.0 (SidneyXie/pi05_robotwin).

Run it in an environment with lerobot (tested with 0.6.1) on a GPU; it needs the checkpoint, which this package does
not ship.
  GET  /health -> {"ok": true, ...}
  POST /act {"task": str, "state": [14 floats], "images": {cam: {"shape": [H, W, 3], "data": b64 uint8}}}
       -> {"actions": 50 x 14 (the unnormalized chunk: absolute joint targets [left 6, left gripper, right 6, right
          gripper], RoboTwin's qpos action order), "seconds": float}
Inputs as the checkpoint was trained (lerobot/robotwin_unified, lerobot's envs/robotwin.py): cam_high = head_camera,
cam_left_wrist = left_camera, cam_right_wrist = right_camera, upright uint8 (4:3, the policy resizes them to 224 with
padding), state = RoboTwin's joint_action vector. The gated paligemma tokenizer is replaced by a local copy.
"""

import argparse
import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
STATE_DIM, ACTION_DIM = 14, 14


def load(checkpoint, tokenizer):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.compile_model = False  # the checkpoint asks for torch.compile max-autotune: minutes of warm-up per job
    policy = PI05Policy.from_pretrained(checkpoint, config=config)
    policy.to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=checkpoint,
                                         preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": tokenizer}})
    return policy, pre, post


class Server:
    def __init__(self, policy, pre, post):
        self.policy, self.pre, self.post = policy, pre, post
        self.lock = threading.Lock()
        self.calls = 0

    def act(self, req):
        state = np.asarray(req["state"], dtype=np.float32).reshape(-1)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError(f"state must be {STATE_DIM} finite floats, got shape {state.shape}")
        batch = {"observation.state": torch.from_numpy(state)[None], "task": [str(req["task"])]}
        for cam in CAMERAS:
            img = req["images"][cam]
            arr = np.frombuffer(base64.b64decode(img["data"]), dtype=np.uint8).reshape(img["shape"])
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"{cam} must be HxWx3 uint8, got {arr.shape}")
            batch[f"observation.images.{cam}"] = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float() / 255.0
        with self.lock, torch.inference_mode():
            self.policy.reset()
            chunk = self.post(self.policy.predict_action_chunk(self.pre(batch)))
            self.calls += 1
        chunk = chunk.detach().float().cpu().numpy().reshape(-1, ACTION_DIM)
        if not np.isfinite(chunk).all():
            raise ValueError("policy produced non-finite actions")
        return chunk


def make_handler(server):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "calls": server.calls})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/reset":
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                return self._send(200, {"ok": True})
            if self.path != "/act":
                return self._send(404, {"error": "not found"})
            started = time.monotonic()
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                chunk = server.act(req)
            except Exception as exc:  # reported to the client, which raises InfrastructureError
                return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
            self._send(200, {"actions": chunk.tolist(), "seconds": round(time.monotonic() - started, 4)})

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.expanduser("checkpoints/robotwin/pi05_robotwin"))
    ap.add_argument("--tokenizer", default=os.path.expanduser("checkpoints/robotwin/paligemma_tokenizer"))
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--ready_file", "--ready-file", dest="ready_file", default=None)
    args = ap.parse_args()
    t0 = time.monotonic()
    policy, pre, post = load(args.checkpoint, args.tokenizer)
    server = Server(policy, pre, post)
    # Warm-up on a dummy input of the env's camera size, so the first real call does not pay for compilation.
    dummy = {"task": "warm up", "state": [0.0] * STATE_DIM,
             "images": {c: {"shape": [240, 320, 3], "data": base64.b64encode(bytes(240 * 320 * 3)).decode()}
                        for c in CAMERAS}}
    w0 = time.monotonic()
    shape = server.act(dummy).shape
    print(f"loaded in {w0 - t0:.1f} s; warm-up chunk {shape} in {time.monotonic() - w0:.1f} s", flush=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(server))
    port = httpd.server_address[1]
    if args.ready_file:
        tmp = args.ready_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"port": port, "pid": os.getpid()}, f)
        os.replace(tmp, args.ready_file)
    print(f"serving on 127.0.0.1:{port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()

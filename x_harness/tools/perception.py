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
"""Client of the perception server (x_harness/tools/perception_server.py) and the wire encoding both sides use.

Policy code never talks to the network or to torch: it calls the Vision facade (x_harness/tools/vision.py), which
calls this client. Server and transport failures raise InfrastructureError; a request the server rejects as
malformed raises ToolInputError (a ValueError) inside the policy code. Images are uint8 (H, W, 3); points and boxes
are (row, col) pixels.

Wire encoding: JSON, with every numpy array as {"__array__": base64 bytes, "dtype", "shape"}. Object arrays are
refused in both directions, so decoding never unpickles anything.
"""
import base64
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping

import numpy as np

from x_harness.core.errors import InfrastructureError, ToolInputError

TOKEN_ENV = "XHARNESS_PERCEPTION_TOKEN"
URL_ENV = "XHARNESS_PERCEPTION_URL"
DEFAULT_URL = "http://127.0.0.1:8765"
ROUTES = ("health", "detect", "detect_masks", "track", "depth")


def encode(value):
    """A JSON-able copy of value: arrays become {"__array__", "dtype", "shape"}, numpy scalars Python scalars."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("object arrays cannot be sent")
        return {"__array__": base64.b64encode(np.ascontiguousarray(value).tobytes()).decode(),
                "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def decode(value):
    """The inverse of encode."""
    if isinstance(value, dict):
        if "__array__" in value:
            dtype = np.dtype(value["dtype"])
            if dtype.hasobject:
                raise ValueError("object arrays cannot be received")
            return np.frombuffer(base64.b64decode(value["__array__"]), dtype=dtype).reshape(value["shape"]).copy()
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


class PerceptionClient:
    """HTTP client of one perception server. post(route, payload) is the whole protocol; the named methods are
    conveniences over it. stats() reports the calls and their wall time per route."""

    def __init__(self, url=None, timeout=120.0, token=None, check=True):
        self.url = (url or os.environ.get(URL_ENV) or DEFAULT_URL).rstrip("/")
        self.timeout, self.token = float(timeout), token if token is not None else os.environ.get(TOKEN_ENV)
        self.calls = {}
        self.config = self.post("health", {}) if check else None

    def post(self, route, payload):
        try:
            data = json.dumps(encode(payload)).encode()
        except (TypeError, ValueError) as exc:
            raise ToolInputError(f"{route}: arguments cannot be sent: {exc}") from exc
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(f"{self.url}/{route}", data=data, headers=headers)
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = decode(json.loads(response.read()))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            try:
                err_obj = json.loads(detail)
                if isinstance(err_obj, dict) and err_obj.get("error"):
                    detail = str(err_obj["error"])
            except ValueError:
                pass
            raise InfrastructureError(
                f"perception server {self.url}/{route} failed ({exc.code}): {detail or exc}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise InfrastructureError(f"perception server {self.url}/{route} failed: {exc}") from exc
        finally:
            entry = self.calls.setdefault(route, {"n": 0, "seconds": 0.0})
            entry["n"] += 1
            entry["seconds"] = round(entry["seconds"] + time.monotonic() - started, 3)
        if not isinstance(reply, dict):
            raise InfrastructureError(f"perception server {route}: the reply is not an object")
        if reply.get("invalid_input"):
            raise ToolInputError(f"{route}: {reply.get('error')}")
        if "error" in reply:
            raise InfrastructureError(f"perception server {route} error: {reply['error']}")
        return reply["result"]

    def detect(self, image, text, threshold=None):
        """Open-vocabulary detections, best first: {"box": [r0, c0, r1, c1], "score", "label", "centroid": [row,
        col], "area", "mask_box", "mask_iou"}."""
        payload = {"image": np.ascontiguousarray(image), "text": text}
        if threshold is not None:
            payload["threshold"] = float(threshold)
        return self.post("detect", payload)

    def detect_masks(self, image, text, threshold=None):
        """detect, plus "mask" (bool H x W) per detection."""
        payload = {"image": np.ascontiguousarray(image), "text": text}
        if threshold is not None:
            payload["threshold"] = float(threshold)
        return self.post("detect_masks", payload)

    def track(self, frames, points, stride=None):
        """Point tracks through frames for queries [(frame, row, col), ...]: {"rc": float32 (T, N, 2), "visible":
        bool (T, N)}."""
        payload = {"frames": np.ascontiguousarray(frames), "points": [list(map(float, p)) for p in points]}
        if stride is not None:
            payload["stride"] = int(stride)
        return self.post("track", payload)

    def depth(self, image):
        """Relative inverse depth, float32 (H, W); only on a server started with --depth."""
        return self.post("depth", {"image": np.ascontiguousarray(image)})

    def stats(self):
        return {"server": self.config, "calls": {k: dict(v) for k, v in self.calls.items()}}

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

"""Client of the perception FM server (scripts/serve_fm_tools.py) for arm I6-fm.

Passed to the runner as its vision tool: the candidate process forwards `vision_tool.detect` and
`vision_tool.track` here (candidate_worker.FM_TOOLS), so the sandboxed tracker never touches the
network or torch. Server and transport failures raise InfrastructureError, which invalidates the
episode instead of scoring it; a request the server rejects as invalid raises ToolInputError (a
ValueError), which the candidate process raises inside the tracker. Images are uint8 (H, W, 3);
points and boxes are (row, col) pixels. tools limits the methods an arm may call (arm I6-track:
("track",)); calling another one raises ToolInputError.
"""
import json
import time
import urllib.error
import urllib.request

from avo_vla.evolution.candidate_worker import FM_TOOLS, PERC3D_TOOLS, decode, encode
from avo_vla.harness.contracts import InfrastructureError, ToolInputError
from avo_vla.tools import perc3d


class FMVision:
    def __init__(self, url, timeout=120, tools=FM_TOOLS):
        if not tools or not set(tools) <= FM_TOOLS | PERC3D_TOOLS:
            raise ValueError(f"tools must be a non-empty subset of {sorted(FM_TOOLS | PERC3D_TOOLS)}")
        self.url, self.timeout, self.tools = url.rstrip("/"), timeout, frozenset(tools)
        self.config = self._post("health", {})
        self.reset_stats()

    def _post(self, route, payload):
        try:
            data = json.dumps(encode(payload)).encode()
        except (TypeError, ValueError) as exc:
            raise ToolInputError(f"{route}: arguments cannot be sent: {exc}") from exc
        request = urllib.request.Request(f"{self.url}/{route}", data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = decode(json.loads(response.read()))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise InfrastructureError(f"FM server {route} failed: {exc}") from exc
        if reply.get("invalid_input"):
            raise ToolInputError(f"{route}: {reply['error']}")
        if "error" in reply:
            raise InfrastructureError(f"FM server {route} error: {reply['error']}")
        return reply["result"]

    def _timed(self, name, payload, run=None):
        """One tool call, counted in stats under name: the server route name, or run() for a composite tool."""
        if name not in self.tools:
            raise ToolInputError(f"vision_tool.{name} is not available")
        started = time.monotonic()
        try:
            return self._post(name, payload) if run is None else run()
        finally:
            elapsed = time.monotonic() - started
            entry = self.calls.setdefault(name, {"n": 0, "seconds": 0.0, "max_seconds": 0.0})
            entry["n"] += 1
            entry["seconds"] = round(entry["seconds"] + elapsed, 3)
            entry["max_seconds"] = round(max(entry["max_seconds"], elapsed), 3)

    def detect(self, image, text, threshold=None):
        """Open-vocabulary detection plus SAM 2 masks: every candidate above threshold, best first, as
        {"box": [r0, c0, r1, c1], "score", "label", "centroid": [row, col], "area", "mask_box"}."""
        payload = {"image": image, "text": text}
        if threshold is not None:
            payload["threshold"] = threshold
        return self._timed("detect", payload)

    def track(self, frames, points, stride=None):
        """CoTracker3 point tracks through `frames` for queries [(frame, row, col), ...]:
        {"rc": float32 (T, N, 2) rows/cols, "visible": bool (T, N)}."""
        payload = {"frames": frames, "points": points}
        if stride is not None:
            payload["stride"] = stride
        return self._timed("track", payload)

    @staticmethod
    def _checked(check, *args):
        try:
            check(*args)
        except (TypeError, ValueError, IndexError) as exc:
            raise ToolInputError(str(exc)) from exc

    def get_scene_graph(self, image, depth, K, T_w2c, queries, threshold=0.15):
        """e5 T-Perc3D: detect + SAM 2 masks for queries, each object back-projected with the front depth
        (avo_vla/tools/perc3d.scene_graph): {"objects", "relations", "free_place_xyz"}."""
        def run():
            self._checked(perc3d.check_camera, image, depth, K, T_w2c)
            dets = self._post("detect_masks", {"image": image, "text": queries, "threshold": threshold})
            return perc3d.scene_graph(dets, image, depth, K, T_w2c)
        return self._timed("get_scene_graph", None, run)

    def analyze_demo_video(self, demo_rgb, init_rgb=None, init_depth=None, K=None, T_w2c=None):
        """e5 T-Perc3D: motion events of the demonstration video by frame differencing, each followed with
        the point tracker (avo_vla/tools/perc3d.demo_events): {"events", "waypoints", "n_frames"}. init_rgb
        is accepted for the design-doc signature and not used."""
        def run():
            frames = demo_rgb if demo_rgb is not None else []
            self._checked(perc3d.check_frames, frames)
            track = lambda f, q: self._post("track", {"frames": list(f), "points": q})
            return perc3d.demo_events(frames, track, init_depth, K, T_w2c)
        return self._timed("analyze_demo_video", None, run)

    def reset_stats(self):
        self.calls = {}

    def stats(self):
        return {"server": self.config, "calls": {k: dict(v) for k, v in self.calls.items()}}

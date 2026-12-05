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
"""The perception server: open-vocabulary detection with masks, point tracking and optional monocular depth over
HTTP, so that policy code and simulators never import torch.

    xharness serve-perception --port 8765            (or: python scripts/serve_perception.py --port 8765)

    POST /health {}                                  -> the loaded models and defaults
    POST /detect {image, text, threshold?}           -> [{box, score, label, centroid, area, mask_box, mask_iou}]
    POST /detect_masks {image, text, threshold?}     -> /detect plus "mask" (bool H x W) per detection
    POST /track {frames, points: [[frame, row, col]], stride?} -> {rc: (T, N, 2), visible: (T, N)}
    POST /depth {image}                              -> relative inverse depth (H, W); needs --depth

Bodies and replies use x_harness.tools.perception.encode. A reply is {"result": ...} or {"error": ...}; a request
rejected before any model runs also carries "invalid_input": true, which the client raises inside the policy code,
while every other error is an infrastructure failure. One lock serializes the GPU; the server holds no episode
state. It listens on 127.0.0.1 by default; any other --host needs XHARNESS_PERCEPTION_TOKEN on both sides.

Tools takes the models as plain callables, so the request checks and the HTTP layer are tested with fakes
(tests/test_perception.py). The model wrappers themselves (perception_models.py) need torch and weights.
"""
import argparse
import hmac
import ipaddress
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from x_harness.tools.perception import TOKEN_ENV, decode, encode
from x_harness.tools.scene_graph import clamp_box

MAX_DETECTIONS = 20
MAX_FRAMES = 1500
MAX_POINTS = 64
MAX_PHRASES = 16
MAX_PHRASE_CHARS = 200


class InvalidInput(ValueError):
    """The request is malformed: the caller's error, not the server's."""


class ServiceUnavailable(Exception):
    """A requested model is not enabled on this server (reported as HTTP 503 / InfrastructureError)."""


def validated(parse):
    """Any failure while parsing a request body is InvalidInput."""
    def wrapper(self, body):
        try:
            return parse(self, body)
        except InvalidInput:
            raise
        except Exception as exc:
            raise InvalidInput(f"{type(exc).__name__}: {exc}") from exc
    return wrapper


def mask_summary(mask):
    """{"centroid": [row, col], "area", "mask_box": [r0, c0, r1, c1]} of a boolean mask, or None when it is empty."""
    rows, cols = np.nonzero(np.asarray(mask, dtype=bool))
    if not len(rows):
        return None
    return {"centroid": [float(rows.mean()), float(cols.mean())], "area": int(len(rows)),
            "mask_box": [int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())]}


class Tools:
    """The routes. detector(image, text, threshold) -> [{"box", "score", "label"}] best first;
    segmenter(image, boxes) -> (masks, ious); tracker(frames, points, stride) -> (rc, visible);
    depth(image) -> float (H, W) or None when the server has no depth model."""

    def __init__(self, detector, segmenter, tracker, depth=None, threshold=0.1, stride=1, config=None):
        self.detector, self.segmenter, self.tracker, self.depth_model = detector, segmenter, tracker, depth
        self.threshold, self.stride = float(threshold), int(stride)
        self.config = dict(config or {}, default_threshold=self.threshold, default_stride=self.stride,
                           max_detections=MAX_DETECTIONS, depth=depth is not None)
        self.config.setdefault("tracker", tracker is not None)
        self.lock = threading.Lock()

    def health(self, _):
        return self.config

    @validated
    def _image(self, body):
        image = np.asarray(body["image"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 8:
            raise InvalidInput(f"image must be uint8 (H, W, 3) with H, W >= 8, got {image.dtype} {image.shape}")
        return image

    @validated
    def _detect_request(self, body):
        image = self._image(body)
        text = body["text"]
        phrases = [text] if isinstance(text, str) else text
        if not (isinstance(phrases, list) and 1 <= len(phrases) <= MAX_PHRASES and all(
                isinstance(t, str) and 0 < len(t.strip()) <= MAX_PHRASE_CHARS for t in phrases)):
            raise InvalidInput(f"text must be a non-empty string or a list of 1..{MAX_PHRASES} of them, "
                               f"each at most {MAX_PHRASE_CHARS} characters")
        threshold = body.get("threshold")
        threshold = self.threshold if threshold is None else float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise InvalidInput("threshold must be in [0, 1]")
        return image, text, threshold

    def detect(self, body, with_masks=False):
        image, text, threshold = self._detect_request(body)
        with self.lock:
            dets = list(self.detector(image, text, threshold=threshold))[:MAX_DETECTIONS]
            for d in dets:
                d["box"] = clamp_box(d["box"], *image.shape[:2])
            masks, ious = self.segmenter(image, [d["box"] for d in dets])
        out = []
        for d, mask, iou in zip(dets, masks, ious):
            summary = mask_summary(mask)
            r0, c0, r1, c1 = d["box"]
            if summary is None:  # empty mask: fall back to the box centre
                summary = {"centroid": [(r0 + r1) / 2, (c0 + c1) / 2], "area": 0,
                           "mask_box": [int(r0), int(c0), int(r1), int(c1)]}
            out.append({"box": [round(v, 1) for v in d["box"]], "score": round(float(d["score"]), 4),
                        "label": d["label"], "centroid": [round(v, 1) for v in summary["centroid"]],
                        "area": summary["area"], "mask_box": summary["mask_box"], "mask_iou": round(float(iou), 4)})
            if with_masks:
                out[-1]["mask"] = np.asarray(mask, dtype=bool)
        return out

    def detect_masks(self, body):
        return self.detect(body, with_masks=True)

    @validated
    def _track_request(self, body):
        frames = np.asarray(body["frames"])
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[3] != 3 or not 1 <= len(frames) <= MAX_FRAMES:
            raise InvalidInput(f"frames must be same-size uint8 (H, W, 3) images, 1..{MAX_FRAMES} of them, "
                               f"got {frames.dtype} {frames.shape}")
        points = [list(map(float, p)) for p in body["points"]]
        if not 1 <= len(points) <= MAX_POINTS or any(len(p) != 3 for p in points):
            raise InvalidInput(f"points must be 1..{MAX_POINTS} triples [frame, row, col]")
        if any(not np.isfinite(p).all() for p in points):
            raise InvalidInput("points must be finite")
        if any(not 0 <= p[0] < len(frames) for p in points):
            raise InvalidInput("a query frame index is outside the clip")
        stride = body.get("stride")
        stride = self.stride if stride is None else int(stride)
        if stride < 1:
            raise InvalidInput("stride must be >= 1")
        return frames, points, stride

    def track(self, body):
        frames, points, stride = self._track_request(body)
        if self.tracker is None:
            raise ServiceUnavailable("this server was started without CoTracker; set XHARNESS_COTRACKER_PATH to enable /track")
        if len(frames) == 1:
            rc = np.array([[p[1:] for p in points]], dtype=np.float32)
            return {"rc": rc, "visible": np.ones(rc.shape[:2], dtype=bool)}
        with self.lock:
            rc, visible = self.tracker(frames, points, stride=stride)
        return {"rc": np.asarray(rc, dtype=np.float32), "visible": np.asarray(visible, dtype=bool)}

    def depth(self, body):
        image = self._image(body)
        if self.depth_model is None:
            raise ServiceUnavailable("this server was started without a depth model (--depth)")
        with self.lock:
            return np.asarray(self.depth_model(image), dtype=np.float32)


def make_handler(tools, log=None, token=None):
    routes = {"/health": tools.health, "/detect": tools.detect, "/track": tools.track,
              "/detect_masks": tools.detect_masks, "/depth": tools.depth}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            started, status = time.monotonic(), 200
            route = routes.get(self.path)
            try:
                if token and not hmac.compare_digest(self.headers.get("Authorization") or "", f"Bearer {token}"):
                    status = 401
                    raise PermissionError("missing or wrong bearer token")
                if route is None:
                    raise ValueError(f"unknown route {self.path}")
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
                try:
                    body = decode(json.loads(raw))
                except Exception as exc:
                    raise InvalidInput(f"undecodable body: {exc}") from exc
                reply = {"result": route(body)}
            except InvalidInput as exc:
                reply = {"error": f"ValueError: {exc}", "invalid_input": True}
            except ServiceUnavailable as exc:
                status = 503
                reply = {"error": f"ServiceUnavailable: {exc}"}
            except Exception as exc:  # noqa: BLE001  (reported to the client as an infrastructure error)
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            data = json.dumps(encode(reply)).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            if log:
                with open(log, "a") as f:
                    f.write(json.dumps({"route": self.path, "seconds": round(time.monotonic() - started, 4),
                                        "error": reply.get("error")}) + "\n")

    return Handler


def is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def serve(tools, host="127.0.0.1", port=8765, log=None, token=None):
    """The bound server (not yet serving). A host that is not loopback needs a token."""
    if not is_loopback(host) and not token:
        raise SystemExit(f"refusing to listen on {host} without {TOKEN_ENV}: the server would be open to the network")
    return ThreadingHTTPServer((host, port), make_handler(tools, log, token))


def load_tools(detector="gdino", tracker="online", depth=False, threshold=0.1, stride=1):
    """Tools with the real models (needs torch, transformers and the weights)."""
    from x_harness.tools import perception_models as M
    sys.path[:0] = M.env_paths()
    try:
        tracker_tool = M.PointTracker(tracker)
        tracker_name = f"cotracker3-{tracker}"
    except (ModuleNotFoundError, ImportError) as exc:
        print(f"warning: CoTracker unavailable ({exc}) — /track disabled; "
              "set XHARNESS_COTRACKER_PATH to enable", file=sys.stderr, flush=True)
        tracker_tool = None
        tracker_name = None
    config = {"detector": detector, "detector_repo": M.DETECTORS[detector], "segmenter": M.SAM2,
              "tracker": tracker_name, "depth_repo": M.DEPTH if depth else None}
    return Tools(M.Detector(detector), M.Segmenter(), tracker_tool,
                 M.DepthEstimator() if depth else None, threshold, stride, config)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--detector", choices=("gdino", "owlv2"), default="gdino")
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--tracker", choices=("online", "offline"), default="online")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--depth", action="store_true", help="also load Depth Anything V2 for POST /depth")
    p.add_argument("--log", help="append one JSON line per request")
    p.add_argument("--ready-file", help="{port, pid, config} written here once the models are loaded and the "
                   "port is bound; pair with --port 0")
    args = p.parse_args(argv)
    token = os.environ.get(TOKEN_ENV)
    if not is_loopback(args.host) and not token:
        raise SystemExit(f"refusing to listen on {args.host} without {TOKEN_ENV}")
    tools = load_tools(args.detector, args.tracker, args.depth, args.threshold, args.stride)
    server = serve(tools, args.host, args.port, args.log, token)
    port = server.server_address[1]
    print("perception server ready", port, json.dumps(tools.config), flush=True)
    if args.ready_file:
        tmp = Path(f"{args.ready_file}.tmp")
        tmp.write_text(json.dumps({"host": args.host, "port": port, "pid": os.getpid(), "token": bool(token),
                                   "config": tools.config}))
        tmp.replace(args.ready_file)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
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

"""Perception FM server for arm I6-fm: open-vocabulary detection with SAM 2 masks, and CoTracker3
point tracking, over HTTP on the GPU node (client: avo_vla/tools/fm_tools.FMVision).

POST /health {}                                        -> the loaded models and defaults
POST /detect {image, text, threshold?}                 -> [{box, score, label, centroid, area, mask_box, mask_iou}]
POST /track  {frames, points: [[frame, row, col]], stride?} -> {rc: (T, N, 2), visible: (T, N)}
POST /detect_masks {image, text, threshold?}           -> /detect plus "mask" (bool H x W) per candidate (e5)
Bodies use the candidate RPC encoding (candidate_worker.encode: numpy arrays as base64). Replies are
{"result": ...} or {"error": ...}; a request rejected before any model runs also carries
"invalid_input": true (the client raises it inside the tracker; every other error is an
infrastructure failure). One lock serializes the GPU; the server holds no episode state.

  python scripts/serve_fm_tools.py --port 0 --ready_file /tmp/fm_ready   (CoTracker code: ~/envs/fm_extra)
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avo_vla.evolution.candidate_worker import decode, encode  # noqa: E402
from avo_vla.tools import fm_models  # noqa: E402
from avo_vla.tools.boxes import clamp_box  # noqa: E402

sys.path[:0] = fm_models.env_paths()

# gdino@0.1 on train episodes 0-9 (fm_acc evaluation run): 11 boxes median, 30 max; the right box ranked
# past 10 once in 606 and never past 20.
MAX_DETECTIONS = 20
MAX_FRAMES = 1500
MAX_POINTS = 64
MAX_PHRASES = 16
MAX_PHRASE_CHARS = 200


class InvalidInput(ValueError):
    """The request is malformed: the caller's error, not the server's."""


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


class Tools:
    def __init__(self, detector, threshold, tracker_mode, stride):
        self.detector = fm_models.Detector(detector)
        self.segmenter = fm_models.Segmenter()
        self.tracker = fm_models.PointTracker(tracker_mode)
        self.threshold, self.stride = threshold, stride
        self.config = {"detector": detector, "detector_repo": fm_models.DETECTORS[detector],
                       "segmenter": fm_models.SAM2, "tracker": f"cotracker3-{tracker_mode}",
                       "default_threshold": threshold, "default_stride": stride,
                       "max_detections": MAX_DETECTIONS}
        self.lock = threading.Lock()

    def health(self, _):
        return self.config

    @validated
    def _detect_request(self, body):
        image = np.asarray(body["image"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 8:
            raise InvalidInput(f"image must be uint8 (H, W, 3) with H, W >= 8, got {image.dtype} {image.shape}")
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
            dets = self.detector(image, text, threshold=threshold)[:MAX_DETECTIONS]
            for d in dets:
                d["box"] = clamp_box(d["box"], *image.shape[:2])
            masks, ious = self.segmenter(image, [d["box"] for d in dets])
        out = []
        for d, mask, iou in zip(dets, masks, ious):
            summary = fm_models.mask_summary(mask)
            r0, c0, r1, c1 = d["box"]
            if summary is None:  # empty mask: fall back to the box centre
                summary = {"centroid": [(r0 + r1) / 2, (c0 + c1) / 2], "area": 0,
                           "mask_box": [int(r0), int(c0), int(r1), int(c1)]}
            out.append({"box": [round(v, 1) for v in d["box"]], "score": round(d["score"], 4),
                        "label": d["label"], "centroid": [round(v, 1) for v in summary["centroid"]],
                        "area": summary["area"], "mask_box": summary["mask_box"], "mask_iou": round(float(iou), 4)})
            if with_masks:
                out[-1]["mask"] = np.asarray(mask, dtype=bool)
        return out

    def detect_masks(self, body):
        """e5 T-Perc3D (FMVision.get_scene_graph): detect, plus each candidate's SAM 2 mask (bool H x W)."""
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
        if len(frames) == 1:
            rc = np.array([[p[1:] for p in points]], dtype=np.float32)
            return {"rc": rc, "visible": np.ones(rc.shape[:2], dtype=bool)}
        with self.lock:
            rc, visible = self.tracker(frames, points, stride=stride)
        return {"rc": rc.astype(np.float32), "visible": visible.astype(bool)}


def make_handler(tools, log):
    routes = {"/health": tools.health, "/detect": tools.detect, "/track": tools.track,
              "/detect_masks": tools.detect_masks}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            started = time.monotonic()
            route = routes.get(self.path)
            try:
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
            except Exception as exc:
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            data = json.dumps(encode(reply)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            if log:
                with open(log, "a") as f:
                    f.write(json.dumps({"route": self.path, "seconds": round(time.monotonic() - started, 4),
                                        "error": reply.get("error")}) + "\n")

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--detector", choices=sorted(fm_models.DETECTORS), default="gdino")
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--tracker", choices=("online", "offline"), default="online")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--log", help="append one JSON line per request")
    p.add_argument("--ready_file", help="{port, pid, config} written here once the models are loaded and the "
                   "port is bound; pair with --port 0")
    args = p.parse_args()
    tools = Tools(args.detector, args.threshold, args.tracker, args.stride)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(tools, args.log))
    port = server.server_address[1]
    print("FM server ready", port, json.dumps(tools.config), flush=True)
    if args.ready_file:
        tmp = Path(f"{args.ready_file}.tmp")
        tmp.write_text(json.dumps({"port": port, "pid": os.getpid(), **tools.config}))
        tmp.rename(args.ready_file)
    server.serve_forever()


if __name__ == "__main__":
    main()

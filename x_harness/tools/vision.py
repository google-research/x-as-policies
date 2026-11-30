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
"""`vision`: the one perception object policy code gets, with input checks and call budgets.

    vision.detect(image, "red mug")                                   -> [{"box", "score", "label", "centroid"}]
    vision.get_scene_graph(image, depth, K, T_w2c, ["mug", "plate"])  -> {"objects": [...], "relations": [...]}
    vision.<tool>(...)                                                any tool of the ToolBox (toolbox.py)

detect and get_scene_graph go to a perception backend: anything with post(route, payload), normally a
PerceptionClient (x_harness/tools/perception.py) in front of the perception server. Each of them counts against
two budgets: 16 calls within one call of the program and 200 per episode. The runner calls start_window() before
every program call. Tools of the ToolBox are plain functions and are not budgeted.

Errors. A bad argument or a spent budget is a ValueError inside the program (the program's fault). A missing or
failing backend is an InfrastructureError (never the program's fault).

ColorPerception is a stand-in backend without any model: it finds the pixels of a color named in the phrase ("red
cube" -> red pixels). The built-in mock benchmark and the tests use it; it is not a detector.
"""
import time

import numpy as np

from x_harness.core.errors import InfrastructureError
from x_harness.tools import scene_graph as SG
from x_harness.tools.toolbox import ToolBox

DETECT_MAX_PHRASES = 16
DETECT_MAX_CHARS = 200
TRACK_MAX_FRAMES = 1500
TRACK_MAX_POINTS = 64
CALLS_PER_PROGRAM_CALL = 16
CALLS_PER_EPISODE = 200
SCENE_GRAPH_THRESHOLD = 0.15
DETECTION_KEYS = ("box", "score", "label", "centroid", "area", "mask_box", "mask_iou")

VISION_TEXT = """vision.detect(image, text, threshold=None) -> list, best first, of
    {"box": [row0, col0, row1, col1], "score", "label", "centroid": [row, col], "area"?, "mask_box"?, "mask_iou"?}
    image: uint8 (H, W, 3). text: one phrase or a list of up to %d phrases.
vision.get_scene_graph(image, depth, K, T_w2c, queries, threshold=None, n_points=0) -> {"objects": [{"id", "label",
    "score", "xyz", "extent", "z_top", "yaw_deg", "major_m", "minor_m", "color", "pixels", "box", "points"?}],
    "relations": [...]}: the 3D objects of the queries in one camera frame, in the frame your actions use.
vision.track(frames, points, stride=None) -> {"rc": float32 (T, N, 2), "visible": bool (T, N)}: point tracks through
    same-size uint8 RGB frames for 1..%d query triples [(frame, row, col), ...].
vision.analyze_demo_video(demo_rgb, init_rgb=None, init_depth=None, K=None, T_w2c=None) -> {"events", "waypoints",
    "n_frames"}: motion events and tracked trajectories of a demonstration video (with end_xyz when depth, K and T_w2c
    are given).
vision.depth(image) -> float32 (H, W): relative inverse depth (requires a server started with --depth).
Each of these counts as one vision call: at most %d per call of your program and %d per episode.""" % (
    DETECT_MAX_PHRASES, TRACK_MAX_POINTS, CALLS_PER_PROGRAM_CALL, CALLS_PER_EPISODE)


def _real(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) \
        and np.isfinite(float(value))


def _default_scene_graph(detections, image, depth, K, T_w2c, n_points=0):
    return SG.scene_graph(detections, image, depth, K, T_w2c, n_points=n_points)


class Vision:
    """What a program sees as `vision`. One instance per episode.

    backend: an object with post(route, payload) for "detect" and "detect_masks"; None refuses both calls with an
    InfrastructureError. scene_graph_fn(detections, image, depth, K, T_w2c, n_points=): a benchmark's own scene
    graph. toolbox: the ToolBox whose tools are reachable as attributes (default: every registered tool).
    """

    def __init__(self, backend=None, scene_graph_fn=None, toolbox=None, *, calls_per_program_call=CALLS_PER_PROGRAM_CALL,
                 calls_per_episode=CALLS_PER_EPISODE, scene_graph_threshold=SCENE_GRAPH_THRESHOLD):
        self._backend, self._scene_graph = backend, scene_graph_fn or _default_scene_graph
        self._toolbox = toolbox if toolbox is not None else ToolBox()
        self._per_call, self._per_episode = int(calls_per_program_call), int(calls_per_episode)
        self._threshold = float(scene_graph_threshold)
        self._window = 0
        self.calls, self.seconds = 0, 0.0

    def start_window(self):
        """Called by the runner before every call of the program: a new per-call budget."""
        self._window = 0

    def stats(self):
        return {"calls": self.calls, "seconds": round(self.seconds, 3)}

    def describe(self):
        """The text the VLM reads about vision and the tools."""
        return VISION_TEXT + "\n" + self._toolbox.describe_for_prompt()

    def __getattr__(self, name):
        toolbox = self.__dict__.get("_toolbox")
        if toolbox is not None and not name.startswith("_") and name in toolbox:
            return toolbox.get(name)
        raise AttributeError(f"vision has no tool {name!r}")

    def _consume_call(self):
        if self._window >= self._per_call:
            raise ValueError(f"at most {self._per_call} vision calls per program call")
        if self.calls >= self._per_episode:
            raise ValueError(f"at most {self._per_episode} vision calls per episode")
        self._window += 1
        self.calls += 1

    def _check_image(self, image):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be a uint8 (H, W, 3) array")

    def _admit(self, image, text, threshold):
        self._check_image(image)
        phrases = [text] if isinstance(text, str) else text
        if not isinstance(phrases, (list, tuple)) or not 1 <= len(phrases) <= DETECT_MAX_PHRASES or not all(
                isinstance(p, str) and 0 < len(p.strip()) <= DETECT_MAX_CHARS for p in phrases):
            raise ValueError(f"text must be a phrase or a list of 1 to {DETECT_MAX_PHRASES} non-empty phrases "
                             f"of at most {DETECT_MAX_CHARS} characters")
        if threshold is not None and not (_real(threshold) and 0.0 < float(threshold) < 1.0):
            raise ValueError("threshold must be None or a number in (0, 1)")
        self._consume_call()
        return list(phrases)

    def _post(self, route, payload):
        if self._backend is None:
            raise InfrastructureError("vision has no perception backend: start a perception server "
                                      "(xharness serve-perception) and set XHARNESS_PERCEPTION_URL")
        started = time.monotonic()
        try:
            return self._backend.post(route, payload)
        finally:
            self.seconds += time.monotonic() - started

    def detect(self, image, text, threshold=None):
        """Every candidate above threshold, best first: {"box": [r0, c0, r1, c1], "score", "label", "centroid", ...}."""
        phrases = self._admit(image, text, threshold)
        payload = {"image": np.ascontiguousarray(image), "text": phrases}
        if threshold is not None:
            payload["threshold"] = float(threshold)
        return [{k: d[k] for k in DETECTION_KEYS if k in d} for d in self._post("detect", payload)]

    def get_scene_graph(self, image, depth, K, T_w2c, queries, threshold=None, n_points=0):
        """3D objects of the queries in one camera frame: {"objects": [{"id", "label", "score", "xyz", "extent",
        "z_top", "yaw_deg", "major_m", "minor_m", "color", "pixels", "box", "points"?}], "relations": [...]}."""
        phrases = self._admit(image, queries, threshold)
        depth, K, T_w2c = np.asarray(depth), np.asarray(K, dtype=np.float64), np.asarray(T_w2c, dtype=np.float64)
        if depth.shape[:2] != image.shape[:2] or K.shape != (3, 3) or T_w2c.size not in (12, 16):
            raise ValueError("depth must match the image; K must be 3x3 and T_w2c 3x4 or 4x4")
        thr = self._threshold if threshold is None else float(threshold)
        dets = self._post("detect_masks", {"image": np.ascontiguousarray(image), "text": phrases, "threshold": thr})
        return self._scene_graph(dets, image, depth, K, T_w2c, n_points=n_points)

    def track(self, frames, points, stride=None):
        """Point tracks through frames for queries [(frame, row, col), ...]: {"rc": float32 (T, N, 2),
        "visible": bool (T, N)}."""
        arr = SG.check_frames(frames)
        if not 1 <= len(arr) <= TRACK_MAX_FRAMES:
            raise ValueError(f"frames must contain 1 to {TRACK_MAX_FRAMES} images")
        try:
            pts = [list(map(float, p)) for p in points]
        except (TypeError, ValueError) as exc:
            raise ValueError("points must be a list of [frame, row, col] triples") from exc
        if not 1 <= len(pts) <= TRACK_MAX_POINTS or any(len(p) != 3 for p in pts):
            raise ValueError(f"points must be 1 to {TRACK_MAX_POINTS} triples [frame, row, col]")
        if any(not np.isfinite(p).all() for p in pts):
            raise ValueError("points must be finite")
        if any(not 0 <= p[0] < len(arr) for p in pts):
            raise ValueError("a query frame index is outside the clip")
        if stride is not None and (isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1):
            raise ValueError("stride must be an int >= 1")
        self._consume_call()
        payload = {"frames": np.ascontiguousarray(np.stack(arr)), "points": pts}
        if stride is not None:
            payload["stride"] = int(stride)
        out = self._post("track", payload)
        return {"rc": np.asarray(out["rc"], dtype=np.float32), "visible": np.asarray(out["visible"], dtype=bool)}

    def analyze_demo_video(self, demo_rgb, init_rgb=None, init_depth=None, K=None, T_w2c=None):
        """Motion events and tracked trajectories of a demonstration video (scene_graph.demo_events):
        {"events", "waypoints", "n_frames"}. With init_depth, K and T_w2c, each event also gets "end_xyz"."""
        frames = SG.check_frames(demo_rgb if demo_rgb is not None else [])
        if len(frames) > TRACK_MAX_FRAMES:
            raise ValueError(f"demo_rgb must contain at most {TRACK_MAX_FRAMES} frames")
        if init_depth is not None or K is not None or T_w2c is not None:
            if init_depth is None or K is None or T_w2c is None:
                raise ValueError("init_depth, K and T_w2c must be passed together")
            ref = init_rgb if init_rgb is not None else (frames[0] if frames else None)
            if ref is not None:
                SG.check_camera(ref, init_depth, K, T_w2c)
            elif np.asarray(K).shape != (3, 3) or np.asarray(T_w2c).size not in (12, 16):
                raise ValueError("K must be 3x3 and T_w2c 3x4 (or 4x4)")
        self._consume_call()

        def track(clip, queries):
            out = self._post("track", {"frames": np.ascontiguousarray(np.stack(clip)),
                                       "points": [list(map(float, p)) for p in queries]})
            return {"rc": np.asarray(out["rc"], dtype=np.float32), "visible": np.asarray(out["visible"], dtype=bool)}

        return SG.demo_events(frames, track, init_depth, K, T_w2c)

    def depth(self, image):
        """Relative inverse depth, float32 (H, W); requires a perception server started with --depth."""
        self._check_image(image)
        self._consume_call()
        return np.asarray(self._post("depth", {"image": np.ascontiguousarray(image)}), dtype=np.float32)


# ---------------------------------------------------------------- a stand-in backend without a model
COLORS = {"red": (220, 40, 40), "green": (40, 190, 70), "blue": (45, 95, 225), "yellow": (230, 200, 45),
          "orange": (240, 140, 30), "purple": (150, 60, 170), "pink": (240, 150, 180), "cyan": (40, 200, 200),
          "white": (250, 250, 250), "black": (20, 20, 20), "gray": (128, 128, 128), "brown": (120, 80, 40)}
_ALIASES = {"grey": "gray"}


class ColorPerception:
    """A perception backend for tests and the mock benchmark: no model, only color words.

    For each phrase it takes the first color word ("the red cube" -> red), marks the pixels whose nearest color of
    COLORS is that one (within max_distance in RGB), and returns one detection per connected blob of at least
    min_pixels, largest first. A phrase without a color word finds nothing.
    """

    def __init__(self, max_distance=90.0, min_pixels=6):
        self.max_distance, self.min_pixels = float(max_distance), int(min_pixels)
        self._names = list(COLORS)
        self._table = np.array([COLORS[n] for n in self._names], dtype=np.float64)
        self.calls = 0

    @staticmethod
    def color_of(phrase):
        for word in phrase.lower().replace("-", " ").split():
            word = _ALIASES.get(word.strip(".,;:!?"), word.strip(".,;:!?"))
            if word in COLORS:
                return word
        return None

    def post(self, route, payload):
        if route not in ("detect", "detect_masks"):
            raise InfrastructureError(f"ColorPerception has no route {route!r}")
        self.calls += 1
        image = np.asarray(payload["image"], dtype=np.float64)
        dist = np.linalg.norm(image[:, :, None, :] - self._table[None, None], axis=-1)
        nearest, best = dist.argmin(axis=-1), dist.min(axis=-1)
        out = []
        for phrase in payload["text"]:
            color = self.color_of(phrase)
            if color is None:
                continue
            mask = (nearest == self._names.index(color)) & (best <= self.max_distance)
            for blob in SG.components(mask, self.min_pixels):
                r0, c0, r1, c1 = blob["box"]
                det = {"box": [r0, c0, r1, c1], "label": phrase, "centroid": blob["centroid"],
                       "score": round(min(0.99, 0.5 + 0.5 * blob["pixels"] / (blob["pixels"] + 40.0)), 4)}
                if route == "detect_masks":
                    part = np.zeros(mask.shape, dtype=bool)
                    part[r0:r1 + 1, c0:c1 + 1] = mask[r0:r1 + 1, c0:c1 + 1]
                    det["mask"] = part
                out.append(det)
        return sorted(out, key=lambda d: -d["score"])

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
"""YamVision: the RGB-only vision tool that Real YAM policy code receives as `vision`.

Two modes, one interface (images are uint8 (H, W, 3) RGB; points are (row, col) pixels; boxes [r0, c0, r1, c1]):

  mode "server"  detect() and track() are answered by the perception server (x_harness/tools/perception_server.py:
                 Grounding DINO + SAM 2, CoTracker3) through x_harness.tools.perception.PerceptionClient.
  mode "cpu"     no server and no GPU: detect() returns [] (open-vocabulary grounding needs the server) and track()
                 is a NumPy template tracker with the same reply format.

Both modes also carry the same generic NumPy primitives (frame differences, connected regions, color statistics and
masks, bright saturated spots). They are tools, not task solutions: nothing here knows a task, a prompt, a pixel
position or a color that matters; every threshold is an argument and a program chooses what to call.
A request a tool rejects raises ValueError (the caller's mistake); a server or transport failure raises VisionError
(an InfrastructureError). The server calls of one episode are budgeted (SERVER_EPISODE_BUDGET).
"""
import colorsys
import os
import time

import numpy as np

from x_harness.core.errors import InfrastructureError, ToolInputError
from x_harness.tools.perception import DEFAULT_URL, URL_ENV, PerceptionClient

MODES = ("server", "cpu")
MAX_REGIONS = 32
RUN_LIMIT = 700                 # runs of a mask labelled in one call (about 1.5 ms of work)
SERVER_LIMITS = {"frames": 1500, "points": 64, "phrases": 16, "phrase_chars": 200}
SERVER_EPISODE_BUDGET = 60      # server calls (detect + track) one program may make in one episode (mode "server")
# What one server call costs on the robot's clock: a replay charges this fixed time as frames that pass unseen.
# detect: 0.5 s; track: 0.5 s + 0.03 s per frame of the clip (the models alone are several times faster on a
# data-center GPU; the margin covers a smaller GPU that also runs the policy, and moving the images).
SERVER_NOMINAL_S = {"detect": 0.5, "track": 0.5}
SERVER_TRACK_FRAME_S = 0.03


def nominal_s(name, frames=0):
    return SERVER_NOMINAL_S[name] + (SERVER_TRACK_FRAME_S * frames if name == "track" else 0.0)


HUES = (("red", 0.0), ("orange", 30.0), ("yellow", 60.0), ("green", 120.0), ("cyan", 180.0), ("blue", 240.0),
        ("purple", 280.0), ("pink", 330.0), ("red", 360.0))


class VisionError(InfrastructureError):
    """The perception server could not answer (transport or server failure)."""


# ---------------------------------------------------------------- NumPy primitives
def _image(image, name="image"):
    im = np.asarray(image)
    if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3 or min(im.shape[:2]) < 1:
        raise ValueError(f"{name} must be a uint8 (H, W, 3) RGB array")
    return im


def _absdiff(a, b):
    """uint16 (H, W): the summed channel differences of two uint8 images of one shape (no wide intermediate)."""
    d = np.maximum(a, b) - np.minimum(a, b)
    return d[..., 0].astype(np.uint16) + d[..., 1] + d[..., 2]


def _maxdiff(a, b):
    d = np.maximum(a, b) - np.minimum(a, b)
    return np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2])


def _sub(im, r0, c0, r1, c1, stride):
    """The box of an image sampled every stride pixels, as a contiguous array (strided views are slow to reduce)."""
    return np.ascontiguousarray(im[r0:r1:stride, c0:c1:stride])


def _stride(stride):
    if type(stride) is not int or not 1 <= stride <= 16:
        raise ValueError("stride must be an int in 1..16")
    return stride


def _box(box, shape):
    """[r0, c0, r1, c1] clipped to the image (None: the whole image); ValueError when it is empty."""
    h, w = shape[:2]
    if box is None:
        return 0, 0, h, w
    try:
        r0, c0, r1, c1 = (int(round(float(v))) for v in box)
    except (TypeError, ValueError) as exc:
        raise ValueError("box must be [r0, c0, r1, c1]") from exc
    r0, c0, r1, c1 = max(0, r0), max(0, c0), min(h, r1), min(w, c1)
    if r1 <= r0 or c1 <= c0:
        raise ValueError("box is empty or outside the image")
    return r0, c0, r1, c1


def gray(image):
    """float32 (H, W) luminance 0..255."""
    im = _image(image)
    return im @ np.array([0.299, 0.587, 0.114], np.float32)


def hsv(image):
    """float32 (H, W, 3): hue in degrees [0, 360), saturation and value in [0, 1]."""
    im = _image(image).astype(np.float32) / 255.0
    mx, mn = im.max(axis=2), im.min(axis=2)
    d = mx - mn
    safe = np.where(d > 0, d, 1.0)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    h = np.where(mx == r, ((g - b) / safe) % 6.0, np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
    h = np.where(d > 0, h * 60.0, 0.0)
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1.0), 0.0)
    return np.stack([h, s, mx], axis=2).astype(np.float32)


def hue_name(rgb):
    """A coarse color word for one RGB triple: black / white / gray, else the nearest of red, orange, yellow, green,
    cyan, blue, purple, pink."""
    r, g, b = (float(np.clip(v, 0, 255)) / 255.0 for v in np.asarray(rgb, np.float64).reshape(3))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.2:
        return "black"
    if s < 0.2:
        return "white" if v > 0.8 else "gray"
    return min(HUES, key=lambda item: abs(item[1] - h * 360.0))[0]


def _runs(m):
    """(rows, starts, ends) of the horizontal runs of True in a bool (H, W) array, row-major; ends exclusive."""
    h, w = m.shape
    pad = np.zeros((h, w + 2), np.bool_)        # a False column on both sides: no run crosses a row boundary
    pad[:, 1:-1] = m
    flat = pad.reshape(-1)
    edges = np.flatnonzero(flat[1:] != flat[:-1])           # alternately the start and the (exclusive) end of a run
    rows, cols = np.divmod(edges, w + 2)
    return rows[0::2], cols[0::2], cols[1::2]


def components(mask, min_area=1, max_regions=MAX_REGIONS):
    """The 8-connected regions of a bool (H, W) mask, largest first: [{"box": [r0, c0, r1, c1] (r1 / c1 exclusive),
    "centroid": [row, col], "area": pixels}], at most max_regions, each of at least min_area pixels. The cost is
    bounded: a mask with more than RUN_LIMIT runs (speckle) is labelled on every 2nd (4th, ...) row and column, with
    boxes, centroids and areas scaled back to the mask's pixels."""
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.ndim != 2:
        raise ValueError("mask must be a bool (H, W) array")
    scale = 1
    rows, starts, ends = _runs(m)
    while len(starts) > RUN_LIMIT and min(m.shape) >= 4:
        m = np.ascontiguousarray(m[::2, ::2])
        scale *= 2
        rows, starts, ends = _runs(m)
    h = m.shape[0]
    n = len(starts)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(rows, np.arange(h + 1)).tolist()     # runs of row r: first[r] .. first[r + 1]
    sl, el = starts.tolist(), ends.tolist()
    for r in range(1, h):
        i, i_end, j, j_end = first[r - 1], first[r], first[r], first[r + 1]
        while i < i_end and j < j_end:
            if sl[i] <= el[j] and sl[j] <= el[i]:            # touching, diagonals included
                a, b = find(i), find(j)
                if a != b:
                    parent[b] = a
            if el[i] < el[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(n)])
    uniq, inv = np.unique(roots, return_inverse=True)
    length = (ends - starts).astype(np.float64)
    area = np.bincount(inv, length)
    rsum = np.bincount(inv, length * rows)
    csum = np.bincount(inv, length * (starts + ends - 1) / 2.0)
    out = []
    for k in np.argsort(-area, kind="stable"):
        if area[k] * scale * scale < min_area or len(out) >= max_regions:
            break
        sel = inv == k
        out.append({"box": [int(rows[sel].min()), int(starts[sel].min()), int(rows[sel].max()) + 1,
                            int(ends[sel].max())],
                    "centroid": [float(rsum[k] / area[k]), float(csum[k] / area[k])], "area": int(area[k])})
    return _scale(out, scale)


def _scale(regions, stride):
    if stride == 1:
        return regions
    for reg in regions:
        reg["box"] = [v * stride for v in reg["box"]]
        reg["centroid"] = [v * stride + (stride - 1) / 2.0 for v in reg["centroid"]]
        reg["area"] = reg["area"] * stride * stride
    return regions


class YamVision:
    def __init__(self, mode="server", url=None, timeout=120.0, server_budget=SERVER_EPISODE_BUDGET):
        if mode not in MODES:
            raise ValueError(f"vision mode must be one of {MODES}")
        self.mode, self.timeout = mode, float(timeout)
        self.url = (url or os.environ.get(URL_ENV) or DEFAULT_URL).rstrip("/") if mode == "server" else None
        self.calls = {}
        self.server_budget = server_budget if mode == "server" else None
        self.server_calls, self.owed = 0, 0.0
        self.client, self.server = None, None
        if mode == "server":
            try:
                self.client = PerceptionClient(self.url, timeout=self.timeout)
            except ToolInputError as exc:
                raise VisionError(f"perception server {self.url}: {exc}") from exc
            except InfrastructureError as exc:
                raise VisionError(str(exc)) from exc
            self.server = self.client.config

    # -- bookkeeping
    def _count(self, name, started):
        dt = time.monotonic() - started
        e = self.calls.setdefault(name, {"n": 0, "seconds": 0.0, "max_seconds": 0.0})
        e["n"] += 1
        e["seconds"] += dt
        e["max_seconds"] = max(e["max_seconds"], dt)

    def reset_stats(self):
        self.calls = {}

    def start_episode(self):
        """A new episode: the server call budget and the statistics start again."""
        self.calls = {}
        self.server_calls, self.owed = 0, 0.0

    def start_window(self):
        """Called before every call of the program (the interface of x_harness.tools.vision.Vision); the budget
        here is per episode, so there is nothing to reset."""

    def take_owed(self):
        """Seconds of nominal server time since the last call of this method (a replay turns them into lost
        frames)."""
        owed, self.owed = self.owed, 0.0
        return owed

    def _server_call(self, name, frames=0):
        if self.server_budget is not None and self.server_calls >= self.server_budget:
            raise ValueError(f"{name}: the episode's budget of {self.server_budget} perception-server calls is used "
                             "up")
        self.server_calls += 1
        self.owed += nominal_s(name, frames)

    def stats(self):
        return {"mode": self.mode, "server": self.server, "server_calls": self.server_calls,
                "server_budget": self.server_budget,
                "calls": {k: {"n": v["n"], "seconds": round(v["seconds"], 4), "max_seconds": round(v["max_seconds"], 4)}
                          for k, v in self.calls.items()}}

    def _post(self, route, payload):
        try:
            return self.client.post(route, payload)
        except ToolInputError:
            raise                               # a ValueError: the caller's mistake
        except InfrastructureError as exc:
            raise VisionError(str(exc)) from exc

    # -- foundation-model tools
    def detect(self, image, text, threshold=None):
        """Open-vocabulary detection: every candidate for the phrase(s) `text` (a str or a list of str), best first:
        [{"box": [r0, c0, r1, c1], "score", "label", "centroid": [row, col], ...}]. mode "cpu": []."""
        started = time.monotonic()
        try:
            im = _image(image)
            phrases = [text] if isinstance(text, str) else list(text) if isinstance(text, (list, tuple)) else None
            if (not phrases or len(phrases) > SERVER_LIMITS["phrases"] or not all(
                    isinstance(p, str) and p.strip() and len(p) <= SERVER_LIMITS["phrase_chars"] for p in phrases)):
                raise ValueError("text must be a non-empty phrase or a list of at most 16 phrases of at most 200 "
                                 "characters")
            if threshold is not None and not (isinstance(threshold, (int, float)) and 0.0 < threshold < 1.0):
                raise ValueError("threshold must be in (0, 1)")
            if self.mode != "server":
                return []
            self._server_call("detect")
            payload = {"image": np.ascontiguousarray(im), "text": text}
            if threshold is not None:
                payload["threshold"] = float(threshold)
            return self._post("detect", payload)
        finally:
            self._count("detect", started)

    def track(self, frames, points, stride=None):
        """Follow points through frames: points [(frame, row, col), ...] -> {"rc": float32 (T, N, 2), "visible":
        bool (T, N)}. mode "server": CoTracker3; mode "cpu": a local template search around each point (small motion)."""
        started = time.monotonic()
        try:
            frames = [_image(f, "frame") for f in frames]
            if not 2 <= len(frames) <= SERVER_LIMITS["frames"] or len({f.shape for f in frames}) != 1:
                raise ValueError("frames must be 2..1500 images of one shape")
            pts = np.asarray(points, np.float64)
            if pts.ndim != 2 or pts.shape[1] != 3 or not 1 <= len(pts) <= SERVER_LIMITS["points"] or not np.isfinite(
                    pts).all():
                raise ValueError("points must be 1..64 (frame, row, col) triples")
            h, w = frames[0].shape[:2]
            if (pts[:, 0] < 0).any() or (pts[:, 0] > len(frames) - 1).any() or (pts[:, 1] < 0).any() or (
                    pts[:, 1] > h - 1).any() or (pts[:, 2] < 0).any() or (pts[:, 2] > w - 1).any():
                raise ValueError("a point is outside the frames")
            if self.mode == "server":
                self._server_call("track", len(frames))
                payload = {"frames": np.stack(frames), "points": pts.tolist()}
                if stride is not None:
                    payload["stride"] = _stride(stride)
                out = self._post("track", payload)
                return {"rc": np.asarray(out["rc"], np.float32), "visible": np.asarray(out["visible"], bool)}
            return _template_track(frames, pts)
        finally:
            self._count("track", started)

    # -- NumPy tools (both modes)
    def _timed(self, name, fn, *args, **kw):
        started = time.monotonic()
        try:
            return fn(*args, **kw)
        finally:
            self._count(name, started)

    def diff(self, a, b, box=None, stride=2):
        """Mean absolute difference (0..255) between two frames inside box."""
        return self._timed("diff", self._diff, a, b, box, stride)

    @staticmethod
    def _diff(a, b, box, stride):
        a, b, stride = _image(a, "a"), _image(b, "b"), _stride(stride)
        if a.shape != b.shape:
            raise ValueError("frames differ in shape")
        r0, c0, r1, c1 = _box(box, a.shape)
        return float(_absdiff(_sub(a, r0, c0, r1, c1, stride), _sub(b, r0, c0, r1, c1, stride)).mean()) / 3.0

    def change_map(self, a, b, cell=32):
        """float32 (H // cell, W // cell): the mean absolute difference of two frames in each cell x cell block."""
        return self._timed("change_map", self._change_map, a, b, cell)

    @staticmethod
    def _change_map(a, b, cell):
        a, b = _image(a, "a"), _image(b, "b")
        if a.shape != b.shape:
            raise ValueError("frames differ in shape")
        if type(cell) is not int or not 4 <= cell <= min(a.shape[:2]):
            raise ValueError("cell must be an int from 4 to the image's smaller side")
        h, w = (a.shape[0] // cell) * cell, (a.shape[1] // cell) * cell
        d = _absdiff(a[:h, :w], b[:h, :w]).reshape(h // cell, cell, w // cell, cell)
        return (d.sum(axis=(1, 3), dtype=np.float64) / (3.0 * cell * cell)).astype(np.float32)

    def changed_regions(self, a, b, threshold=30.0, min_area=64, box=None, stride=2):
        """The connected regions where two frames differ by more than threshold (0..255, the largest channel
        difference), largest first: [{"box", "centroid", "area"}] in full-image pixels."""
        return self._timed("changed_regions", self._changed_regions, a, b, threshold, min_area, box, stride)

    @staticmethod
    def _changed_regions(a, b, threshold, min_area, box, stride):
        a, b, stride = _image(a, "a"), _image(b, "b"), _stride(stride)
        if a.shape != b.shape:
            raise ValueError("frames differ in shape")
        r0, c0, r1, c1 = _box(box, a.shape)
        d = _maxdiff(_sub(a, r0, c0, r1, c1, stride), _sub(b, r0, c0, r1, c1, stride))
        return _offset(_scale(components(d > float(threshold), max(1, int(min_area) // (stride * stride))), stride),
                       r0, c0)

    def color_mask(self, image, hue=None, hue_tol=20.0, min_sat=0.3, min_val=0.3, max_sat=1.0, max_val=1.0):
        """bool (H, W): pixels whose saturation and value are inside [min, max] and, when hue (degrees) is given,
        whose hue is within hue_tol of it."""
        return self._timed("color_mask", self._color_mask, image, hue, hue_tol, min_sat, min_val, max_sat, max_val)

    @staticmethod
    def _color_mask(image, hue, hue_tol, min_sat, min_val, max_sat, max_val):
        im = _image(image)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
        d, mxf = (mx - mn).astype(np.float32), mx.astype(np.float32)       # saturation = d / mx, value = mx / 255
        m = (mxf >= float(min_val) * 255.0) & (d >= float(min_sat) * mxf)
        if min_sat > 0:
            m &= mx > 0
        if max_val < 1.0:
            m &= mxf <= float(max_val) * 255.0
        if max_sat < 1.0:
            m &= d <= float(max_sat) * mxf
        if hue is not None and m.any():         # the hue of the remaining pixels only
            idx = np.nonzero(m)
            px = im[idx].astype(np.float32)
            pr, pg, pb = px[:, 0], px[:, 1], px[:, 2]
            pmx, pd = mxf[idx], np.maximum(d[idx], 1e-6)
            h = np.where(pmx == pr, ((pg - pb) / pd) % 6.0, np.where(pmx == pg, (pb - pr) / pd + 2.0,
                                                                     (pr - pg) / pd + 4.0)) * 60.0
            m[idx] = (np.abs((h - float(hue) + 180.0) % 360.0 - 180.0) <= float(hue_tol)) & (d[idx] > 0)
        return m

    def color_regions(self, image, hue=None, hue_tol=20.0, min_sat=0.3, min_val=0.3, max_sat=1.0, max_val=1.0,
                      min_area=64, box=None, stride=2):
        """The connected regions of color_mask inside box, largest first: [{"box", "centroid", "area", "mean_rgb",
        "color"}] in full-image pixels."""
        return self._timed("color_regions", self._color_regions, image, hue, hue_tol, min_sat, min_val, max_sat,
                           max_val, min_area, box, stride)

    def _color_regions(self, image, hue, hue_tol, min_sat, min_val, max_sat, max_val, min_area, box, stride):
        im, stride = _image(image), _stride(stride)
        r0, c0, r1, c1 = _box(box, im.shape)
        sub = _sub(im, r0, c0, r1, c1, stride)
        mask = self._color_mask(sub, hue, hue_tol, min_sat, min_val, max_sat, max_val)
        regs = components(mask, max(1, int(min_area) // (stride * stride)))
        for reg in regs:
            b0, b1, b2, b3 = reg["box"]
            k = max(1, int(np.sqrt((b2 - b0) * (b3 - b1) / 4096.0)))       # a large box is sampled
            sel = mask[b0:b2:k, b1:b3:k]
            if k > 1 and not sel.any():
                k, sel = 1, mask[b0:b2, b1:b3]
            rgb = sub[b0:b2:k, b1:b3:k][sel].mean(axis=0) if sel.any() else np.zeros(3)
            reg["mean_rgb"] = [float(v) for v in rgb]
            reg["color"] = hue_name(rgb)
        return _offset(_scale(regs, stride), r0, c0)

    def bright_spots(self, image, min_val=0.85, min_sat=0.0, min_area=4, max_area=None, box=None, stride=2):
        """Bright regions (value >= min_val, saturation >= min_sat), largest first, with their mean color:
        [{"box", "centroid", "area", "mean_rgb", "color"}]. max_area drops larger regions (lit surfaces)."""
        return self._timed("bright_spots", self._bright_spots, image, min_val, min_sat, min_area, max_area, box,
                           stride)

    def _bright_spots(self, image, min_val, min_sat, min_area, max_area, box, stride):
        regs = self._color_regions(image, None, 0.0, min_sat, min_val, 1.0, 1.0, min_area, box, stride)
        return [r for r in regs if max_area is None or r["area"] <= max_area]

    def box_stats(self, image, box=None):
        """Color statistics of a box: {"mean_rgb", "hue", "saturation", "value", "brightness", "color"}."""
        return self._timed("box_stats", self._box_stats, image, box)

    @staticmethod
    def _box_stats(image, box):
        im = _image(image)
        r0, c0, r1, c1 = _box(box, im.shape)
        k = max(1, int(np.sqrt((r1 - r0) * (c1 - c0) / 40000.0)))     # large boxes are sampled
        sub = im[r0:r1:k, c0:c1:k]
        rgb = np.array([float(sub[..., i].mean()) for i in range(3)])
        h, s, v = colorsys.rgb_to_hsv(*(float(x) / 255.0 for x in rgb))
        return {"mean_rgb": [float(x) for x in rgb], "hue": h * 360.0, "saturation": s, "value": v,
                "brightness": float(rgb @ np.array([0.299, 0.587, 0.114])), "color": hue_name(rgb)}

    def regions(self, mask, min_area=1):
        """The 8-connected regions of a bool (H, W) mask, largest first: [{"box", "centroid", "area"}]."""
        return self._timed("regions", components, mask, min_area)

    hue_name = staticmethod(hue_name)
    gray = staticmethod(gray)
    hsv = staticmethod(hsv)


def _offset(regions, r0, c0):
    if r0 or c0:
        for reg in regions:
            b = reg["box"]
            reg["box"] = [b[0] + r0, b[1] + c0, b[2] + r0, b[3] + c0]
            reg["centroid"] = [reg["centroid"][0] + r0, reg["centroid"][1] + c0]
    return regions


def _template_track(frames, pts, patch=10, search=14, stride=2):
    """Each point's patch (its query frame) searched in a window around the point's last position, frame by frame
    forward and backward. visible: the best match's mean absolute difference stays below a bound set by the patch's
    own contrast."""
    lum = np.array([0.299, 0.587, 0.114], np.float32)
    hh, ww = (frames[0].shape[0] // stride) * stride, (frames[0].shape[1] // stride) * stride
    g = [(f[:hh, :ww].astype(np.float32) @ lum).reshape(hh // stride, stride, ww // stride, stride).mean(axis=(1, 3))
         for f in frames]                      # block means: a shift that is not a multiple of stride still matches
    T, N = len(g), len(pts)
    h, w = g[0].shape
    p, s = max(2, patch // stride), max(2, search // stride)
    rc = np.zeros((T, N, 2), np.float32)
    vis = np.zeros((T, N), bool)
    win = np.lib.stride_tricks.sliding_window_view
    for n, (f0, r, c) in enumerate(pts):
        f0 = int(round(f0))
        r0, c0 = min(h - 1, int(r // stride)), min(w - 1, int(c // stride))
        ra, rb, ca, cb = max(0, r0 - p), min(h, r0 + p + 1), max(0, c0 - p), min(w, c0 + p + 1)
        tmpl = g[f0][ra:rb, ca:cb]
        off = (r0 - ra, c0 - ca)
        bound = max(8.0, 0.6 * float(tmpl.std()))
        rc[f0, n], vis[f0, n] = (r, c), True
        for order in (range(f0 + 1, T), range(f0 - 1, -1, -1)):
            cr, cc = r0, c0
            for t in order:
                ok = False
                top, left = max(0, cr - off[0] - s), max(0, cc - off[1] - s)
                bot = min(h, cr - off[0] + s + tmpl.shape[0])
                right = min(w, cc - off[1] + s + tmpl.shape[1])
                area = g[t][top:bot, left:right]
                if area.shape[0] >= tmpl.shape[0] and area.shape[1] >= tmpl.shape[1]:
                    err = np.abs(win(area, tmpl.shape) - tmpl).mean(axis=(2, 3))
                    k = np.unravel_index(int(np.argmin(err)), err.shape)
                    ok = float(err[k]) <= bound
                    if ok:                      # an unmatched frame keeps the last matched position
                        cr, cc = top + k[0] + off[0], left + k[1] + off[1]
                rc[t, n] = (cr * stride + (stride - 1) / 2.0, cc * stride + (stride - 1) / 2.0)
                vis[t, n] = ok
    return {"rc": rc, "visible": vis}

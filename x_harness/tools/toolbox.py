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
"""The tool registry: plain Python functions that policy code can call.

    from x_harness.tools import register_tool

    @register_tool(category="geometry")
    def highest_point(camera):
        "World [x, y, z] of the highest pixel with known depth."
        ...

A registered tool is listed with its signature in the text the VLM reads before it writes policy code
(ToolBox.describe_for_prompt), and policy code calls it as vision.highest_point(camera) (x_harness/tools/vision.py).
A tool is ordinary trusted code of the harness: it runs outside the audit that policy code goes through, so it may
import anything. Keep tools deterministic and free of simulator state, so they do the same on a real robot.

The built-in tools below take a camera dict as policy code gets it in obs["cameras"][name]: {"rgb": uint8 (H, W, 3),
"depth": int16 millimetres with 0 for unknown, or None, "K": 3x3, "T_w2c": world-to-camera, 3x4 or 4x4, OpenCV
axes}. Pixels are (row, col) at integer pixel centres, as in x_harness/tools/scene_graph.py.
"""
import inspect
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToolSpec:
    """One tool: its callable, its category, and the one line and signature shown to the VLM."""

    name: str
    fn: object
    category: str
    description: str
    signature: str

    def prompt_line(self):
        return f"- vision.{self.name}{self.signature}  [{self.category}] {self.description}"


_REGISTRY = {}


def _spec(fn, name=None, category="general", description=None):
    name = (name or fn.__name__).strip()
    if not name.isidentifier() or name.startswith("_"):
        raise ValueError(f"a tool name must be a public Python identifier, got {name!r}")
    text = (description or inspect.getdoc(fn) or "").strip()
    return ToolSpec(name, fn, category, " ".join(text.split("\n\n")[0].split()) or "No description.",
                    str(inspect.signature(fn)))


def register_tool(name=None, *, category="general", description=None):
    """Register a function as a tool; use as @register_tool or @register_tool(name=..., category=...). Registering
    a name again replaces the tool."""
    def wrap(fn, explicit=None):
        spec = _spec(fn, explicit, category, description)
        _REGISTRY[spec.name] = spec
        return fn
    if callable(name):
        return wrap(name)
    return lambda fn: wrap(fn, name)


def unregister_tool(name):
    _REGISTRY.pop(name, None)


def get_registered_tools(category=None):
    """{name: ToolSpec} of the registered tools, optionally of one category."""
    return {k: v for k, v in _REGISTRY.items() if category is None or v.category == category}


class ToolBox:
    """The tools one episode may use: the registered ones (all, or some categories) plus any added here."""

    def __init__(self, *, include_registered=True, categories=None, extra=None):
        self._specs = {}
        if include_registered:
            self._specs.update({k: v for k, v in _REGISTRY.items() if categories is None or v.category in categories})
        for name, fn in (extra or {}).items():
            self.add(fn, name=name)

    def add(self, fn, *, name=None, category="custom", description=None):
        spec = _spec(fn, name, category, description)
        self._specs[spec.name] = spec
        return spec

    def names(self):
        return sorted(self._specs)

    def get(self, name):
        if name not in self._specs:
            raise KeyError(f"no tool {name!r}; available: {self.names()}")
        return self._specs[name].fn

    def call(self, name, *args, **kwargs):
        return self.get(name)(*args, **kwargs)

    def __contains__(self, name):
        return name in self._specs

    def describe_for_prompt(self):
        """The tool list as the VLM reads it, one line per tool, grouped by category."""
        if not self._specs:
            return "No extra tools."
        specs = sorted(self._specs.values(), key=lambda s: (s.category, s.name))
        return "\n".join(["Tools (plain functions, no call budget):"] + [s.prompt_line() for s in specs])


# ---------------------------------------------------------------- built-in tools
def _camera(camera):
    K = np.asarray(camera["K"], dtype=np.float64).reshape(3, 3)
    E = np.asarray(camera["T_w2c"], dtype=np.float64).reshape(-1, 4)[:3]
    return K, E[:, :3], E[:, 3]


def _depth_m(camera):
    depth = camera.get("depth")
    if depth is None:
        return None
    depth = np.asarray(depth)
    return depth.reshape(depth.shape[:2]).astype(np.float64) / 1000.0


@register_tool(category="geometry")
def world_to_pixel(camera, xyz):
    """Project a world point [x, y, z] (metres) into a camera: (row, col, depth_m); depth_m <= 0 is behind it."""
    K, R, t = _camera(camera)
    p = R @ np.asarray(xyz, dtype=np.float64).reshape(3) + t
    if abs(p[2]) < 1e-9:
        return float("nan"), float("nan"), float(p[2])
    return float(K[1, 1] * p[1] / p[2] + K[1, 2]), float(K[0, 0] * p[0] / p[2] + K[0, 2]), float(p[2])


@register_tool(category="geometry")
def pixel_to_world(camera, row, col, depth_m=None, window=2):
    """World [x, y, z] of a pixel; depth_m defaults to the median known depth around it. None when unknown."""
    K, R, t = _camera(camera)
    if depth_m is None:
        depth = _depth_m(camera)
        if depth is None:
            return None
        r, c = int(round(row)), int(round(col))
        if not (0 <= r < depth.shape[0] and 0 <= c < depth.shape[1]):
            return None
        patch = depth[max(0, r - window):r + window + 1, max(0, c - window):c + window + 1]
        patch = patch[patch > 0]
        if not patch.size:
            return None
        depth_m = float(np.median(patch))
    z = float(depth_m)
    cam = np.array([(float(col) - K[0, 2]) * z / K[0, 0], (float(row) - K[1, 2]) * z / K[1, 1], z])
    return [float(v) for v in R.T @ (cam - t)]


@register_tool(category="perception")
def color_blob_3d(camera, rgb, tolerance=55.0, min_pixels=6):
    """Find the pixels within tolerance of an RGB color: {"ok", "xyz", "pixel" [row, col], "depth_m", "pixels"}."""
    image, depth = np.asarray(camera["rgb"], dtype=np.float64), _depth_m(camera)
    if depth is None:
        return {"ok": False, "reason": "no depth"}
    near = np.linalg.norm(image - np.asarray(rgb, dtype=np.float64).reshape(1, 1, 3), axis=-1) <= float(tolerance)
    rows, cols = np.nonzero(near & (depth > 0))
    if rows.size < int(min_pixels):
        return {"ok": False, "reason": "not found", "pixels": int(rows.size)}
    row, col, z = float(np.median(rows)), float(np.median(cols)), float(np.median(depth[rows, cols]))
    return {"ok": True, "xyz": [round(v, 4) for v in pixel_to_world(camera, row, col, z)],
            "pixel": [round(row, 1), round(col, 1)], "depth_m": round(z, 4), "pixels": int(rows.size)}


@register_tool(category="geometry")
def table_height(camera, percentile=15.0, max_samples=400):
    """Estimate the height z (metres) of the main support surface from a depth image; None without depth."""
    depth = _depth_m(camera)
    if depth is None:
        return None
    rows, cols = np.nonzero(depth > 0)
    if not rows.size:
        return None
    step = max(1, rows.size // int(max_samples))
    rows, cols = rows[::step], cols[::step]
    K, R, t = _camera(camera)
    z = depth[rows, cols]
    cam = np.stack([(cols - K[0, 2]) * z / K[0, 0], (rows - K[1, 2]) * z / K[1, 1], z], axis=1)
    return float(np.percentile(((cam - t) @ R)[:, 2], float(percentile)))


def _cam4(camera):
    K, R, t = _camera(camera)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3], T[:3, 3] = R, t
    return {"K": K, "T_w2c": T, "convention": camera.get("convention", "opencv")}


@register_tool(category="geometry")
def triangulate_pixels(camera1, rc1, camera2, rc2, max_skew_m=0.03):
    """Triangulate a 3D world point from two camera views and (row, col) pixels: {"ok", "xyz", "skew_m", ...}."""
    from x_harness.tools.geometry.active_geometry import triangulate_rays
    r1, c1 = float(rc1[0]), float(rc1[1])
    r2, c2 = float(rc2[0]), float(rc2[1])
    return triangulate_rays(_cam4(camera1), (c1, r1), _cam4(camera2), (c2, r2),
                            depth1=_depth_m(camera1), depth2=_depth_m(camera2), max_skew_m=float(max_skew_m))


@register_tool(category="geometry")
def object_obb_3d(camera, mask, z_band_m=None):
    """Oriented 3D box of a boolean mask from a camera's depth: {"ok", "xyz", "yaw_deg", "length_m", "width_m", ...}."""
    from x_harness.tools.geometry.obb import obb_3d
    depth = _depth_m(camera)
    if depth is None:
        return {"ok": False, "reason": "no_depth", "n_pts": 0}
    return obb_3d(mask, depth, camera["K"], camera["T_w2c"], z_band_m=z_band_m)


@register_tool(category="geometry")
def arc_waypoints(handle_xyz, pivot_xyz, hinge_axis, sweep_deg, n_waypoints=8):
    """Waypoints [[x, y, z], ...] sweeping handle_xyz around a hinge pivot and axis by sweep_deg degrees."""
    from x_harness.tools.geometry.active_geometry import arc_waypoints as _arc_waypoints
    pts, _ = _arc_waypoints(handle_xyz, pivot_xyz, hinge_axis, sweep_deg, n_waypoints=int(n_waypoints))
    return [[float(v) for v in p] for p in pts]


@register_tool(category="geometry")
def probe_offsets(sigma_m, axis, step_m=0.002, max_sigma=2.0):
    """Lateral spiral offsets [[dx, dy, dz], ...] perpendicular to axis for repairing a blocked or misaligned move."""
    from x_harness.tools.geometry.micro_search import probe_offsets as _probe_offsets
    return [[float(v) for v in p] for p in _probe_offsets(sigma_m, axis, step_m=float(step_m),
                                                          max_sigma=float(max_sigma))]

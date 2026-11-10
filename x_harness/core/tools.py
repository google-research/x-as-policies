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

"""Axis 2 — Pluggable Embodied Tool Layer (T).

Register custom 2D/3D perception, geometry, tactile, or motion-planning tools with
:func:`register_tool`. Registered tools automatically:
  1. Generate structured API documentation for LLM/VLM synthesizer & agent prompts;
  2. Bind onto :class:`ToolBox` instances as callable methods;
  3. Synchronize with the sandboxed candidate RPC allowlist in ``avo_vla.evolution.candidate_worker``.

Example::

    import numpy as np
    import x_harness as xh

    @xh.register_tool(category="perception")
    def find_highest_point(depth_mm: np.ndarray, K: np.ndarray, T_w2c: np.ndarray) -> list[float] | None:
        "Return world [x, y, z] metres of the highest valid depth pixel."
        ...
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Callable

import numpy as np

from x_harness.core.types import CameraFrame
from x_harness.primitives import active_geometry as _geo


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and callable handle for one embodied tool."""

    name: str
    fn: Callable[..., Any]
    category: str
    description: str
    signature_str: str

    def format_prompt_line(self) -> str:
        return f"- `{self.name}{self.signature_str}` [{self.category}]: {self.description}"


_GLOBAL_TOOLS: dict[str, ToolSpec] = {}


def register_tool(
    name: str | Callable[..., Any] | None = None,
    *,
    category: str = "general",
    description: str | None = None,
) -> Any:
    """Register a Python function as an X-Harness embodied tool (usable as ``@register_tool`` or ``@register_tool(...)``)."""

    def _wrap(fn: Callable[..., Any], explicit_name: str | None = None) -> Callable[..., Any]:
        tool_name = (explicit_name or fn.__name__).strip()
        if not tool_name:
            raise ValueError("Tool name must be non-empty")
        sig = str(inspect.signature(fn))
        doc = (description or inspect.getdoc(fn) or "No description provided.").strip().splitlines()[0]
        _GLOBAL_TOOLS[tool_name] = ToolSpec(
            name=tool_name,
            fn=fn,
            category=category,
            description=doc,
            signature_str=sig,
        )
        return fn

    if callable(name):
        return _wrap(name, None)
    return lambda fn: _wrap(fn, name)


def get_registered_tools(category: str | None = None) -> dict[str, ToolSpec]:
    """Return a copy of registered tool specs, optionally filtered by ``category``."""
    if category is None:
        return dict(_GLOBAL_TOOLS)
    return {k: v for k, v in _GLOBAL_TOOLS.items() if v.category == category}


def get_registered_tool_names() -> frozenset[str]:
    """Return the set of all registered tool names (used by sandbox RPC allowlists)."""
    return frozenset(_GLOBAL_TOOLS.keys())


class ToolBox:
    """Runtime container exposing embodied tools to Policy Structures X, Agents, and RPC Workers."""

    def __init__(
        self,
        *,
        include_defaults: bool = True,
        categories: tuple[str, ...] | None = None,
        extra_tools: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._specs: dict[str, ToolSpec] = {}
        if include_defaults:
            for spec in _GLOBAL_TOOLS.values():
                if categories is None or spec.category in categories:
                    self._specs[spec.name] = spec
        for name, fn in (extra_tools or {}).items():
            self.add(fn, name=name)

    def add(self, fn: Callable[..., Any], *, name: str | None = None, category: str = "custom") -> ToolSpec:
        tool_name = (name or fn.__name__).strip()
        sig = str(inspect.signature(fn))
        doc = (inspect.getdoc(fn) or "Custom tool.").strip().splitlines()[0]
        spec = ToolSpec(name=tool_name, fn=fn, category=category, description=doc, signature_str=sig)
        self._specs[tool_name] = spec
        return spec

    def names(self) -> list[str]:
        return sorted(self._specs.keys())

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name not in self._specs:
            raise KeyError(f"Tool {name!r} is not in ToolBox. Available: {self.names()}")
        return self._specs[name].fn(*args, **kwargs)

    def describe_for_prompt(self) -> str:
        """Render a concise Markdown tool specification block for LLM code synthesis or online VLM prompts."""
        if not self._specs:
            return "No embodied tools registered."
        lines = ["### Available Embodied Tools (`toolbox.<name>(...)`)"]
        for name in self.names():
            lines.append(self._specs[name].format_prompt_line())
        return "\n".join(lines)

    def as_namespace_dict(self) -> dict[str, Callable[..., Any]]:
        return {name: spec.fn for name, spec in self._specs.items()}

    def __getattr__(self, name: str) -> Callable[..., Any]:
        specs = object.__getattribute__(self, "_specs")
        if name in specs:
            return specs[name].fn
        raise AttributeError(f"{type(self).__name__!r} has no tool {name!r}")


# ---------------------------------------------------------------------------
# Built-in task-neutral 3D perception & geometry tools
# ---------------------------------------------------------------------------


@register_tool(category="geometry_3d")
def project_world_to_pixel(camera: CameraFrame | dict[str, Any], xyz: list[float] | np.ndarray) -> tuple[float, float, float]:
    """Project a 3D world point [x, y, z] (metres) to camera pixel (u, v, depth_m)."""
    cam = camera.to_camera_dict() if isinstance(camera, CameraFrame) else camera
    u, v, z = _geo.project(cam, xyz)
    return float(u), float(v), float(z)


@register_tool(category="geometry_3d")
def backproject_pixel_to_3d(
    camera: CameraFrame | dict[str, Any], uv: tuple[float, float], depth_m: float
) -> list[float]:
    """Back-project pixel (u, v) with depth_m (metres) into world [x, y, z] coordinates."""
    cam = camera.to_camera_dict() if isinstance(camera, CameraFrame) else camera
    xyz = _geo.backproject(cam, uv, float(depth_m))
    return [float(xyz[0]), float(xyz[1]), float(xyz[2])]


@register_tool(category="perception_3d")
def detect_color_blob_3d(
    camera_frame: CameraFrame,
    target_rgb: tuple[int, int, int],
    *,
    color_tolerance: float = 55.0,
    min_pixels: int = 6,
) -> dict[str, Any]:
    """Segment pixels matching target_rgb and back-project their median depth to world 3D [x, y, z]."""
    rgb = np.asarray(camera_frame.rgb, dtype=np.float64)
    if camera_frame.depth_mm is None:
        return {"ok": False, "reason": "no_depth"}
    depth_m = np.asarray(camera_frame.depth_mm, dtype=np.float64) / 1000.0
    diff = np.linalg.norm(rgb - np.asarray(target_rgb, dtype=np.float64).reshape(1, 1, 3), axis=-1)
    mask = (diff <= color_tolerance) & (depth_m > 0.05) & (depth_m < 5.0)
    vs, us = np.nonzero(mask)
    if us.size < min_pixels:
        return {"ok": False, "reason": "not_detected", "pixel_count": int(us.size)}
    u_med = float(np.median(us))
    v_med = float(np.median(vs))
    z_med = float(np.median(depth_m[vs, us]))
    xyz = backproject_pixel_to_3d(camera_frame, (u_med, v_med), z_med)
    return {
        "ok": True,
        "xyz": [round(c, 4) for c in xyz],
        "uv": [round(u_med, 1), round(v_med, 1)],
        "depth_m": round(z_med, 4),
        "pixel_count": int(us.size),
    }


@register_tool(category="geometry_3d")
def estimate_table_height_z(camera_frame: CameraFrame) -> float:
    """Estimate the dominant horizontal support-plane height z (metres) from a calibrated depth frame."""
    if camera_frame.depth_mm is None:
        return 0.0
    depth_m = np.asarray(camera_frame.depth_mm, dtype=np.float64) / 1000.0
    vs, us = np.nonzero((depth_m > 0.1) & (depth_m < 4.0))
    if us.size == 0:
        return 0.0
    step = max(1, us.size // 400)
    cam = camera_frame.to_camera_dict()
    zs = [_geo.backproject(cam, (float(u), float(v)), float(depth_m[v, u]))[2] for u, v in zip(us[::step], vs[::step])]
    return float(np.percentile(zs, 15))

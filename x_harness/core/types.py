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

"""Canonical data structures and generic plugin registry for X-Harness.

Every module in ``x_harness.core`` exchanges these plain dataclasses so researchers
can inspect observations, primitive actions, rollout traces, candidate programs,
and routing decisions without hunting through untyped dictionaries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Callable, Generic, TypeVar

import numpy as np

T = TypeVar("T")


class Registry(Generic[T]):
    """Lightweight decorator registry for pluggable research components."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}
        self._metadata: dict[str, dict[str, Any]] = {}

    def register(self, name: str, **metadata: Any) -> Callable[[T], T]:
        """Register a class or factory under ``name`` (case-insensitive normalized)."""
        key = name.strip().lower()
        if not key:
            raise ValueError(f"{self.kind} registration name must be non-empty")

        def _decorator(obj: T) -> T:
            self._items[key] = obj
            doc = (getattr(obj, "__doc__", None) or "").strip().splitlines()
            summary = metadata.pop("description", doc[0] if doc else "")
            self._metadata[key] = {"name": key, "description": summary, **metadata}
            return obj

        return _decorator

    def get(self, name: str) -> T:
        key = name.strip().lower()
        if key not in self._items:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(f"Unknown {self.kind} {name!r}. Registered {self.kind}s: {available}")
        return self._items[key]

    def create(self, name_or_instance: str | Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(name_or_instance, str):
            return name_or_instance
        target = self.get(name_or_instance)
        return target(*args, **kwargs) if callable(target) else target

    def names(self) -> list[str]:
        return sorted(self._items.keys())

    def describe(self) -> list[dict[str, Any]]:
        return [dict(self._metadata[k]) for k in self.names()]

    def __contains__(self, name: str) -> bool:
        return name.strip().lower() in self._items


@dataclass
class CameraFrame:
    """Calibrated RGB-D camera observation in standard OpenCV pinhole convention.

    Attributes:
        rgb: ``(H, W, 3)`` ``uint8`` RGB image.
        depth_mm: Optional ``(H, W)`` ``int16`` or ``uint16`` depth in millimetres (0 = invalid).
        intrinsics_K: ``(3, 3)`` ``float64`` pinhole camera matrix ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``.
        extrinsics_w2c: ``(4, 4)`` or ``(3, 4)`` world-to-camera rigid transform in OpenCV axes (+z forward).
        convention: Camera axis convention tag (default ``"opencv"``).
    """

    rgb: np.ndarray
    depth_mm: np.ndarray | None = None
    intrinsics_K: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    extrinsics_w2c: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    convention: str = "opencv"

    def to_camera_dict(self) -> dict[str, Any]:
        """Return the ``{"K", "T_w2c", "convention"}`` dict used by ``active_geometry``."""
        return {
            "K": np.asarray(self.intrinsics_K, dtype=np.float64),
            "T_w2c": np.asarray(self.extrinsics_w2c, dtype=np.float64),
            "convention": self.convention,
        }


@dataclass
class Observation:
    """Unified robot observation passed to Policies, Tools, and Policy Structures X."""

    step: int
    instruction: str
    tcp_xyz: np.ndarray
    gripper_open: float = 1.0
    proprio: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float64))
    cameras: dict[str, CameraFrame] = field(default_factory=dict)
    remaining_steps: int = 100
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain dict for standalone sandboxed ``Program.act(obs)`` structures."""
        return {
            "step": self.step,
            "instruction": self.instruction,
            "tcp_xyz": [float(v) for v in np.asarray(self.tcp_xyz, dtype=float).reshape(-1)[:3]],
            "gripper_open": float(self.gripper_open),
            "proprio": np.asarray(self.proprio, dtype=float).tolist(),
            "cameras": self.cameras,
            "remaining_steps": int(self.remaining_steps),
            **self.extra,
        }


@dataclass
class PrimitiveAction:
    """Validated embodiment-neutral action command emitted by an Agent or Policy Structure X.

    Standard ``control`` primitives shared across X-Harness benchmarks:
      - ``"move_ee"``: Move end-effector TCP to ``params["xyz"]`` (world metres) + optional Euler angles.
      - ``"gripper"``: Open (``value=1.0``) or close (``value=0.0`` or ``-1.0``) the gripper.
      - ``"call_vla"``: Delegate ``steps`` low-level control steps to the frozen Base Policy ``pi``
        under an optional subgoal ``instruction`` override.
      - ``"hold"``: Hold current pose for ``steps`` environment steps.
      - ``"done"``: Signal episode completion cleanly.
    """

    control: str
    params: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {"control": self.control, **self.params}
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_any(cls, raw: PrimitiveAction | dict[str, Any]) -> PrimitiveAction:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict) or "control" not in raw:
            raise ValueError(f"Action must be a PrimitiveAction or dict with 'control', got {raw!r}")
        params = {k: v for k, v in raw.items() if k not in ("control", "note")}
        return cls(control=str(raw["control"]), params=params, note=str(raw.get("note", "")))


@dataclass
class StepOutcome:
    """Structured execution report returned by a benchmark environment after one primitive call."""

    status: str = "reached"
    success: bool = False
    reward: float = 0.0
    tcp_xyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    grasp_verified: bool = False
    steps_used: int = 1
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "success": bool(self.success),
            "reward": float(self.reward),
            "tcp_xyz": list(self.tcp_xyz),
            "grasp_verified": bool(self.grasp_verified),
            "steps_used": int(self.steps_used),
            **self.info,
        }


@dataclass
class EpisodeRecord:
    """Complete record of one closed-loop episode for scoring, auditing, and skill distillation."""

    episode_id: int
    seed: int
    benchmark: str
    task: str
    success: bool
    steps: int
    max_score: float = 0.0
    status: str = "ok"
    trace: list[dict[str, Any]] = field(default_factory=list)
    gt_timeline: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_progress_dict(self) -> dict[str, Any]:
        """Format compatible with ``x_harness.compiler.progress.tuple_of``."""
        out: dict[str, Any] = {
            "episode_id": self.episode_id,
            "seed": self.seed,
            "status": self.status,
            "success": bool(self.success),
            "steps": self.steps,
            "score": float(self.max_score),
            "trace": self.trace,
        }
        if self.gt_timeline:
            out["gt"] = {"timeline": self.gt_timeline}
        if self.error:
            out["error"] = self.error
        return out


@dataclass
class CandidateBundle:
    """Executable policy-residual bundle produced or evaluated during offline evolution E."""

    name: str
    representation: str
    program_source: str
    tools_source: str = ""
    model: str = "local"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def program_sha256(self) -> str:
        return hashlib.sha256(self.program_source.encode("utf-8")).hexdigest()


@dataclass
class EvalSummary:
    """Aggregated evaluation metrics across a set of episode seeds."""

    benchmark: str
    task: str
    mode: str
    episodes: int
    successes: int
    success_rate: float
    progress_tuple: tuple[float, ...] = ()
    records: list[EpisodeRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "task": self.task,
            "mode": self.mode,
            "episodes": self.episodes,
            "successes": self.successes,
            "success_rate": round(self.success_rate, 4),
            "progress_tuple": [round(float(x), 4) for x in self.progress_tuple],
        }


@dataclass
class RoutingDecision:
    """Output of a Runtime Router G selecting the optimal execution mode for a task cell."""

    cell_id: str
    selected_mode: str
    sr_dev_policy: float | None
    sr_dev_compiled: float
    threshold_tau: float
    rationale: str

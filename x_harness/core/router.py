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

"""Axis 5 — Pluggable Adaptive Runtime Routers (G).

Selects between System-1 frozen Base Policy execution (``"native_policy"`` / ``"VLA-P0"``),
zero-LLM-call compiled Policy Structure residuals (``"compiled_x"`` / ``"C(8)"``),
and System-2 online VLM supervision (``"online_vlm"`` / ``"C-Online"``) using ONLY
development-split statistics.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from x_harness.compiler import router as _compiler_router
from x_harness.core.types import Registry, RoutingDecision

ROUTER_REGISTRY: Registry[type["BaseRouter"]] = Registry("router")


def register_router(name: str, **metadata: Any) -> Callable[[type["BaseRouter"]], type["BaseRouter"]]:
    """Decorator registering a runtime Router G."""
    return ROUTER_REGISTRY.register(name, **metadata)


def list_routers() -> list[dict[str, Any]]:
    return ROUTER_REGISTRY.describe()


class BaseRouter(ABC):
    """Abstract base class for development-split runtime routing rules G*(M, B)."""

    name: str = "base_router"

    @abstractmethod
    def select_mode(
        self,
        cell_id: str,
        *,
        sr_dev_policy: float | None,
        sr_dev_compiled: float,
    ) -> RoutingDecision:
        """Choose the runtime execution arm strictly from development-split validation rates."""


@register_router(
    "x_adaptive",
    description="Paper 3-way validation gate G*(M, B) routing across VLA-P0, C(8), and C-Online.",
)
class XAdaptiveRouter(BaseRouter):
    """Canonical 3-way development-split gate from *X as Policy*."""

    name = "x_adaptive"

    def __init__(self, tau: float = _compiler_router.TAU) -> None:
        self.tau = float(tau)

    def select_mode(
        self,
        cell_id: str,
        *,
        sr_dev_policy: float | None,
        sr_dev_compiled: float,
    ) -> RoutingDecision:
        arm = _compiler_router.branch(sr_dev_policy, sr_dev_compiled, tau=self.tau)
        rationale_map = {
            "VLA-P0": "Native base policy saturates or outperforms compiled residual on dev split; zero harness overhead.",
            "C(8)": f"Compiled policy structure X meets reliability threshold (SR >= {self.tau:.2f}) with zero test-time LLM calls.",
            "C-Online": f"Task remains below offline threshold (SR < {self.tau:.2f}); escalate to System-2 online VLM supervision.",
        }
        return RoutingDecision(
            cell_id=cell_id,
            selected_mode=arm,
            sr_dev_policy=sr_dev_policy,
            sr_dev_compiled=sr_dev_compiled,
            threshold_tau=self.tau,
            rationale=rationale_map[arm],
        )

    def route_manifest(self, cells: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
        return _compiler_router.route_manifest(cells, tau=self.tau)


@register_router("fixed", description="Ablation router always selecting a single configured execution arm.")
class FixedModeRouter(BaseRouter):
    """Single-arm baseline router for controlled ablations."""

    name = "fixed"

    def __init__(self, mode: str = "C(8)") -> None:
        self.mode = mode

    def select_mode(
        self,
        cell_id: str,
        *,
        sr_dev_policy: float | None,
        sr_dev_compiled: float,
    ) -> RoutingDecision:
        return RoutingDecision(
            cell_id=cell_id,
            selected_mode=self.mode,
            sr_dev_policy=sr_dev_policy,
            sr_dev_compiled=sr_dev_compiled,
            threshold_tau=0.0,
            rationale=f"Fixed ablation router pinned to {self.mode}.",
        )


def make_router(router: str | BaseRouter, **kwargs: Any) -> BaseRouter:
    if isinstance(router, BaseRouter):
        return router
    cls = ROUTER_REGISTRY.get(router)
    return cls(**kwargs)

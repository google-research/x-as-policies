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

"""Axis 1 — Pluggable Base Policy Interface (pi).

Researchers can wrap any VLA, Diffusion Policy, ACT, Octo, OpenVLA, or custom
PyTorch/JAX controller by subclassing :class:`BasePolicy` and decorating with
:func:`register_policy`::

    import numpy as np
    import x_harness as xh

    @xh.register_policy("my_vla")
    class MyVLAPolicy(xh.BasePolicy):
        action_dim = 4

        def predict(self, observation, instruction: str) -> np.ndarray:
            # Return shape (action_dim,) or action chunk (chunk_size, action_dim)
            return np.zeros(self.action_dim, dtype=np.float32)

Any :class:`BasePolicy` can also be exposed immediately as a multi-threaded HTTP
server compatible with X-Harness benchmark workers via :func:`serve_policy_http`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import re
import threading
from typing import Any, Callable

import numpy as np

from x_harness.core.types import Observation, Registry

POLICY_REGISTRY: Registry[type["BasePolicy"]] = Registry("policy")


def register_policy(name: str, **metadata: Any) -> Callable[[type["BasePolicy"]], type["BasePolicy"]]:
    """Decorator registering a :class:`BasePolicy` subclass under ``name``."""
    return POLICY_REGISTRY.register(name, **metadata)


def list_policies() -> list[dict[str, Any]]:
    """Return metadata for all registered base policies."""
    return POLICY_REGISTRY.describe()


class BasePolicy(ABC):
    """Abstract base class for frozen or fine-tuned robot base policies (pi)."""

    name: str = "base_policy"
    action_dim: int = 7
    chunk_size: int = 1

    def reset(self, seed: int = 0) -> None:
        """Reset any episode-level recurrent state or RNG seed."""

    @abstractmethod
    def predict(self, observation: Observation | dict[str, Any], instruction: str) -> np.ndarray:
        """Predict either a single action ``(action_dim,)`` or an action chunk ``(H, action_dim)``."""

    def predict_step(self, observation: Observation | dict[str, Any], instruction: str) -> np.ndarray:
        """Convenience helper always returning the immediate 1-step action vector ``(action_dim,)``."""
        act = np.asarray(self.predict(observation, instruction), dtype=np.float64)
        if act.ndim == 2:
            return act[0]
        if act.ndim == 1:
            return act
        raise ValueError(f"{type(self).__name__}.predict returned invalid shape {act.shape}")


def make_policy(policy: str | BasePolicy | Callable[..., Any], **kwargs: Any) -> BasePolicy:
    """Instantiate a registered policy by name, pass through a ``BasePolicy``, or wrap a callable."""
    if isinstance(policy, BasePolicy):
        return policy
    if isinstance(policy, str):
        cls = POLICY_REGISTRY.get(policy)
        return cls(**kwargs)
    if callable(policy):
        return CallablePolicy(fn=policy, **kwargs)
    raise TypeError(f"Unsupported policy specification: {policy!r}")


@register_policy("callable", description="Wrap any Python function fn(observation, instruction) -> np.ndarray.")
class CallablePolicy(BasePolicy):
    """Adapter turning a plain Python callable into a :class:`BasePolicy`."""

    def __init__(
        self,
        fn: Callable[[Observation | dict[str, Any], str], np.ndarray],
        *,
        name: str = "callable_policy",
        action_dim: int = 7,
        chunk_size: int = 1,
    ) -> None:
        self.fn = fn
        self.name = name
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    def predict(self, observation: Observation | dict[str, Any], instruction: str) -> np.ndarray:
        return np.asarray(self.fn(observation, instruction), dtype=np.float64)


@register_policy("pytorch", description="Wrap a local PyTorch module or HuggingFace VLA model with torch.no_grad().")
class PyTorchPolicyAdapter(BasePolicy):
    """Zero-boilerplate adapter for local PyTorch / OpenVLA / Diffusion / ACT checkpoints."""

    def __init__(
        self,
        model: Any,
        preprocess_fn: Callable[[Observation | dict[str, Any], str], dict[str, Any]] | None = None,
        postprocess_fn: Callable[[Any], np.ndarray] | None = None,
        *,
        device: str = "cpu",
        action_dim: int = 7,
        chunk_size: int = 1,
    ) -> None:
        import torch

        self._torch = torch
        self.device = device
        self.model = model.to(device) if hasattr(model, "to") else model
        if hasattr(self.model, "eval"):
            self.model.eval()
        self.preprocess_fn = preprocess_fn
        self.postprocess_fn = postprocess_fn
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    def predict(self, observation: Observation | dict[str, Any], instruction: str) -> np.ndarray:
        torch = self._torch
        batch = (
            self.preprocess_fn(observation, instruction)
            if self.preprocess_fn is not None
            else {"observation": observation, "instruction": instruction}
        )
        batch_dev = {
            k: (v.to(self.device) if hasattr(v, "to") else v)
            for k, v in batch.items()
        }
        with torch.no_grad():
            raw = self.model(**batch_dev) if isinstance(batch_dev, dict) else self.model(batch_dev)
        if self.postprocess_fn is not None:
            return np.asarray(self.postprocess_fn(raw), dtype=np.float64)
        if hasattr(raw, "detach"):
            return raw.detach().cpu().float().numpy()
        return np.asarray(raw, dtype=np.float64)


@register_policy("http", description="REST HTTP policy client compatible with X-Harness benchmark VLA servers.")
class HTTPPolicyClient(BasePolicy):
    """Client for HTTP VLA servers exposing ``POST /act`` (used by RoboCasa, RoboTwin, SIMPLER, VLABench)."""

    def __init__(self, url: str | None = None, *, timeout: float = 30.0, action_dim: int = 7) -> None:
        self.url = (url or os.environ.get("XHARNESS_POLICY_URL") or os.environ.get("E8_VLA_URL") or "").rstrip("/")
        if not self.url:
            raise ValueError("HTTPPolicyClient requires url=... or XHARNESS_POLICY_URL environment variable")
        self.timeout = timeout
        self.action_dim = action_dim

    def reset(self, seed: int = 0) -> None:
        import requests

        try:
            requests.post(f"{self.url}/reset", json={"seed": int(seed)}, timeout=self.timeout)
        except requests.RequestException:
            pass

    def predict(self, observation: Observation | dict[str, Any], instruction: str) -> np.ndarray:
        import requests
        from PIL import Image

        obs_dict = observation.to_dict() if isinstance(observation, Observation) else dict(observation)
        images_b64: dict[str, str] = {}
        for cam_name, cam_val in (obs_dict.get("cameras") or {}).items():
            rgb = cam_val.rgb if hasattr(cam_val, "rgb") else (cam_val.get("rgb") if isinstance(cam_val, dict) else None)
            if rgb is not None:
                buf = io.BytesIO()
                Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
                images_b64[cam_name] = base64.b64encode(buf.getvalue()).decode("ascii")
        state = obs_dict.get("proprio") or obs_dict.get("tcp_xyz") or [0.0, 0.0, 0.0]
        payload = {"images": images_b64, "state": list(np.asarray(state, dtype=float).reshape(-1)), "task": instruction}
        resp = requests.post(f"{self.url}/act", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return np.asarray(resp.json()["actions"], dtype=np.float64)


@register_policy("websocket", description="OpenPI WebSocket policy client (compatible with serve_harness_policy.py).")
class WebSocketPolicyClient(BasePolicy):
    """Bridge to OpenPI WebSocket policy servers used in RoboMME and LIBERO tracks."""

    def __init__(self, url: str | None = None, *, action_dim: int = 7) -> None:
        self.url = (url or os.environ.get("XHARNESS_POLICY_URL") or os.environ.get("E8_VLA_URL") or "").rstrip("/")
        if not self.url:
            raise ValueError("WebSocketPolicyClient requires url=... or XHARNESS_POLICY_URL")
        self.action_dim = action_dim
        self._transport: Any = None

    def _ensure_connected(self) -> Any:
        if self._transport is None:
            from avo_vla.tools.policy_transport import PolicyTransport

            self._transport = PolicyTransport(self.url)
        return self._transport

    def predict(self, observation: Observation | dict[str, Any], instruction: str) -> np.ndarray:
        obs_dict = observation.to_dict() if isinstance(observation, Observation) else dict(observation)
        reply = self._ensure_connected().infer({**obs_dict, "prompt": instruction})
        return np.asarray(reply["actions"], dtype=np.float64)


_COORD_RE = re.compile(r"\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]?")


@register_policy(
    "mock_reaching",
    description="Built-in CPU proportional 3D reaching policy for instant closed-loop testing on MockTabletopEnv.",
)
class MockReachingPolicy(BasePolicy):
    """Lightweight reactive visuomotor policy for CPU quickstarts and unit tests.

    Exhibits the exact inductive bias of frozen reactive VLAs:
      - Follows explicit 3D subgoal coordinates ``"move to [x, y, z]"`` or visual colour cues accurately;
      - Lacks persistent episodic memory across occlusions (e.g., container swaps in ``button_unmask_swap``),
        making the value of Policy Structure ``X`` + 3D Tools ``T`` immediately observable!
    """

    name = "mock_reaching"
    action_dim = 4  # [dx, dy, dz, gripper_open]
    chunk_size = 4

    def __init__(self, gain: float = 0.65, noise_std: float = 0.004) -> None:
        self.gain = gain
        self.noise_std = noise_std
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def predict(self, observation: Observation | dict[str, Any], instruction: str) -> np.ndarray:
        obs = observation.to_dict() if isinstance(observation, Observation) else observation
        tcp = np.asarray(obs.get("tcp_xyz", [0.0, 0.0, 0.20]), dtype=np.float64)
        gripper = float(obs.get("gripper_open", 1.0))
        text = instruction.lower()

        target_xyz: np.ndarray | None = None
        match = _COORD_RE.search(text)
        if match:
            target_xyz = np.array([float(match.group(1)), float(match.group(2)), float(match.group(3))], dtype=np.float64)
        elif "policy_hint_xyz" in obs and obs["policy_hint_xyz"] is not None:
            target_xyz = np.asarray(obs["policy_hint_xyz"], dtype=np.float64)

        if target_xyz is None:
            target_xyz = np.array([0.0, 0.0, 0.12], dtype=np.float64)

        proprio = np.asarray(obs.get("proprio", []), dtype=np.float64).reshape(-1)
        holding = bool(proprio.size >= 5 and proprio[4] > 0.5)

        chunk = []
        sim_tcp = tcp.copy()
        sim_holding = holding
        for _ in range(self.chunk_size):
            delta = np.clip((target_xyz - sim_tcp) * self.gain, -0.06, 0.06)
            if self.noise_std > 0:
                delta = delta + self._rng.normal(0.0, self.noise_std, size=3)
            sim_tcp = sim_tcp + delta
            if "open" in text or "release" in text:
                next_gripper = 1.0
                sim_holding = False
            elif "close" in text or "grasp" in text:
                next_gripper = 0.0
            elif sim_holding:
                # Keep holding while transporting; release once aligned over goal!
                if np.linalg.norm(target_xyz[:2] - sim_tcp[:2]) < 0.028:
                    next_gripper = 1.0
                    sim_holding = False
                else:
                    next_gripper = 0.0
            elif np.linalg.norm(target_xyz - sim_tcp) < 0.032:
                next_gripper = 0.0
                sim_holding = True
            else:
                next_gripper = 1.0
            chunk.append([float(delta[0]), float(delta[1]), float(delta[2]), next_gripper])
        return np.asarray(chunk, dtype=np.float64)


def serve_policy_http(
    policy: str | BasePolicy,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    background: bool = False,
) -> ThreadingHTTPServer:
    """Expose any :class:`BasePolicy` as a standard X-Harness HTTP VLA server (``GET /health``, ``POST /act``).

    When ``background=True``, starts a daemon thread and returns the live ``ThreadingHTTPServer``
    (call ``server.shutdown()`` when finished). Otherwise blocks serving forever.
    """
    resolved = make_policy(policy)
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # quiet in tests/benchmarks
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in ("", "/health"):
                self._send_json(200, {"status": "ok", "policy": resolved.name, "action_dim": resolved.action_dim})
            else:
                self._send_json(404, {"error": f"unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path.rstrip("/") == "/reset":
                with lock:
                    resolved.reset(int(body.get("seed", 0)))
                self._send_json(200, {"status": "reset"})
                return
            if self.path.rstrip("/") != "/act":
                self._send_json(404, {"error": f"unknown endpoint {self.path}"})
                return
            state = np.asarray(body.get("state", [0.0, 0.0, 0.0]), dtype=np.float64)
            obs_dict: dict[str, Any] = {
                "proprio": state,
                "tcp_xyz": state[:3] if state.size >= 3 else np.zeros(3),
                "cameras": {},
            }
            for cam_name, img_val in (body.get("images") or {}).items():
                if isinstance(img_val, str):
                    from PIL import Image

                    arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(img_val))).convert("RGB"))
                    obs_dict["cameras"][cam_name] = {"rgb": arr}
                else:
                    obs_dict["cameras"][cam_name] = {"rgb": np.asarray(img_val, dtype=np.uint8)}
            with lock:
                actions = np.asarray(resolved.predict(obs_dict, str(body.get("task", ""))), dtype=np.float64)
            self._send_json(200, {"actions": actions.tolist()})

    server = ThreadingHTTPServer((host, port), _Handler)
    if background:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return server

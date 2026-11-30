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
"""Policies you can use without a checkpoint: a wrapper for any function, a client of an HTTP server, and the
scripted policy of the built-in mock benchmark.

    policy = make_policy("mock")                                  # the mock benchmark's policy
    policy = make_policy(lambda obs, instruction: np.zeros(4))    # any function
    policy = make_policy("http://127.0.0.1:8000")                 # a server that speaks POST /act
"""
import re

import numpy as np

from x_harness.policies.transports import HTTPPolicyTransport


class CallablePolicy:
    """Any function fn(obs, instruction) -> actions as a policy."""

    def __init__(self, fn, name="callable", reset=None):
        self.fn, self.name, self._reset = fn, name, reset

    def reset(self, seed=0):
        if self._reset is not None:
            self._reset(seed)

    def predict(self, obs, instruction):
        return np.asarray(self.fn(obs, instruction), dtype=np.float64)


class HTTPPolicy:
    """A policy behind an HTTP server (POST /act): obs["state"] and obs["images"] travel, nothing else."""

    def __init__(self, url=None, timeout=30.0, name="http"):
        self.transport, self.name = HTTPPolicyTransport(url, timeout), name

    def reset(self, seed=0):
        self.transport.reset(seed)

    def predict(self, obs, instruction):
        return self.transport.act(instruction, obs.get("state", []), obs.get("images") or {})


_XYZ = re.compile(r"\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]?")


class MockPolicy:
    """The base policy of the built-in mock benchmark: a reactive reacher with no memory.

    It stands in for a learned visuomotor policy so that the whole harness runs on a CPU. Like one, it follows what
    is visible now: the mock benchmark puts the position of the currently visible target into its state (what a
    trained policy would infer from the image), and after the two covers swap that target is the wrong cover, so
    the policy alone fails the memory task. Policy code can steer it with a sub-goal: an instruction that contains
    "[x, y, z]" makes it reach for that point instead.

    obs["state"] = [x, y, z, gripper_open, holding, target_x, target_y, target_z]. An action row is
    [dx, dy, dz, gripper_open]; predict returns a chunk of chunk_size rows.
    """

    name = "mock"
    action_dim = 4
    chunk_size = 4

    def __init__(self, gain=0.65, noise_std=0.004):
        self.gain, self.noise_std = float(gain), float(noise_std)
        self._rng = np.random.default_rng(0)

    def reset(self, seed=0):
        self._rng = np.random.default_rng(seed)

    def predict(self, obs, instruction):
        state = np.asarray(obs.get("state", []), dtype=np.float64).reshape(-1)
        tcp = state[:3].copy() if state.size >= 3 else np.array([0.0, 0.0, 0.20])
        holding = bool(state.size >= 5 and state[4] > 0.5)
        text = instruction.lower()
        match = _XYZ.search(text)
        if match:
            target = np.array([float(match.group(1)), float(match.group(2)), float(match.group(3))])
        elif state.size >= 8 and np.isfinite(state[5:8]).all():
            target = state[5:8].copy()
        else:
            target = np.array([0.0, 0.0, 0.12])
        chunk = []
        for _ in range(self.chunk_size):
            delta = np.clip((target - tcp) * self.gain, -0.06, 0.06)
            if self.noise_std > 0:
                delta = delta + self._rng.normal(0.0, self.noise_std, size=3)
            tcp = tcp + delta
            if "open" in text or "release" in text:
                gripper, holding = 1.0, False
            elif "close" in text or "grasp" in text:
                gripper = 0.0
            elif holding:
                if np.linalg.norm(target[:2] - tcp[:2]) < 0.028:      # over the goal: let go
                    gripper, holding = 1.0, False
                else:
                    gripper = 0.0
            elif np.linalg.norm(target - tcp) < 0.032:                # at the object: close
                gripper, holding = 0.0, True
            else:
                gripper = 1.0
            chunk.append([float(delta[0]), float(delta[1]), float(delta[2]), gripper])
        return np.asarray(chunk, dtype=np.float64)


def make_policy(policy):
    """A policy object from "mock", an http(s) URL, a function, or an object that already has predict(); None
    stays None (a benchmark run without a base policy)."""
    if policy is None or hasattr(policy, "predict"):
        return policy
    if isinstance(policy, str):
        if policy == "mock":
            return MockPolicy()
        if policy.startswith(("http://", "https://")):
            return HTTPPolicy(policy)
        raise ValueError(f"unknown policy {policy!r}: use 'mock', an http(s) URL, a function, or an object with "
                         "predict(obs, instruction)")
    if callable(policy):
        return CallablePolicy(policy)
    raise TypeError(f"cannot make a policy from {type(policy).__name__}")


def first_action(policy, obs, instruction):
    """The first row of the policy's answer, as a float vector."""
    actions = np.asarray(policy.predict(obs, instruction), dtype=np.float64)
    if actions.ndim == 2 and len(actions):
        return actions[0]
    if actions.ndim == 1:
        return actions
    raise ValueError(f"the policy returned actions of shape {actions.shape}")

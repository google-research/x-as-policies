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
"""What a base policy is to the harness, and the catalog of the checkpoints the paper used.

A base policy (a VLA, a world-action model, any learned controller) is an object with

    predict(obs, instruction) -> actions      (D,) or (N, D) float array: one action or a chunk of N actions
    reset(seed)                               optional, called at the start of an episode

obs is a dict built by the benchmark for its policy: {"state": float vector, "images": {camera: uint8 (H, W, 3)}}
plus keys of the benchmark's own. The meaning of an action row (joint targets, end-effector deltas, gripper) is the
benchmark's, because the benchmark executes it. Policy code never calls the policy itself: it returns the action
{"control": "policy", "instruction": ..., "steps": n} and the benchmark lets the policy drive for n steps.

No weights and no inference code ship with this package. POLICY_CATALOG lists the 15 public checkpoints of the
paper as data, so that results can be matched to a checkpoint by name; to use one, serve it with its own
repository's inference code and point XHARNESS_POLICY_URL at the server (x_harness/policies/transports.py has the
two client protocols and a small HTTP server for policies written in Python).
"""
from dataclasses import dataclass

BRING_YOUR_OWN = ("Not shipped: serve the public checkpoint with its own repository's inference code, then set "
                  "XHARNESS_POLICY_URL.")


@dataclass(frozen=True)
class PolicySpec:
    """One base-policy checkpoint of the paper, as data."""

    key: str                    # short name used in this package
    name: str                   # the name the paper uses
    family: str                 # model family
    benchmarks: tuple           # benchmark keys where the paper runs it
    role: str                   # what it is used for there
    transport: str = "any"      # "openpi-websocket", "http", or "any": the protocol its server is expected to speak
    note: str = BRING_YOUR_OWN


POLICY_CATALOG = (
    PolicySpec("mme_vla_memory", "MME-VLA, memory (frame sampling)", "MME-VLA", ("robomme",), "VLA alone",
               "openpi-websocket"),
    PolicySpec("pi05_robomme", "pi0.5 RoboMME baseline", "pi0.5", ("robomme",), "reference", "openpi-websocket"),
    PolicySpec("mme_vla_marked", "MME-VLA, target-marked sub-goal", "MME-VLA", ("robomme",), "base policy of the harness",
               "openpi-websocket"),
    PolicySpec("mme_vla_language", "MME-VLA, language-only sub-goal", "MME-VLA", ("robomme",),
               "action-level study", "openpi-websocket"),
    PolicySpec("pi05_libero", "pi0.5 LIBERO", "pi0.5", ("libero",), "LIBERO and LIBERO-PRO", "openpi-websocket"),
    PolicySpec("pi05_robocasa", "pi0.5 RoboCasa", "pi0.5", ("robocasa",), "RoboCasa365"),
    PolicySpec("pi05_robotwin", "pi0.5 RoboTwin", "pi0.5", ("robotwin",), "RoboTwin 2.0"),
    PolicySpec("pi05_robodojo", "pi0.5 RoboDojo", "pi0.5", ("robodojo",), "RoboDojo"),
    PolicySpec("pi05_vlabench", "pi0.5 VLABench", "pi0.5", ("vlabench",), "VLABench"),
    PolicySpec("pi0", "pi0", "pi0", ("simpler", "vlabench"), "SimplerEnv and VLABench (three public fine-tunes, "
               "counted as one model)"),
    PolicySpec("rldx1", "RLDX-1", "RLDX", ("robocasa",), "RoboCasa365"),
    PolicySpec("xr1", "Xiaomi-Robotics-1 (XR-1)", "XR", ("robocasa",), "RoboCasa365"),
    PolicySpec("dm05", "DM0.5", "DM", ("robodojo",), "RoboDojo"),
    PolicySpec("wall_oss_lite", "WALL-OSS-1.0-lite", "WALL-OSS", ("robodojo",), "RoboDojo, stronger-policy rows"),
    PolicySpec("awomo_05i", "Awomo-0.5I", "Awomo", ("robocasa", "robodojo"), "RoboCasa365 and RoboDojo, "
               "stronger-policy rows (official weights for each)"),
)


def list_policies(benchmark=None):
    """The catalog rows, optionally only those the paper runs on one benchmark."""
    return [p for p in POLICY_CATALOG if benchmark is None or benchmark in p.benchmarks]


def get_policy_spec(key):
    for spec in POLICY_CATALOG:
        if spec.key == key:
            return spec
    raise KeyError(f"no checkpoint {key!r} in the catalog; known: {[p.key for p in POLICY_CATALOG]}")

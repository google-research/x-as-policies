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
"""RoboMME: tasks, motion primitives and the policy control, perception, action contract and episode runner. RoboMME
builds on ManiSkill3 (the same simulator and robot), so the motion primitives and the scene graph are ManiSkill3's;
the policy control talks to an MME-VLA server.
"""
from x_harness.benchmarks.base import STATUS_ADAPTER, BenchmarkSpec

from . import contract
from .tasks import TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="robomme", display_name="RoboMME", robot="Franka Panda", engine="SAPIEN (ManiSkill)",
    cameras=("front", "hand"), depth="simulator depth",
    controls=tuple(dict.fromkeys(c for robot in contract.CONTROLS.values() for c in robot)),
    train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=16,
    status=STATUS_ADAPTER, requires=("mani_skill", "mplib", "gymnasium"),
    setup="Install ManiSkill3 and mplib, check out RoboMME's policy-learning repository and set ROBOMME_POLICY_ROOT to it; the policy control needs an MME-VLA server (see primitives.py).",
    policies=("mme_vla_memory", "pi05_robomme", "mme_vla_marked", "mme_vla_language"), example_tasks=("ButtonUnmaskSwap", "PickXtimes", "InsertPeg"),
    notes="14 of the 16 tasks (the two stick tasks are not adapted).")


def make(**options):
    """The benchmark (imports the simulator only when an episode is made)."""
    from x_harness.benchmarks.sim import SimBenchmark

    class RoboMMEBenchmark(SimBenchmark):
        spec, package = SPEC, __name__

    return RoboMMEBenchmark(**options)

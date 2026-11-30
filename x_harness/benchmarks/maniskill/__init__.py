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
"""ManiSkill3: tasks, motion primitives, perception, action contract and episode runner. No policy control: the paper
runs ManiSkill3 with perception tools and motion primitives alone.
"""
from x_harness.benchmarks.base import STATUS_ADAPTER, BenchmarkSpec

from . import contract
from .tasks import TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="maniskill", display_name="ManiSkill3", robot="Franka Panda", engine="SAPIEN 3",
    cameras=("base", "hand"), depth="simulator depth",
    controls=tuple(dict.fromkeys(c for robot in contract.CONTROLS.values() for c in robot)),
    train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=14,
    status=STATUS_ADAPTER, requires=("mani_skill", "mplib", "gymnasium"),
    setup="pip install mani_skill mplib",
    policies=(), example_tasks=("StackCube-v1", "PegInsertionSide-v1", "PushT-v1"),
    notes="8 of the 14 tasks; no policy control (no public language-conditioned checkpoint).")


def make(**options):
    """The benchmark (imports the simulator only when an episode is made)."""
    from x_harness.benchmarks.sim import SimBenchmark

    class ManiSkillBenchmark(SimBenchmark):
        spec, package = SPEC, __name__

    return ManiSkillBenchmark(**options)

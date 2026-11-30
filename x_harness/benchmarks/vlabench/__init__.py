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
"""VLABench (Franka table-top tasks): tasks, motion primitives and the policy control, perception, action contract and
episode runner.
"""
from x_harness.benchmarks.base import STATUS_ADAPTER, BenchmarkSpec

from . import contract
from .tasks import TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="vlabench", display_name="VLABench", robot="Franka Panda", engine="dm_control + MuJoCo",
    cameras=("front", "hand"), depth="simulator depth",
    controls=tuple(dict.fromkeys(c for robot in contract.CONTROLS.values() for c in robot)),
    train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=49,
    status=STATUS_ADAPTER, requires=("VLABench", "dm_control", "mujoco"),
    setup="Install VLABench with its assets (VLABENCH_ROOT names a checkout elsewhere); serve pi0.5 or pi0 for VLABench behind POST /act.",
    policies=("pi05_vlabench", "pi0"), example_tasks=("t1_select_book", "t2_insert_flower", "t4_add_condiment"),
    notes="50 units (5 evaluation tracks x 10 tasks); the paper counts 49 tasks.")


def make(**options):
    """The benchmark (imports the simulator only when an episode is made)."""
    from x_harness.benchmarks.sim import SimBenchmark

    class VLABenchBenchmark(SimBenchmark):
        spec, package = SPEC, __name__

    return VLABenchBenchmark(**options)

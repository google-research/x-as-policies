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
"""LIBERO and LIBERO-PRO: tasks, motion primitives and the policy control, perception, action contract and
episode runner. The LIBERO-PRO shift is a parameter (condition="std" | "swap" | "task"), not an environment variable.
"""
from x_harness.benchmarks.base import STATUS_ADAPTER, BenchmarkSpec

from . import contract
from .tasks import TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="libero", display_name="LIBERO / LIBERO-PRO", robot="Franka Panda", engine="robosuite + MuJoCo",
    cameras=("front", "hand"), depth="simulator depth",
    controls=tuple(dict.fromkeys(c for robot in contract.CONTROLS.values() for c in robot)),
    train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=40,
    status=STATUS_ADAPTER, requires=("libero", "robosuite", "mujoco"),
    setup="Install LIBERO (and LIBERO-PRO for the shifted suites), robosuite 1.4.1 and MuJoCo; serve pi0.5 for LIBERO with openpi.",
    policies=("pi05_libero",), example_tasks=("libero_10_t1", "libero_spatial_t3", "libero_goal_t8"),
    notes="All 40 tasks; make_benchmark(\"libero\", condition=\"object\" | \"swap\" | \"lan\" | \"task\") selects a LIBERO-PRO shift.")


def make(**options):
    """The benchmark (imports the simulator only when an episode is made)."""
    from x_harness.benchmarks.sim import SimBenchmark

    class LiberoBenchmark(SimBenchmark):
        spec, package = SPEC, __name__

    return LiberoBenchmark(**options)

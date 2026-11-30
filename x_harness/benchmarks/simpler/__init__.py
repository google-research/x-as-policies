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
"""SimplerEnv: tasks, episode building, the policy client, motion primitives and the policy control, perception, action
contract and episode runner.
"""
from x_harness.benchmarks.base import STATUS_ADAPTER, BenchmarkSpec

from . import contract
from .tasks import TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="simpler", display_name="SimplerEnv", robot="WidowX 250 / Google robot", engine="SAPIEN 2 (ManiSkill2_real2sim)",
    cameras=("front",), depth="simulator depth",
    controls=tuple(dict.fromkeys(c for robot in contract.CONTROLS.values() for c in robot)),
    train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=6,
    status=STATUS_ADAPTER, requires=("simpler_env", "sapien"),
    setup="Install SimplerEnv with ManiSkill2_real2sim; serve the pi0 checkpoints (INT-ACT Bridge, open-pi-zero Fractal) behind POST /act.",
    policies=("pi0",), example_tasks=("bridge_carrot", "bridge_stack", "google_coke"),
    notes="The six rasterized visual-matching tasks.")


def make(**options):
    """The benchmark (imports the simulator only when an episode is made)."""
    from x_harness.benchmarks.sim import SimBenchmark

    class SimplerBenchmark(SimBenchmark):
        spec, package = SPEC, __name__

        def scene_graph_fn(self, task):
            import functools
            family = TASKS[task]["family"] if task in TASKS else "bridge"
            return functools.partial(self.module("perception").scene_graph, family=family)

    return SimplerBenchmark(**options)

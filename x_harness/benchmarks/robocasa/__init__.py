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
"""RoboCasa365: tasks, motion primitives and the policy control, perception, action contract and episode runner."""
from x_harness.benchmarks.base import STATUS_ADAPTER, BenchmarkSpec

from . import contract
from .tasks import TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="robocasa", display_name="RoboCasa365", robot="mobile Panda (PandaOmron)", engine="robosuite + MuJoCo",
    cameras=("base", "hand"), depth="simulator depth",
    controls=tuple(dict.fromkeys(c for robot in contract.CONTROLS.values() for c in robot)),
    train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=50,
    status=STATUS_ADAPTER, requires=("robocasa", "robosuite", "mujoco"),
    setup="Install robocasa with its kitchen assets and robosuite; serve a policy with vla_server.py or your own server.",
    policies=("pi05_robocasa", "rldx1", "xr1", "awomo_05i"), example_tasks=("OpenDrawer", "TurnOnSinkFaucet", "PrepareCoffee"),
    notes="All 50 tasks (37 fixed-base + 13 mobile-base); base stays fixed by default (pass allow_mobile_base=True "
          "to let policy base/torso actions through).")


def make(**options):
    """The benchmark (imports the simulator only when an episode is made)."""
    from x_harness.benchmarks.sim import SimBenchmark

    class RoboCasaBenchmark(SimBenchmark):
        spec, package = SPEC, __name__

    return RoboCasaBenchmark(**options)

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
"""RoboDojo: a specification of the benchmark as the paper uses it (tasks.py, contract.py), without simulator code.

Status "Specification / external checkout": RoboDojo runs inside its own evaluation stack, and the adapter between
that stack and the harness is not part of this package (env.py says what it takes). The specification is here so
that the paper's RoboDojo results can be read against a concrete contract and seed protocol.
"""
from x_harness.benchmarks.base import STATUS_SPEC, Benchmark, BenchmarkSpec

from . import contract
from .env import SETUP, make_env
from .tasks import PAPER_TASK_COUNT, TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="robodojo", display_name="RoboDojo", robot="two-arm ARX-X5", engine="Isaac Sim 5.1",
    cameras=contract.CAMERAS, depth="none (RGB only)", controls=contract.CONTROLS["arx_x5"],
    train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=PAPER_TASK_COUNT,
    status=STATUS_SPEC, requires=(), setup=SETUP,
    policies=("pi05_robodojo", "dm05", "wall_oss_lite", "awomo_05i"), example_tasks=(),
    notes="42 tasks on five skill axes in the paper; no task table or simulator adapter ships here.")


class RoboDojoBenchmark(Benchmark):
    spec = SPEC

    def tasks(self):
        return list(TASKS)

    def make_episode(self, task, seed, *, split="train", **kw):
        self.guard.check(seed, split, task=task)
        return make_env(task)           # raises InfrastructureError with the setup text

    def describe(self, task=None):
        return contract.__doc__


def make(**options):
    return RoboDojoBenchmark(**options)

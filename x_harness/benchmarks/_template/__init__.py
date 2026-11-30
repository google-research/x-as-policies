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
"""A starter benchmark to copy: the smallest complete Benchmark, in four files.

    cp -r x_harness/benchmarks/_template x_harness/benchmarks/my_bench        # then edit the four files
    register_benchmark("my_bench", "x_harness.benchmarks.my_bench:make", "x_harness.benchmarks.my_bench:SPEC")

  tasks.py      the task table and the train / test seeds
  contract.py   which actions exist and their limits (the shared ActionContract, with your numbers)
  env.py        the world: an Episode with observe(), execute(action), diagnostics()
  __init__.py   the BenchmarkSpec and the Benchmark class (this file)

The template is a working toy (a slider that must reach a goal mark), so the copy runs before you change anything:
tests/test_benchmarks.py runs it, and docs/extending.md walks through the edits. It is not registered by default.
"""
from x_harness.benchmarks.base import STATUS_VERIFIED, Benchmark, BenchmarkSpec
from x_harness.policies.adapters import make_policy

from . import contract
from .tasks import TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="template", display_name="Template (slider)", robot="1-D slider", engine="pure Python",
    cameras=(), depth="none", controls=contract.CONTROLS["slider"], train_seeds=TRAIN_SEEDS,
    test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=0, status=STATUS_VERIFIED,
    example_tasks=("reach_mark",), notes="A scaffold to copy; not a benchmark of the paper.")


class TemplateBenchmark(Benchmark):
    spec = SPEC

    def __init__(self, policy=None, *, allow_test=False, test_log=None):
        super().__init__(allow_test=allow_test, test_log=test_log)
        self.policy = make_policy(policy)          # bound here, once; never passed per action

    def tasks(self):
        return list(TASKS)

    def _episode(self, task, seed):
        from .env import SliderEpisode
        return SliderEpisode(task, seed, self.policy)

    def describe(self, task=None):
        return contract.__doc__

    def task_instruction(self, task):
        return TASKS[task]["instruction"] if task in TASKS else None

    def max_policy_steps(self, task=None):
        return contract.MAX_POLICY_STEPS


def make(**options):
    return TemplateBenchmark(**options)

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
"""Real YAM: client-side code for a two-arm YAM robot driven by a prompt-conditioned base policy.

What ships: the wire client (wire.py), the live and replay environments (env.py), the action contract and audit
limits (contract.py), the task settings (tasks.py), the server identity pin (profiles.py) and, with the harness, the
runner with its motion gates (run.py, runtime.py). What does not ship: the hardware bridge, the policy servers, the
checkpoints, the recordings and any lab's profile.

Episodes are run by this package's own runner (python -m x_harness.benchmarks.real_yam.run), not by the generic
episode loop: a real episode has operator phases, a typed motion confirmation and a dry-run default that the
generic loop does not model.
"""
from x_harness.benchmarks.base import STATUS_REPLAY, Benchmark, BenchmarkSpec
from x_harness.core.errors import InfrastructureError

from . import contract
from .tasks import TASKS

SPEC = BenchmarkSpec(
    name="real_yam", display_name="Real YAM (two-arm robot)", robot="two-arm YAM, 14 joint encoders",
    engine="real robot / recorded episodes", cameras=("head", "left_wrist", "right_wrist"),
    depth="none (RGB only)", controls=contract.CONTROLS["yam"], train_seeds=(), test_seeds=(),
    shipped_tasks=len(TASKS), paper_tasks=0, status=STATUS_REPLAY, requires=("zmq", "websockets", "msgpack"),
    setup="pip install 'x-harness[yam]'; bring your own hardware bridge, policy server, server profile and "
          "recordings; run with python -m x_harness.benchmarks.real_yam.run (dry run by default).",
    example_tasks=("two_bin", "bean_scoop"),
    notes="Two real-robot tasks outside the paper's 267 simulation tasks. Recordings are split by recording id, "
          "not by seed.")


class RealYamBenchmark(Benchmark):
    spec = SPEC

    def tasks(self):
        return list(TASKS)

    def make_episode(self, task, seed, *, split="train", **kw):
        raise InfrastructureError(
            "real_yam episodes are not started through make_episode: use its runner, "
            "python -m x_harness.benchmarks.real_yam.run --task ... --program ... --profile ... "
            "(--replay episode.npz for a recording; the robot moves only with --execute-motion and a typed "
            "confirmation)")

    def describe(self, task=None):
        return contract.__doc__


def make(**options):
    return RealYamBenchmark(**options)

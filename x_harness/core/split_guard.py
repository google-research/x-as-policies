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
"""Train / test separation by seed.

A benchmark declares which seeds are training seeds and which are test seeds (BenchmarkSpec.train_seeds /
test_seeds); the two sets are disjoint. The guard enforces three rules:

  1. An episode is started on a seed of the split it is asked for; a seed of neither split is refused.
  2. A test episode needs allow_test=True (the command line's --allow-test), and every one is written to an
     append-only access log, so test use can be audited after the fact.
  3. Evolution (and anything else that learns from episodes) may only name training seeds: require_train.

The fourth rule is the benchmark's: Episode.diagnostics() raises SplitViolation on a test episode, so no detailed
feedback from the test split can reach a model.
"""
import json
import os
import time

from x_harness.core.errors import SplitViolation

SPLITS = ("train", "test")


class SplitGuard:
    def __init__(self, train_seeds, test_seeds, *, allow_test=False, log_path=None, name=""):
        self.train, self.test = frozenset(int(s) for s in train_seeds), frozenset(int(s) for s in test_seeds)
        if self.train & self.test:
            raise ValueError(f"train and test seeds overlap: {sorted(self.train & self.test)}")
        self.allow_test, self.log_path, self.name = bool(allow_test), log_path, name
        self.test_accesses = 0

    def split_of(self, seed):
        """"train", "test", or None for a seed of neither split."""
        seed = int(seed)
        return "train" if seed in self.train else ("test" if seed in self.test else None)

    def check(self, seed, split, *, task="", purpose="evaluation"):
        """Admit one episode start, or raise SplitViolation. Returns the split."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        actual = self.split_of(seed)
        if actual is None:
            raise SplitViolation(f"{self.name}: seed {seed} is neither a train seed nor a test seed")
        if actual != split:
            raise SplitViolation(f"{self.name}: seed {seed} is a {actual} seed, asked for as {split}")
        if split == "test":
            if not self.allow_test:
                raise SplitViolation(f"{self.name}: test seed {seed} refused: pass allow_test=True (--allow-test) to "
                                     "run a test evaluation")
            self.test_accesses += 1
            self._log({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "benchmark": self.name, "task": task,
                       "seed": int(seed), "purpose": purpose})
        return split

    def require_train(self, seeds, purpose="evolution"):
        """Raise SplitViolation unless every seed is a training seed. Returns the seeds as a list of ints."""
        seeds = [int(s) for s in seeds]
        bad = [s for s in seeds if s not in self.train]
        if bad:
            raise SplitViolation(f"{self.name}: {purpose} may only use training seeds; not training seeds: {bad}")
        return seeds

    def _log(self, row):
        if not self.log_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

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
"""Train / test separation by seed."""
import json

import pytest

from x_harness.core.errors import SplitViolation
from x_harness.core.split_guard import SplitGuard


def test_seeds_must_belong_to_the_split_they_are_asked_for():
    guard = SplitGuard(range(1000, 1005), range(20), name="bench")
    assert guard.check(1002, "train") == "train"
    assert guard.split_of(3) == "test" and guard.split_of(1000) == "train" and guard.split_of(77) is None
    with pytest.raises(SplitViolation, match="seed 3 is a test seed, asked for as train"):
        guard.check(3, "train")
    with pytest.raises(SplitViolation, match="seed 1002 is a train seed, asked for as test"):
        guard.check(1002, "test")
    with pytest.raises(SplitViolation, match="neither a train seed nor a test seed"):
        guard.check(77, "train")
    with pytest.raises(ValueError, match="split must be one of"):
        guard.check(3, "dev")


def test_test_seeds_need_permission_and_are_logged(tmp_path):
    log = tmp_path / "logs" / "test_access.jsonl"
    closed = SplitGuard(range(1000, 1005), range(20), name="bench", log_path=log)
    with pytest.raises(SplitViolation, match="allow_test=True"):
        closed.check(3, "test")
    assert not log.exists() and closed.test_accesses == 0
    opened = SplitGuard(range(1000, 1005), range(20), name="bench", allow_test=True, log_path=log)
    opened.check(3, "test", task="pick")
    opened.check(4, "test", task="pick", purpose="final table")
    opened.check(1000, "train")                                    # training access is not logged
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["seed"], r["task"], r["purpose"], r["benchmark"]) for r in rows] == [
        (3, "pick", "evaluation", "bench"), (4, "pick", "final table", "bench")]
    opened.check(5, "test")
    assert len(log.read_text().splitlines()) == 3 and opened.test_accesses == 3     # appended, never rewritten


def test_evolution_may_only_name_training_seeds():
    guard = SplitGuard(range(1000, 1005), range(20), name="bench", allow_test=True)
    assert guard.require_train([1000, 1001]) == [1000, 1001]
    with pytest.raises(SplitViolation, match=r"evolution may only use training seeds; not training seeds: \[0, 77\]"):
        guard.require_train([1000, 0, 77])                         # allow_test does not open evolution


def test_overlapping_splits_are_refused_at_construction():
    with pytest.raises(ValueError, match="overlap"):
        SplitGuard([1, 2, 3], [3, 4])

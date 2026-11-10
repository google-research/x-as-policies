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

"""pair_bootstrap.main: a pair's CI must not depend on the other pairs (their order, data or the --suites rows)."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pair_bootstrap import SUITES, main  # noqa: E402

TASKS = [t for members in SUITES.values() for t in members]


def pair_rows(seed):
    r = random.Random(seed)
    rows = []
    for t in TASKS:
        a_only, b_only, both = r.randint(0, 8), r.randint(0, 8), r.randint(0, 20)
        rows.append({"task": t, "pairs": 50, "a": a_only + both, "b": b_only + both, "a_only": a_only, "b_only": b_only})
    return rows + [{"task": "ALL", "pairs": 800, "a": 0, "b": 0, "a_only": 0, "b_only": 0}]


def run(tmp_path, name, pairs, *flags):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"pairs_seed7": pairs}))
    return main([str(path), "--resamples", "2000", *flags])


def test_ci_independent_of_order_and_other_pairs(tmp_path):
    base = run(tmp_path, "base", {"P:Q": pair_rows(1), "R:S": pair_rows(2), "U:V": pair_rows(3)}, "--suites")
    moved = run(tmp_path, "moved", {"R:S": pair_rows(9), "U:V": pair_rows(3), "P:Q": pair_rows(1)}, "--suites")
    for key in base:
        if not key.startswith("R:S"):
            assert moved[key] == base[key], key
    assert moved["R:S"] != base["R:S"]


def test_overall_ci_independent_of_suite_rows(tmp_path):
    pairs = {"P:Q": pair_rows(1), "R:S": pair_rows(2)}
    with_suites = run(tmp_path, "with", pairs, "--suites")
    without = run(tmp_path, "without", pairs)
    assert without == {k: v for k, v in with_suites.items() if "/" not in k}

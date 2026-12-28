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
"""x_harness/core/stats.py: the paired bootstrap, the sign test and Holm's correction."""
import json
import random

import pytest

from x_harness.core import stats

GROUPS = {"Counting": ["BinFill", "PickXtimes", "SwingXtimes", "StopCube"],
          "Persistent": ["ButtonUnmask", "VideoUnmask", "VideoUnmaskSwap", "ButtonUnmaskSwap"],
          "Referential": ["PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder"],
          "Behavior": ["MoveCube", "InsertPeg", "PatternLock", "RouteStick"]}
TASKS = [t for members in GROUPS.values() for t in members]


def pair_rows(seed):
    r = random.Random(seed)
    rows = []
    for t in TASKS:
        a_only, b_only, both = r.randint(0, 8), r.randint(0, 8), r.randint(0, 20)
        rows.append({"task": t, "pairs": 50, "a": a_only + both, "b": b_only + both, "a_only": a_only,
                     "b_only": b_only})
    return rows + [{"task": "ALL", "pairs": 800, "a": 0, "b": 0, "a_only": 0, "b_only": 0}]


def test_ci_independent_of_order_and_other_pairs():
    base = stats.paired_table({"P:Q": pair_rows(1), "R:S": pair_rows(2), "U:V": pair_rows(3)}, GROUPS, 2000)
    moved = stats.paired_table({"R:S": pair_rows(9), "U:V": pair_rows(3), "P:Q": pair_rows(1)}, GROUPS, 2000)
    for key in base:
        if not key.startswith("R:S"):
            assert moved[key] == base[key], key
    assert moved["R:S"] != base["R:S"]


def test_overall_ci_independent_of_group_rows():
    pairs = {"P:Q": pair_rows(1), "R:S": pair_rows(2)}
    with_groups = stats.paired_table(pairs, GROUPS, 2000)
    without = stats.paired_table(pairs, None, 2000)
    assert without == {k: v for k, v in with_groups.items() if "/" not in k}
    assert set(with_groups) == {f"{p}{g}" for p in pairs for g in [""] + [f"/{name}" for name in GROUPS]}


def test_group_named_all_keeps_the_overall_row():
    pairs = {"P:Q": pair_rows(1)}
    overall = stats.paired_table(pairs, resamples=500)["P:Q"]
    table = stats.paired_table(pairs, {"all": TASKS[:1]}, 500)
    assert table["P:Q"] == overall
    assert table["P:Q/all"]["tasks"] == 1
    text = stats.markdown(table)
    assert f"| P:Q | all | {len(TASKS)} |" in text
    assert "| P:Q | all (group) | 1 |" in text


def test_group_key_cannot_overwrite_another_comparison():
    pairs = {"P:Q/Counting": pair_rows(1), "P:Q": pair_rows(2)}
    with pytest.raises(ValueError, match="P:Q/Counting"):
        stats.paired_table(pairs, GROUPS, 500)


def test_pair_stats_numbers_and_the_pooled_row_is_not_a_task():
    rows = [{"task": "a", "pairs": 20, "a": 15, "b": 5, "a_only": 10, "b_only": 0},
            {"task": "b", "pairs": 20, "a": 10, "b": 10, "a_only": 3, "b_only": 3},
            {"task": "c", "pairs": 0, "a": 0, "b": 0, "a_only": 0, "b_only": 0},
            {"task": "ALL", "pairs": 40, "a": 25, "b": 15, "a_only": 13, "b_only": 3}]
    s = stats.pair_stats(rows, 4000, stats.label_rng(0, "x"))
    assert (s["tasks"], s["pairs"], s["diff_pp"], s["task_wins"], s["task_losses"]) == (2, 40, 25.0, 1, 0)
    assert s["ci95"][0] < 25.0 < s["ci95"][1] and s["ci95"][0] > 0 and s["p_sign"] == 1.0
    with pytest.raises(ValueError, match="no task"):
        stats.pair_stats(rows[2:3])


def test_sign_test_holm_and_rows_from_records():
    assert stats.sign_test(0, 0) == 1.0 and stats.sign_test(5, 0) == pytest.approx(2 / 32)
    assert stats.sign_test(3, 3) == 1.0 and stats.sign_test(9, 1) == pytest.approx(22 / 1024)
    assert stats.holm([0.01, 0.04, 0.03]) == [(0.03, True), (0.06, False), (0.06, False)]
    assert stats.holm([]) == [] and stats.holm([0.5]) == [(0.5, False)]
    a = {"t1": {0: True, 1: True, 2: False, 3: True}, "t2": {0: False, 1: False}, "only_a": {0: True}}
    b = {"t1": {0: True, 1: False, 2: True, 3: False, 9: True}, "t2": {0: False, 1: True}}
    assert stats.pairs_from_records(a, b) == [
        {"task": "t1", "pairs": 4, "a": 3, "b": 2, "a_only": 2, "b_only": 1},
        {"task": "t2", "pairs": 2, "a": 0, "b": 1, "a_only": 0, "b_only": 1}]


def test_command_line_prints_the_table_and_writes_markdown(tmp_path, capsys):
    (tmp_path / "pairs.json").write_text(json.dumps({"P:Q": pair_rows(1)}))
    (tmp_path / "groups.json").write_text(json.dumps(GROUPS))
    table = stats.main([str(tmp_path / "pairs.json"), "--groups", str(tmp_path / "groups.json"), "--resamples",
                        "500", "--md", str(tmp_path / "out.md")])
    text = capsys.readouterr().out
    assert set(table) == {"P:Q"} | {f"P:Q/{g}" for g in GROUPS} and text.count("| P:Q |") == 5
    assert (tmp_path / "out.md").read_text() == text

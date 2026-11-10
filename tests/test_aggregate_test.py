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

"""aggregate_test.load: merging reports of the same episode across files (oldest first)."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate_test import load  # noqa: E402


def direct(path, mtime, results):
    path.write_text(json.dumps({"settings": {"task": "InsertPeg"}, "results": {
        str(e): {"status": s, "success": s == "success"} for e, s in results.items()}}))
    os.utime(path, (mtime, mtime))


def test_newer_error_does_not_replace_result(tmp_path):
    direct(tmp_path / "InsertPeg_x1-3.json", 100, {1: "success", 2: "fail"})
    direct(tmp_path / "InsertPeg_0-9.json", 200, {0: "fail", 1: "infra_error", 2: "infra_error", 3: "infra_error"})
    data, _ = load(str(tmp_path / "*.json"))
    assert data["InsertPeg"]["-"] == {0: False, 1: True, 2: False, 3: "error"}


def test_newer_result_replaces_error_but_not_result(tmp_path):
    # Protocol §5.1 reruns only infra errors: the first result of an episode stands.
    direct(tmp_path / "InsertPeg_0-9.json", 100, {1: "infra_error", 2: "success", 3: "fail"})
    direct(tmp_path / "InsertPeg_x1-3.json", 200, {1: "success", 2: "fail", 3: "success"})
    data, notes = load(str(tmp_path / "*.json"))
    assert data["InsertPeg"]["-"] == {1: True, 2: True, 3: False}
    assert sorted(n.split(":")[0] for n in notes) == ["InsertPeg ep 2", "InsertPeg ep 3"]
    assert all("InsertPeg_x1-3.json ignored" in n for n in notes)


def harness(path, mtime, results):
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"task": "BinFill", "status": "completed_with_invalid", "episode_results": [
        {"episode_id": e, "policy_seed": 7, "status": s, "success": s == "success"} for e, s in results.items()]}))
    os.utime(path, (mtime, mtime))


def test_harness_newer_error_does_not_replace_result(tmp_path):
    harness(tmp_path / "a" / "summary.json", 100, {4: "success"})
    harness(tmp_path / "b" / "summary.json", 200, {4: "infrastructure_error", 5: "failure"})
    data, _ = load(str(tmp_path / "*" / "summary.json"))
    assert data["BinFill"]["7"] == {4: True, 5: False}


def test_harness_first_result_stands(tmp_path):
    harness(tmp_path / "a" / "summary.json", 100, {4: "failure", 5: "infrastructure_error"})
    harness(tmp_path / "b" / "summary.json", 200, {4: "success", 5: "success"})
    data, notes = load(str(tmp_path / "*" / "summary.json"))
    assert data["BinFill"]["7"] == {4: False, 5: True}
    assert [n.split(":")[0] for n in notes] == ["BinFill seed 7 ep 4"]


def test_seed_filter_and_several_globs(tmp_path):
    harness(tmp_path / "x" / "a" / "summary.json", 100, {4: "success"})
    (tmp_path / "y" / "b").mkdir(parents=True)
    (tmp_path / "y" / "b" / "summary.json").write_text(json.dumps({"task": "BinFill", "status": "completed", "episode_results": [
        {"episode_id": 4, "policy_seed": 0, "status": "failure", "success": False}]}))
    both = f"{tmp_path}/x/*/summary.json|{tmp_path}/y/*/summary.json"
    data, _ = load(both)
    assert data["BinFill"] == {"7": {4: True}, "0": {4: False}}
    data, notes = load(both, {"7"})
    assert data["BinFill"] == {"7": {4: True}} and any("left out seeds {'0': 1}" in n for n in notes)
    data, _ = load(both, {"42"})
    assert data == {}

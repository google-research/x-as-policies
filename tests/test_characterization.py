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
"""Golden regression checks: tests/_characterize.py runs the built-in tabletop environment, every benchmark's
action contract and scene graph, and the image helpers on fixed inputs and compares them with the recorded baseline
in tests/golden/characterization.json."""
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _characterize as C  # noqa: E402

GOLDEN = json.loads(C.GOLDEN.read_text())
# obb_motion drove a runtime that is no longer part of the package; its runtime-independent core is obb.py.
GEOMETRY = ("x_harness.tools.geometry.active_geometry", "x_harness.tools.geometry.obb",
            "x_harness.tools.geometry.inhand_geometry", "x_harness.tools.geometry.micro_search")


def _diff(a, b, path=""):
    """The first few places where two JSON values differ, as text."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: only in {'recorded' if k in a else 'now'}" for k in sorted(set(a) ^ set(b))]
        for k in sorted(set(a) & set(b)):
            out += _diff(a[k], b[k], f"{path}/{k}")
        return out[:8]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff(x, y, f"{path}[{i}]")
        return out[:8]
    return [] if a == b else [f"{path}: recorded {a!r}, now {b!r}"]


@pytest.mark.parametrize("bench", C.BENCHMARKS)
def test_action_check_of_every_benchmark_is_unchanged(bench):
    now = json.loads(json.dumps(C._plain(C.action_checks())))[bench]
    assert not _diff(GOLDEN["action_checks"][bench], now)
    rows = [r for robot in now["robots"].values() for r in robot]
    assert sum("ok" in r for r in rows) >= 6 and sum("error" in r for r in rows) >= 20      # both kinds are covered


@pytest.mark.parametrize("bench", C.BENCHMARKS)
def test_scene_graph_of_every_benchmark_is_unchanged(bench):
    now = json.loads(json.dumps(C._plain(C.scene_graphs())))[bench]
    assert not _diff(GOLDEN["scene_graphs"][bench], now)
    labels = [o["label"] for o in now["graph"]["objects"]]
    assert labels[:2] == ["red block", "green bar"] and "red block again" not in labels      # the duplicate is merged
    assert len(now["with_points"]["objects"][0]["points"]) == 5


def test_image_helpers_are_unchanged():
    now = json.loads(json.dumps(C._plain(C.image_helpers())))
    assert not _diff(GOLDEN["image_helpers"], now)


def test_built_in_tabletop_environment_is_unchanged():
    now = json.loads(json.dumps(C._plain(C.mock_env())))
    assert not _diff(GOLDEN["mock_env"], now)
    for seed, rows in now.items():
        assert rows["pick"][-1]["success"] and rows["push"][-1]["success"] and rows["swap_tracked"][-1]["success"]
        assert not rows["swap_untracked"][-1]["success"]          # the task needs memory of the first frame
        assert rows["refused"][0]["status"] == "unreachable" and rows["refused"][-1]["done"]
        assert not rows["policy_alone"]["button_unmask_swap"]["last"]["success"]


@pytest.mark.parametrize("module", GEOMETRY)
def test_geometry_self_tests_pass(module, capsys):
    assert importlib.import_module(module).selftest() in (None, 0)

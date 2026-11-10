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

"""Narrow runtime identity and cross-run rollout reuse; no simulator or model calls."""
from pathlib import Path

from avo_vla.evolution.evaluation import PairedEvaluator, RolloutCache
from avo_vla.evolution.experiment_store import ExperimentBudget, ExperimentStore, runtime_files

ROOT = Path(__file__).resolve().parents[1] / "avo_vla"
PROTOCOL = {"dataset": "val", "task": "BinFill", "episodes": [0, 1], "seeds": [7],
            "policy": {"checkpoint": "ckpt"}, "max_steps": 1300, "max_subgoals": 1200,
            "oracle": False, "vision": False, "judge_model": None, "judge_models": [],
            "acceptance": {"rule": "paired_p_better", "min_p_better": 0.9}}


def write(root, name, text=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_runtime_files_follow_static_imports_but_skip_search_code(tmp_path):
    root = tmp_path / "avo_vla"
    write(root, "__init__.py")
    write(root, "main.py", "import avo_vla.sub.d\nfrom avo_vla import a\n"
                           "from avo_vla.evolution.vary_loop import Loop\n"
                           "def late():\n    from avo_vla.b import x\n")
    write(root, "a.py", "from .c import y\n")
    write(root, "b.py")
    write(root, "c.py", "import numpy\n")
    write(root, "sub/__init__.py")
    write(root, "sub/d.py", "from ..e import z\n")
    write(root, "e.py")
    write(root, "evolution/__init__.py")
    write(root, "evolution/vary_loop.py", "from avo_vla import unrelated\n")
    write(root, "unrelated.py")
    found = {str(p.relative_to(root)) for p in runtime_files(root)}
    assert found == {"__init__.py", "main.py", "a.py", "b.py", "c.py", "sub/__init__.py",
                     "sub/d.py", "e.py", "evolution/__init__.py"}


def test_real_runtime_excludes_search_code_and_unloaded_trackers():
    found = {str(p.relative_to(ROOT)) for p in runtime_files()}
    assert {"main.py", "harness/runner.py", "tools/env_tools.py", "tools/seeded_policy_server.py",
            "modules/base_tracker.py", "evolution/candidate_worker.py"} <= found
    assert not found & {"evolution/vary_loop.py", "evolution/offline_scorer.py",
                        "modules/reference_grounded.py", "agent/frontier_client.py"}


class FakeRunner:
    def __init__(self, statuses=None):
        self.calls, self.statuses = [], statuses or {}
        self.module_path = None

    def run_episode(self, task, episode, policy_seed):
        from avo_vla.evolution.packages import module_hash
        self.calls.append((episode, policy_seed))
        status = self.statuses.get(episode, "success" if episode == 0 else "failure")
        return {"episode_id": episode, "policy_seed": policy_seed, "status": status,
                "success": status == "success", "code_hash": module_hash(self.module_path)}


def evaluate(tmp_path, name, code, cache, protocol=PROTOCOL, runner=None):
    store = ExperimentStore(tmp_path / name, {})
    budget = ExperimentBudget(store, rollouts=10, wall_seconds=60)
    runner = runner or FakeRunner()
    candidate = store.add_candidate(code)
    report = PairedEvaluator(store, budget, runner, protocol, cache=cache).evaluate(candidate)
    usage = store.manifest["usage"]["rollouts"]
    store.close()
    return report, runner, usage


def test_second_run_reuses_rollouts_of_identical_code(tmp_path):
    cache = RolloutCache(tmp_path / "cache")
    first, runner, usage = evaluate(tmp_path, "one", "X = 1\n", cache)
    assert len(runner.calls) == 2 and usage == 2 and first["cache_hits"] == 0
    second, runner, usage = evaluate(tmp_path, "two", "X = 1\n", cache)
    assert runner.calls == [] and usage == 0 and second["cache_hits"] == 2
    assert all(r["cached"] for r in second["records"]) and second["metrics"]["complete"]
    assert [r["success"] for r in second["records"]] == [r["success"] for r in first["records"]]


def test_other_code_or_protocol_misses_the_cache(tmp_path):
    cache = RolloutCache(tmp_path / "cache")
    evaluate(tmp_path, "one", "X = 1\n", cache)
    _, runner, _ = evaluate(tmp_path, "two", "X = 2\n", cache)
    assert len(runner.calls) == 2
    _, runner, _ = evaluate(tmp_path, "three", "X = 1\n", cache, {**PROTOCOL, "max_steps": 900})
    assert len(runner.calls) == 2
    # The grid is not part of a rollout: a subset protocol still hits.
    _, runner, _ = evaluate(tmp_path, "four", "X = 1\n", cache, {**PROTOCOL, "episodes": [1]})
    assert runner.calls == []


def test_harness_runtime_change_misses_the_cache(tmp_path, monkeypatch):
    cache = RolloutCache(tmp_path / "cache")
    evaluate(tmp_path, "one", "X = 1\n", cache)
    monkeypatch.setattr("avo_vla.evolution.evaluation.runtime_hash", lambda: "edited-harness")
    _, runner, _ = evaluate(tmp_path, "two", "X = 1\n", cache)
    assert len(runner.calls) == 2


def test_errors_are_never_cached(tmp_path):
    cache = RolloutCache(tmp_path / "cache")
    report, runner, _ = evaluate(tmp_path, "one", "X = 1\n", cache,
                                 runner=FakeRunner({0: "infrastructure_error"}))
    assert len(runner.calls) == 1 and not report["metrics"]["complete"]
    assert not list((tmp_path / "cache").glob("*.json"))
    _, runner, _ = evaluate(tmp_path, "two", "X = 1\n", cache)
    assert len(runner.calls) == 2

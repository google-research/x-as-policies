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

"""Screen gate: compare_candidate stops a clearly worse candidate after the first policy seed."""
import json

from avo_vla.evolution.evaluation import screen, summarize
from avo_vla.evolution.vary_loop import AVOVariationLoop
from avo_vla.harness.contracts import InfrastructureError
from test_harness_reliability import FakeEnv


def report(outcomes):
    """outcomes maps (episode, seed) to True/False, or to a non-policy status string."""
    records = [{"episode_id": e, "policy_seed": s, "success": ok is True,
                "status": ok if isinstance(ok, str) else ("success" if ok else "failure")}
               for (e, s), ok in outcomes.items()]
    return {"schema_version": 2, "records": records, "metrics": summarize(records, len(records))}


def grid(episodes, seeds, ok):
    return {(e, s): ok(e, s) for e in episodes for s in seeds}


def test_screen_rejects_when_the_parent_is_better_with_promotion_confidence():
    parent = report(grid(range(4), (7, 17), lambda e, s: True))
    early = report(grid(range(4), (7,), lambda e, s: e == 3))
    gate = screen(parent, early)
    assert not gate["passed"] and not gate["accepted"] and gate["reason"] == "screen_regression"
    assert len(gate["regressions"]) == 3 and gate["gains"] == []
    # Parent metrics cover the screened pairs only, not the parent's full grid.
    assert gate["parent_metrics"]["episodes"] == 4 and gate["parent_metrics"]["successes"] == 4
    assert gate["screen_pairs"] == [[e, 7] for e in range(4)]


def test_screen_threshold_mirrors_the_promotion_rule():
    def verdict(regressions, gains):
        # Episodes below `regressions` regress, the next `gains` improve, and the last one fails in both.
        n = regressions + gains
        parent = report(grid(range(n + 1), (7, 17), lambda e, s: e < regressions))
        return screen(parent, report(grid(range(n + 1), (7,), lambda e, s: regressions <= e < n)))
    # P(parent better) for 4:1 is 0.89 < 0.9, for 3:0 and 5:1 it is 0.9375.
    assert verdict(4, 1)["passed"] and verdict(2, 0)["passed"] and verdict(0, 0)["passed"]
    assert not verdict(3, 0)["passed"] and not verdict(5, 1)["passed"]
    assert verdict(0, 3)["passed"] and verdict(0, 3)["p_better"] == 1 - 1 / 16


def test_screen_never_promotes():
    parent = report(grid(range(6), (7, 17), lambda e, s: False))
    gate = screen(parent, report(grid(range(6), (7,), lambda e, s: True)))
    assert gate["passed"] and gate["reason"] == "screen_passed" and gate["accepted"] is False


def test_invalid_or_unpaired_screen_is_rejected():
    parent = report(grid(range(3), (7, 17), lambda e, s: False))
    crashed = report({(0, 7): False, (1, 7): "candidate_error"})
    assert screen(parent, crashed)["reason"] == "incomplete_or_legacy_evaluation"
    assert not screen(parent, crashed)["passed"]
    assert screen(parent, report({(0, 7): True, (9, 7): True}))["reason"] == "unpaired_evaluation"
    assert not screen(report({(0, 7): True, (1, 7): "infrastructure_error"}), report({(0, 7): True}))["passed"]


def search(tmp_path, env, generations, **kwargs):
    result = AVOVariationLoop(env_tool=env, strategy="simple", eval_episodes=4, max_generations=generations,
                              run_dir=tmp_path / "run", policy_seeds=[7, 17, 27], enable_vision=False,
                              **{"rollout_cache": tmp_path / "cache", **kwargs}).run_evolution()
    events = [json.loads(p.read_text()) for p in sorted((tmp_path / "run" / "experiments").glob("*.json"))]
    return result, env, [e for e in events if e["event"] == "comparison"]


def test_clearly_worse_candidate_stops_after_the_screen(tmp_path):
    # The seed tracker acts for 16 steps and succeeds; the first simple candidate acts for 4 and fails.
    result, env, comparisons = search(tmp_path, FakeEnv(threshold=16), generations=1)
    assert result["protocol"]["acceptance"]["screen_seeds"] == [7]
    assert [c["verdict"]["reason"] for c in comparisons] == ["screen_regression"]
    # Reference grid, then the candidate on seed 7 only; the parent's second evaluation is cached.
    assert result["usage"]["rollouts"] == 12 + 4
    assert env.resets[12:] == [(e, 7) for e in range(4)]
    run = tmp_path / "run" / "candidates" / comparisons[0]["candidate_id"] / "candidate.json"
    meta = json.loads(run.read_text())
    assert meta["status"] == "rejected" and meta["verdict"]["stage"] == "screen"
    assert "evaluation" not in meta and meta["diagnostic_evaluation"] == comparisons[0]["candidate_report"]


def test_full_grid_reuses_the_screen_rollouts(tmp_path):
    # Candidates acting for 4, 8 and 12 steps tie the failing seed; the 24-step one succeeds.
    result, env, comparisons = search(tmp_path, FakeEnv(threshold=24), generations=4)
    assert [c["verdict"]["reason"] for c in comparisons] == ["no_improvement"] * 3 + ["paired_improvement"]
    assert all(c["verdict"]["screen"]["regressions"] == [] for c in comparisons)
    assert len(comparisons[-1]["verdict"]["screen"]["gains"]) == 4
    # Each candidate costs exactly its 12 grid rollouts: the screen's 4 are not run twice.
    assert result["usage"]["rollouts"] == len(env.resets) == 12 * 5
    assert "step_budget=24" in open(result["best_module"]).read()


def test_compare_reserves_only_the_rollouts_it_still_needs(tmp_path):
    # Before the fourth compare 48 rollouts are spent and the parent is cached, so it needs 12, not 24.
    result, env, comparisons = search(tmp_path / "exact", FakeEnv(threshold=24), generations=4, max_rollouts=60)
    assert result["status"] == "completed" and result["usage"]["rollouts"] == 60
    assert comparisons[-1]["verdict"]["reason"] == "paired_improvement"
    # One short: the fourth comparison is refused before any of its rollouts, not cut off after the screen.
    result, env, comparisons = search(tmp_path / "short", FakeEnv(threshold=24), generations=4, max_rollouts=59)
    assert result["status"] == "budget_exhausted:rollouts" and len(comparisons) == 3
    assert result["usage"]["rollouts"] == len(env.resets) == 48


def test_misses_counts_the_grid_pairs_not_in_the_cache(tmp_path):
    loop = AVOVariationLoop(env_tool=FakeEnv(threshold=16), strategy="simple", eval_episodes=4, max_generations=1,
                            run_dir=tmp_path / "run", policy_seeds=[7, 17, 27], enable_vision=False,
                            rollout_cache=tmp_path / "cache")
    best = loop.run_evolution()["best_candidate"]
    screened = next(p.name for p in (tmp_path / "run" / "candidates").iterdir() if p.name != best)
    assert loop.evaluator.misses(best) == 0 and loop.evaluator.misses(screened) == 12 - 4
    uncached = AVOVariationLoop(env_tool=FakeEnv(), strategy="simple", eval_episodes=1, max_generations=1,
                                run_dir=tmp_path / "plain", policy_seeds=[7, 17], enable_vision=False)
    evaluated = uncached.run_evolution()["best_candidate"]
    assert uncached.evaluator.misses(evaluated) == 2


class CandidateOutage(FakeEnv):
    """The service fails whenever the 4-step candidate acts; the seed tracker is unaffected."""
    def execute_subgoal(self, prompt, num_steps, action=None):
        if num_steps == 4:
            raise InfrastructureError("disconnected")
        return super().execute_subgoal(prompt, num_steps, action)


def test_screen_infrastructure_failure_neither_rejects_nor_promotes(tmp_path):
    result, env, comparisons = search(tmp_path, CandidateOutage(threshold=16), generations=1)
    assert result["status"].startswith("infrastructure_error") and comparisons == []
    candidates = [json.loads(p.read_text()) for p in (tmp_path / "run" / "candidates").glob("*/candidate.json")]
    candidate = next(m for m in candidates if m["id"] != result["best_candidate"])
    assert candidate["status"] == "verified" and "verdict" not in candidate
    assert candidate["diagnostic_evaluation"]


def test_screen_needs_the_cache_and_several_seeds(tmp_path):
    for i, kwargs in enumerate(({"rollout_cache": None}, {"screen_gate": False}, {"policy_seeds": [7]})):
        loop = AVOVariationLoop(env_tool=FakeEnv(), strategy="simple", eval_episodes=1, max_generations=1,
                                run_dir=tmp_path / str(i), enable_vision=False,
                                **{"rollout_cache": tmp_path / "cache", "policy_seeds": [7, 17], **kwargs})
        result = loop.run_evolution()
        assert "screen_seeds" not in result["protocol"]["acceptance"]


def test_no_screen_flag():
    from avo_vla.main import parse_args
    assert parse_args(["--mode", "evolve"]).screen_gate is True
    assert parse_args(["--mode", "evolve", "--no_screen"]).screen_gate is False

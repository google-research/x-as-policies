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

"""Tests for SOTA X-Harness Regression-Guided Branch Merge gate and A/B/C Self-Evolve variants."""
from avo_vla.evolution.evaluation import compare, screen, summarize
from avo_vla.evolution.vary_loop import AVOVariationLoop, EVOLVE_VARIANT_SPECS, VALID_EVOLVE_VARIANTS
from test_harness_reliability import FakeEnv


def make_report(values):
    rows = [
        {
            "episode_id": i,
            "policy_seed": 7,
            "success": bool(v),
            "status": "success" if v else "failure",
            "total_steps": 48 if v else 160,
            "termination_reason": "success" if v else "timeout",
            "diagnostic_feedback": {"failure_reason": None if v else "grasp_slip"},
        }
        for i, v in enumerate(values)
    ]
    return {"schema_version": 2, "protocol": {"dataset": "val"}, "records": rows, "metrics": summarize(rows)}


def test_regression_guided_merge_promotes_stepping_stones_and_valley_crossings():
    # 1. Incremental stepping stone (+1 / -0 on 8 episodes): rejected by bayesian 0.9, promoted by regression_guided_merge!
    parent = make_report([True, True, False, False, False, False, False, False])
    cand_step = make_report([True, True, True, False, False, False, False, False])
    assert not compare(parent, cand_step, gate_mode="bayesian")["accepted"]
    v_step = compare(parent, cand_step, gate_mode="regression_guided_merge")
    assert v_step["accepted"] and v_step["reason"] == "paired_improvement"
    assert v_step["merge_guidance"]["action"] == "none"

    # 2. Valley-crossing refactor (+3 gains / -1 regression on 8 episodes, 12.5% <= 20% soft margin):
    # Rejected by strict_zero and bayesian 0.9, promoted with actionable merge guidance by regression_guided_merge!
    cand_valley = make_report([False, True, True, True, True, False, False, False])
    assert not compare(parent, cand_valley, gate_mode="strict_zero")["accepted"]
    assert not compare(parent, cand_valley, gate_mode="bayesian")["accepted"]
    v_valley = compare(parent, cand_valley, gate_mode="regression_guided_merge")
    assert v_valley["accepted"]
    assert v_valley["reason"] == "paired_improvement_with_merge_guidance"
    mg = v_valley["merge_guidance"]
    assert mg["branch_merge_candidate"] is True
    assert mg["net_gain"] == 2
    assert mg["regressions"] == [[0, 7]]
    assert mg["gains"] == [[2, 7], [3, 7], [4, 7]]
    assert mg["action"] == "repair_regressions_on_promoted_best"
    assert mg["regression_details"][0]["candidate_failure_reason"] == "grasp_slip"


def test_regression_guided_merge_preserves_specialized_branch_when_not_promoted():
    # Candidate solves episode 5 (which parent failed) but regresses on episodes 0 and 1 (+1 / -2):
    # Not promoted as best, but flagged as a branch_merge_candidate so the Agent merges the branch!
    parent = make_report([True, True, False, False, False, False])
    cand_branch = make_report([False, False, False, False, False, True])
    verdict = compare(parent, cand_branch, gate_mode="regression_guided_merge")
    assert not verdict["accepted"]
    assert verdict["reason"] == "branch_merge_candidate"
    mg = verdict["merge_guidance"]
    assert mg["branch_merge_candidate"] is True
    assert mg["action"] == "merge_specialized_branch_into_parent"
    assert mg["gains"] == [[5, 7]]
    assert mg["regressions"] == [[0, 7], [1, 7]]


def test_screen_under_regression_guided_merge_never_kills_gain_bearing_candidates():
    parent = make_report([True, True, True, False])
    # Candidate loses 2 on screen seed but gains 1 new episode:
    early = make_report([False, False, True, True])
    s_rgm = screen(parent, early, gate_mode="regression_guided_merge")
    assert s_rgm["passed"] is True


def test_abc_self_evolve_variants_and_default_gates(tmp_path):
    assert VALID_EVOLVE_VARIANTS == ("avo_unprivileged", "rpg_symbolic", "avo_rpg_vla")
    # Variant A: AVO-Unprivileged@N
    loop_a = AVOVariationLoop(env_tool=FakeEnv(), strategy="simple", eval_episodes=2, max_generations=1,
                              run_dir=tmp_path / "a", evolve_variant="avo_unprivileged")
    assert loop_a.gate_mode == "regression_guided_merge"
    assert loop_a.variant_spec["privileged_counterfactual"] is False
    assert loop_a.variant_spec["allow_vla_tool"] is True

    # Variant B: RPG-Symbolic@N (arXiv:2610.02204)
    loop_b = AVOVariationLoop(env_tool=FakeEnv(), strategy="simple", eval_episodes=2, max_generations=1,
                              run_dir=tmp_path / "b", evolve_variant="rpg_symbolic")
    assert loop_b.gate_mode == "soft_margin"
    assert loop_b.variant_spec["privileged_counterfactual"] is True
    assert loop_b.variant_spec["allow_vla_tool"] is False
    assert loop_b.variant_spec["evolve_system_prompt"] is True

    # Variant C: AVO-RPG-VLA@N (Our SOTA X-Harness with Regression-Guided Branch Merge)
    loop_c = AVOVariationLoop(env_tool=FakeEnv(), strategy="simple", eval_episodes=2, max_generations=1,
                              run_dir=tmp_path / "c", evolve_variant="avo_rpg_vla")
    assert loop_c.gate_mode == "regression_guided_merge"
    assert loop_c.variant_spec["privileged_counterfactual"] is True
    assert loop_c.variant_spec["allow_vla_tool"] is True
    assert loop_c.variant_spec["evolve_system_prompt"] is True
    summary_c = loop_c.run_evolution()
    assert summary_c["protocol"]["acceptance"]["evolve_variant"] == "avo_rpg_vla"
    assert summary_c["protocol"]["acceptance"]["gate_mode"] == "regression_guided_merge"

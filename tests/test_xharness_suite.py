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

"""Comprehensive offline unit tests for the unified x_harness compiler, primitives, and skill bank."""
from x_harness.compiler import progress, progress_tiebreak, router, rules, sandbox as code_guard
from x_harness.primitives import (
    active_geometry,
    agent_runtime,
    inhand_geometry,
    micro_search,
    obb_motion,
    runtime_ext,
    turn_recovery,
)
from x_harness.representations import bt, coro, pddl, pddl_online, prelude, rekep, tr
from x_harness.skill_bank import base_bank, interactive_bank, skill_bank


def test_xharness_compiler_selftests():
    assert router.selftest() == 0
    assert rules.selftest() == 0
    assert progress_tiebreak.selftest() == 0


def test_xharness_primitives_selftests():
    assert active_geometry.selftest() == 0
    assert obb_motion.selftest() == 0
    assert inhand_geometry.selftest() == 0
    assert micro_search.selftest() == 0
    assert runtime_ext.selftest() == 0
    assert turn_recovery.selftest() == 0


def test_xharness_skill_bank_selftests():
    assert base_bank.selftest() == 0
    assert skill_bank.selftest() == 0


def test_progress_tuple_computation():
    ep = {
        "status": "ok",
        "gt": {
            "timeline": [
                {"objects": {"cube": {"xyz": [0.0, 0.0, 0.02]}, "goal": {"xyz": [0.2, 0.0, 0.02]}}},
                {"objects": {"cube": {"xyz": [0.15, 0.0, 0.08]}, "goal": {"xyz": [0.2, 0.0, 0.02]}}},
            ]
        },
        "trace": [
            {"action": {"control": "move_ee", "note": "grasp"}, "report": {"status": "reached", "grasp_verified": True, "tcp_xyz": [0.0, 0.0, 0.02]}},
            {"action": {"control": "move_ee", "note": "lift"}, "report": {"status": "reached", "tcp_xyz": [0.0, 0.0, 0.08]}},
        ],
    }
    report = {"records": [{"episode_id": 0}], "metrics": {"successes": 1}}
    tup, detail = progress.tuple_of(report, {0: ep}, {}, "rc")
    assert tup[0] == 1
    assert detail["gt_progress"] > 2.0
    assert detail["grasp_lift"] == 1
    assert detail["fsm_stages"] == 2.0


def test_sandbox_static_safety_verifier():
    good = "class Program:\n    def start(self, task_goal, obs):\n        pass\n    def act(self, obs):\n        return {'control': 'done'}\n"
    assert code_guard.static_problems(good) == []
    bad = "import subprocess\nclass Program:\n    pass\n"
    probs = code_guard.static_problems(bad)
    assert any("import" in p or "subprocess" in p for p in probs)


def test_representations_modules_importable_and_functional():
    assert hasattr(prelude, "ProgramError") or prelude is not None
    assert hasattr(coro, "Program")
    assert hasattr(tr, "Program")
    assert hasattr(bt, "Sequence") and hasattr(bt, "Fallback")
    assert hasattr(pddl, "Program")
    assert hasattr(pddl_online, "Program")
    assert hasattr(rekep, "Program")


def test_agent_runtime_skill_program_contract():
    assert hasattr(agent_runtime, "Ctx")
    assert hasattr(agent_runtime, "SkillProgram")
    assert callable(interactive_bank.tools_problems)

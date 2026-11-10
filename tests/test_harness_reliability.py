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

"""Offline regression tests: no simulator, GPU, credentials or model calls."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from avo_vla.harness.contracts import InfrastructureError, runtime_observation
from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
from avo_vla.harness.runner import AVOHarnessRunner
from avo_vla.modules.base_tracker import ExecutionAction
from avo_vla.modules.state_machine import DeclarativeStateMachine, StageSpec
from avo_vla.evolution.code_verifier import CodeVerifier
from avo_vla.evolution.evaluation import compare, summarize
from avo_vla.evolution.experiment_store import ExperimentStore, ExperimentBudget, BudgetExceeded
from avo_vla.evolution.vary_loop import AVOVariationLoop
from avo_vla.tools.seeded_policy_server import SeededPolicyProtocol
from avo_vla.agent.experiment_client import AgentResponse, ToolCall

SEED = Path("avo_vla/modules/native_tracker.py").read_text()

class FakeEnv:
    def __init__(self, dataset="val", threshold=32, fail=False):
        self.dataset, self.threshold, self.fail = dataset, threshold, fail
        self.adapter = PolicyAdapter()
        self.max_steps = 1200
        self.current_step = 0
        self.calls, self.resets = [], []
        self.closed = 0

    def reset_env(self, task, episode, policy_seed):
        self.current_step = 0
        self.resets.append((episode, policy_seed))
        self.task_goal = "complete the full task"
        return {"task_goal": self.task_goal, "front_image": np.zeros((8,8,3), dtype=np.uint8),
                "wrist_image": np.zeros((8,8,3), dtype=np.uint8), "robot_state": np.zeros(8),
                "active_stage": "SECRET", "target_position": [1,2,3]}

    def execute_subgoal(self, prompt, num_steps, action=None):
        if self.fail:
            raise InfrastructureError("disconnected")
        self.calls.append(action)
        self.current_step += num_steps
        success = num_steps >= self.threshold
        return {"executed_steps": num_steps, "total_steps": self.current_step,
                "success_flag": "success" if success else "fail", "stop_flag": True,
                "front_image": np.zeros((8,8,3), dtype=np.uint8),
                "wrist_image": np.zeros((8,8,3), dtype=np.uint8),
                "active_stage": "SECRET", "task_failed": False,
                "execution": {"policy_prompt": self.task_goal, "language_mode": "native"}}

    def get_diagnostic_feedback(self):
        return {"active_stage": "SECRET", "task_failed": False}

    def close(self, **kwargs):
        self.closed += 1
        return ""

def module(tmp_path, code=SEED):
    p = tmp_path / "tracker.py"
    p.write_text(code)
    return str(p)

def test_native_mode_never_loads_or_calls_agent(tmp_path):
    class BadAgent:
        def query(self, **kw): raise AssertionError("Must not call")
    runner = AVOHarnessRunner(BadAgent(), env_tool=FakeEnv(), module_path="none")
    result = runner.run_episode("AnyTask", policy_seed=17)
    assert result["runtime_mode"] == "native"
    assert result["status"] == "failure"
    assert runner.env.resets == [(0,17)]

def test_tracker_interface_and_seed_reset(tmp_path):
    runner = AVOHarnessRunner(env_tool=FakeEnv(threshold=16), module_path=module(tmp_path))
    result = runner.run_episode("Task", episode_id=3, policy_seed=27)
    assert result["success"] and result["code_hash"]
    assert runner.env.closed == 1
    from avo_vla.modules.state_tracker_stopcube import WorkingMemoryTracker
    tracker = WorkingMemoryTracker()
    tracker.set_task("any")
    tracker.get_action().validate()
    tracker.update_step(1, None, {})
    assert tracker.step_count == 1
    tracker.set_task("new")
    assert tracker.step_count == 0

@pytest.mark.parametrize("verdict", ["NO", "UNKNOWN"])
def test_failed_stage_never_advances(verdict):
    sm = DeclarativeStateMachine([StageSpec("pick","pick",retry_limit=1)], task_family="")
    sm.set_task("do a task")
    outcome = {"visual_verification": {"judgment": verdict}, "executed_steps":100}
    sm.update_step(1,"pick",outcome)
    sm.update_step(2,"pick",outcome)
    assert sm.current_stage_idx == 0 and not sm.runtime_stages[0].completed
    assert sm.get_action().abort_reason == "retry_budget_exhausted:pick"
    sm.set_task("another task")
    assert sm.get_action().abort_reason is None

def test_wait_timeout_is_failure():
    sm = DeclarativeStateMachine([StageSpec("wait","observe",wait_until=True,max_wait_steps=20)])
    sm.set_task("task")
    sm.update_step(1,"observe",{"executed_steps":25,"visual_verification":{"judgment":"UNKNOWN"}})
    assert sm.current_stage_idx == 0
    assert sm.get_action().abort_reason == "wait_budget_exhausted:wait"

def test_partial_timed_action_does_not_complete():
    sm = DeclarativeStateMachine([StageSpec("move","move",step_budget=100,advance_on="STEP_BUDGET")])
    sm.set_task("task")
    sm.update_step(1,"move",{"executed_steps":2,"stop_flag":True})
    assert sm.current_stage_idx == 0

def test_infrastructure_fault_excluded_from_score(tmp_path):
    result = AVOHarnessRunner(env_tool=FakeEnv(fail=True), module_path=module(tmp_path)).run_episode("task")
    assert result["status"] == "infrastructure_error"
    assert summarize([result])["complete"] is False
    assert summarize([result])["success_rate"] is None

def test_stop_override_does_not_fabricate_success(tmp_path):
    code = SEED.replace("ExecutionAction(step_budget=16)", "ExecutionAction(step_budget=0, stop_override=True)")
    result = AVOHarnessRunner(env_tool=FakeEnv(), module_path=module(tmp_path,code)).run_episode("task")
    assert not result["success"]
    assert result["termination_reason"] == "tracker_stopped_before_success"
    assert not result["history"]

def test_no_hidden_observations(tmp_path):
    code = SEED.replace("self.task_goal = task_goal", 'assert "active_stage" not in initial_obs\n        self.task_goal = task_goal')
    result = AVOHarnessRunner(env_tool=FakeEnv(), module_path=module(tmp_path,code)).run_episode("task")
    assert result["status"] == "failure"
    assert "active_stage" not in runtime_observation({"active_stage":"secret"})
    assert runtime_observation({"active_stage":"secret"}, oracle=True)["active_stage"] == "secret"

def test_exception_is_not_retried(tmp_path):
    code = SEED.replace("return ExecutionAction(step_budget=16)", 'raise TypeError("contract failure")')
    env = FakeEnv()
    result = AVOHarnessRunner(env_tool=env, module_path=module(tmp_path,code)).run_episode("task")
    assert result["status"] == "candidate_error" and not env.calls

def test_adapter_capabilities_and_coordinates():
    adapter = PolicyAdapter()
    obs = {"front_image":None,"wrist_image":None,"robot_state":np.zeros(8)}
    inputs, execution = adapter.prepare("full task",obs,ExecutionAction(subgoal_prompt="pick cube"))
    assert inputs["prompt"] == "full task" and inputs["simple_subgoal"] is None
    with pytest.raises(ValueError, match="full task goals"):
        adapter.prepare("task",obs,ExecutionAction(language_mode="replace"))
    with pytest.raises(ValueError, match="coordinates"):
        adapter.prepare("task",obs,ExecutionAction(subgoal_prompt="pick at <100,200>"))
    replacement = PolicyAdapter(PolicyCapabilities(prompt_granularity="both",language_mode="replace"))
    inputs,_ = replacement.prepare("task",obs,ExecutionAction(subgoal_prompt="pick cube"))
    assert inputs["prompt"] == "pick cube"
    symbolic = PolicyAdapter(PolicyCapabilities(prompt_granularity="both", symbolic_subgoals=True, language_mode="symbolic"))
    inputs,_ = symbolic.prepare("task",obs,ExecutionAction(subgoal_prompt="pick cube"))
    assert inputs["prompt"] == "task" and inputs["simple_subgoal"] == "pick cube"
    with pytest.raises(ValueError):
        PolicyAdapter(PolicyCapabilities(supports_text_coordinates=True))

@pytest.mark.parametrize("actions",[[],[1,2],[[0]*7],[[float("nan")]*8]])
def test_invalid_actions_are_errors(actions):
    with pytest.raises(InfrastructureError):
        PolicyAdapter().validate_actions(actions)

@pytest.mark.parametrize("addition,error",[
    ("import os\n","Import outside"),
    ("unbound_name\n","Static name"),
    ("while True:\n    pass\n","Unbounded"),
    ("def dead():\n    return 1\n    x = 2\n","Unreachable"),
])
def test_ast_rejects_before_contract(addition,error):
    valid,reason = CodeVerifier.verify_contract(addition+SEED, PolicyAdapter().describe())
    assert not valid and error.lower() in reason.lower()

def test_contract_rejects_dead_step_interface():
    code = SEED.replace("def get_action(self):","def step(self, obs):")
    valid,error = CodeVerifier.verify_contract(code, PolicyAdapter().describe())
    assert not valid and "get_action()" in error

def test_contract_reset_and_native_seed():
    valid,error = CodeVerifier.verify_contract(SEED, PolicyAdapter().describe())
    assert valid, error

def test_contract_timeout():
    # Loop is dynamic so the bounded worker, not a false static guarantee, catches it.
    code = SEED.replace("self.steps = 0", "self.steps = sum(1 for _ in iter(int, 1))")
    valid,error = CodeVerifier.verify_contract(code, PolicyAdapter().describe(), timeout=0.8)
    assert not valid and "timeout" in error

def test_candidate_isolation_lock_and_resume(tmp_path):
    config = {"test":1}
    store = ExperimentStore(tmp_path/"run",config)
    candidate = store.add_candidate(SEED)
    with pytest.raises(ValueError,match="Another"):
        ExperimentStore(tmp_path/"run",config,resume=True)
    store.manifest["best"] = candidate
    store.save()
    store.close()
    resumed = ExperimentStore(tmp_path/"run",config,resume=True)
    assert resumed.manifest["best"] == candidate
    assert resumed.candidate(candidate)[1] == SEED
    path = resumed.candidate(candidate)[2]
    path.write_text("mutated")
    with pytest.raises(ValueError,match="changed"):
        resumed.candidate(candidate)
    resumed.close()
    with pytest.raises(ValueError,match="mismatch"):
        ExperimentStore(tmp_path/"run",{"test":2},resume=True)

def test_no_publication_without_accepted_candidate(tmp_path):
    store = ExperimentStore(tmp_path, {})
    candidate = store.add_candidate(SEED)
    store.manifest["best"] = candidate
    assert store.publish() is None
    assert not (tmp_path/"published.json").exists()
    store.close()

def report(success, seed=7, violation=False):
    rows = [{"episode_id":0,"policy_seed":seed,"status":"success" if success else "failure",
             "success":success,"diagnostic_feedback":{"task_failed":violation}}]
    return {"schema_version":2,"records":rows,"metrics":summarize(rows),"protocol":{"split":"val"}}

def test_paired_selection_and_legacy_rejection():
    assert compare(report(False),report(True),min_p_better=0.75)["accepted"]
    assert not compare(report(False),report(True))["accepted"]  # one pair is never significant
    assert not compare(report(False),report(True,seed=17),min_p_better=0.75)["accepted"]
    assert not compare({},report(True))["accepted"]

def test_env_fail_flags_are_failures_not_a_promotion_veto():
    # Pilot: the parent timed out on 60/60 pairs before any container choice, so it raised no fail
    # flag; the candidate won 21 pairs and picked a wrong container in 25, and was rejected.
    def wrap(outcomes):
        rows = [{"episode_id":i,"policy_seed":7,"status":"success" if o == "win" else "failure",
                 "success":o == "win","diagnostic_feedback":{"task_failed":o == "wrong"}} for i, o in enumerate(outcomes)]
        return {"schema_version":2,"records":rows,"metrics":summarize(rows),"protocol":{"split":"val"}}
    parent = wrap(["timeout"]*6)
    verdict = compare(parent, wrap(["win","win","win","wrong","wrong","timeout"]))
    assert verdict["accepted"] and verdict["reason"] == "paired_improvement"
    assert verdict["candidate_metrics"]["violation_rate"] == 2/6 and verdict["parent_metrics"]["violation_rate"] == 0
    assert compare(parent, wrap(["wrong"]*6))["reason"] == "no_improvement"

def test_budget_persists_attempts(tmp_path):
    store = ExperimentStore(tmp_path,{})
    budget = ExperimentBudget(store,rollouts=1,model_calls=1,wall_seconds=100)
    budget.charge("rollouts")
    with pytest.raises(BudgetExceeded):
        budget.charge("rollouts")
    store.close()
    store = ExperimentStore(tmp_path,{},resume=True)
    assert store.manifest["usage"]["rollouts"] == 1
    store.close()

class FakePolicy:
    def __init__(self): self._seed = 0
    def reset(self): self.rng=np.random.default_rng(self._seed);self.buffer=[]
    def add_buffer(self,obs): self.buffer.append(obs)
    def infer(self,obs): return {"actions":self.rng.random((2,8))}

def test_server_actual_seed_and_history_reset():
    p=SeededPolicyProtocol(FakePolicy())
    with pytest.raises(ValueError): p.dispatch({})
    assert p.dispatch({"reset":True,"seed":17})["seed"] == 17
    a=p.dispatch({})["actions"]
    p.dispatch({"add_buffer":True,"images":np.zeros((3,1,2,2,3)),"state":np.zeros((3,8))})
    assert len(p.policy.buffer) == 2  # Split into the closed set of history sizes (2 + 1).
    p.dispatch({"reset":True,"seed":17})
    assert p.policy.buffer == []
    assert np.array_equal(a,p.dispatch({})["actions"])
    p.dispatch({"reset":True,"seed":27})
    assert not np.array_equal(a,p.dispatch({})["actions"])

def test_cli_none_seed_and_split():
    from avo_vla.main import parse_args, resolve_module
    args=parse_args(["--dataset","val","--module_path","none","--source_knowledge","nonexistent","--trial_id","2"])
    assert resolve_module(args) is None and args.seeds == [17]
    with pytest.raises(ValueError):
        parse_args(["--mode","evolve","--dataset","test"])
    # Frozen evaluation never falls back to the test split implicitly.
    for mode in ("eval", "transfer"):
        with pytest.raises(SystemExit):
            parse_args(["--mode",mode])
    assert parse_args(["--mode","evolve"]).dataset == "val"
    with pytest.raises(SystemExit):
        parse_args(["--trial_id","1","--policy_seeds","7"])

class FakeAgent:
    model_name="fake"
    def __init__(self): self.count=0;self.responses=[]
    def query(self, prompt, **kw):
        self.count+=1
        if self.count==1:
            args={"code":SEED.replace("step_budget=16","step_budget=32"),
                  "hypothesis":"Longer action completes primitive","change":"Duration only"}
            return AgentResponse("submit", [ToolCall("submit_candidate",args)])
        # Read the actual previous tool result instead of guessing an ID.
        feedback=json.loads(prompt.split("Latest tool result: ",1)[1])
        if self.count==2:
            return AgentResponse("compare",[ToolCall("compare_candidate",{"candidate_id":feedback["candidate_id"]})])
        if feedback.get("skill_completion", {}).get("required"):
            return AgentResponse("complete", [ToolCall("complete_skill", {
                "documentation":"# Controlled duration test\nOnly verified in the test environment; no RoboMME performance claim.",
                "tests":{"tests/test_contract.py":"from ..tracker import WorkingMemoryTracker\ndef test_action_contract():\n    tracker = WorkingMemoryTracker()\n    tracker.set_task('complete test task')\n    action = tracker.get_action()\n    action.validate()\n    assert action.step_budget > 0\n"},
                "description":"Controlled duration mechanism", "applicability":"Controlled test environment", "limitations":"Not RoboMME evidence"})])
        return AgentResponse("finish",[ToolCall("finish",{})])

def test_full_search_promotes_only_paired_candidate(tmp_path):
    env=FakeEnv()
    loop=AVOVariationLoop(FakeAgent(),env_tool=env,target_task="UnseenTask",
        eval_episodes=2,max_generations=2,run_dir=tmp_path/"run",policy_seeds=[7,17],
        max_rollouts=20,max_model_calls=10,enable_vision=False)
    result=loop.run_evolution()
    assert result["best_score"] == 100
    assert result["publication"] is not None
    assert result["usage"]["rollouts"] == 12  # reference, paired parent, candidate
    assert env.resets[:4] == [(0,7),(0,17),(1,7),(1,17)]
    assert env.resets[4:8] == env.resets[8:12]
    assert "step_budget=32" in Path(result["best_module"]).read_text()
    assert result["usage"]["model_calls"] == 4
    assert result["status"] == "improved_with_skill"

def test_budget_exhaustion_keeps_verified_parent(tmp_path):
    loop=AVOVariationLoop(FakeAgent(),env_tool=FakeEnv(),eval_episodes=1,
        max_generations=1,run_dir=tmp_path/"run",policy_seeds=[7],max_rollouts=2,
        max_model_calls=10,enable_vision=False)
    result=loop.run_evolution()
    assert result["status"] == "budget_exhausted:rollouts"
    assert result["best_score"] == 0
    assert result["publication"] is None
    assert "step_budget=16" in Path(result["best_module"]).read_text()

def test_bad_candidate_consumes_no_rollouts(tmp_path):
    class BadAgent:
        model_name="fake"
        def __init__(self): self.n=0
        def query(self, **kw):
            self.n+=1
            if self.n==1:
                return AgentResponse("bad",[ToolCall("submit_candidate",{
                    "code":"import socket\n"+SEED,"hypothesis":"invalid","change":"import"})])
            return AgentResponse("finish",[ToolCall("finish",{})])
    result=AVOVariationLoop(BadAgent(),env_tool=FakeEnv(),eval_episodes=1,
        run_dir=tmp_path,policy_seeds=[7],enable_vision=False).run_evolution()
    assert result["usage"]["rollouts"] == 1
    assert result["publication"] is None

def test_infrastructure_failure_stops_evolution_without_mutation(tmp_path):
    result=AVOVariationLoop(FakeAgent(),env_tool=FakeEnv(fail=True),eval_episodes=1,
        run_dir=tmp_path,policy_seeds=[7],enable_vision=False).run_evolution()
    assert result["status"].startswith("infrastructure_error")
    assert result["best_candidate"] is None
    assert result["usage"]["model_calls"] == 0

def test_transport_timeout_and_seed_ack():
    from avo_vla.tools.policy_transport import PolicyTransport
    transport=PolicyTransport.__new__(PolicyTransport)
    transport._request=lambda data: {"reset_finished":True,"seed":7}
    with pytest.raises(InfrastructureError,match="acknowledge"):
        transport.reset(17)
    transport.packer=SimpleNamespace(pack=lambda data: b"request")
    transport.ws=SimpleNamespace(send=lambda data: None)
    def timeout():
        raise TimeoutError("recv")
    transport._receive=timeout
    # Remove instance override so the real exception conversion is tested.
    del transport._request
    with pytest.raises(InfrastructureError,match="recv"):
        transport.infer({})

def test_reset_fault_not_candidate_failure():
    env=FakeEnv()
    def broken(*args, **kw):
        raise RuntimeError("simulator reset broke")
    env.reset_env=broken
    result=AVOHarnessRunner(env_tool=env,runtime_mode="native").run_episode("task")
    assert result["status"] == "infrastructure_error"

def test_empty_policy_actions_stop_environment(tmp_path, monkeypatch):
    from avo_vla.tools.env_tools import RoboMMEEnvTool
    monkeypatch.setitem(sys.modules,"utils",SimpleNamespace(pack_buffer=lambda *args:{}))
    env=RoboMMEEnvTool(video_dir=str(tmp_path),adapter=PolicyAdapter())
    env.env_runner=SimpleNamespace()
    env.epstate=SimpleNamespace()
    env.policy_client=SimpleNamespace(infer=lambda data:{"actions":[]})
    env.task_goal="task"
    env.current_img=np.zeros((8,8,3),dtype=np.uint8)
    env.current_wrist_img=env.current_img
    env.current_state=np.zeros(8)
    with pytest.raises(InfrastructureError,match="empty"):
        env.execute_subgoal(None,16)
    assert env.current_step == 0

def test_server_metadata_mismatch_fails_fast(tmp_path, monkeypatch):
    from avo_vla.tools import env_tools
    class Transport:
        metadata={"checkpoint":"different","policy_type":"mme_vla_suite"}
        closed=False
        def __init__(self,*args):pass
        def close(self):self.closed=True
    monkeypatch.setattr(env_tools,"PolicyTransport",Transport)
    env=env_tools.RoboMMEEnvTool(video_dir=str(tmp_path))
    with pytest.raises(InfrastructureError,match="checkpoint"):
        env.connect_policy_server()
    assert env.policy_client is None

def test_interrupted_search_resumes_verified_baseline(tmp_path):
    class Interrupting:
        model_name="same"
        def query(self, **kw):raise KeyboardInterrupt()
    class Finishing:
        model_name="same"
        def query(self, **kw):return AgentResponse("done",[ToolCall("finish",{})])
    kwargs=dict(env_tool=FakeEnv(),eval_episodes=1,max_generations=1,
                run_dir=tmp_path,policy_seeds=[7],enable_vision=False)
    first=AVOVariationLoop(Interrupting(),**kwargs).run_evolution()
    assert first["status"] == "interrupted"
    second=AVOVariationLoop(Finishing(),resume=True,**kwargs).run_evolution()
    assert second["best_candidate"] == first["best_candidate"]
    assert second["usage"]["rollouts"] == 1  # No redundant baseline rollout on resume.

def test_diagnostic_tools_restrict_split_and_bind_frames(tmp_path):
    env=FakeEnv()
    loop=AVOVariationLoop(FakeAgent(),env_tool=env,eval_episodes=1,
                         max_generations=2,run_dir=tmp_path,policy_seeds=[7],enable_vision=False)
    result=loop.run_evolution()
    # Reopen exclusively before issuing diagnostic tools in the test.
    config=json.loads((tmp_path/"manifest.json").read_text())["config"]
    loop.store=ExperimentStore(tmp_path,config,resume=True)
    loop.budget=ExperimentBudget(loop.store)
    loop.evaluator.store=loop.store
    loop.evaluator.budget=loop.budget
    try:
        best=result["best_candidate"]
        with pytest.raises(ValueError,match="development"):
            loop._tool("evaluate_candidate",{"candidate_id":best,"episodes":[999]})
        trace=loop._tool("read_trace",{"candidate_id":best,"episode_id":0,"policy_seed":7})
        assert trace["code_hash"] == result["best_code_hash"]
        assert len(loop.pending_images)>=2
        with pytest.raises(ValueError):
            loop._tool("read_candidate",{"candidate_id":"../../secret"})
    finally:
        loop.store.close()

def test_all_no_early_stop_cannot_mask_yes_path_error():
    code=SEED.replace('self.steps += outcome.get("executed_steps", 0)',
        'self.steps += outcome.get("executed_steps", 0)\n        if outcome["visual_verification"]["judgment"] == "YES":\n            raise ValueError("positive path broken")')
    ok,error=CodeVerifier.verify_contract(code,PolicyAdapter().describe())
    assert not ok and "positive path broken" in error

def test_ast_unknown_state_and_coordinate_template():
    code=SEED+'\nfrom avo_vla.modules.state_machine import StageSpec\nSPEC=StageSpec("a","move",advance_on="TYPO")\n'
    ok,error=CodeVerifier.validate_syntax(code,PolicyAdapter().describe())
    assert not ok and "advance_on" in error
    ok,error=CodeVerifier.validate_syntax(SEED+'\nTEMPLATE="pick{target.at_coord}"\n',PolicyAdapter().describe())
    assert ok  # An internal template is not a Policy input.

def test_wall_budget_restored_on_resume(tmp_path):
    store=ExperimentStore(tmp_path,{})
    store.manifest["usage"]["elapsed_sec"]=12
    budget=ExperimentBudget(store,wall_seconds=10)
    with pytest.raises(BudgetExceeded,match="wall"):
        budget.check()
    store.close()

def test_experiment_plan_is_print_only_and_requires_frozen_final_modules():
    from scripts.plan_harness_experiments import plan
    matrix=json.loads(Path("avo_vla/config/experiment_matrix.json").read_text())
    result=plan(matrix,"development")
    assert len(result["commands"])==24
    assert all("--dataset val" in c["command"] for c in result["commands"])
    with pytest.raises(ValueError,match="explicit frozen"):
        plan(matrix,"final")

def test_legacy_summaries_are_readable_but_ineligible(tmp_path):
    from scripts.summarize_harness_runs import summarize_runs
    (tmp_path/"old.json").write_text(json.dumps({"task":"x","success_rate":50}))
    row=summarize_runs(tmp_path)[0]
    assert row["provenance"].startswith("unknown")
    assert not row["eligible_for_comparison"]

def test_final_operation_time_is_persisted_before_unlock(tmp_path, monkeypatch):
    import avo_vla.evolution.experiment_store as store_module
    clock = [100.0]
    monkeypatch.setattr(store_module.time, "monotonic", lambda: clock[0])
    save = ExperimentStore.save
    def guarded_save(self):
        assert not self.lock.closed, "A manifest write must retain the run lock"
        return save(self)
    monkeypatch.setattr(ExperimentStore, "save", guarded_save)
    class FailingAgent:
        model_name = "fake"
        def query(self, **kwargs):
            clock[0] += 3
            raise RuntimeError("unexpected search error")
    loop = AVOVariationLoop(FailingAgent(), env_tool=FakeEnv(), eval_episodes=1,
        max_generations=1, run_dir=tmp_path, policy_seeds=[7], enable_vision=False)
    with pytest.raises(RuntimeError, match="unexpected search error"):
        loop.run_evolution()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["status"] == "error"
    assert manifest["usage"]["elapsed_sec"] == 3
    assert loop.store.lock.closed

def test_budget_flush_records_final_time_without_rethrowing_limit(tmp_path, monkeypatch):
    import avo_vla.evolution.experiment_store as store_module
    clock = [100.0]
    monkeypatch.setattr(store_module.time, "monotonic", lambda: clock[0])
    store = ExperimentStore(tmp_path, {})
    budget = ExperimentBudget(store, wall_seconds=2)
    clock[0] += 3
    assert budget.flush() == 3
    assert json.loads((tmp_path / "manifest.json").read_text())["usage"]["elapsed_sec"] == 3
    store.close()

def test_default_experiment_modules_pass_policy_contract():
    for name in ("native_tracker.py", "fixed_tracker.py"):
        code = Path("avo_vla/modules", name).read_text()
        valid, error = CodeVerifier.verify_contract(code, PolicyAdapter().describe())
        assert valid, error
    from scripts.plan_harness_experiments import plan
    matrix = json.loads(Path("avo_vla/config/experiment_matrix.json").read_text())
    commands = plan(matrix, "development")["commands"]
    assert all("avo_vla/modules/fixed_tracker.py" in row["command"]
               for row in commands if row["arm"] == "fixed")

# Four-task experiment readiness regressions.
def execution_env(tmp_path, monkeypatch, max_steps=17, bad_observation=False):
    from avo_vla.tools.env_tools import RoboMMEEnvTool
    monkeypatch.setitem(sys.modules, "utils", SimpleNamespace(pack_buffer=lambda images, states, start:
        {"images": list(images), "states": list(states), "start": start}))
    env = RoboMMEEnvTool(video_dir=str(tmp_path), max_steps=max_steps, adapter=PolicyAdapter())
    env.task_goal = "complete the full task"
    env.current_img = np.zeros((8, 8, 3), dtype=np.uint8)
    env.current_wrist_img = env.current_img
    env.current_state = np.zeros(8)
    class Buffer:
        def __init__(self): self.clear_buffers()
        def clear_buffers(self): self.image_buffer, self.state_buffer = [], []
        def add_observation(self, image, wrist, state):
            self.image_buffer.append(image)
            self.state_buffer.append(state)
    env.epstate = Buffer()
    events = []
    def infer(data):
        events.append(("infer", data["prompt"]))
        return {"actions": np.zeros((16, 8))}
    def history(data):
        events.append(("history", len(data["images"])))
        return {"add_buffer_finished": True}
    def step(action):
        if bad_observation:
            return (None, None, None), True, "error"
        return (env.current_img, env.current_wrist_img, env.current_state), False, "unknown"
    env.policy_client = SimpleNamespace(infer=infer, add_buffer=history)
    env.env_runner = SimpleNamespace(step=step, close_env=lambda: None)
    env.recorder = None
    # Avoid allocating video frames; this check concerns simulator and policy semantics.
    env.recorder = SimpleNamespace(record=lambda **kw: None, save_video=lambda *a: None)
    env.env_runner.env_id = "Fake"
    env.env_runner.episode_id = 0
    env.get_diagnostic_feedback = lambda: {}
    env.reset_env = lambda *args, **kwargs: {"task_goal": env.task_goal,
        "front_image": env.current_img, "wrist_image": env.current_wrist_img,
        "robot_state": env.current_state}
    return env, events

def test_chunk_clamped_to_remaining_environment_steps(tmp_path, monkeypatch):
    env, events = execution_env(tmp_path, monkeypatch)
    result = env.execute_subgoal(None, 32)
    assert env.current_step == result["executed_steps"] == 17
    assert result["execution"]["chunk_lengths"] == [16, 1]
    assert result["execution"]["infer_count"] == 2
    assert result["execution"]["history_updates"] == 1
    assert events == [("infer", env.task_goal), ("history", 16), ("infer", env.task_goal)]

def test_returned_simulator_error_is_infrastructure_failure(tmp_path, monkeypatch):
    env, _ = execution_env(tmp_path, monkeypatch, bad_observation=True)
    result = AVOHarnessRunner(env_tool=env, runtime_mode="native").run_episode("Fake")
    assert result["status"] == "infrastructure_error"
    assert result["total_steps"] == 0
    assert "Simulator returned error" in result["termination_reason"]

def test_short_actions_receive_full_environment_budget(tmp_path, monkeypatch):
    env, events = execution_env(tmp_path, monkeypatch, max_steps=1200)
    runner = AVOHarnessRunner(env_tool=env,
        module_path=module(tmp_path, SEED.replace("step_budget=16", "step_budget=4")))
    result = runner.run_episode("Fake")
    assert result["total_steps"] == 1200
    assert result["subgoals_issued"] == 300
    assert result["termination_reason"] == "environment_step_budget_exhausted"
    assert sum(event[0] == "infer" for event in events) == 300

def test_comparison_reserves_full_pair_before_parent_rollout(tmp_path):
    env = FakeEnv()
    result = AVOVariationLoop(FakeAgent(), env_tool=env, eval_episodes=1,
        max_generations=1, run_dir=tmp_path, policy_seeds=[7], max_rollouts=2,
        enable_vision=False).run_evolution()
    assert result["status"] == "budget_exhausted:rollouts"
    assert result["usage"]["rollouts"] == 1
    assert len(env.resets) == 1

def test_malformed_tools_are_feedback_not_search_crashes(tmp_path):
    class MalformedAgent:
        model_name = "fake"
        def __init__(self): self.index = 0
        def query(self, **kw):
            calls = [ToolCall([], {}), ToolCall("read_candidate", None),
                     ToolCall("submit_candidate", {}), ToolCall("finish", {})]
            call = calls[min(self.index, len(calls)-1)]
            self.index += 1
            return AgentResponse("bad parameters", [call])
    result = AVOVariationLoop(MalformedAgent(), env_tool=FakeEnv(), eval_episodes=1,
        max_generations=1, run_dir=tmp_path, policy_seeds=[7], enable_vision=False).run_evolution()
    assert result["status"] == "not_explored"
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["search_progress"]["turns"] == 5
    assert manifest["usage"]["model_calls_by_role"]["search"] == 5
    errors = [json.loads(p.read_text()) for p in (tmp_path / "experiments").glob("*.json")]
    assert sum(e["event"] == "tool_error" for e in errors) == 3

def test_search_does_not_read_sibling_runs(tmp_path):
    loop = AVOVariationLoop(FakeAgent(), env_tool=FakeEnv(), run_dir=tmp_path / "one")
    loop.store = ExperimentStore(tmp_path / "one", {})
    other = ExperimentStore(tmp_path / "two", {"dataset": "val", "policy": PolicyAdapter().describe()})
    other.record({"event": "comparison", "hypothesis": "sibling secret"})
    loop.store.record({"event": "comparison", "hypothesis": "local evidence"})
    try:
        assert len(loop._search()) == 1
        assert loop._search("sibling") == []
    finally:
        loop.store.close()
        other.close()

def test_simple_resume_reuses_candidate_and_cursor(tmp_path):
    class InterruptedEnv(FakeEnv):
        def __init__(self):
            super().__init__()
            self.interrupted = False
        def reset_env(self, *args, **kwargs):
            if len(self.resets) == 1 and not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt()
            return super().reset_env(*args, **kwargs)
    env = InterruptedEnv()
    kwargs = dict(env_tool=env, strategy="simple", eval_episodes=1, max_generations=1,
                  run_dir=tmp_path, policy_seeds=[7], enable_vision=False)
    first = AVOVariationLoop(**kwargs).run_evolution()
    assert first["status"] == "interrupted"
    candidates = list((tmp_path / "candidates").glob("*/candidate.json"))
    assert len(candidates) == 2
    second = AVOVariationLoop(resume=True, **kwargs).run_evolution()
    assert second["status"] == "completed"
    assert len(list((tmp_path / "candidates").glob("*/candidate.json"))) == 2
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["search_progress"]["simple_index"] == 1
    before = len(env.resets)
    AVOVariationLoop(resume=True, **kwargs).run_evolution()
    assert len(env.resets) == before

def test_interrupted_model_turn_remains_charged_on_resume(tmp_path):
    class Model:
        model_name = "same"
        def query(self, **kw): raise KeyboardInterrupt()
    kwargs = dict(env_tool=FakeEnv(), eval_episodes=1, max_generations=1,
        run_dir=tmp_path, policy_seeds=[7], enable_vision=False)
    AVOVariationLoop(Model(), **kwargs).run_evolution()
    class Finish:
        model_name = "same"
        def query(self, **kw): return AgentResponse("finish", [ToolCall("finish", {})])
    AVOVariationLoop(Finish(), resume=True, **kwargs).run_evolution()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["search_progress"]["turns"] == 3
    assert manifest["usage"]["model_calls"] == 3

def test_finished_agent_resume_does_not_restart_search(tmp_path):
    class Finish:
        model_name = "same"
        calls = 0
        def query(self, **kw):
            self.calls += 1
            return AgentResponse("finish", [ToolCall("finish", {})])
    agent = Finish()
    kwargs = dict(frontier_client=agent, env_tool=FakeEnv(), eval_episodes=1, max_generations=1,
        run_dir=tmp_path, policy_seeds=[7], enable_vision=False)
    first = AVOVariationLoop(**kwargs).run_evolution()
    second = AVOVariationLoop(resume=True, **kwargs).run_evolution()
    assert agent.calls == 2  # One evidence reminder, then an honest not_explored exit.
    assert first["status"] == second["status"] == "not_explored"
    assert first["usage"]["rollouts"] == second["usage"]["rollouts"] == 1

def test_policy_transport_uses_request_timeout_not_short_heartbeat(monkeypatch):
    import websockets.sync.client
    msgpack_numpy = pytest.importorskip("openpi_client.msgpack_numpy")
    from avo_vla.tools.policy_transport import PolicyTransport
    captured = {}
    class Socket:
        def recv(self, timeout):
            captured["recv_timeout"] = timeout
            return msgpack_numpy.Packer().pack({"seeded_reset": True})
        def close(self): pass
    def connect(*args, **kwargs):
        captured.update(kwargs)
        return Socket()
    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    transport = PolicyTransport("localhost", 12345, timeout=120)
    assert captured["ping_interval"] is None
    assert captured["recv_timeout"] == captured["open_timeout"] == 120
    transport.close()

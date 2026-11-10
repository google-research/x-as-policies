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

"""Real serialization and injected service failures; no external model calls."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from avo_vla.agent.experiment_client import ExperimentClient, ExperimentVision, AgentResponse, ToolCall
from avo_vla.evolution.experiment_store import ExperimentStore, ExperimentBudget, BudgetExceeded
from avo_vla.evolution.vary_loop import AVOVariationLoop
from avo_vla.harness.contracts import InfrastructureError, RecoverableInfrastructureError
from avo_vla.harness.runner import AVOHarnessRunner
from test_harness_reliability import FakeEnv, SEED


def response(text):
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason='STOP', content=None)], usage_metadata=None)


class HTTPError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(f'HTTP {code}')


def client(tmp_path, monkeypatch, outcomes, limit=20, wall_seconds=60):
    monkeypatch.setattr('avo_vla.agent.experiment_client.time.sleep', lambda _: None)
    store = ExperimentStore(tmp_path/'run', {})
    budget = ExperimentBudget(store, model_calls=limit, wall_seconds=wall_seconds)
    c = object.__new__(ExperimentClient)
    c.model_name = 'fake-service'; c.budget = budget; c.timeout = 5
    c.temperature = 0; c.max_attempts = 4; c.last_error = None
    c.session_path = None; c.history = []; c.role = 'search'; c._api_key = 'private-test-value'
    remaining = iter(outcomes)
    def generate(**kwargs):
        item = next(remaining)
        if isinstance(item, Exception): raise item
        return response(item)
    c.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    return c, store


def test_empty_timeout_and_503_retry_charge_every_attempt_once_in_history(tmp_path, monkeypatch):
    good = '{"tool_call":{"name":"read_reference","path":"base_tracker.py"}}'
    c, store = client(tmp_path, monkeypatch, ['', TimeoutError('timeout'), HTTPError(503), good])
    try:
        c.start_scene_session(session_path=tmp_path/'conversation.json')
        result = c.query('request')
        assert result.tool_calls[0].args == {'path':'base_tracker.py'}
        assert store.manifest['usage']['model_calls'] == 4
        assert [m['role'] for m in c.history] == ['user','model']
        events = [json.loads(p.read_text()) for p in (store.root/'experiments').glob('*.json')]
        assert len(events) == 4 and sum(e['ok'] for e in events) == 1
        assert any(e.get('candidates', [{}])[0].get('finish_reason') == 'STOP' for e in events if e.get('candidates'))
    finally: store.close()


@pytest.mark.parametrize('code',[400,401,403,404])
def test_permanent_http_error_does_not_spin(tmp_path, monkeypatch, code):
    c, store = client(tmp_path,monkeypatch,[HTTPError(code)])
    try:
        with pytest.raises(InfrastructureError) as failure: c.query('request')
        assert not isinstance(failure.value, RecoverableInfrastructureError)
        assert store.manifest['usage']['model_calls'] == 1
    finally: store.close()


def test_retry_budget_is_not_swallowed(tmp_path, monkeypatch):
    c, store = client(tmp_path,monkeypatch,['','','would succeed'],limit=2)
    try:
        with pytest.raises(BudgetExceeded): c.query('request')
        assert store.manifest['usage']['model_calls']==2
    finally: store.close()


def test_exhaustion_is_recoverable_and_keeps_diagnostics(tmp_path, monkeypatch):
    c, store = client(tmp_path,monkeypatch,['']*4)
    try:
        with pytest.raises(RecoverableInfrastructureError): c.query('request')
        assert len(list((store.root/'experiments').glob('*.json')))==4
        assert store.manifest['usage']['model_calls']==4
    finally: store.close()


def test_vision_malformed_response_retries_without_fabricating_success(tmp_path, monkeypatch):
    c, store = client(tmp_path,monkeypatch,['not json','{"judgment":"maybe"}','{"judgment":"UNKNOWN","reason":"occluded"}'])
    try:
        result = ExperimentVision(c).judge_subgoal('task','action')
        assert result['judgment']=='UNKNOWN' and not result['action_completed']
        assert store.manifest['usage']['model_calls_by_role']=={'vision':3}
    finally: store.close()


def test_localization_bad_json_is_repaired(tmp_path, monkeypatch):
    c, store = client(tmp_path,monkeypatch,['bad json','{"object":{"detected":false}}'])
    try:
        result = ExperimentVision(c).locate_all(np.zeros((4,4,3),dtype=np.uint8),['object'])
        assert result['object']['detected'] is False
        assert store.manifest['usage']['model_calls']==2
    finally: store.close()


def test_real_tensor_roundtrip_and_nonterminal_tracker_update(tmp_path):
    torch = pytest.importorskip("torch")
    from avo_vla.evolution.candidate_worker import encode, decode
    value={'nested':[torch.tensor([1.,2.],requires_grad=True),torch.tensor(True)],'bfloat':torch.ones(2,dtype=torch.bfloat16)}
    decoded=decode(json.loads(json.dumps(encode(value))))
    np.testing.assert_array_equal(decoded['nested'][0],[1,2])
    assert bool(decoded['nested'][1]) and decoded['bfloat'].dtype==np.float32
    class TensorEnv(FakeEnv):
        def execute_subgoal(self,*args,**kwargs):
            result=super().execute_subgoal(*args,**kwargs)
            result.update(robot_state=torch.zeros(8),stop_flag=torch.tensor(self.current_step>=32),
                          success_flag='success' if self.current_step>=32 else 'ongoing')
            return result
    p=tmp_path/'tracker.py';p.write_text(SEED)
    result=AVOHarnessRunner(env_tool=TensorEnv(),module_path=str(p),visual_verify=False).run_episode('Any')
    assert result['status']=='success' and result['total_steps']==32


def test_rpc_input_bug_is_infrastructure_not_candidate_fault(tmp_path):
    class InvalidEnv(FakeEnv):
        def reset_env(self,*args,**kwargs):
            return {**super().reset_env(*args,**kwargs),'robot_state':object()}
    p=tmp_path/'tracker.py';p.write_text(SEED)
    result=AVOHarnessRunner(env_tool=InvalidEnv(),module_path=str(p)).run_episode('Any')
    assert result['status']=='infrastructure_error'
    assert 'serialization' in result['termination_reason']


def test_search_continues_after_recoverable_query_failure(tmp_path,monkeypatch):
    monkeypatch.setattr('avo_vla.evolution.vary_loop.time.sleep',lambda _:None)
    class Agent:
        model_name='fake';calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            if self.calls==1: raise RecoverableInfrastructureError('transient service failure')
            if self.calls==2:
                assert 'candidate_fault' in prompt
                return AgentResponse('',[ToolCall('write_notebook',{'content':'Still investigating after service recovery.'})])
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    a=Agent()
    result=AVOVariationLoop(a,env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7]).run_evolution()
    assert a.calls==4 and result['status']=='not_explored'
    assert (tmp_path/'run/notebook.md').exists() and result['usage']['rollouts']==0


def test_evaluation_failure_returns_to_agent_and_keeps_invalid_report(tmp_path,monkeypatch):
    monkeypatch.setattr('avo_vla.evolution.vary_loop.time.sleep',lambda _:None)
    class Env(FakeEnv):
        broken=True
        def execute_subgoal(self,*args,**kwargs):
            if self.broken:
                self.broken=False
                raise InfrastructureError('temporary transport failure')
            return super().execute_subgoal(*args,**kwargs)
    class Agent:
        model_name='fake';calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            if self.calls<=2:
                if self.calls==2: assert 'candidate_fault' in prompt
                return AgentResponse('',[ToolCall('evaluate_candidate',{'episodes':[0],'policy_seeds':[7]})])
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    result=AVOVariationLoop(Agent(),env_tool=Env(threshold=16),run_dir=tmp_path/'run',defer_baseline=True,eval_episodes=1,policy_seeds=[7]).run_evolution()
    assert result['usage']['rollouts']==2 and result['published_skills']==[]
    records=[json.loads(p.read_text()) for p in (tmp_path/'run/experiments').glob('*.json')]
    reports=[r['report'] for r in records if r['event']=='evaluation']
    assert len(reports)==2 and sum(r['metrics']['complete'] for r in reports)==1


def test_persistent_outage_has_bounded_recovery_and_preserves_workspace(tmp_path,monkeypatch):
    monkeypatch.setattr('avo_vla.evolution.vary_loop.time.sleep',lambda _:None)
    class Agent:
        model_name='fake';calls=0
        def query(self,**kwargs):
            self.calls+=1
            assert self.calls<=3,'a non-quota outage kept retrying past 3 recovery cycles'
            raise RecoverableInfrastructureError('offline')
    a=Agent()
    result=AVOVariationLoop(a,env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7]).run_evolution()
    assert a.calls==3 and result['status'].startswith('infrastructure_error:Persistent search')
    assert list((tmp_path/'run/workspace').glob('*.py'))


def loop_sleep(monkeypatch,sleep):
    """Replace time.sleep for the search loop only. Patching the shared time module also turns
    subprocess waits (preflight) into fake sleeps, which moved a fake wall clock under load."""
    import time
    clock=SimpleNamespace(**{k:getattr(time,k) for k in dir(time) if not k.startswith('_')})
    clock.sleep=sleep
    monkeypatch.setattr('avo_vla.evolution.vary_loop.time',clock)


@pytest.mark.parametrize('session',[None,'conversation.json'])
def test_quota_rejections_wait_without_ending_the_search_or_spending_turns(tmp_path,monkeypatch,session):
    sleeps=[]
    loop_sleep(monkeypatch,sleeps.append)
    class Agent:
        model_name='fake';calls=0;session_path=session
        def query(self,prompt,**kwargs):
            self.calls+=1
            assert self.calls<=9,'the search kept querying after finish'
            if self.calls<=5:  # More than the 3 cycles that end a search on an outage.
                if self.calls>1:
                    # A conversation already holds the rejected prompt; without one it is resent.
                    assert ('model_quota' in prompt)==bool(session)
                    assert ('Start exploration now' in prompt)==(not session)
                raise RecoverableInfrastructureError('Model call failed (fake): HTTP 429') from HTTPError(429)
            if self.calls==6:
                return AgentResponse('',[ToolCall('write_notebook',{'content':'Still investigating after the quota recovered.'})])
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    a=Agent()
    # 3 turns: rejected requests that spent turns would exhaust it before the agent ever answered.
    result=AVOVariationLoop(a,env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7],
                            max_model_calls=3).run_evolution()
    assert result['status']=='not_explored' and a.calls==8 and result['usage']['model_calls']==3
    manifest=json.loads((tmp_path/'run/manifest.json').read_text())
    assert manifest['search_progress']['turns']==3 and manifest['search_progress']['quota_waits']==5
    events=[json.loads(p.read_text())['event'] for p in (tmp_path/'run/experiments').glob('*.json')]
    assert events.count('quota_wait')==5 and 'infrastructure_recovery' not in events
    assert len(sleeps)==5 and all(45<=s<=75 for s in sleeps)


def test_quota_wait_is_bounded_by_the_wall_clock(tmp_path,monkeypatch):
    class Agent:
        model_name='fake';calls=0;session_path=None
        def query(self,**kwargs):
            self.calls+=1
            assert self.calls<=20,'the quota wait ignored the wall-clock budget'
            raise RecoverableInfrastructureError('Model call failed (fake): HTTP 429') from HTTPError(429)
    a=Agent()
    loop=AVOVariationLoop(a,env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7],wall_seconds=600)
    sleeps=[]
    def sleep(seconds):
        sleeps.append(seconds)
        loop.budget.started-=seconds
    loop_sleep(monkeypatch,sleep)
    monkeypatch.setattr('avo_vla.evolution.vary_loop.random',SimpleNamespace(uniform=lambda a,b:1.2))  # 72 s waits
    result=loop.run_evolution()
    # Eight 72 s waits leave 24 s less real time; the ninth is cut to what remains, never past it.
    assert result['status']=='budget_exhausted:wall_seconds' and a.calls==len(sleeps)
    assert sleeps[:-1]==[72]*(len(sleeps)-1) and sum(sleeps)<=600<sum(sleeps)+72
    assert result['usage']['elapsed_sec']<610


def test_real_client_quota_exhaustion_waits_in_the_search_loop(tmp_path,monkeypatch):
    monkeypatch.setattr('avo_vla.evolution.vary_loop.time.sleep',lambda _:None)
    call=lambda name,**args:json.dumps({'tool_call':{'name':name,**args}})
    # Two exhausted requests (4 attempts each), then the agent answers.
    c,own=client(tmp_path,monkeypatch,[HTTPError(429)]*8+[call('write_notebook',content='Investigating after the quota recovered.'),
                                                        call('finish',reason='test'),call('finish',reason='test')])
    own.close()
    result=AVOVariationLoop(c,env_tool=FakeEnv(),run_dir=tmp_path/'loop',defer_baseline=True,policy_seeds=[7],
                            max_model_calls=3).run_evolution()
    # The client refunds its own 429 attempts; a second refund in the loop would raise or undercount.
    assert result['status']=='not_explored' and result['usage']['model_calls']==3
    assert json.loads((tmp_path/'loop/manifest.json').read_text())['search_progress']['quota_waits']==2
    users=[m['text'] for m in json.loads((tmp_path/'loop/conversation.json').read_text()) if m['role']=='user']
    assert len(users)==5 and 'model_quota' not in users[0] and all('model_quota' in u for u in users[1:3])


def test_missing_tool_argument_feedback_is_actionable(tmp_path):
    class Agent:
        model_name='fake';calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            if self.calls==1: return AgentResponse('',[ToolCall('read_reference',{})])
            if self.calls==2:
                assert 'missing required arguments: path' in prompt
                return AgentResponse('',[ToolCall('read_reference',{'path':'base_tracker.py'})])
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    result=AVOVariationLoop(Agent(),env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7]).run_evolution()
    assert result['status']=='not_explored'


def test_namespaced_native_tool_names_reach_the_documented_tool(tmp_path):
    # gemini-3-flash-preview's native function calls came back as "avo_vla:read_demonstration".
    class Agent:
        model_name='fake';calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            if self.calls==1: return AgentResponse('',[ToolCall('avo_vla:read_reference',{'path':'base_tracker.py'})])
            if self.calls==2:
                assert 'class ' in prompt and 'Unknown tool' not in prompt
                return AgentResponse('',[ToolCall('default_api.search_experiments',{'query':'x'})])
            if self.calls==3:
                assert 'Unknown tool' not in prompt
                return AgentResponse('',[ToolCall('avo_vla:no_such_tool',{})])
            if self.calls==4: assert 'Unknown tool name' in prompt
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    AVOVariationLoop(Agent(),env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7]).run_evolution()
    events=[json.loads(p.read_text()) for p in (tmp_path/'run'/'experiments').glob('*.json')]
    assert {e['tool'] for e in events if e['event']=='tool_result'} >= {'read_reference','search_experiments'}
    assert [e['tool'] for e in events if e['event']=='tool_error'] == ['avo_vla:no_such_tool']


def test_mangled_native_names_and_quoted_argument_keys_are_executed(tmp_path):
    # Pilot native calls: 'read_session,args:' and {'"dataset_id"': 0, '"episode"': 0}.
    from avo_vla.evolution.vary_loop import canonical_call
    class Agent:
        model_name='fake';calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            if self.calls==1: return AgentResponse('',[ToolCall('read_reference,args:',{'"path"':'base_tracker.py'})])
            if self.calls==2:
                assert 'class ' in prompt and 'Unknown tool' not in prompt and 'missing required' not in prompt
                return AgentResponse('',[ToolCall('read_reference',{"'path'":'base_tracker.py'})])
            if self.calls==3: assert 'class ' in prompt and 'missing required' not in prompt
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    AVOVariationLoop(Agent(),env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7]).run_evolution()
    events=[json.loads(p.read_text()) for p in (tmp_path/'run'/'experiments').glob('*.json')]
    assert [e['tool'] for e in events if e['event']=='tool_result'].count('read_reference')==2
    assert not [e for e in events if e['event']=='tool_error']
    kept=canonical_call(ToolCall('read_reference',{'"path"':'a.py','path':'b.py'}))
    assert kept.args=={'"path"':'a.py','path':'b.py'}
    assert canonical_call(ToolCall('"path"',{'"x"':1,'"':2})).name=='"path"'
    assert canonical_call(ToolCall('read_reference',{'"x"':1,'"':2})).args=={'x':1,'"':2}
    assert canonical_call(ToolCall('read_reference',{'"x\'':1})).args=={'"x\'':1}


def test_search_agent_asks_for_the_format_reminder(tmp_path):
    seen=[]
    class Agent:
        model_name='fake'
        def query(self,prompt,**kwargs):
            seen.append(kwargs.get('format_reminder'))
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    AVOVariationLoop(Agent(),env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7]).run_evolution()
    assert seen and all(s is True for s in seen)


def test_experiment_search_skips_rereadable_results_and_does_not_nest(tmp_path):
    # In a pilot the second search returned the first search's 58k-char result inside its own.
    rereadable={'read_candidate','search_experiments','read_trace','list_files','read_reference','read_file',
                'list_demonstrations','read_demonstration','read_session','search_skills','load_skill'}
    class Agent:
        model_name='fake';calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            store=self.loop.store
            if self.calls==1:
                for tool in sorted(rereadable-{'search_experiments'}):
                    store.record({'event':'tool_result','tool':tool,'result':'zebra'})
                for event in ('agent_turn','model_attempt','system_prompt'):
                    store.record({'event':event,'content':'zebra'})
                store.record({'event':'tool_result','tool':'evaluate_candidate','result':'zebra'})
            if self.calls<=4:  # The 15th call trips the supervisor's no-experiment rule right after a search.
                return AgentResponse('',[ToolCall('search_experiments',{'query':'zebra','limit':50})]*[2,8,5,1][self.calls-1])
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    agent=Agent()
    agent.loop=AVOVariationLoop(agent,env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7])
    agent.loop.run_evolution()
    events=sorted((json.loads(p.read_text()) for p in (tmp_path/'run'/'experiments').glob('*.json')),key=lambda e:e['time'])
    assert [e['tool'] for e in events if e['event']=='supervisor_intervention']==['search_experiments']
    searches=[e['result'] for e in events if e['event']=='tool_result' and e['tool']=='search_experiments']
    assert [[(r['event'],r.get('tool')) for r in s] for s in searches]==[[('tool_result','evaluate_candidate')]]*16


def test_previous_vision_error_does_not_poison_next_episode(tmp_path):
    p=tmp_path/'tracker.py';p.write_text(SEED)
    judge=SimpleNamespace(client=SimpleNamespace(last_error='previous request failed'))
    runner=AVOHarnessRunner(vlm_judge=judge,env_tool=FakeEnv(threshold=16),module_path=str(p),visual_verify=False)
    assert runner.run_episode('Any')['status']=='success'
    assert judge.client.last_error is None


def test_current_swallowed_vision_error_still_invalidates_episode(tmp_path,monkeypatch):
    p=tmp_path/'tracker.py';p.write_text(SEED)
    judge=SimpleNamespace(client=SimpleNamespace(last_error=None))
    runner=AVOHarnessRunner(vlm_judge=judge,env_tool=FakeEnv(threshold=16),module_path=str(p),visual_verify=False)
    load=runner._load_tracker
    def fail_after_load(*args,**kwargs):
        tracker=load(*args,**kwargs)
        judge.client.last_error='current request failed'
        return tracker
    monkeypatch.setattr(runner,'_load_tracker',fail_after_load)
    result=runner.run_episode('Any')
    assert result['status']=='infrastructure_error' and not result['success']


def test_supervisor_does_not_tell_agent_to_rewrite_code_for_service_failure():
    from avo_vla.agent.supervisor import AVOSupervisor
    progress={'consecutive_errors':2,'rejected_comparisons':2}
    hint=AVOSupervisor.observe_search(progress,'compare_candidate',{'error':'offline','error_scope':'infrastructure'})
    assert 'Preserve candidate code' in hint
    assert progress=={'consecutive_errors':2,'rejected_comparisons':2}


def test_search_hits_and_turn_results_stay_bounded(tmp_path):
    # A search returned 4.8M chars of evaluation records; the next request exceeded the model's 1M-token input.
    from avo_vla.evolution.vary_loop import MAX_RESULT_CHARS, MAX_TURN_RESULT_CHARS, SEARCH_RECORD_FIELDS
    record={'episode_id':0,'policy_seed':7,'success':False,'status':'failure','termination_reason':'timeout','total_steps':9,
            'history':[{'frame':'h'*50}]*20,'diagnostic_feedback':{'note':'d'*500}}
    prompts=[]
    class Agent:
        model_name='fake';calls=0
        def query(self,prompt,**kwargs):
            prompts.append(prompt);self.calls+=1
            if self.calls==1:
                for i in range(40):
                    self.loop.store.record({'event':'evaluation','candidate_id':f'c{i}','report':{'metrics':{'successes':0},'records':[record]*60}})
                return AgentResponse('',[ToolCall('search_experiments',{'query':'evaluation','limit':50})])
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    agent=Agent()
    agent.loop=AVOVariationLoop(agent,env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7])
    agent.loop.run_evolution()
    assert len(prompts[1]) < MAX_RESULT_CHARS + 20000
    assert 'hhhh' not in prompts[1] and 'dddd' not in prompts[1] and '"truncated"' not in prompts[1]
    events=[json.loads(p.read_text()) for p in (tmp_path/'run'/'experiments').glob('*.json')]
    [search]=[e['result'] for e in events if e['event']=='tool_result' and e['tool']=='search_experiments']
    assert 0 < len(search['results']) < 40 and search['omitted'] == 40 - len(search['results'])
    assert all(set(r)==set(SEARCH_RECORD_FIELDS) for hit in search['results'] for r in hit['report']['records'])
    assert all(len(hit['report']['records'])==60 and hit['report']['metrics']=={'successes':0} for hit in search['results'])
    view=AVOVariationLoop._prompt_view
    assert view({'a':1})=={'a':1}
    big='z'*(2*MAX_RESULT_CHARS)
    cut=view(big)
    assert cut['truncated'] and cut['chars']==len(big)+2 and json.dumps(big).startswith(cut['preview'])
    assert MAX_RESULT_CHARS-10 < len(json.dumps(cut['preview'])) <= MAX_RESULT_CHARS
    quoted=view(['"']*MAX_RESULT_CHARS)  # each character of this preview is escaped again inside the prompt
    assert 0.99*MAX_RESULT_CHARS < len(json.dumps(quoted['preview'])) <= MAX_RESULT_CHARS
    batch=view({'tool_results':[{'tool':'read_file','result':big}]*3})['tool_results']
    sizes=[len(json.dumps(r['result']['preview'])) for r in batch]
    assert sizes[0] > MAX_RESULT_CHARS-10 and 1990 < sizes[2] <= 2000
    assert sum(len(json.dumps(r['result'])) for r in batch) <= MAX_TURN_RESULT_CHARS + 3000
    import signal
    def hung(*_): raise AssertionError('_bounded never finished shrinking the preview for a tiny limit')
    old=signal.signal(signal.SIGALRM,hung);signal.alarm(10)
    try: tiny=AVOVariationLoop._bounded(big,1)
    finally: signal.alarm(0);signal.signal(signal.SIGALRM,old)
    assert tiny['truncated'] and tiny['preview']==''
    report={'metrics':{'successes':1},'records':[record]}
    [shown]=view({'tool_results':[{'tool':'evaluate_candidate','result':report}]})['tool_results'][0]['result']['records']
    assert shown['diagnostic_feedback']==record['diagnostic_feedback'] and shown['trace_steps']==20 and 'history' not in shown


def test_oversized_tool_results_are_cut_in_the_prompt(tmp_path):
    prompts=[]
    class Agent:
        model_name='fake'
        def query(self,prompt,**kwargs):
            prompts.append(prompt)
            if len(prompts)==1:
                return AgentResponse('',[ToolCall('write_file',{'path':'notes.txt','content':'q'*300_000})]+[ToolCall('read_file',{'path':'notes.txt'})]*7)
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    AVOVariationLoop(Agent(),env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7]).run_evolution()
    # At 2+ chars per token this turn stays under half of the model's 1,048,576-token input limit.
    assert len(prompts[1]) < 500_000 and prompts[1].count('"truncated": true')==7


def ceiling_run(tmp_path,threshold,evaluate):
    class Agent:
        model_name='fake';calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            if self.calls==1: return AgentResponse('',[ToolCall('evaluate_candidate',evaluate)])
            return AgentResponse('',[ToolCall('finish',{'reason':'done'})])
    loop=AVOVariationLoop(Agent(),env_tool=FakeEnv(threshold=threshold),run_dir=tmp_path/'run',eval_episodes=2,policy_seeds=[7,17],
                          defer_baseline=True,max_model_calls=20,early_finish_retries=2)
    return loop,loop.run_evolution()


@pytest.mark.parametrize('threshold,evaluate,status',[(16,{},'at_ceiling'),(16,{'episodes':[0]},'search_stalled'),
                                                      (16,{'policy_seeds':[7]},'search_stalled'),(32,{},'search_stalled')])
def test_finish_is_final_when_the_best_already_solves_the_whole_grid(tmp_path,threshold,evaluate,status):
    # VideoUnmask's seed scored 60/60, which no paired comparison can beat, yet finish was refused.
    _,result=ceiling_run(tmp_path,threshold,evaluate)
    assert result['status']==status
    assert result['usage']['model_calls']==(2 if status=='at_ceiling' else 4)


def test_ceiling_needs_a_complete_full_grid_report_of_the_current_code(tmp_path):
    loop,result=ceiling_run(tmp_path,16,{})
    assert result['status']=='at_ceiling'
    [path]=loop.store.candidate(loop.store.manifest['best'])[2].parent.glob('evaluation_*.json')
    original=json.loads(path.read_text())
    for change in ({'code_hash':'other'},{'metrics':{**original['metrics'],'complete':False}},
                   {'metrics':{**original['metrics'],'success_rate':0.75}}):
        path.write_text(json.dumps({**original,**change}))
        assert not loop._best_at_ceiling(), change
    path.write_text(json.dumps(original))
    assert loop._best_at_ceiling()


def test_read_demonstration_names_bad_steps_instead_of_leaking_type_errors(tmp_path):
    # Searches sent steps=4 ("object of type 'int' has no len()") and guessed missing timesteps three times.
    from test_autonomous_packages import expert
    prompts=[]
    calls=[{'dataset_id':0,'episode':0,'steps':4},{'dataset_id':0,'episode':0,'steps':[0,2,5,9]},{'dataset_id':0,'episode':0,'steps':[0,2]}]
    class Agent:
        model_name='fake'
        def query(self,prompt,**kwargs):
            prompts.append(prompt)
            if len(prompts)<=len(calls): return AgentResponse('',[ToolCall('read_demonstration',calls[len(prompts)-1])])
            return AgentResponse('',[ToolCall('finish',{'reason':'test'})])
    AVOVariationLoop(Agent(),env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7],
                     target_task='Unknown',demonstration_manifest=expert(tmp_path)).run_evolution()
    assert 'steps must be a list of 1..8 integer timestep IDs' in prompts[1] and 'has no len' not in prompts[1]
    assert 'Episode 0 has 3 timesteps, 0..2; not present: [5, 9]' in prompts[2]
    assert '"available_steps": [0, 1, 2]' in prompts[3]

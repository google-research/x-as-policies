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

"""Regression protection, publication completion, shared knowledge and model routing."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from avo_vla.evolution.evaluation import compare, summarize
from avo_vla.evolution.experiment_store import ExperimentStore, ExperimentBudget, BudgetExceeded, atomic_json
from avo_vla.evolution.packages import read_package, module_hash
from avo_vla.evolution.vary_loop import AVOVariationLoop
from avo_vla.knowledge.skill_library import SkillLibrary
from avo_vla.harness.policy_adapter import PolicyAdapter
from avo_vla.agent.context_memory import conversation_context
from avo_vla.agent.experiment_client import AgentResponse, ToolCall
from test_harness_reliability import FakeAgent, FakeEnv, SEED
from test_exploration_recovery import client, HTTPError


def report(values):
    rows=[{'episode_id':i,'policy_seed':7,'success':value,'status':'success' if value else 'failure'} for i,value in enumerate(values)]
    return {'schema_version':2,'protocol':{'dataset':'val'},'records':rows,'metrics':summarize(rows)}


def test_paired_acceptance_needs_confident_net_gain_not_zero_regressions():
    result=compare(report([True,False,False]),report([False,True,True]))
    assert not result['accepted'] and result['reason']=='improvement_not_significant'
    assert result['regressions']==[[0,7]] and len(result['gains'])==2 and result['p_better']==pytest.approx(11/16)
    # 5 gains against 1 regression: P(better)=120/128 clears 0.9 despite the regression.
    result=compare(report([True]+[False]*5),report([False]+[True]*5))
    assert result['accepted'] and result['p_better']==pytest.approx(0.9375)
    assert not compare(report([False]*2),report([True]*2))['accepted']  # 7/8 < 0.9
    assert compare(report([False]*3),report([True]*3))['accepted']
    assert compare(report([False]),report([True]),min_p_better=0.75)['accepted']
    assert compare(report([True]*3),report([True]*3))['reason']=='no_improvement'


def test_historical_success_is_reported_not_a_veto():
    result=compare(report([False]*4),report([False]+[True]*3),protected_pairs=[(0,7),(9,7)])
    assert result['accepted'] and result['protected_regressions']==[[0,7]]


def accepted_store(tmp_path):
    store=ExperimentStore(tmp_path/'run',{'policy':PolicyAdapter().describe()})
    cid=store.add_candidate(SEED, hypothesis='Test-only mechanism', change='controlled test')
    meta,_,entry=store.candidate(cid)
    evidence={'metrics':{'complete':True,'success_rate':1.0},'code_hash':meta['code_hash'],'protocol':{'task':'SourceTask','dataset':'val'}}
    ep=tmp_path/'evidence.json';atomic_json(ep,evidence)
    store.annotate(cid,status='accepted',verdict={'accepted':True},evaluation=str(ep))
    return store,cid


TESTS={'tests/test_contract.py':"from ..tracker import WorkingMemoryTracker\ndef test_contract():\n    t = WorkingMemoryTracker()\n    t.set_task('complete task')\n    action = t.get_action()\n    action.validate()\n    assert action.step_budget > 0\n"}


def test_completion_registers_skill_without_changing_evaluated_runtime(tmp_path):
    store,cid=accepted_store(tmp_path);library=SkillLibrary(tmp_path/'shared')
    try:
        meta,_,entry=store.candidate(cid)
        record=library.publish(store,cid,'learned mechanism','controlled fixture','no robot claim',documentation='# Learned skill\nKnown limits documented.',tests=TESTS)
        snapshot=library.snapshot(tmp_path/'later/knowledge.json')
        loaded,files,main=library.load(snapshot,record['skill_id'])
        assert module_hash(entry)==record['candidate_hash']
        assert record['package_hash']==module_hash(library.root/record['skill_id'])
        assert read_package(entry)[0]==files  # Single-file and bundle hashes have different domains.
        assert files=={'tracker.py':SEED}
        assert 'skill_documentation/SKILL.md' in loaded['documentation']
        assert loaded['source_run']==str(store.root) and not loaded['transfer_validated']
        attachment=library.root/record['skill_id']/'skill_documentation/SKILL.md'
        attachment.write_text('tampered')
        with pytest.raises(ValueError,match='documentation changed'):library.load(snapshot,record['skill_id'])
    finally:store.close()


def test_failed_completion_does_not_publish_or_change_source(tmp_path):
    store,cid=accepted_store(tmp_path);library=SkillLibrary(tmp_path/'shared')
    try:
        with pytest.raises(ValueError,match='diagnostic failed'):
            library.publish(store,cid,'d','a','l',documentation='Agent notes',tests={'tests/test_wrong.py':'def test_wrong():\n    assert False\n'})
        assert not list(library.root.glob('*/skill.json'))
        assert store.candidate(cid)[1]==SEED
        with pytest.raises(ValueError,match='tests/test_'):
            library.publish(store,cid,'d','a','l',documentation='notes',tests={'tracker.py':'changed'})
    finally:store.close()


def test_finished_improvement_requires_agent_skill_completion(tmp_path):
    class Agent(FakeAgent):
        def query(self,prompt,**kwargs):
            if self.count==2:
                self.count+=1
                return AgentResponse('finish early',[ToolCall('finish',{})])
            if self.count==3:
                feedback=json.loads(prompt.split('Latest tool result: ',1)[1])
                assert feedback['phase']=='skill_completion'
                self.count+=1
                return AgentResponse('complete',[ToolCall('complete_skill',{'documentation':'# Test skill\nControlled evidence only.','tests':TESTS,'description':'fixture','applicability':'fixture','limitations':'unvalidated transfer'})])
            return super().query(prompt,**kwargs)
    result=AVOVariationLoop(Agent(),env_tool=FakeEnv(),run_dir=tmp_path/'run',skill_library=tmp_path/'shared',eval_episodes=1,policy_seeds=[7],defer_baseline=True,max_model_calls=15,min_p_better=0.75).run_evolution()
    assert result['status']=='improved_with_skill' and result['skill_completion_pending'] is None
    assert result['usage']['rollouts']==2 and result['protected_pairs']==[[0,7]]
    later=AVOVariationLoop(object(),env_tool=FakeEnv(),run_dir=tmp_path/'new_batch/task',skill_library=tmp_path/'shared',target_task='DifferentTask')
    assert len(later.snapshot)==1
    assert later.library.load(later.snapshot,result['published_skills'][0])[1]['tracker.py'].find('step_budget=32')>=0



def test_old_history_beyond_16_messages_is_automatically_available():
    history=[{'role':'user' if i%2==0 else 'model','text':str(i),'images':[]} for i in range(40)]
    selected,memory,_=conversation_context(history)
    assert len(selected)==40 and memory['archived_messages']==0


def test_compaction_retains_early_failed_experiment_with_source_pointer():
    early={'role':'user','text':'Latest tool result: '+json.dumps({'candidate_id':'early','accepted':False,'reason':'regression on solved scene','regressions':[[0,7]]})}
    history=[early]+[{'role':'user','text':'large recent context '*1000} for _ in range(30)]
    selected,memory,summary=conversation_context(history,max_chars=30000)
    assert memory['archived_messages']>16
    assert 'regression on solved scene' in summary
    assert memory['facts'][0]['message']==0
    assert history[0]==early  # Original evidence remains unchanged.


def test_backup_model_routing_is_explicit_charged_and_persisted(tmp_path,monkeypatch):
    c,store=client(tmp_path,monkeypatch,[HTTPError(503),'','{"tool_call":{"name":"list_files","args":{}}}','{"ok":true}'])
    c.models=[c.model_name,'backup'];c.max_attempts=2
    try:
        c.start_scene_session(session_path=tmp_path/'conversation.json')
        c.query('request')
        assert c.last_model=='backup' and store.manifest['usage']['model_calls']==3
        c.query('next request')
        assert c.last_model=='backup' and c.history[-1]['model_name']=='backup'
        events=[json.loads(p.read_text()) for p in (store.root/'experiments').glob('*.json')]
        assert {e['model'] for e in events}=={'fake-service','backup'}
    finally:store.close()


def test_fallback_cannot_bypass_budget_or_authentication(tmp_path,monkeypatch):
    c,store=client(tmp_path,monkeypatch,['','','success'],limit=2);c.models=[c.model_name,'backup'];c.max_attempts=2
    try:
        with pytest.raises(BudgetExceeded):c.query('request')
        assert store.manifest['usage']['model_calls']==2
    finally:store.close()




def test_accepted_complete_package_is_registered_without_publish_tool(tmp_path):
    from test_autonomous_packages import RepairingAgent
    class Agent(RepairingAgent):
        def query(self,*args,**kwargs):
            response=super().query(*args,**kwargs)
            if response.tool_calls[0].name=='publish_skill':
                return AgentResponse('finish',[ToolCall('finish',{'reason':'accepted package already contains notes and tests'})])
            return response
    result=AVOVariationLoop(Agent(),env_tool=FakeEnv(),target_task='Unknown',eval_episodes=1,policy_seeds=[7],run_dir=tmp_path/'run',skill_library=tmp_path/'shared',max_model_calls=25,min_p_better=0.75).run_evolution()
    assert result['status']=='improved_with_skill'
    assert len(result['published_skills'])==1 and result['skill_completion_pending'] is None


class HalfEnv(FakeEnv):
    """Episode 1 never succeeds, so an accepted candidate stays below the ceiling."""
    def reset_env(self,task,episode,policy_seed):
        self.episode=episode
        return super().reset_env(task,episode,policy_seed)
    def execute_subgoal(self,prompt,num_steps,action=None):
        out=super().execute_subgoal(prompt,num_steps,action)
        if self.episode==1: out['success_flag']='fail'
        return out


@pytest.mark.parametrize('env,retries,calls,continued',[(HalfEnv,2,13,2),(FakeEnv,2,11,0),(HalfEnv,0,11,0)])
def test_accepted_improvement_below_the_ceiling_keeps_searching(tmp_path,env,retries,calls,continued):
    # PickHighlight and PatternLock stopped at 50% and 58% after one comparison, with 350 of 400 model calls unused.
    from test_autonomous_packages import RepairingAgent
    prompts=[]
    class Agent(RepairingAgent):
        def query(self,prompt,**kwargs):
            if self.step<10: return super().query(prompt,**kwargs)  # through the accepted compare_candidate
            prompts.append(prompt)
            return AgentResponse('finish',[ToolCall('finish',{'reason':'accepted'})])
    result=AVOVariationLoop(Agent(),env_tool=env(),target_task='Unknown',eval_episodes=2,policy_seeds=[7],run_dir=tmp_path/'run',skill_library=tmp_path/'shared',
                            max_model_calls=25,min_p_better=0.75,early_finish_retries=retries).run_evolution()
    assert result['status']=='improved_with_skill' and result['comparisons']==1
    assert result['best_score']==(50 if env is HalfEnv else 100)
    assert result['usage']['model_calls']==calls
    assert sum('continue_improving' in p for p in prompts)==continued



def test_premature_finish_receives_bounded_recovery_and_model_switch(tmp_path):
    class Agent:
        model_name='primary'
        models=['primary','backup']
        active_model='primary'
        def query(self,*args,**kwargs):
            return AgentResponse('stop',[ToolCall('finish',{'reason':'cannot improve'})])
    agent=Agent()
    result=AVOVariationLoop(agent,env_tool=FakeEnv(),run_dir=tmp_path/'run',eval_episodes=1,policy_seeds=[7],defer_baseline=True,max_model_calls=20,early_finish_retries=3).run_evolution()
    assert result['status']=='search_stalled'
    assert result['usage']['model_calls']==4 and result['usage']['rollouts']==0
    assert agent.active_model=='backup'
    manifest=json.loads((tmp_path/'run/manifest.json').read_text())
    assert manifest['search_progress']['early_finish_recovery']['attempts']==3



def test_complete_parent_success_is_protected_if_candidate_call_is_interrupted(tmp_path):
    from avo_vla.harness.contracts import RecoverableInfrastructureError
    loop=AVOVariationLoop(object(),env_tool=FakeEnv(),run_dir=tmp_path/'run',eval_episodes=1,policy_seeds=[7])
    store=ExperimentStore(tmp_path/'run',{'policy':PolicyAdapter().describe()})
    try:
        baseline=store.add_candidate(SEED,hypothesis='reference',change='none')
        candidate=store.add_candidate(SEED.replace('step_budget=16','step_budget=32'),parent=baseline,hypothesis='test',change='duration')
        store.annotate(candidate,status='verified');store.manifest['best']=baseline
        loop.store=store;loop.budget=ExperimentBudget(store);loop.protocol={'episodes':[0],'seeds':[7],'acceptance':{}}
        class Evaluator:
            def misses(self,cid):return 1
            def evaluate(self,cid):
                if cid==baseline:return {**report([True]),'path':str(tmp_path/'parent.json')}
                raise RecoverableInfrastructureError('interrupted after complete parent')
        loop.evaluator=Evaluator()
        with pytest.raises(RecoverableInfrastructureError):loop._compare(candidate)
        assert json.loads((store.root/'manifest.json').read_text())['protected_pairs']==[[0,7]]
    finally:store.close()

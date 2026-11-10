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

"""Mechanism tests use controlled feedback; they make no RoboMME performance claim."""
import json
from pathlib import Path
import numpy as np
import pytest
from avo_vla.evolution.packages import CandidateWorkspace, read_package, write_package, module_hash
from avo_vla.evolution.code_verifier import CodeVerifier
from avo_vla.evolution.experiment_store import ExperimentStore, ExperimentBudget
from avo_vla.evolution.vary_loop import AVOVariationLoop
from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
from avo_vla.harness.runner import AVOHarnessRunner
from avo_vla.modules.base_tracker import ExecutionAction
from avo_vla.knowledge.skill_library import SkillLibrary
from avo_vla.tools.demonstrations import DemonstrationCatalog
from avo_vla.agent.experiment_client import AgentResponse, ToolCall
from test_harness_reliability import SEED, FakeEnv


def package(duration=32):
    return {'tracker.py': 'from .timing import duration\n' + SEED.replace('step_budget=16', 'step_budget=duration()'),
            'timing.py': f'def duration():\n    return {duration}\n',
            'SKILL.md': '# Test-only duration skill\nUse only with the controlled unit-test environment. No real-robot evidence.\n',
            'tests/test_timing.py': 'from ..timing import duration\ndef test_positive_duration():\n    assert duration() > 0\n'}


def test_package_helpers_tests_and_frozen_hash(tmp_path):
    entry = write_package(tmp_path / 'bundle', package())
    assert CodeVerifier.verify_package(entry, PolicyAdapter().describe())[0]
    ok, details = CodeVerifier.verify_package(entry, PolicyAdapter().describe(), diagnostic='tests/test_timing.py')
    assert ok, details
    result = AVOHarnessRunner(env_tool=FakeEnv(), module_path=str(entry), visual_verify=False).run_episode('Unknown')
    assert result['success'] and result['code_hash'] == module_hash(entry)
    (entry.parent / 'timing.py').write_text('def duration():\n    return 0\n')
    with pytest.raises(ValueError, match='changed'): read_package(entry)


def test_helper_versions_do_not_leak_between_candidates(tmp_path):
    good = write_package(tmp_path / 'good', package(32))
    bad = write_package(tmp_path / 'bad', package(8))
    results = [AVOHarnessRunner(env_tool=FakeEnv(), module_path=str(p), visual_verify=False).run_episode('Unknown')['success'] for p in (good, bad, good)]
    assert results == [True, False, True]


def test_ast_internal_coordinates_vs_policy_sink():
    internal = SEED + '\nCOORD="<20,30>"\ndef track(point):\n    return point.coord\n'
    assert CodeVerifier.verify_contract(internal, PolicyAdapter().describe())[0]
    sent = SEED.replace('step_budget=16', 'step_budget=16, subgoal_prompt="<20,30>"')
    assert not CodeVerifier.verify_contract(sent, PolicyAdapter().describe())[0]
    dynamic = 'def location():\n    return "<20,30>"\n' + SEED.replace('step_budget=16', 'step_budget=16, subgoal_prompt=location()')
    assert not CodeVerifier.verify_contract(dynamic, PolicyAdapter().describe())[0]


@pytest.mark.parametrize('path', ['../outside.py', '/tmp/out.py', 'x/../../outside.py', 'bundle.json', 'x.sh'])
def test_workspace_paths_are_confined(tmp_path, path):
    with pytest.raises(ValueError): CandidateWorkspace(tmp_path).write(path, 'x')


def test_relative_import_escape_and_missing_names(tmp_path):
    files = package(); files['timing.py'] = 'from ..outside import secret\n'
    entry = write_package(tmp_path / 'one', files)
    assert not CodeVerifier.verify_package(entry)[0]
    files = package(); files['timing.py'] = 'def duration():\n    return missing\n'
    entry = write_package(tmp_path / 'two', files)
    ok, reason = CodeVerifier.verify_package(entry)
    assert not ok and 'timing.py' in reason and 'Static name' in reason


def test_diagnostic_failure_costs_no_rollout(tmp_path):
    files = package(); files['tests/test_timing.py'] = 'def test_wrong():\n    assert False\n'
    entry = write_package(tmp_path, files)
    ok, reason = CodeVerifier.verify_package(entry, diagnostic='tests/test_timing.py')
    assert not ok and 'AssertionError' in reason


def test_controlled_inputs_require_opt_in_and_keep_history_alignment():
    obs = {'front_image': np.zeros((2,2,3)), 'wrist_image': np.zeros((2,2,3)), 'robot_state': np.zeros(8)}
    action = ExecutionAction(policy_prompt='complete the instructed task', history_stride=3)
    with pytest.raises(ValueError, match='disabled'): PolicyAdapter().prepare('original', obs, action)
    adapter = PolicyAdapter(PolicyCapabilities(allow_input_experiments=True))
    element, trace = adapter.prepare('original', obs, action)
    assert element['prompt'] == action.policy_prompt and trace['input_experiment']
    images, states = adapter.select_history(list(range(5)), list(range(10,15)), action)
    assert images == [0,3,4] and states == [10,13,14]
    native, trace = adapter.prepare('original', obs, ExecutionAction())
    assert native['prompt'] == 'original' and not trace['input_experiment']
    with pytest.raises(ValueError, match='coordinates'):
        adapter.prepare('original', obs, ExecutionAction(policy_prompt='move <1,2>'))


def expert(tmp_path, split='train'):
    import h5py
    path = tmp_path / 'expert.h5'
    with h5py.File(path, 'w') as h5:
        e = h5.create_group('episode_0'); e['setup/task_goal'] = ['complete task']
        for i in range(3):
            g = e.create_group(f'timestep_{i}')
            g['obs/front_rgb'] = np.full((4,4,3), i, dtype=np.uint8)
            g['obs/joint_state'] = np.zeros(7)
            g['action/joint_action'] = np.zeros(8)
            g['info/is_completed'] = i == 2
    manifest = tmp_path / 'demos.json'
    manifest.write_text(json.dumps({'datasets':[{'task':'Unknown', 'split':split, 'path':str(path), 'episodes':[0]}]}))
    return manifest


def test_expert_feedback_and_split_boundary(tmp_path):
    manifest = expert(tmp_path)
    catalog = DemonstrationCatalog(manifest, 'Unknown')
    result, images = catalog.read(0, 0)
    assert len(images) == 3 and result['records'][-1]['feedback']['is_completed'] is True
    assert result['offline_only'] and result['split'] == 'train'
    with pytest.raises(ValueError, match='outside'): catalog.read(0, 1)
    data = json.loads(manifest.read_text()); data['datasets'][0]['split'] = 'test'; manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='test'): DemonstrationCatalog(manifest, 'Unknown')


def test_missing_expert_data_fails_before_environment(tmp_path):
    with pytest.raises(ValueError, match='required'):
        AVOVariationLoop(frontier_client=object(), env_tool=FakeEnv(), run_dir=tmp_path, require_demonstrations=True)


class RepairingAgent:
    """Scripted mechanism probe, explicitly not an autonomous model benchmark."""
    model_name = 'controlled-test'
    def __init__(self): self.step = 0
    def query(self, prompt, **kwargs):
        result = json.loads(prompt.split('Latest tool result: ',1)[1]); self.step += 1
        # The first hypothesis fails, then the feedback leads to a revised helper.
        steps = [
            ('write_file', {'path':'tracker.py', 'content':package(8)['tracker.py']}),
            ('write_file', {'path':'timing.py', 'content':package(8)['timing.py']}),
            ('write_file', {'path':'SKILL.md', 'content':package()['SKILL.md']}),
            ('write_file', {'path':'tests/test_timing.py', 'content':package()['tests/test_timing.py']}),
            ('freeze_workspace', {'hypothesis':'short duration works', 'change':'helper'}),
            ('evaluate_candidate', {'candidate_id':result.get('candidate_id')}),
            ('write_notebook', {'content':'Short duration failed. Evidence: the preceding evaluated candidate. Test a longer duration.'}),
            ('write_file', {'path':'timing.py', 'content':package(32)['timing.py']}),
            ('freeze_workspace', {'hypothesis':'longer duration works', 'change':'revise helper based on feedback'}),
            ('compare_candidate', {'candidate_id':result.get('candidate_id')}),
            ('publish_skill', {'description':'controlled test only', 'applicability':'controlled environment', 'limitations':'not validated on RoboMME'}),
            ('finish', {'reason':'controlled package accepted and published'})]
        name, args = steps[self.step-1]
        return AgentResponse(name, [ToolCall(name, args)])


def test_full_repair_publish_new_process_and_frozen_retrieval(tmp_path):
    library = tmp_path / 'skills'
    loop = AVOVariationLoop(RepairingAgent(), env_tool=FakeEnv(), target_task='Unknown', eval_episodes=1,
        policy_seeds=[7], run_dir=tmp_path/'run', skill_library=library, enable_vision=False, max_model_calls=25,
        min_p_better=0.75)  # one paired rollout
    result = loop.run_evolution()
    assert result['status'] == 'improved_with_skill'
    assert result['candidate_evaluations'] == 1 and result['comparisons'] == 1
    assert result['best_score'] == 100 and len(result['published_skills']) == 1
    assert loop.snapshot == []  # Live publications do not change a running snapshot.
    new = SkillLibrary(library); snapshot = new.snapshot(tmp_path/'later_snapshot.json')
    meta, files, main = new.load(snapshot, result['published_skills'][0])
    assert not meta['transfer_validated']
    entry = write_package(tmp_path/'later_task', files, main)
    reuse = AVOHarnessRunner(env_tool=FakeEnv(), module_path=str(entry), visual_verify=False).run_episode('NewTask', episode_id=9)
    assert reuse['success']
    assert len(list((tmp_path/'run/candidates').glob('*/candidate.json'))) == 3


def test_unaccepted_skill_cannot_publish(tmp_path):
    store = ExperimentStore(tmp_path/'run', {'policy':PolicyAdapter().describe()})
    try:
        candidate = store.add_package(package())
        with pytest.raises(ValueError, match='accepted'):
            SkillLibrary(tmp_path/'skills').publish(store,candidate,'description','conditions','limits')
    finally: store.close()


def test_worker_blocks_file_reads_even_through_numpy_internal_os(tmp_path):
    # Static allowlists alone are insufficient: a trusted extension can expose os.
    secret = tmp_path/'secret.txt'; secret.write_text('held-out evaluator data')
    files = package()
    files['timing.py'] = ('import numpy as np\ndef duration():\n'
                         f'    return np.lib._npyio_impl.os.open({str(secret)!r}, 0)\n')
    entry = write_package(tmp_path/'candidate', files)
    ok, reason = CodeVerifier.verify_package(entry)
    assert not ok and ('PermissionError' in reason or 'AttributeError' in reason)


def test_cold_and_cross_task_snapshot_filters(tmp_path):
    library=tmp_path/'skills'; library.mkdir()
    # Exercise filtering without hand-authored modules being silently registered.
    loop=AVOVariationLoop(object(), env_tool=FakeEnv(), target_task='Unknown',
                          run_dir=tmp_path/'cold',skill_library=library,cold_start=True)
    assert loop.snapshot == []
    snapshot=tmp_path/'warm/knowledge_snapshot.json'; snapshot.parent.mkdir()
    snapshot.write_text(json.dumps([{'skill_id':'same','protocol':{'task':'Unknown'}},
                                    {'skill_id':'other','protocol':{'task':'Different'}}]))
    warm=AVOVariationLoop(object(), env_tool=FakeEnv(), target_task='Unknown',
                          run_dir=tmp_path/'warm',skill_library=library,cross_task_only=True)
    assert [s['skill_id'] for s in warm.snapshot] == ['other']


def test_validation_demonstrations_cannot_include_confirmation_scenes(tmp_path):
    manifest=expert(tmp_path,split='val')
    catalog=DemonstrationCatalog(manifest,'Unknown')
    catalog.validate_exploration_split('val',[0,1])
    with pytest.raises(ValueError,match='confirmation'):
        catalog.validate_exploration_split('val',[8,9])


def test_supervisor_counts_errors_without_candidate_uuid_matching():
    from avo_vla.agent.supervisor import AVOSupervisor
    progress={}
    assert AVOSupervisor.observe_search(progress,'freeze_workspace',{'candidate_id':'one','valid':False}) is None
    assert AVOSupervisor.observe_search(progress,'freeze_workspace',{'candidate_id':'two','valid':False}) is None
    assert 'diagnostic' in AVOSupervisor.observe_search(progress,'freeze_workspace',{'candidate_id':'three','valid':False})


def test_direct_explore_calls_agent_before_any_rollout_and_resumes(tmp_path):
    env=FakeEnv()
    class Agent:
        model_name='direct-test'
        calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            assert env.resets == []
            if self.calls==1:
                feedback=json.loads(prompt.split('Latest tool result: ',1)[1])
                assert feedback['reference_evaluated'] is False
            return AgentResponse('stop',[ToolCall('finish',{'reason':'mechanism test'})])
    agent=Agent()
    args=dict(frontier_client=agent,env_tool=env,run_dir=tmp_path/'run',defer_baseline=True,policy_seeds=[7])
    first=AVOVariationLoop(**args).run_evolution()
    assert first['usage']['rollouts']==0 and first['best_score'] is None
    assert first['status']=='not_explored'
    second=AVOVariationLoop(resume=True,**args).run_evolution()
    assert second['usage']['rollouts']==0 and agent.calls==2


def test_direct_agent_selects_one_scene_seed_without_scoring_full_suite(tmp_path):
    env=FakeEnv()
    class Agent:
        model_name='direct-diagnostic'
        calls=0
        def query(self,prompt,**kwargs):
            self.calls+=1
            result=json.loads(prompt.split('Latest tool result: ',1)[1])
            if self.calls==1:
                return AgentResponse('diagnostic',[ToolCall('evaluate_candidate',{
                    'candidate_id':result['reference_candidate'],'episodes':[1],'policy_seeds':[17]})])
            return AgentResponse('finish',[ToolCall('finish',{'reason':'mechanism test'})])
    result=AVOVariationLoop(Agent(),env_tool=env,run_dir=tmp_path/'run',defer_baseline=True,
                            eval_episodes=3,policy_seeds=[7,17]).run_evolution()
    assert env.resets==[(1,17)]
    assert result['best_score'] is None and result['usage']['rollouts']==1


def test_direct_promotion_still_requires_complete_pair(tmp_path):
    from test_harness_reliability import FakeAgent
    result=AVOVariationLoop(FakeAgent(),env_tool=FakeEnv(),run_dir=tmp_path/'run',defer_baseline=True,
                            eval_episodes=2,policy_seeds=[7,17],enable_vision=False).run_evolution()
    assert result['best_score']==100 and result['publication']
    assert result['usage']['rollouts']==8  # No initial four-rollout suite; only the required comparison pair.

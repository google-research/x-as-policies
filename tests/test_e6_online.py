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

"""e6 Track B: avo_vla/online, avo_vla/representations/pddl_online_tracker.py, avo_vla/online/build_context.py and main.py
--runtime_mode online, against protocol e6 registration II. Model replies are scripted (FakeLLM); programs run in real
CandidateProcess workers, episodes in the real runner on a scripted environment (OnlineEnv)."""
import copy
import importlib.util
import io
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "scripts", ROOT / "avo_vla/evolution", ROOT / "tests"):
    sys.path.insert(0, str(_path))

import synthesize_trackers as S  # noqa: E402
from test_e5_structures import (DIGEST, E, FAKE_KINEMATICS, FM_SERVER, IMPORT, K, OPERATORS, PREDICATES,  # noqa: E402
                                make, package, pddl_program, run, state, subgoals, tr_program)
from avo_vla import main as M  # noqa: E402
from avo_vla.evolution.packages import package_hash, read_package, write_package  # noqa: E402
from avo_vla.harness.contracts import InfrastructureError, ToolInputError  # noqa: E402
from avo_vla.harness.policy_adapter import PolicyAdapter  # noqa: E402
from avo_vla.harness.runner import AVOHarnessRunner  # noqa: E402
from avo_vla.online import ADAPTERS, ARMS, FROZEN_ARMS  # noqa: E402
from avo_vla.online import actions as A  # noqa: E402
from avo_vla.online import controllers as C  # noqa: E402
from avo_vla.online import llm as L  # noqa: E402
from avo_vla.online import prompts as P  # noqa: E402
from avo_vla.online import scene as SC  # noqa: E402

KIN = S.kinematics_source("BinFill")
FRAME = np.zeros((32, 32, 3), np.uint8)
DEPTH = np.zeros((32, 32, 1), np.int16)
CAPS = S.capabilities(ROOT / "avo_vla/config/policy_symbolic_grounded_e6full.json")
PHRASES = ["red cube", "bin"]
GOAL = "put the red cube into the bin"
OBJECTS = [{"id": 0, "label": "red cube", "score": 0.9, "box": [4, 4, 12, 12], "xyz": [0.1, 0.05, 0.02],
            "z_top": 0.04, "yaw": 0.3},
           {"id": 1, "label": "bin", "score": 0.8, "box": [14, 14, 28, 28], "xyz": [0.0, -0.1, 0.03],
            "z_top": 0.06, "yaw": 0.0}]
CONTEXT = {"task": "BinFill", "kinematics": KIN, "camera": S.CAMERA.read_text(), "fm_server": FM_SERVER,
           "system_code": "SYS-CODE", "request_coro": "REQ-CORO", "request_rekep": "REQ-REKEP",
           "digest_frames": [__import__("base64").b64encode(SC.png(FRAME)).decode()] * 2, "repair": S.REPAIR,
           "interpreters": {**{s: S.X_TRACKERS[s].read_text() for s in ("coro", "rekep", "tr")},
                            "pddl_online": (ROOT / "avo_vla/representations/pddl_online_tracker.py").read_text()},
           "graph_last_line": S.GRAPH_LAST_LINE, "policy_facts": "FACTS", "tool_text_prim": "TOOLS-PRIM",
           "tool_text_macro": "TOOLS-MACRO", "tool_text_full": "TOOLS-FULL", "perc_text": "PERC",
           "upstream_prompt": "UPSTREAM-PROMPT", "digest_text": "DIGEST-TEXT", "detector": "gdino"}


# --- fakes -----------------------------------------------------------------------------------------------------

class FakeVision:
    """FMVision stand-in: a fixed two-object scene graph, a 50-waypoint demo analysis, no detections."""

    def __init__(self):
        self.objects, self.queries, self.detects = copy.deepcopy(OBJECTS), [], 0

    def get_scene_graph(self, image, depth, K, T_w2c, queries, threshold=None):
        self.queries.append(list(queries))
        return {"objects": copy.deepcopy(self.objects), "relations": [], "free_place_xyz": [0.1, 0.2, 0.0]}

    def analyze_demo_video(self, demo_rgb, init_rgb=None, init_depth=None, K=None, T_w2c=None):
        return {"events": [{"start_frame": 0, "end_frame": 5, "trajectory": [[0, 1, 2, True]]}],
                "waypoints": [[0.01 * i, 0.0, 0.1] for i in range(50)], "n_frames": len(demo_rgb)}

    def detect(self, image, text, threshold=None):
        self.detects += 1
        return []

    def reset_stats(self):
        self.queries = []

    def stats(self):
        return {"scene_graphs": len(self.queries)}


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.asked, self.calls = list(replies), [], []

    def ask(self, contents, system, tag):
        reply = self.replies.pop(0)
        self.asked.append({"tag": tag, "system": system, "contents": list(contents)})
        self.calls.append({"tag": tag})
        return reply, L.user([reply])

    def reset(self):
        self.calls = []

    def describe(self):
        return {"model": "fake"}

    def stats(self):
        return {"n_calls": len(self.calls)}


class OnlineEnv:
    """Scripted environment: success after `success_at` actions; states[n] / executions[n] after the n-th action."""

    def __init__(self, success_at, demo=True, states=None, executions=None):
        self.success_at, self.demo, self.states, self.executions = success_at, demo, states or {}, executions or {}
        self.adapter, self.dataset, self.max_steps, self.current_step, self.actions = PolicyAdapter(), "val", 1300, 0, []

    @staticmethod
    def observation(robot_state):
        return {"front_image": FRAME, "wrist_image": FRAME, "robot_state": robot_state, "front_depth": DEPTH,
                "front_camera_intrinsic": np.array(K), "front_camera_extrinsic": np.array(E)}

    def reset_env(self, task, episode, policy_seed):
        self.current_step, self.actions = 0, []
        return {"task_name": task, "task_goal": GOAL, "episode_id": episode, "first_frame": FRAME,
                "demo_frames": [FRAME] * 20 if self.demo else [], **self.observation(np.zeros(8))}

    def execute_subgoal(self, prompt, num_steps, action=None):
        self.actions.append(action)
        n, steps = len(self.actions), max(1, num_steps)
        self.current_step += steps
        s = np.asarray(self.states.get(n, np.zeros(8)), dtype=float)
        return {**self.observation(s), "chunk_states": [s, s], "executed_steps": steps,
                "total_steps": self.current_step, "success_flag": "success" if n >= self.success_at else "ongoing",
                "stop_flag": False, "execution": dict(self.executions.get(n, {"policy_prompt": prompt}))}

    def get_diagnostic_feedback(self):
        return {}

    def close(self, **kwargs):
        return ""


def flagged(index, value=1.0):
    s = np.zeros(8)
    s[index] = value
    return s


def controller(arm, replies, module=None, program_vision=None):
    llm, vision = FakeLLM(replies), FakeVision()
    ctrl = C.make_controller(arm, llm, vision, CONTEXT, PHRASES, CAPS, program_vision=program_vision, module=module)
    return ctrl, llm, vision


def episode(ctrl, env, tmp_path):
    runner = AVOHarnessRunner(env_tool=env, runtime_mode="online", online_controller=ctrl, visual_verify=False,
                              artifact_dir=tmp_path / "art", save_frames=False)
    return runner.run_episode("BinFill", 0, 7)


def coro(*names, boom=False):
    """An X-Coro program.py yielding one policy chunk per name; with boom, run() raises once robot_state[4] > 0."""
    return IMPORT + f"\nNAMES = {list(names)!r}\nBOOM = {boom!r}\n" + '''

class Program:
    def __init__(self, task_goal, ctx):
        self.goal = task_goal

    def run(self, ctx):
        for name in NAMES:
            if BOOM and ctx["robot_state"][4] > 0:
                raise RuntimeError("boom")
            ctx = yield ExecutionAction(subgoal_prompt=name, step_budget=16, language_mode="symbolic")
'''


def code(source):
    return "Here is program.py.\n```python\n" + source + "```\n"


def block(value):
    return "```json\n" + json.dumps(value) + "\n```"


def sent(ctrl):
    return [c["sent"] for c in ctrl.calls]


def tags(ctrl):
    return [c["tag"] for c in ctrl.calls]


def events(ctrl, skip=("check",)):
    return [e["event"] for e in ctrl.events if e["event"] not in skip]


def controls(env):
    return [a.control for a in env.actions]


def prompts(env):
    return [a.subgoal_prompt for a in env.actions]


# --- prompts, actions, scene ------------------------------------------------------------------------------------

def test_box_colors_match_the_e5_overlays():
    assert SC.BOX_COLORS == S.BOX_COLORS


def test_fill_keeps_literal_braces_and_unknown_fields_and_uses_every_value():
    assert P.fill('{a} {"x": 1} {b}', a=1) == '1 {"x": 1} {b}'
    with pytest.raises(AssertionError):
        P.fill("{a}", a=1, b=2)


def test_to_actions_policy_chunks_and_motion_defaults():
    actions = A.to_actions({"tool": "policy", "subgoal": "grasp", "chunks": 3, "stop_when": {"is_grasping": True}})
    assert [(a.control, a.subgoal_prompt, a.step_budget, a.stop_when) for a in actions] == \
        [("policy", "grasp", 16, {"is_grasping": True})] * 3
    [only] = A.to_actions({"tool": "policy"})
    assert only.subgoal_prompt is None and only.stop_when is None
    [move] = A.to_actions({"tool": "move", "target": None, "gripper": -1})
    assert (move.control, move.target, move.gripper, move.step_budget) == ("move", None, -1.0, A.DEFAULT_BUDGET) \
        and A.DEFAULT_BUDGET == 150
    [push] = A.to_actions({"tool": "push", "target": [0, 0, 0.02], "target_end": [0.1, 0, 0.02], "step_budget": 300})
    assert push.target == [0.0, 0.0, 0.02] and push.target_end == [0.1, 0.0, 0.02] and push.step_budget == 300


@pytest.mark.parametrize("spec", [
    {"tool": "fly"}, "policy", {"tool": "move", "target": [0, 0, 0.1], "speed": 1}, {"tool": "policy", "chunks": 0},
    {"tool": "policy", "chunks": 9}, {"tool": "policy", "chunks": True}, {"tool": "policy", "subgoal": "x" * 501},
    {"tool": "policy", "subgoal": 3}, {"tool": "pick", "target": [0, 0]}, {"tool": "pick", "target": [0, 0, True]},
    {"tool": "move", "target": [0, 0, 0.1], "yaw": True}, {"tool": "press", "target": [0, 0, 0.1], "step_budget": 301},
    {"tool": "press", "target": [0, 0, 0.1], "step_budget": 1.5}, {"tool": "push", "target": [0, 0, 0.02]},
    {"tool": "move"}, {"tool": "move", "gripper": 2}, {"tool": "press", "target": None},
    {"tool": "policy", "stop_when": {"is_grasping": 1}}])
def test_to_actions_rejects(spec):
    with pytest.raises(ValueError):
        A.to_actions(spec)


def test_moka_steps_take_targets_from_the_scene_graph():
    free = [0.1, 0.2, 0.0]

    def one(step):
        [action] = A.moka_actions(step, OBJECTS, free)
        return action
    pick = one({"op": "pick", "object": 0})
    assert (pick.control, pick.target, pick.yaw, pick.step_budget) == ("pick", [0.1, 0.05, 0.02], 0.3, 150)
    assert one({"op": "place", "object": 1}).target == [0.0, -0.1, 0.06]
    assert one({"op": "place", "free": True}).target == free
    assert one({"op": "press", "object": 0}).target == [0.1, 0.05, 0.04]
    push = one({"op": "push", "object": 0, "to_object": 1})
    assert push.target == [0.1, 0.05, 0.02] and push.target_end == [0.0, -0.1, 0.03]
    assert one({"op": "push", "object": 0, "to_free": True}).target_end == free
    chunks = A.moka_actions({"op": "policy", "subgoal": "a", "chunks": 2}, OBJECTS, free)
    assert [a.subgoal_prompt for a in chunks] == ["a", "a"]
    with pytest.raises(ValueError, match=r"ids: \[0, 1\]"):
        A.moka_actions({"op": "pick", "object": 7}, OBJECTS, free)
    with pytest.raises(ValueError, match="free_place_xyz is None"):
        A.moka_actions({"op": "place", "free": True}, OBJECTS, None)


@pytest.mark.parametrize("step", [{"op": "place", "object": 0, "free": True}, {"op": "place", "free": False},
                                  {"op": "throw", "object": 0}, {"op": "pick", "object": True}, ["pick"],
                                  {"op": "push", "object": 0}, {"op": "pick", "object": 0, "yaw": 1}])
def test_moka_rejects(step):
    with pytest.raises(ValueError):
        A.moka_actions(step, OBJECTS, [0.1, 0.2, 0.0])


def test_parse_reply_prefers_a_json_block_then_the_first_object():
    assert A.parse_reply('x ```json\n{"a": 1}\n``` {"b": 2}') == {"a": 1}
    assert A.parse_reply('```json\nnot json\n```\nso {"b": 2} and {"c": 3}') == {"b": 2}
    assert A.parse_reply('```\n{"d": 4}\n```') == {"d": 4}
    for text in ("```json\n[1, 2]\n```", "no json", None):
        with pytest.raises(ValueError):
            A.parse_reply(text)


def test_extract_code_takes_the_longest_python_block():
    assert A.extract_code("```python\nx = 1\n```\n```python\nlonger = 2\n```") == "longer = 2\n"
    assert A.extract_code("no code") is None


def test_describe_and_compact_execution():
    [policy] = A.to_actions({"tool": "policy", "subgoal": "a", "stop_when": {"ee_z_above": 0.1234}})
    assert A.describe(policy) == {"tool": "policy", "subgoal": "a", "stop_when": {"ee_z_above": 0.123}}
    [move] = A.to_actions({"tool": "move", "target": [0.12345, 0, 0.2]})
    assert A.describe(move) == {"tool": "move", "target": [0.123, 0.0, 0.2], "step_budget": 150}
    press = C.ExecutionAction(control="press", target=[0.1, 0.0, 0.05], step_budget=30, subgoal_prompt="ignored")
    assert A.describe(press, program=True) == {"control": "press", "step_budget": 30, "target": [0.1, 0.0, 0.05]}
    assert A.compact_execution({"infer_count": 3, "chunk_lengths": [16], "policy_prompt": "p", "x": 0.12345}) == \
        '{"policy_prompt":"p","x":0.123}'
    long = A.compact_execution({"policy_prompt": "p" * 100}, chars=50)
    assert len(long) == 50 and long.endswith("...")


def test_scene_graph_errors_and_demo_sampling():
    vision = FakeVision()
    scene = SC.Scene(vision, KIN, PHRASES)
    graph, objects, free = scene.graph({"front_image": FRAME})
    assert graph == {"error": "the observation lacks front_depth, front_camera_intrinsic, front_camera_extrinsic"} \
        and objects == [] and free is None
    obs = OnlineEnv.observation(np.zeros(8))
    graph, objects, free = scene.graph(obs)
    assert vision.queries == [PHRASES] and len(objects) == 2 and free == [0.1, 0.2, 0.0]

    class Rejecting(FakeVision):
        def get_scene_graph(self, *args, **kwargs):
            raise ToolInputError("bad")

        def analyze_demo_video(self, *args, **kwargs):
            raise ToolInputError("bad")
    rejecting = SC.Scene(Rejecting(), KIN, PHRASES)
    assert rejecting.graph(obs) == ({"error": "ValueError: bad"}, [], None)
    assert rejecting.demo({**obs, "demo_frames": [FRAME] * 3}) == ({"error": "ValueError: bad"}, [0, 1, 2])
    assert scene.demo({**obs, "demo_frames": []}) == (None, [])
    analysis, indices = scene.demo({**obs, "demo_frames": [FRAME] * 20})
    assert indices == [0, 3, 5, 8, 11, 14, 16, 19] and SC.sample_indices(5) == [0, 1, 2, 3, 4]
    assert len(analysis["waypoints"]) == P.MAX_WAYPOINTS == 40 and analysis["waypoints_total"] == 50
    assert analysis["events"] == [{"start_frame": 0, "end_frame": 5}] and analysis["n_frames"] == 20
    with pytest.raises(ValueError):
        SC.Scene(vision, KIN, [])


def test_boxed_and_proprio():
    from PIL import Image
    assert Image.open(io.BytesIO(SC.boxed(FRAME, OBJECTS))).size == (64, 64)
    tcp, gripper = SC.Scene(FakeVision(), KIN, PHRASES).proprio(flagged(7, 0.02))
    assert len(tcp) == 3 and gripper == 0.04


def test_no_progress_uses_the_watchdog_thresholds():
    scene, zero = SC.Scene(FakeVision(), KIN, PHRASES), np.zeros(8)
    moved = zero.copy()
    moved[1] = 0.3
    assert scene.no_progress(zero, {"chunk_states": [zero, zero]}) and scene.no_progress(zero, {})
    assert not scene.no_progress(zero, {"chunk_states": [zero, moved]})
    assert not scene.no_progress(zero, {"chunk_states": [flagged(7, 0.002)]})
    assert scene.no_progress(zero, {"chunk_states": [flagged(7, 0.001)]})


def test_watched_vision_counts_empty_perception_calls():
    vision = FakeVision()
    watched = C.WatchedVision(vision)
    assert watched.detect(FRAME, "cube") == [] and watched.get_scene_graph(FRAME, DEPTH, K, E, ["cube"])["objects"]
    vision.objects = []
    watched.get_scene_graph(FRAME, DEPTH, K, E, ["cube"])
    assert watched.empty == ["detect", "get_scene_graph"] and watched.analyze_demo_video([FRAME])["n_frames"] == 1


# --- pddl_online_tracker.py (in process) ------------------------------------------------------------------------

def pddl_online(tmp_path, program=None, flags=()):
    t = make(tmp_path, "pddl_online", program or pddl_program())
    t.set_task("g", initial_obs={"robot_state": state(*flags)})
    return t


@pytest.mark.parametrize("steps", [[(), (4,), (4, 5)], [()] * 6, [(), (), (), (4,), ()]])
def test_pddl_online_without_corrections_is_the_e5_interpreter(tmp_path, steps):
    e5, e5_actions = run(tmp_path, "pddl", pddl_program(), steps)
    e6, e6_actions = run(tmp_path, "pddl_online", pddl_program(), steps)
    assert subgoals(e6_actions) == subgoals(e5_actions) and e6.get_context_summary() == e5.get_context_summary()
    assert (e6.penalty, e6.stalls, e6.program.stalled) == (e5.penalty, e5.stalls, e5.program.stalled)


def test_pddl_online_domain(tmp_path):
    assert pddl_online(tmp_path).online_hook({"op": "domain"}) == {
        "goal": ["lifted"], "vocabulary": ["holding", "lifted"],
        "operators": [{"name": o["name"], "pre": o["pre"], "add": o["add"], "del": o["del"]} for o in OPERATORS]}


def test_pddl_online_correction_adds_until_own_s_changes(tmp_path):
    t = pddl_online(tmp_path)
    info = t.online_hook({"op": "correct", "true": ["holding"]})
    assert (info["own"], info["effective"], info["next"]) == ([], ["holding"], "lift")
    assert info["correction"] == {"add": ["holding"], "remove": []}
    assert t.get_action().subgoal_prompt == "b"
    assert "(own S []; corrected: added ['holding'], removed [])" in t.get_context_summary()
    t.update_step(1, None, {"robot_state": state()})
    assert t.get_action().subgoal_prompt == "b" and t.correction is not None
    t.update_step(2, None, {"robot_state": state(4)})
    # Own S now equals the corrected S: the correction goes, S stays, so the third lift chunk is a stall.
    action = t.get_action()
    assert t.correction is None and t.corrections == 1 and t.state == {"holding"}
    assert action.subgoal_prompt == "c" and t.stalls == 1 and t.penalty == {"lift": 100.0}


def test_pddl_online_correction_removes_until_own_s_changes(tmp_path):
    t = pddl_online(tmp_path, flags=(4,))
    assert t.online_hook({"op": "correct", "true": []})["correction"] == {"add": [], "remove": ["holding"]}
    assert t.get_action().subgoal_prompt == "a"
    t.update_step(1, None, {"robot_state": state(4)})
    assert t.get_action().subgoal_prompt == "a"
    t.update_step(2, None, {"robot_state": state(4, 5)})
    assert t.get_action().subgoal_prompt is None and t.correction is None


def test_pddl_online_correction_keeps_predicates_outside_the_vocabulary(tmp_path):
    predicates = '        return ["extra"] + [n for n, i in (("holding", 4), ("lifted", 5)) if ctx["robot_state"][i] > 0]\n'
    t = pddl_online(tmp_path, pddl_program(predicates=predicates))
    info = t.online_hook({"op": "correct", "true": ["bogus", "lifted"]})
    assert (info["effective"], info["next"]) == (["extra", "lifted"], None)
    assert info["correction"] == {"add": ["lifted"], "remove": []}


def test_pddl_online_reports_a_coming_stall_and_a_correction_clears_the_run(tmp_path):
    t = pddl_online(tmp_path)
    assert t.get_action().subgoal_prompt == "a"
    t.update_step(1, None, {"robot_state": state()})
    assert t.get_action().subgoal_prompt == "a"
    t.update_step(2, None, {"robot_state": state()})
    info = t.online_hook({"op": "predicates"})
    assert (info["would_stall"], info["next"], info["operator"], info["run"]) == (True, "grasp", "grasp", 2)
    info = t.online_hook({"op": "correct", "true": ["holding"]})
    assert (info["would_stall"], info["next"], info["run"]) == (False, "lift", 0)
    assert t.get_action().subgoal_prompt == "b" and t.stalls == 0 and t.penalty == {}


def test_pddl_online_rejects_bad_requests(tmp_path):
    t = pddl_online(tmp_path)
    with pytest.raises(ValueError, match="unknown online_hook op"):
        t.online_hook({"op": "bogus"})
    with pytest.raises(ValueError):
        t.online_hook({"op": "correct", "true": "holding"})


def test_pddl_online_computes_s_once_per_observation(tmp_path):
    program = pddl_program(predicates="        CALLS.append(1)\n" + PREDICATES, body="\nCALLS = []\n")
    t = pddl_online(tmp_path, program)
    calls = t.program.get_predicates.__globals__["CALLS"]
    t.online_hook({"op": "predicates"})
    assert len(calls) == 1
    t.get_action()
    assert len(calls) == 1
    t.update_step(1, None, {"robot_state": state()})
    t.get_action()
    assert len(calls) == 2


# --- action arms ------------------------------------------------------------------------------------------------

def test_fulltool_decisions_reasks_memory_queries_and_demo(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "R3_MAX_DECISIONS", 2)
    replies = ["no json here",
               block({"action": {"tool": "move", "target": [0.1, 0, 0.2]}, "memory": "m1", "queries": ["red cube"]}),
               '{"action": {"tool": "policy", "subgoal": "pick up the cube", "chunks": 2}}']
    ctrl, llm, vision = controller("R3-Online-FullTool", replies)
    env = OnlineEnv(success_at=5)
    result = episode(ctrl, env, tmp_path)
    assert result["status"] == "success" and controls(env) == ["move"] + ["policy"] * 4
    assert prompts(env) == [None, "pick up the cube", "pick up the cube", None, None]
    assert env.actions[0].step_budget == 150 and env.actions[0].target == [0.1, 0.0, 0.2]
    assert tags(ctrl) == ["decision1", "decision1_reask1", "decision2"]
    assert [c["images"] for c in ctrl.calls] == [11, 0, 3] and vision.queries == [PHRASES, ["red cube"]]
    first, reask, second = sent(ctrl)
    assert "Decision 1 of at most 2" in first and P.NO_RESULTS in first
    assert '"waypoints_total":50' in first and '"trajectory"' not in first
    assert P.fill(P.DEMO_IMAGES, n=8, total=20, indices="0, 3, 5, 8, 11, 14, 16, 19") in first
    assert reask.startswith("Your reply could not be used: the reply contains no JSON object")
    assert "Your note from your previous decision: m1" in second and "waypoints_total" not in second
    assert '- {"tool":"move","target":[0.1,0.0,0.2],"step_budget":150}: 150 steps' in second
    static = llm.asked[0]["contents"][0].parts[0].text
    assert static == ctrl.static and llm.asked[0]["system"] == P.ACTION_SYSTEM
    assert all(s in static for s in ("FACTS", "TOOLS-FULL", "PERC", "UPSTREAM-PROMPT", "DIGEST-TEXT", "gdino"))
    assert "step_budget too (150)" in static and len(llm.asked[0]["contents"][0].parts) == 2 + 11
    assert not any(P.FIELD.search(text) for text in [static, *sent(ctrl)])
    assert result["online"]["counts"] == {"model_calls": 3, "unusable_reply": 1}
    [transcript] = (tmp_path / "art").glob("*/online/transcript.json")
    assert [c["tag"] for c in json.loads(transcript.read_text())["calls"]] == tags(ctrl)


def test_fulltool_failed_decision_runs_the_policy_on_none(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "R3_MAX_DECISIONS", 1)
    ctrl, _, _ = controller("R3-Online-FullTool", ["a", "b", "c"])
    env = OnlineEnv(success_at=2)
    episode(ctrl, env, tmp_path)
    assert tags(ctrl) == ["decision1", "decision1_reask1", "decision1_reask2"] and prompts(env) == [None, None]
    assert events(ctrl) == ["unusable_reply"] * 3 + ["decision_failed"]


def test_stop_when_drops_the_rest_of_the_group(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "R3_MAX_DECISIONS", 1)
    reply = block({"action": {"tool": "policy", "subgoal": "grasp", "chunks": 3, "stop_when": {"is_grasping": True}}})
    ctrl, _, _ = controller("R3-Online-FullTool", [reply])
    env = OnlineEnv(success_at=3, executions={1: {"policy_prompt": "grasp", "stopped_early": True}})
    episode(ctrl, env, tmp_path)
    assert prompts(env) == ["grasp", None, None]
    ctrl, _, _ = controller("R3-Online-FullTool", [reply])
    env = OnlineEnv(success_at=3)
    episode(ctrl, env, tmp_path)
    assert prompts(env) == ["grasp"] * 3


def test_sketch_plans_once(tmp_path):
    replies = [block({"plan": [{"tool": "policy"}, {"tool": "fly"}]}),
               block({"plan": [{"tool": "policy", "subgoal": "a", "chunks": 2}, {"tool": "press", "target": [0.1, 0, 0.05]}]})]
    ctrl, _, _ = controller("R1-Ep-Sketch", replies)
    env = OnlineEnv(success_at=4)
    episode(ctrl, env, tmp_path)
    assert tags(ctrl) == ["plan", "plan_reask1"] and controls(env) == ["policy", "policy", "press", "policy"]
    assert prompts(env) == ["a", "a", None, None]
    assert sent(ctrl)[1].startswith('Your reply could not be used: plan[1]: an action must be a JSON object')


def test_moka_turns_object_steps_into_motions(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MOKA_MAX_CALLS", 1)
    replies = [block({"steps": [{"op": "pick", "object": 7}]}),
               block({"steps": [{"op": "pick", "object": 0}, {"op": "place", "free": True}], "memory": "placed"})]
    ctrl, _, _ = controller("R2-Online-MOKA", replies)
    env = OnlineEnv(success_at=3)
    episode(ctrl, env, tmp_path)
    assert "steps[0]: object must be the id" in sent(ctrl)[1] and "ids: [0, 1]" in sent(ctrl)[1]
    pick, place, release = env.actions
    assert (pick.control, pick.target, pick.yaw) == ("pick", [0.1, 0.05, 0.02], 0.3)
    assert (place.control, place.target) == ("place", [0.1, 0.2, 0.0])
    assert (release.control, release.subgoal_prompt) == ("policy", None)
    assert "MOKA" not in ctrl.static and "Steps. You do not give coordinates" in ctrl.static


# --- code arms --------------------------------------------------------------------------------------------------

def test_code_arm_repairs_a_failed_check_then_runs_the_program(tmp_path):
    ctrl, llm, _ = controller("R1-Ep-Code", [code("class Prog:\n    pass\n"), code(coro("reach", "lift"))])
    env = OnlineEnv(success_at=3)
    result = episode(ctrl, env, tmp_path)
    assert result["status"] == "success" and prompts(env) == ["reach", "lift", None]
    assert tags(ctrl) == ["program_0", "program_1"] and [c["images"] for c in ctrl.calls] == [13, 0]
    parts = llm.asked[0]["contents"][0].parts
    assert len(parts) == 15 and parts[0].text == "REQ-CORO" and parts[3].text.endswith(S.GRAPH_LAST_LINE)
    assert parts[3].text.startswith(P.LIVE_INTRO) and llm.asked[0]["system"] == "SYS-CODE"
    error = P.fill(P.CHECK_STRUCTURE, findings="define class Program once, at module level")
    assert sent(ctrl)[1] == S.REPAIR.format(error=error, filename="program.py")
    assert [(e["tag"], e["passed"]) for e in ctrl.events if e["event"] == "check"] == \
        [("program_0", False), ("program_1", True)]


def test_code_arm_program_error_ends_the_episode(tmp_path):
    ctrl, _, _ = controller("R1-Ep-Code", [code(coro("a1", "a2", "a3", boom=True))])
    env = OnlineEnv(success_at=10, states={1: flagged(4)})
    result = episode(ctrl, env, tmp_path)
    assert result["status"] == "failure" and len(env.actions) == 1
    assert result["termination_reason"] == "online_program_error: ValueError: RuntimeError: boom"
    assert events(ctrl) == ["program_error"]


@pytest.mark.parametrize("arm, request_text", [("R1-Ep-Code", "REQ-CORO"), ("R1-Ep-ReKep", "REQ-REKEP")])
def test_code_arm_without_code_runs_the_policy_on_none(tmp_path, arm, request_text):
    ctrl, llm, _ = controller(arm, ["no code"] * 3)
    env = OnlineEnv(success_at=2)
    episode(ctrl, env, tmp_path)
    assert prompts(env) == [None, None] and events(ctrl) == ["no_program"]
    assert tags(ctrl) == ["program_0", "program_1", "program_2"] and sent(ctrl)[1:] == [P.NO_CODE] * 2
    assert llm.asked[0]["contents"][0].parts[0].text == request_text


def test_repl_turns_end_on_return_and_raise(tmp_path):
    replies = [code(coro("a1", "a2")), code(coro("b1", "b2", boom=True))] + ["no code"] * 3
    ctrl, _, _ = controller("R2-REPL-CaPX", replies)
    env = OnlineEnv(success_at=5, states={3: flagged(4)})
    episode(ctrl, env, tmp_path)
    assert prompts(env) == ["a1", "a2", "b1", None, None]
    assert tags(ctrl) == ["turn1_0", "turn2_0", "turn3_0", "turn3_1", "turn3_2"]
    assert [c["images"] for c in ctrl.calls] == [13, 3, 3, 0, 0]
    assert events(ctrl) == ["turn_end", "turn_end", "no_program"]
    first, second, third = sent(ctrl)[:3]
    assert first.startswith(P.fill(P.REPL_TURNS, max_actions=40, max_turns=5)) and P.REPL_INTRO in first
    assert second.startswith("Turn 1 ended: run() returned.")
    assert "Interpreter summary at the end of the turn: run() finished; 2 actions yielded" in second
    assert '"subgoal_prompt":"a1"' in second and '"subgoal_prompt":"a2"' in second
    assert "3 more turns remain after the next one." in second and "Write program.py for turn 2" in second
    assert third.startswith("Turn 2 ended: the program raised ValueError: RuntimeError: boom.")
    assert f"Interpreter summary at the end of the turn: {C.NO_SUMMARY}" in third
    assert "2 more turns remain after the next one." in third


# --- frozen-program arms ------------------------------------------------------------------------------------------

def test_pddl_arm_corrects_s_and_keeps_it_on_an_unusable_reply(tmp_path):
    entry = package(tmp_path, "pddl_online", pddl_program())
    ctrl, llm, _ = controller("R2-Online-PDDL", [block({"true": ["holding", "bogus"]}), "not sure"], module=entry)
    env = OnlineEnv(success_at=4)
    result = episode(ctrl, env, tmp_path)
    assert prompts(env) == ["b", "b", "c", "c"] and tags(ctrl) == ["pddl1", "pddl2"]
    assert events(ctrl) == ["pddl_correction", "unusable_reply", "pddl_unchanged"]
    [correction] = [e for e in ctrl.events if e["event"] == "pddl_correction"]
    assert correction["listed"] == ["holding"] and correction["correction"] == {"add": ["holding"], "remove": []}
    first, second = sent(ctrl)
    assert "Why you are asked now: the episode starts" in first
    assert 'Vocabulary (every predicate in GOAL and the operators): ["holding","lifted"]' in first
    assert P.fill(P.PDDL_STALLED, name="lift", run=2) in second and 'Your previous answer: ["holding"]' in second
    assert "The program's own S: []" in second and 'S the planner uses now: ["holding"]' in second
    assert llm.asked[0]["system"] == P.PDDL_SYSTEM and "TOOLS-PRIM" in ctrl.static
    assert "Actions. An action is a JSON object" not in ctrl.static
    assert result["code_hash"] is not None and result["history"][3]["state_before"].endswith("; 2 model answers")


def test_pddl_arm_on_a_fallback_never_asks(tmp_path):
    entry = write_package(tmp_path / "fallback", {"tracker.py": S.FALLBACK})
    ctrl, llm, _ = controller("R2-Online-PDDL", [], module=entry)
    env = OnlineEnv(success_at=2)
    assert episode(ctrl, env, tmp_path)["status"] == "success"
    assert prompts(env) == [None, None] and llm.asked == [] and not ctrl.consulting


def test_hybrid_guard_overrides_at_the_start_and_continues_on_a_stall(tmp_path):
    entry = package(tmp_path, "tr", tr_program())
    replies = [block({"decision": "override", "actions": [{"tool": "move", "target": [0.1, 0, 0.2]}]}),
               block({"decision": "continue"})]
    ctrl, llm, _ = controller("R2-Hybrid-Guard", replies, module=entry, program_vision=FakeVision())
    env = OnlineEnv(success_at=5)
    result = episode(ctrl, env, tmp_path)
    assert controls(env) == ["move"] + ["policy"] * 4 and prompts(env) == [None, "d", "d", "d", "d"]
    assert tags(ctrl) == ["guard1", "guard2"]
    guards = [e for e in ctrl.events if e["event"] == "guard"]
    assert [(g["trigger"], g["decision"]) for g in guards] == [(P.HYBRID_START, "override"), (P.HYBRID_STALL, "continue")]
    first = sent(ctrl)[0]
    assert 'The program\'s next action: {"control":"policy","subgoal_prompt":"d","step_budget":16}' in first
    assert "Interpreter summary: rule approach (1 in a row); 0 rule timeouts" in first
    assert llm.asked[0]["system"] == P.HYBRID_SYSTEM and "TOOLS-MACRO" in ctrl.static and "TOOLS-FULL" not in ctrl.static
    assert result["code_hash"] is not None and result["history"][1]["state_before"].endswith("; 1 model answers")


def test_hybrid_guard_is_asked_after_an_empty_perception_call(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "HYBRID_MAX_CALLS", 1)
    program = tr_program().replace("    def update_beliefs(self, ctx):\n        pass",
                                   '    def update_beliefs(self, ctx):\n'
                                   '        self.found = ctx["vision_tool"].detect(ctx["front_image"], "cube")')
    entry = package(tmp_path, "tr", program)
    program_vision = FakeVision()
    ctrl, _, _ = controller("R2-Hybrid-Guard", [block({"decision": "continue"})], module=entry,
                            program_vision=program_vision)
    env = OnlineEnv(success_at=2, demo=False)
    episode(ctrl, env, tmp_path)
    assert tags(ctrl) == ["guard1"] and prompts(env) == ["d", "d"] and program_vision.detects == 2
    assert "Why you are asked now: " + P.fill(P.HYBRID_EMPTY, calls="detect") in sent(ctrl)[0]
    assert P.NO_DEMO in sent(ctrl)[0]


# --- runner and registry ----------------------------------------------------------------------------------------

def test_model_infrastructure_error_reruns_the_episode(tmp_path):
    class Failing(FakeLLM):
        def ask(self, contents, system, tag):
            raise InfrastructureError("Online model call failed (m) after 8 attempts: 429")
    ctrl = C.make_controller("R3-Online-FullTool", Failing([]), FakeVision(), CONTEXT, PHRASES, CAPS)
    result = episode(ctrl, OnlineEnv(success_at=1), tmp_path)
    assert result["status"] == "infrastructure_error" and result["online"]["arm"] == "R3-Online-FullTool"


def test_runner_online_mode_needs_a_controller_and_no_module():
    ctrl, _, _ = controller("R3-Online-FullTool", [])
    with pytest.raises(ValueError, match="online_controller"):
        AVOHarnessRunner(env_tool=OnlineEnv(1), runtime_mode="online")
    with pytest.raises(ValueError, match="without a runner tracker module"):
        AVOHarnessRunner(env_tool=OnlineEnv(1), runtime_mode="online", online_controller=ctrl, module_path="x.py")


def test_registry_and_make_controller_errors():
    assert set(C.CLASSES) == set(ARMS) and set(ADAPTERS) == set(FROZEN_ARMS) <= set(ARMS)
    args = (FakeLLM([]), FakeVision(), CONTEXT, PHRASES, CAPS)
    with pytest.raises(ValueError, match="arm must be one of"):
        C.make_controller("R9", *args)
    with pytest.raises(ValueError, match="needs frozen module"):
        C.make_controller("R2-Online-PDDL", *args)
    with pytest.raises(ValueError, match="takes no frozen module"):
        C.make_controller("R3-Online-FullTool", *args, module="tracker.py")
    ctrl, _, _ = controller("R3-Online-FullTool", [])
    with pytest.raises(ValueError, match="built for BinFill"):
        ctrl.start_episode("StopCube", 0, 7)


def test_e6full_is_e5wd_fixb_plus_macros():
    def config(name):
        return json.loads((ROOT / f"avo_vla/config/policy_symbolic_grounded_{name}.json").read_text())
    assert config("e6full") == {**config("e5wd_fixb"), "macros": True}


# --- main.py ----------------------------------------------------------------------------------------------------

ONLINE = ["--dataset", "test", "--runtime_mode", "online", "--online_arm", "R3-Online-FullTool", "--online_model", "m",
          "--online_context", "c", "--online_phrases", "p", "--no_vision", "--fm_url", "http://fm",
          "--fm_tools", ",".join(M.FM_TOOLS)]


def without(flag, argv=ONLINE):
    i = argv.index(flag)
    return argv[:i] + argv[i + (1 if flag == "--no_vision" else 2):]


def test_parse_args_accepts_an_online_eval():
    args = M.parse_args(ONLINE + ["--online_thinking", "high"])
    assert (args.online_arm, args.online_model, args.online_thinking, args.online_timeout) == \
        ("R3-Online-FullTool", "m", "high", 600)


@pytest.mark.parametrize("argv, message", [
    (without("--online_arm"), "together with --online_arm"),
    (without("--runtime_mode"), "together with --online_arm"),
    (without("--no_vision"), "with --no_vision"),
    (ONLINE + ["--oracle"], "non-oracle evals"),
    (without("--online_model"), "needs --online_model"),
    (ONLINE + ["--online_timeout", "0"], "positive --online_timeout"),
    (ONLINE + ["--source_knowledge", "x"], "through --module_path only"),
    (["--dataset", "test", "--online_model", "m"], "need --runtime_mode online")])
def test_parse_args_refuses(argv, message, capsys):
    with pytest.raises(SystemExit):
        M.parse_args(argv)
    assert message in capsys.readouterr().err


def online_args(tmp_path, arm="R3-Online-FullTool", adapter="policy_symbolic_grounded_e6full.json",
                tools=",".join(M.FM_TOOLS)):
    (tmp_path / "BinFill.json").write_text("{}")
    (tmp_path / "phrases.json").write_text("{}")
    return Namespace(online_arm=arm, adapter_config=str(ROOT / "avo_vla/config" / adapter), fm_tools=tools,
                     online_model="m", online_thinking="high", online_timeout=600, online_context=str(tmp_path),
                     online_phrases=str(tmp_path / "phrases.json"))


def test_check_online_accepts_the_registered_configurations(tmp_path):
    config = M.check_online(online_args(tmp_path), ["BinFill"], None)
    assert (config["arm"], config["model"], config["thinking"], config["timeout"]) == ("R3-Online-FullTool", "m", "high", 600)
    assert len(config["files"]) == 4 and str((tmp_path / "BinFill.json").resolve()) in config["files"]
    hybrid = online_args(tmp_path, "R2-Hybrid-Guard", "policy_symbolic_grounded_e5macro.json", "track,detect")
    assert M.check_online(hybrid, ["BinFill"], "tracker.py")["arm"] == "R2-Hybrid-Guard"
    pddl = online_args(tmp_path, "R2-Online-PDDL", "policy_symbolic_grounded_e2a.json", "detect,track")
    assert M.check_online(pddl, ["BinFill"], "tracker.py")["arm"] == "R2-Online-PDDL"


@pytest.mark.parametrize("kw, tasks, module, message", [
    ({}, ["BinFill", "StopCube"], None, "one task"),
    ({}, ["BinFill"], "tracker.py", "takes no --module_path"),
    ({"arm": "R2-Hybrid-Guard", "adapter": "policy_symbolic_grounded_e5macro.json", "tools": "detect,track"},
     ["BinFill"], None, "needs --module_path"),
    ({"adapter": "policy_symbolic_grounded_e5wd_fixb.json"}, ["BinFill"], None, "--adapter_config"),
    ({"arm": "R2-Online-PDDL", "tools": "detect,track"}, ["BinFill"], "tracker.py", "--adapter_config"),
    ({"tools": "detect,track"}, ["BinFill"], None, "--fm_tools"),
    ({"arm": "R2-Hybrid-Guard", "adapter": "policy_symbolic_grounded_e5macro.json"}, ["BinFill"], "tracker.py",
     "--fm_tools")])
def test_check_online_refuses(tmp_path, kw, tasks, module, message):
    with pytest.raises(ValueError, match=message):
        M.check_online(online_args(tmp_path, **kw), tasks, module)


def test_build_controller_checks_the_context_phrases_and_fm_server(tmp_path, monkeypatch):
    (tmp_path / "BinFill.json").write_text(json.dumps(CONTEXT))
    (tmp_path / "phrases.json").write_text(json.dumps({"BinFill": PHRASES}))
    (tmp_path / "other.json").write_text(json.dumps({"StopCube": PHRASES}))
    served = {"config": dict(FM_SERVER)}

    class FakeFM(FakeVision):
        def __init__(self, url, timeout=None, tools=None):
            super().__init__()
            self.url, self.tools, self.config = url, tools, served["config"]
    monkeypatch.setattr("avo_vla.tools.fm_tools.FMVision", FakeFM)
    monkeypatch.setattr(L, "OnlineLLM", lambda model, thinking, timeout: FakeLLM([]))
    args = Namespace(online_context=str(tmp_path), online_phrases=str(tmp_path / "phrases.json"), online_model="m",
                     online_thinking=None, online_timeout=600, fm_url="http://fm", request_timeout=120,
                     online_arm="R3-Online-FullTool")
    adapter = SimpleNamespace(describe=lambda: CAPS)
    ctrl = M.build_controller(args, "BinFill", adapter, "program vision", None)
    assert isinstance(ctrl, C.FullToolArm) and ctrl.vision.tools == list(M.FM_TOOLS) and ctrl.caps == CAPS
    assert ctrl.program_vision == "program vision" and ctrl.scene.phrases == PHRASES
    with pytest.raises(ValueError, match="do not cover BinFill"):
        M.build_controller(Namespace(**{**vars(args), "online_phrases": str(tmp_path / "other.json")}),
                           "BinFill", adapter, None, None)
    served["config"] = {**FM_SERVER, "default_threshold": 0.3}
    with pytest.raises(ValueError, match="The FM server reports"):
        M.build_controller(args, "BinFill", adapter, None, None)


# --- OnlineLLM --------------------------------------------------------------------------------------------------

class FakeClient:
    def __init__(self, outcomes):
        self.outcomes, self.configs, self.models = list(outcomes), [], self

    def generate_content(self, model, contents, config):
        self.configs.append(config)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class Status(Exception):
    def __init__(self, code):
        super().__init__(f"status {code}")
        self.code = code


def response(text, tokens=(10, 5, 2)):
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(content="CONTENT")],
                           usage_metadata=SimpleNamespace(**dict(zip(L.TOKEN_KEYS, tokens))))


def test_online_llm_retries_an_empty_reply_and_records_the_call():
    sleeps = []
    llm = L.OnlineLLM("m", "high", client=FakeClient([response(""), response("ok")]), sleep=sleeps.append)
    assert llm.ask([L.user(["hi"])], "SYS", "t") == ("ok", "CONTENT")
    config = llm.client.configs[0]
    assert config.system_instruction == "SYS" and "high" in str(config.thinking_config.thinking_level).lower()
    assert len(sleeps) == 1 and llm.calls[0]["attempts"] == 2
    assert llm.calls[0]["tokens"] == dict(zip(L.TOKEN_KEYS, (10, 5, 2)))
    stats = llm.stats()
    assert (stats["n_calls"], stats["input_tokens"], stats["output_tokens"], stats["thought_tokens"],
            stats["api_attempts"]) == (1, 10, 5, 2, 2)
    llm.reset()
    assert llm.stats()["n_calls"] == 0


def test_online_llm_without_thinking_leaves_the_model_default():
    llm = L.OnlineLLM("m", None, client=FakeClient([response("ok")]), sleep=lambda s: None)
    llm.ask([L.user(["hi"])], "SYS", "t")
    assert llm.client.configs[0].thinking_config is None


def test_online_llm_raises_infrastructure_errors():
    llm = L.OnlineLLM("m", None, attempts=3, client=FakeClient([Status(429)] * 3), sleep=lambda s: None)
    with pytest.raises(InfrastructureError, match="after 3 attempts"):
        llm.ask([L.user(["hi"])], "SYS", "t")
    client = FakeClient([Status(400), response("never")])
    llm = L.OnlineLLM("m", None, client=client, sleep=lambda s: None)
    with pytest.raises(InfrastructureError, match="status 400"):
        llm.ask([L.user(["hi"])], "SYS", "t")
    assert len(client.outcomes) == 1 and "error" in llm.calls[-1] and llm.stats()["n_calls"] == 0


# --- avo_vla/online/build_context.py ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bc():
    spec = importlib.util.spec_from_file_location("e6_build_context", ROOT / "avo_vla/online/build_context.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("structure", ["coro", "rekep"])
def test_code_request_is_the_e5_request_without_the_probe_ask_and_the_replay(bc, structure):
    goals = ["put one red cube into the bin"]
    text, base = bc.code_request("BinFill", DIGEST, goals, FM_SERVER, structure)
    e5 = S.build_request("BinFill", DIGEST, goals, "fm-probe", FM_SERVER, primitives=True, structure=structure)
    assert base == bc.sha(e5) and S.PROBE_ASK not in text and "replay" not in text.lower()
    assert S.X_TRACKERS[structure].read_text().strip() in text
    assert (S.macro_base_tracker().strip() in text) == (structure == "coro")


def test_pieces_fill_the_facts_goals_and_digest(bc):
    facts, digest = bc.pieces("BinFill", DIGEST, ["put one red cube into the bin"])
    assert "press the button at <70, 80>" in facts and "put one red cube into the bin" in facts
    assert bc.FRAMES not in digest and digest.endswith(bc.render(DIGEST))


def test_write_new_and_tasks_of(bc, tmp_path):
    bc.write_new(tmp_path / "a" / "x.json", b"1")
    bc.write_new(tmp_path / "a" / "x.json", b"1")
    with pytest.raises(SystemExit):
        bc.write_new(tmp_path / "a" / "x.json", b"2")
    assert bc.tasks_of({"PatternLock": 1, "BinFill": 2, "RouteStick": 3}) == ["BinFill"]


def test_e5_requests_reads_the_third_draw_of_a_fallback(bc, tmp_path):
    for name, record in (("TWd_a", {"status": "ok", "request_sha256": "r1"}),
                         ("TWd_a_k2", {"status": "synthesis_failed", "draw3_request_sha256": "r2"}),
                         ("TR_a", {"status": "ok", "request_sha256": "r3"})):
        (tmp_path / name / "BinFill").mkdir(parents=True)
        (tmp_path / name / "BinFill" / "synthesis.json").write_text(json.dumps(record))
    assert bc.e5_requests(tmp_path, "TWd", "BinFill") == {"r1", "r2"}
    with pytest.raises(SystemExit, match="no e5 TWd package of StopCube"):
        bc.e5_requests(tmp_path, "TWd", "StopCube")


def test_bases_swap_the_pddl_interpreter_and_copy_fallbacks(bc, tmp_path):
    pkgs, out, digest = tmp_path / "pkgs", tmp_path / "out", tmp_path / "digest.json"
    digest.write_text(json.dumps({"BinFill": [], "StopCube": [], "PatternLock": []}))
    programs = {"pddl": pddl_program(), "tr": tr_program()}
    for cell, structure in (("PDDL", "pddl"), ("TR", "tr")):
        for task, ok in (("BinFill", True), ("StopCube", False)):
            files = ({"tracker.py": S.X_TRACKERS[structure].read_text(), "program.py": programs[structure],
                      "kinematics.py": FAKE_KINEMATICS, "camera.py": S.CAMERA.read_text()}
                     if ok else {"tracker.py": S.FALLBACK})
            write_package(pkgs / f"{cell}_tag" / task, files)
            (pkgs / f"{cell}_tag" / task / "synthesis.json").write_text(json.dumps(
                {"status": "ok" if ok else "synthesis_failed", "package_hash": package_hash(files)}))
    args = Namespace(digest=str(digest), tag="tag", pkgs=str(pkgs), out=str(out))
    bc.build_bases(args)
    files = read_package(out / "PDDLon_tag/BinFill/tracker.py")[0]
    assert files["tracker.py"] == bc.PDDL_ONLINE.read_text() and files["program.py"] == programs["pddl"]
    assert read_package(out / "TRbase_tag/BinFill/tracker.py")[0]["tracker.py"] == S.X_TRACKERS["tr"].read_text()
    for name in ("PDDLon_tag", "TRbase_tag"):
        assert read_package(out / name / "StopCube/tracker.py")[0] == {"tracker.py": S.FALLBACK}
        manifest = json.loads((out / name / "manifest.json").read_text())
        assert sorted(manifest) == ["BinFill", "StopCube"]
        assert manifest["BinFill"]["consults_model"] and not manifest["StopCube"]["consults_model"]
    bc.build_bases(args)  # the same packages again: nothing changes
    record = pkgs / "TR_tag/BinFill/synthesis.json"
    record.write_text(json.dumps({**json.loads(record.read_text()), "status": "synthesis_failed"}))
    with pytest.raises(SystemExit, match="neither"):
        bc.build_bases(args)

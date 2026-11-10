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

"""Offline tests for the direct-action interfaces (plan arms I1, I4, I5)."""
from types import SimpleNamespace

import numpy as np
import pytest

from avo_vla.harness import interfaces as itf
from avo_vla.harness.contracts import InfrastructureError

FRAME = np.zeros((32, 32, 3), dtype=np.uint8)
OPTIONS = [{"label": "a", "action": "pick up the cube", "need_parameter": True},
           {"label": "b", "action": "press the button", "need_parameter": False}]


def reply(text):
    from google.genai import types
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]))],
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=5))


class FakeClient:
    def __init__(self, *script):
        self.script, self.requests = list(script), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append({"contents": list(contents), "config": config})
        return reply(self.script.pop(0))


def agent(client, interface, **kwargs):
    return itf.DirectActionAgent(client, "gemini-test", interface, sleep=lambda s: None, **kwargs)


# Parsers.

def test_extract_json_fenced_bare_and_junk():
    assert itf.extract_json('```json\n{"choice": "a"}\n```') == {"choice": "a"}
    assert itf.extract_json('I pick {"choice": "b"} now') == {"choice": "b"}
    assert itf.extract_json("no json") is None
    assert itf.extract_json("[1, 2]") is None


def test_multi_choice_scales_point_and_checks_label():
    ctx = {"options": OPTIONS}
    assert itf.parse_multi_choice('{"choice": "A", "point": [500, 1000]}', ctx) == {"choice": "a", "point": [128, 255]}
    assert itf.parse_multi_choice('{"choice": "b"}', ctx) == {"choice": "b"}
    assert itf.parse_multi_choice('{"choice": "a"}', ctx) is None  # needs a point
    assert itf.parse_multi_choice('{"choice": "a", "point": [1200, 3]}', ctx) is None
    assert itf.parse_multi_choice('{"choice": "z"}', ctx) is None


def test_pose_parsers_validate_shape_and_snap_gripper():
    ctx = {"has_gripper": True, "max_poses": 2}
    pose = itf.parse_waypoint('{"pose": [0.1, 0, 0.2, 3.14, 0, 0, 0.3]}', ctx)
    assert pose.tolist() == [0.1, 0, 0.2, 3.14, 0, 0, 1.0]
    assert itf.parse_waypoint('{"pose": [0.1, 0, 0.2, 3.14, 0, 0, 0]}', ctx) is None
    assert itf.parse_waypoint('{"pose": [0.1, 0, 0.2, 3.14, 0, 0]}', ctx) is None
    assert itf.parse_waypoint('{"pose": [0.1, 0, 0.2, 3.14, 0, 0]}', {"has_gripper": False}).size == 6
    assert itf.parse_waypoint('{"pose": [NaN, 0, 0.2, 3.14, 0, 0, 1]}', ctx) is None
    chunk = itf.parse_ee_pose('{"poses": [[0, 0, 0.2, 3.1, 0, 0, -1], [0, 0, 0.19, 3.1, 0, 0, -0.5]]}', ctx)
    assert [p[6] for p in chunk] == [-1.0, -1.0]
    assert itf.parse_ee_pose('{"poses": [[0,0,0,0,0,0,1],[0,0,0,0,0,0,1],[0,0,0,0,0,0,1]]}', ctx) is None


# Agent.

def test_agent_reasks_on_bad_reply_and_logs_tokens():
    client = FakeClient('{"choice": "z"}', '{"choice": "b"}')
    a = agent(client, "multi_choice")
    a.start("ButtonUnmask", "press the button", [], FRAME)
    assert a.act({"options": OPTIONS, "eef": [0] * 6}) == {"choice": "b"}
    call = a.stats()["calls"][0]
    assert call["parse_failures"] == 1 and call["tokens"]["prompt_token_count"] == 100
    assert "b: press the button" in client.requests[0]["contents"][-1].parts[0].text
    assert a.describe()["privileged"] is True and a.describe()["leaderboard_legal"] is False


def test_agent_gives_up_after_parse_attempts():
    a = agent(FakeClient("x", "y", "z"), "waypoint")
    a.start("PickXtimes", "pick", [], FRAME)
    with pytest.raises(InfrastructureError, match="no valid action"):
        a.act({"eef": [0] * 6, "gripper_width": 0.08})


def test_system_prompt_per_interface_and_stick_tasks():
    a = agent(FakeClient(), "ee_pose", max_poses=8)
    a.start("PickXtimes", "pick the cube", [], FRAME)
    assert "1 to 8" in a.system_prompt and '"poses"' in a.system_prompt and "gripper" in a.system_prompt
    a.start("RouteStick", "trace the route", [], FRAME)
    assert "no gripper" in a.system_prompt and "[x, y, z, roll, pitch, yaw]" in a.system_prompt
    w = agent(FakeClient(), "waypoint")
    w.start("PickXtimes", "pick the cube", [], FRAME)
    assert "{pose_format}" not in w.system_prompt and "gripper 1 = open" in w.system_prompt


def test_parse_locate_scales_and_bounds_points():
    ctx = {"locate_points": 2}
    req = itf.parse_locate('{"locate": [[500, 1000], [0, 250]]}', ctx)
    assert req.pixels == [(128, 255), (0, 64)] and req.normalized == [[500.0, 1000.0], [0.0, 250.0]]
    assert itf.parse_locate('{"locate": [[1, 1], [2, 2], [3, 3]]}', ctx) is None
    assert itf.parse_locate('{"locate": [[1001, 1]]}', ctx) is None
    assert itf.parse_locate('{"locate": []}', ctx) is None


def test_agent_locate_rounds_then_action():
    pose = '{"pose": [0, 0, 0.1, 3.1, 0, 0, 1]}'
    client = FakeClient('{"locate": [[500, 500]]}', '{"locate": [[0, 0], [10, 10]]}', '{"locate": [[1, 1]]}', pose)
    asked = []

    def locate(pixels):
        asked.append(pixels)
        return [[0.1, 0.2, 0.0]] + [None] * (len(pixels) - 1)

    a = agent(client, "waypoint", locate_rounds=2)
    a.start("PickXtimes", "pick", [], FRAME)
    assert '"locate"' in a.system_prompt and "At most 2" in a.system_prompt
    action = a.act({"eef": [0] * 6, "gripper_width": 0.08}, locate=locate)
    assert action.tolist() == [0, 0, 0.1, 3.1, 0, 0, 1] and asked == [[(128, 128)], [(0, 0), (2, 2)]]
    calls = a.stats()["calls"]
    assert [c["round"] for c in calls] == [0, 1, 2] and calls[2]["parse_failures"] == 1  # third locate refused
    assert calls[1]["located"] == [[0.1, 0.2, 0.0], None]
    parts = client.requests[1]["contents"][-1].parts
    assert len(parts) == 1 and "[500, 500] -> [0.100, 0.200, 0.000]" in parts[0].text
    assert "No more locate requests" in client.requests[2]["contents"][-1].parts[0].text
    assert a.turn == 1 and a.describe()["locate_rounds"] == 2


def test_locate_reply_is_invalid_without_helper():
    a = agent(FakeClient('{"locate": [[5, 5]]}', '{"pose": [0, 0, 0.1, 3.1, 0, 0, 1]}'), "waypoint")
    a.start("PickXtimes", "pick", [], FRAME)
    a.act({"eef": [0] * 6})
    assert a.stats()["calls"][0]["parse_failures"] == 1
    assert a.locate_rounds == 0 and '"locate"' not in a.system_prompt  # off unless asked for
    m = agent(FakeClient(), "multi_choice", locate_rounds=2)
    m.start("ButtonUnmask", "press", [], FRAME)
    assert m.locate_rounds == 0 and '"locate"' not in m.system_prompt


def test_pixel_world_roundtrip_with_robomme_front_camera():
    # K and extrinsic as read from RoboMME's front camera (evaluation run).
    K = [[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1]]
    E = [[0.0, 1.0, 0.0, 0.0], [0.8944, 0.0, -0.4472, -0.0894], [-0.4472, 0.0, -0.8944, 0.4919]]
    point = [0.05, -0.1, 0.02]
    row, col = itf.world_to_pixel(point, K, E)
    cam_z = np.asarray(E)[2, :3] @ point + E[2][3]
    depth = np.full((256, 256, 1), int(round(cam_z * 1000)), dtype=np.int16)
    back = itf.pixel_to_world([(row, col)], depth, K, E)[0]
    assert np.abs(np.asarray(back) - point).max() < 0.005  # pixel and mm quantization
    assert itf.pixel_to_world([(0, 0)], np.zeros((4, 4)), K, E) == [None]


def test_short_clip_threshold_matches_upstream_except_on_gemini_3():
    assert itf.min_video_frames("gemini-2.5-pro") == 4 and itf.min_video_frames("gemini-test") == 4
    assert itf.min_video_frames("gemini-3-flash-preview") == 15 and itf.min_video_frames("gemini-3.1-flash-lite-preview") == 15


def test_short_clips_go_as_last_frame():
    pose = '{"pose": [0, 0, 0.1, 3.1, 0, 0, 1]}'
    a = itf.DirectActionAgent(FakeClient(pose, pose, pose), "gemini-3-flash-preview", "waypoint", locate_rounds=0,
                              sleep=lambda s: None)
    a.start("PickXtimes", "pick", [], FRAME)
    a.act({"eef": [0] * 6})
    a.observe([FRAME] * 14)
    a.act({"eef": [0] * 6})
    a.observe([FRAME] * 15)
    a.act({"eef": [0] * 6})
    assert [(c["frames"], c["mime_type"]) for c in a.calls] == [
        (1, "image/png"), (14, "image/png"), (15, "video/mp4")]


def test_runner_turn_budget_defaults_to_the_step_budget():
    r = itf.DirectActionRunner(agent(FakeClient(), "multi_choice"))
    assert r.max_steps == 1300 and r.max_turns == 1300


def test_thinking_config_is_passed():
    client = FakeClient('{"choice": "b"}')
    a = agent(client, "multi_choice", thinking={"thinking_level": "low"})
    a.start("ButtonUnmask", "press", [], FRAME)
    a.act({"options": OPTIONS})
    assert client.requests[0]["config"].thinking_config.thinking_level.value.lower() == "low"
    assert a.describe()["thinking"] == {"thinking_level": "low"}


# Arm I1-up (upstream oracle-planner prompts) and task notes.

def test_upstream_oracle_parser_matches_action_text():
    ctx = {"options": OPTIONS}
    first = '{"subgoal_sequence": "1. pick", "subgoal": {"action": "Pick up the cube.", "point": [500, 1000]}}'
    assert itf.parse_upstream_oracle(first, ctx) == {"choice": "a", "point": [128, 255]}
    # The upstream format writes `otherwise None`; the Python literal is read as null.
    assert itf.parse_upstream_oracle('{"description": "d", "subgoal": {"action": "press the button", "point": None}}',
                                     ctx) == {"choice": "b"}
    assert itf.parse_upstream_oracle('{"subgoal": "press the button"}', ctx) == {"choice": "b"}
    assert itf.parse_upstream_oracle('{"subgoal": {"action": "b"}}', ctx) == {"choice": "b"}
    assert itf.parse_upstream_oracle('{"subgoal": {"action": "pick up the cube", "point": null}}', ctx) is None
    assert itf.parse_upstream_oracle('{"subgoal": {"action": "put the cube on the table"}}', ctx) is None
    assert itf.parse_upstream_oracle('{"subgoal_sequence": "1. pick"}', ctx) is None


def test_upstream_oracle_agent_uses_upstream_prompts_and_queries():
    prompts = itf.load_prompts()
    client = FakeClient('{"subgoal_sequence": "s", "subgoal": {"action": "pick up the cube", "point": [10, 20]}}',
                        '{"description": "d", "subgoal": {"action": "press the button", "point": null}}')
    a = itf.UpstreamOracleAgent(client, "gemini-test", sleep=lambda s: None)
    a.start("SwingXtimes", "swing twice", [], FRAME)
    assert a.system_prompt == prompts.prompt_dict_oracle_planner["SwingXtimes"]
    assert a.act({"options": OPTIONS}) == {"choice": "a", "point": [2, 5]}
    a.observe([FRAME] * 3)
    assert a.act({"options": OPTIONS}) == {"choice": "b"}
    queries = [r["contents"][-1].parts[0].text for r in client.requests]
    assert queries[0].startswith(prompts.IMAGE_TEXT_QUERY.format(task_goal="swing twice"))
    assert queries[1].startswith(prompts.VIDEO_TEXT_QUERY)
    assert "- pick up the cube (needs a point)\n- press the button" in queries[0]
    d = a.describe()
    assert d["predictor"] == "direct_multi_choice_upstream_oracle" and d["prompts_hash"] == itf.upstream_oracle_hash()
    demo = itf.UpstreamOracleAgent(FakeClient(), "gemini-test")
    demo.start("PatternLock", "trace", [FRAME] * 20, FRAME)
    assert demo.query({"options": []}).startswith(prompts.DEMO_TEXT_QUERY.format(task_goal="trace"))
    with pytest.raises(ValueError, match="already carry"):
        itf.UpstreamOracleAgent(FakeClient(), "gemini-test", task_notes="upstream")


def test_task_notes_append_the_upstream_notes():
    plain, noted = agent(FakeClient(), "waypoint"), agent(FakeClient(), "waypoint", task_notes="upstream")
    plain.start("SwingXtimes", "swing", [], FRAME)
    noted.start("SwingXtimes", "swing", [], FRAME)
    notes = itf.upstream_notes("SwingXtimes")
    assert "appears on the left side of the camera" in notes and notes.startswith("Notes:")
    assert noted.system_prompt == plain.system_prompt + itf.TASK_NOTES_HEADER + notes + "\n"
    assert noted.describe()["task_notes"] == "upstream" and plain.describe()["upstream_prompts_hash"] is None
    for task in ("PatternLock", "RouteStick", "StopCube"):
        assert itf.upstream_notes(task)
    with pytest.raises(ValueError, match="No upstream notes"):
        noted.start("VideoRepick", "repick", [], FRAME)
    with pytest.raises(ValueError, match="task_notes"):
        agent(FakeClient(), "waypoint", task_notes="ours")


# Runner.

class FakeEnv:
    """Scripted env: each step returns the next status; frames and eef lists like RoboMME."""
    def __init__(self, statuses, error_at=None):
        self.statuses, self.error_at, self.actions, self.closed = list(statuses), error_at, [], False

    def obs(self, n=1):
        return {"front_rgb_list": [FRAME] * n, "eef_state_list": [np.arange(6.0)] * n,
                "gripper_state_list": [np.array([0.04, 0.04])] * n}

    def reset(self):
        return self.obs(3), {"task_goal": ["pick the cube"], "available_multi_choices": OPTIONS}

    def step(self, action):
        self.actions.append(action)
        if self.error_at == len(self.actions):
            return {}, 0.0, True, False, {"status": "error", "error_message": "IK failed"}
        status = self.statuses.pop(0)
        return self.obs(), 0.0, status in ("success", "fail"), False, {"status": status, "available_multi_choices": OPTIONS}

    def close(self):
        self.closed = True


def runner(env, a, **kwargs):
    builder = lambda task, space: SimpleNamespace(make_env_for_episode=lambda ep, **kw: env)
    return itf.DirectActionRunner(a, builder=builder, **kwargs)


def test_runner_waypoint_success():
    env = FakeEnv(["ongoing", "success"])
    a = agent(FakeClient(*['{"pose": [0, 0, 0.1, 3.1, 0, 0, 1]}'] * 2), "waypoint")
    result = runner(env, a).run_episode("PickXtimes", 0)
    assert result["success"] and result["turns"] == 2 and env.closed
    assert "Gripper finger opening: 0.0800 m" in a.stats()["calls"][0]["query"]


def test_runner_pads_stick_waypoints_but_not_ee_poses():
    # MultiStepDemonstrationWrapper rejects 6 values even on stick tasks (evaluation run).
    env = FakeEnv(["success"])
    runner(env, agent(FakeClient('{"pose": [0, 0, 0.1, 3.1, 0, 0]}'), "waypoint")).run_episode("RouteStick", 0)
    assert list(env.actions[0]) == [0, 0, 0.1, 3.1, 0, 0, 1.0]
    env = FakeEnv(["success"])
    runner(env, agent(FakeClient('{"poses": [[0, 0, 0.1, 3.1, 0, 0]]}'), "ee_pose")).run_episode("RouteStick", 0)
    assert len(env.actions[0]) == 6


def test_runner_ee_pose_chunk_stops_on_env_error():
    env = FakeEnv(["ongoing"] * 5, error_at=2)
    chunk = '{"poses": [[0,0,0.1,3.1,0,0,1],[0,0,0.09,3.1,0,0,1],[0,0,0.08,3.1,0,0,1]]}'
    result = runner(env, agent(FakeClient(chunk), "ee_pose")).run_episode("PickXtimes", 0)
    assert result["status"] == "env_error" and result["env_steps"] == 2 and not result["success"]


def test_is_hold_needs_same_position_and_orientation():
    eef = [0.1, 0.0, 0.2, -3.1416, 0.0, 0.0]
    assert itf.is_hold([0.1, 0.0, 0.2, -3.1416, 0.0, 0.0, -1], eef)
    assert itf.is_hold([0.1005, 0.0, 0.2, 3.1416, 0.0, 0.0, -1], eef)  # yaw wraps
    assert not itf.is_hold([0.1, 0.0, 0.197, -3.1416, 0.0, 0.0, -1], eef)
    assert not itf.is_hold([0.1, 0.0, 0.2, -3.1416, 0.0, 0.3, -1], eef)
    assert not itf.is_hold([0.1, 0.0, 0.2, -3.1416, 0.0, 0.0, -1], None)


def test_runner_executes_hold_waypoint_as_gripper_only():
    env = FakeEnv(["ongoing", "success"])
    held = []

    def gripper_only(e, gripper):
        held.append(gripper)
        return e.obs(), 0.0, False, False, {"status": "ongoing"}

    replies = ['{"pose": [0, 1, 2, 3, 4, 5, -1]}', '{"pose": [0, 1, 2.1, 3, 4, 5, -1]}', '{"pose": [0.3, 1, 2, 3, 4, 5, 1]}']
    r = runner(env, agent(FakeClient(*replies), "waypoint"), gripper_only=gripper_only).run_episode("PickXtimes", 0)
    assert held == [-1.0] and r["holds"] == 1 and len(env.actions) == 2 and r["success"]


def test_turn_after_a_no_op_hold_resends_latest_frame():
    # A stick-task hold executes nothing, so the next turn has no new frames (evaluation run crashed here).
    env = FakeEnv(["success"])
    client = FakeClient('{"pose": [0, 1, 2, 3, 4, 5]}', '{"pose": [0.3, 1, 2, 3, 4, 5]}')
    a = agent(client, "waypoint")
    r = runner(env, a, gripper_only=lambda e, g: None).run_episode("RouteStick", 0)
    assert r["success"] and r["holds"] == 1 and r["turns"] == 2
    second = a.stats()["calls"][1]
    assert second["frames"] == 0 and second["mime_type"] == "image/png"
    assert "executed nothing" in second["query"]


def test_multi_choice_option_that_executes_nothing_is_a_noop():
    # StopCube: an option that runs no control step returns an empty batch (jobs 83655/83831 crashed here).
    torch = pytest.importorskip("torch")

    class EmptyBatchEnv(FakeEnv):
        def step(self, action):
            if not self.actions:
                self.actions.append(action)
                return {"front_rgb_list": []}, torch.empty(0), torch.empty(0), torch.empty(0), {"available_multi_choices": OPTIONS}
            return super().step(action)

    env = EmptyBatchEnv(["success"])
    a = agent(FakeClient('{"choice": "b"}', '{"choice": "b"}'), "multi_choice")
    r = runner(env, a).run_episode("StopCube", 0)
    assert r["success"] and r["noops"] == 1 and r["turns"] == 2 and r["env_steps"] == 1
    second = a.stats()["calls"][1]
    assert "executed nothing" in second["query"] and "b: press the button" in second["query"]
    assert itf._executed_nothing(np.zeros(0)) and not itf._executed_nothing(False)
    assert not itf._executed_nothing(torch.tensor(True))


class CameraEnv(FakeEnv):
    """Camera at the world origin looking along +z; every pixel 1 m deep."""
    def obs(self, n=1):
        return {**super().obs(n), "front_depth_list": [np.full((256, 256, 1), 1000, np.int16)] * n,
                "front_camera_extrinsic_list": [np.hstack([np.eye(3), np.zeros((3, 1))])] * n}

    def reset(self):
        obs, info = super().reset()
        return obs, {**info, "front_camera_intrinsic": [[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1]]}


def test_runner_requests_camera_and_answers_locate():
    env, flags = CameraEnv(["success"]), {}

    def builder(task, space):
        return SimpleNamespace(make_env_for_episode=lambda ep, **kw: flags.update(kw) or env)

    a = agent(FakeClient('{"locate": [[500, 500], [0, 500]]}', '{"pose": [0, 0, 0.1, 3.1, 0, 0, 1]}'), "waypoint",
              locate_rounds=2)
    result = itf.DirectActionRunner(a, builder=builder).run_episode("PickXtimes", 0)
    assert result["success"] and flags["include_front_depth"] and flags["include_front_camera_intrinsic"]
    assert result["vlm"]["calls"][0]["located"] == [[0.0, 0.0, 1.0], [0.0, -1.0, 1.0]]
    m_flags = {}
    m_builder = lambda task, space: SimpleNamespace(make_env_for_episode=lambda ep, **kw: m_flags.update(kw) or FakeEnv(["success"]))
    itf.DirectActionRunner(agent(FakeClient('{"choice": "b"}'), "multi_choice"), builder=m_builder).run_episode("ButtonUnmask", 0)
    assert not m_flags["include_front_depth"] and m_flags["include_available_multi_choices"]


def test_runner_separates_invalid_replies_from_infra_errors():
    r = runner(FakeEnv(["ongoing"]), agent(FakeClient("x", "y", "z"), "waypoint")).run_episode("PickXtimes", 0)
    assert r["status"] == "invalid_reply" and not r["success"] and r["vlm"]["calls"][0]["parse_failures"] == 3

    class Broken(FakeClient):
        def generate_content(self, model, contents, config):
            raise ValueError("400 INVALID_ARGUMENT")

    r = runner(FakeEnv(["ongoing"]), agent(Broken(), "waypoint")).run_episode("PickXtimes", 0)
    assert r["status"] == "infra_error" and "INVALID_ARGUMENT" in r["vlm"]["calls"][0]["error"]


def test_runner_turn_budget():
    env = FakeEnv(["ongoing"] * 3)
    result = runner(env, agent(FakeClient(*['{"choice": "b"}'] * 3), "multi_choice"), max_turns=3).run_episode("ButtonUnmask", 0)
    assert result["status"] == "turn_budget_exhausted" and env.actions == [{"choice": "b"}] * 3

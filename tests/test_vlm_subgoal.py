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

"""Offline tests for the upstream Gemini grounded-subgoal predictor port (ladder arm D)."""
import ast
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from avo_vla.harness import vlm_subgoal as vs
from avo_vla.harness.contracts import InfrastructureError
from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
from avo_vla.harness.runner import AVOHarnessRunner
TASKS = ('BinFill', 'PickXtimes', 'SwingXtimes', 'StopCube', 'VideoUnmask', 'VideoUnmaskSwap', 'ButtonUnmask', 'ButtonUnmaskSwap', 'PickHighlight', 'VideoRepick', 'VideoPlaceButton', 'VideoPlaceOrder', 'MoveCube', 'InsertPeg', 'PatternLock', 'RouteStick')

FRAME = np.zeros((32, 32, 3), dtype=np.uint8)
GOOD = '```json\n{\n  "subgoal_sequence": "1. pick",\n  "subgoal": "pick up the cube at <500, 1000>"\n}\n```'


def reply(text, prompt_tokens=100):
    from google.genai import types
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]))],
        usage_metadata=SimpleNamespace(prompt_token_count=prompt_tokens, candidates_token_count=20,
                                       thoughts_token_count=7))


class APIError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


class FakeClient:
    """Plays scripted replies (text or exceptions) and records each request."""
    def __init__(self, *script):
        self.script, self.requests = list(script), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, SimpleNamespace) else reply(item)


def predictor(client, **kwargs):
    return vs.GeminiSubgoalPredictor(client, "gemini-test", {"provider": "vertex"}, sleep=lambda s: None, **kwargs)


def media(request):
    part = request["contents"][-1].parts[1]
    return part.inline_data.mime_type


def query(request):
    return request["contents"][-1].parts[0].text


# Fidelity to the upstream sources.

def upstream_assignment(path, name):
    tree = ast.parse(path.read_text())
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets))


@pytest.mark.skipif(not vs.UPSTREAM.is_dir(), reason="external robomme_policy_learning checkout not present")
def test_task_lists_match_upstream():
    assert vs.LONG_FIRST_ACTION_TASKS == upstream_assignment(vs.UPSTREAM / "subgoal_predictor.py", "LONG_FIRST_ACTION_TASKS")
    assert vs.TASK_WITH_VIDEO_DEMO == upstream_assignment(vs.UPSTREAM / "utils.py", "TASK_WITH_VIDEO_DEMO")


@pytest.mark.skipif(not vs.UPSTREAM.is_dir(), reason="external robomme_policy_learning checkout not present")
def test_reply_parser_is_the_upstream_function():
    def function(tree):
        return ast.dump(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_markdown_json"))
    upstream = ast.parse((vs.UPSTREAM / "subgoal_prediction/gemini/api.py").read_text())
    assert function(ast.parse(vs.Path(vs.__file__).read_text())) == function(upstream)
    assert vs.parse_markdown_json(GOOD) == {"subgoal": "pick up the cube at <500, 1000>"}
    assert vs.parse_markdown_json('{"subgoal": "press the button"}') == {"subgoal": "press the button"}
    assert vs.parse_markdown_json("no json here") is None


def test_prompts_come_from_the_upstream_package():
    prompts = vs.load_prompts()
    assert set(prompts.prompt_dict_grounded) == set(TASKS)
    # No grounded system prompt has a <task_goal> slot; the goal reaches the model in the first query.
    assert "{task_goal}" in prompts.DEMO_TEXT_QUERY and "{task_goal}" in prompts.IMAGE_TEXT_QUERY
    assert len(vs.prompts_hash()) == 64


def test_points_rescale_from_0_1000_to_pixels_and_clip():
    assert vs.rescale_points("pick up the cube at <500, 1000>") == "pick up the cube at <128, 256>"
    assert vs.rescale_points("move to <1500, 3> then <10, 999>") == "move to <256, 0> then <2, 255>"
    assert vs.rescale_points("press the button") == "press the button"


def test_media_is_the_last_frame_as_png_up_to_three_frames_then_an_mp4():
    from PIL import Image
    frames = [np.full((32, 32, 3), v, dtype=np.uint8) for v in (10, 20, 30, 40)]
    data, mime = vs.encode_media(frames[:3])
    assert mime == "image/png" and (np.asarray(Image.open(io.BytesIO(data))) == 30).all()
    data, mime = vs.encode_media(frames)
    assert mime == "video/mp4" and data[4:8] == b"ftyp"


def test_call_schedule_follows_upstream():
    counts = [0, 16, 32, 48, 64, 80, 96, 112, 128, 144]
    assert [c for c in counts if vs.should_call("StopCube", c)] == [0, 48, 96, 144]
    assert [c for c in counts if vs.should_call("BinFill", c)] == [0, 96, 144]


# Episode protocol.

def test_demo_task_sends_the_demo_video_then_48_step_clips_in_one_chat():
    client = FakeClient(GOOD, '```json\n{"description": "d",\n "subgoal": "put it on <250, 250>"\n}\n```',
                        '{"description": "d", "subgoal": "the task is complete"}')
    p = predictor(client)
    p.start("VideoUnmask", "pick up the cube", [FRAME] * 5, FRAME)
    prompts = vs.load_prompts()
    assert p.subgoal(0) == "pick up the cube at <128, 256>"
    first = client.requests[0]
    assert first["config"].system_instruction == prompts.prompt_dict_grounded["VideoUnmask"].replace(
        "<task_goal>", "pick up the cube")
    assert query(first) == prompts.DEMO_TEXT_QUERY.format(task_goal="pick up the cube") and media(first) == "video/mp4"
    for count in (16, 32):
        p.observe([FRAME] * 16)
        assert p.subgoal(count) == "pick up the cube at <128, 256>"
    assert len(client.requests) == 1
    p.observe([FRAME] * 16)
    assert p.subgoal(48) == "put it on <64, 64>"
    second = client.requests[1]
    assert query(second) == prompts.VIDEO_TEXT_QUERY and media(second) == "video/mp4"
    assert [c.role for c in second["contents"]] == ["user", "model", "user"]
    for count in (64, 80):
        p.observe([FRAME] * 16)
        p.subgoal(count)
    p.observe([FRAME] * 16)
    # "is complete" replies keep the previous subgoal, as upstream.
    assert p.subgoal(96) == "put it on <64, 64>"
    stats = p.stats()
    assert [c["frames"] for c in stats["calls"]] == [6, 48, 48]
    assert [c["query"] for c in stats["calls"]] == ["demo", "video", "video"]
    assert stats["calls"][2]["raw_subgoal"] == "the task is complete"
    assert stats["n_calls"] == 3 and stats["prompt_tokens"] == 300 and stats["thought_tokens"] == 21


def test_task_without_demo_starts_from_one_png_and_waits_75_steps_when_long():
    client = FakeClient(GOOD, GOOD)
    p = predictor(client)
    p.start("BinFill", "put two red cubes in the bin", [], FRAME)
    p.subgoal(0)
    assert media(client.requests[0]) == "image/png"
    assert query(client.requests[0]) == vs.load_prompts().IMAGE_TEXT_QUERY.format(task_goal="put two red cubes in the bin")
    for count in range(16, 96, 16):
        p.observe([FRAME] * 16)
        p.subgoal(count)
    assert len(client.requests) == 1
    p.observe([FRAME] * 16)
    p.subgoal(96)
    assert p.stats()["calls"][1]["frames"] == 96


def test_first_reply_complete_means_no_subgoal():
    p = predictor(FakeClient('{"subgoal": "the task is finished"}'))
    p.start("StopCube", "stop the cube", [], FRAME)
    assert p.subgoal(0) is None


def test_transient_errors_and_bad_replies_are_retried_without_touching_the_chat():
    client = FakeClient(APIError(429), TimeoutError("slow"), "I think the robot should pick", GOOD)
    slept = []
    p = vs.GeminiSubgoalPredictor(client, "gemini-test", sleep=slept.append)
    p.start("StopCube", "stop the cube", [], FRAME)
    assert p.subgoal(0) == "pick up the cube at <128, 256>"
    assert len(slept) == 2 and len(client.requests) == 4
    assert all(len(r["contents"]) == 1 for r in client.requests)
    call = p.stats()["calls"][0]
    assert (call["api_failures"], call["parse_failures"]) == (2, 1)
    assert len(p.history) == 2


@pytest.mark.parametrize("script,match", [
    ([APIError(400)], "call failed"),
    ([APIError(503)] * 3, "call failed"),
    (["no subgoal"] * 3, "no subgoal"),
    (['"subgoal": no quotes\n'] * 3, "no subgoal"),
])
def test_persistent_failures_are_infrastructure_errors(script, match):
    client = FakeClient(*script)
    p = predictor(client, max_attempts=3)
    p.start("StopCube", "stop the cube", [], FRAME)
    with pytest.raises(InfrastructureError, match=match):
        p.subgoal(0)
    assert len(client.requests) == len(script) and p.history == []
    assert p.stats()["calls"][0]["error"]


def test_start_resets_the_episode():
    p = predictor(FakeClient(GOOD, GOOD))
    p.start("StopCube", "stop the cube", [], FRAME)
    p.subgoal(0)
    p.start("StopCube", "stop the cube", [], FRAME)
    assert p.history == [] and p.calls == [] and p.current is None
    with pytest.raises(ValueError, match="No upstream grounded_subgoal prompt"):
        p.start("NotATask", "goal", [], FRAME)


# Arm I3: upstream simple subgoals.

def test_simple_subgoal_uses_the_upstream_simple_prompts_and_leaves_points_alone():
    prompts = vs.load_prompts()
    assert set(prompts.prompt_dict_simple) == set(TASKS)
    client = FakeClient(GOOD)
    p = predictor(client, subgoal_type="simple_subgoal")
    p.start("VideoUnmask", "pick up the cube", [FRAME] * 5, FRAME)
    # Upstream normalize_point_in_response only rescales grounded subgoals.
    assert p.subgoal(0) == "pick up the cube at <500, 1000>"
    assert client.requests[0]["config"].system_instruction == prompts.prompt_dict_simple["VideoUnmask"].replace(
        "<task_goal>", "pick up the cube")
    assert query(client.requests[0]) == prompts.DEMO_TEXT_QUERY.format(task_goal="pick up the cube")
    assert p.describe()["predictor"] == "upstream_gemini_simple_subgoal"
    with pytest.raises(ValueError, match="subgoal_type"):
        predictor(client, subgoal_type="simple")


# Arm VA: first and current frame only.

def shade(v):
    return np.full((32, 32, 3), v, dtype=np.uint8)


def images(request):
    from PIL import Image
    parts = request["contents"][-1].parts[1:]
    assert all(p.inline_data.mime_type == "image/png" for p in parts)
    return [int(np.asarray(Image.open(io.BytesIO(p.inline_data.data)))[0, 0, 0]) for p in parts]


def test_first_current_sends_the_demo_start_and_the_current_frame_and_drops_old_images():
    client = FakeClient(GOOD, GOOD)
    p = vs.FirstCurrentSubgoalPredictor(client, "gemini-test", sleep=lambda s: None)
    p.start("VideoUnmask", "pick up the cube", [shade(v) for v in (10, 20, 30, 40)], shade(50))
    assert p.subgoal(0) == "pick up the cube at <128, 256>"
    assert images(client.requests[0]) == [10, 50]
    assert query(client.requests[0]) == vs.VA_FIRST_QUERY.format(task_goal="pick up the cube", first=vs.VA_FIRST_DEMO)
    for count, v in ((16, 60), (32, 70), (48, 80)):
        p.observe([shade(v)] * 16)
        p.subgoal(count)
    second = client.requests[1]
    assert images(second) == [10, 80] and query(second) == vs.VA_STEP_QUERY.format(first=vs.VA_FIRST_DEMO)
    earlier = second["contents"][0]
    assert all(getattr(part, "inline_data", None) is None for part in earlier.parts)
    assert earlier.parts[-1].text == vs.VA_OMITTED and [c.role for c in second["contents"]] == ["user", "model", "user"]
    calls = p.stats()["calls"]
    assert [(c["query"], c["frames"], c["new_frames"]) for c in calls] == [("va_first", 2, 0), ("va_step", 2, 48)]
    assert p.describe()["predictor"] == "first_current_grounded_subgoal"


def test_first_current_without_a_demo_starts_like_upstream():
    client = FakeClient(GOOD, GOOD)
    p = vs.FirstCurrentSubgoalPredictor(client, "gemini-test", sleep=lambda s: None)
    p.start("BinFill", "put two red cubes in the bin", [], shade(10))
    p.subgoal(0)
    assert images(client.requests[0]) == [10]
    assert query(client.requests[0]) == vs.load_prompts().IMAGE_TEXT_QUERY.format(task_goal="put two red cubes in the bin")
    for count in range(16, 112, 16):
        p.observe([shade(count)] * 16)
        p.subgoal(count)
    assert len(client.requests) == 2  # BinFill waits until count 96, as upstream
    assert images(client.requests[1]) == [10, 96]
    assert query(client.requests[1]) == vs.VA_STEP_QUERY.format(first=vs.VA_FIRST_EPISODE)


def test_clips_past_the_request_limit_are_elided_oldest_first_after_the_demo():
    assert predictor(FakeClient()).describe()["max_videos_per_request"] == vs.MAX_VIDEOS == 10
    with pytest.raises(ValueError, match="max_videos"):
        predictor(FakeClient(), max_videos=1)
    client = FakeClient(*[GOOD] * 6)
    p = predictor(client, max_videos=3)
    p.start("VideoUnmask", "pick up the cube", [FRAME] * 5, FRAME)
    for count in range(0, 48 * 6, 48):
        if count:
            p.observe([FRAME] * 48)
        p.subgoal(count)

    def videos(request):
        return [i for i, c in enumerate(request["contents"]) if any(vs._is_video(x) for x in c.parts)]
    assert [len(videos(r)) for r in client.requests] == [1, 2, 3, 3, 3, 3]
    last = client.requests[-1]["contents"]
    assert [c.role for c in last] == ["user", "model"] * 5 + ["user"]
    assert videos(client.requests[-1]) == [0, 8, 10]  # the demo turn and the two newest clips
    for i in (2, 4, 6):
        assert [x.text for x in last[i].parts] == [vs.load_prompts().VIDEO_TEXT_QUERY, vs.ELIDED_VIDEO.format(n=3)]
    # Model turns go back untouched, thought signatures included, and the chat keeps every clip.
    assert all(last[i] is p.history[i] for i in (1, 3, 5, 7, 9))
    assert sum(any(vs._is_video(x) for x in c.parts) for c in p.history) == 6
    assert [c["videos_elided"] for c in p.stats()["calls"]] == [0, 0, 0, 1, 2, 3]
    assert p.stats()["calls_with_elided_videos"] == 3
    # A first PNG is not a clip: the limit counts, and elision keeps, the first video.
    client = FakeClient(*[GOOD] * 4)
    p = predictor(client, max_videos=2)
    p.start("BinFill", "put two red cubes in the bin", [], FRAME)
    for count in range(0, 208, 16):
        if count:
            p.observe([FRAME] * 16)
        p.subgoal(count)
    assert [c["videos_elided"] for c in p.stats()["calls"]] == [0, 0, 0, 1]
    assert videos(client.requests[-1]) == [2, 6] and media({"contents": client.requests[-1]["contents"][:1]}) == "image/png"


@pytest.mark.parametrize("max_videos", [2, 3, vs.MAX_VIDEOS])
def test_elision_keeps_every_clip_up_to_the_limit_then_the_first_and_newest(max_videos):
    # Every clip count at the production limit: a computed slice end once went negative for
    # 6-8 clips at max 10 and wrapped, eliding clips from requests under the limit.
    from google.genai import types
    for n in range(26):
        contents = [types.Content(role="user", parts=[types.Part.from_bytes(data=bytes([i]), mime_type="video/mp4")])
                    for i in range(n)]
        out, elided = vs.elide_videos(contents, max_videos)
        kept = [i for i, c in enumerate(out) if vs._is_video(c.parts[0])]
        assert elided == max(0, n - max_videos) == n - len(kept)
        assert kept == ([] if n == 0 else [0, *range(n - min(n, max_videos) + 1, n)])
        assert all(a is b for a, b in zip(out, contents) if vs._is_video(a.parts[0]))


# Runner mode.

class ChunkEnv:
    """Public-only environment that reports each chunk's frames; the `chunks`-th chunk succeeds."""
    def __init__(self, chunks):
        config = json.loads(Path("avo_vla/config/policy_symbolic_grounded.json").read_text())
        self.adapter = PolicyAdapter(PolicyCapabilities(**config))
        self.dataset, self.max_steps, self.current_step = "val", 1300, 0
        self.chunks, self.actions = chunks, []

    def reset_env(self, task, episode, policy_seed):
        self.current_step = 0
        return {"task_goal": "goal", "front_image": FRAME, "wrist_image": FRAME,
                "robot_state": np.zeros(8), "demo_frames": []}

    def execute_subgoal(self, prompt, num_steps, action=None):
        self.actions.append(action)
        self.current_step += num_steps
        done = len(self.actions) >= self.chunks
        return {"executed_steps": num_steps, "total_steps": self.current_step,
                "success_flag": "success" if done else "unknown", "stop_flag": done,
                "front_image": FRAME, "wrist_image": FRAME, "robot_state": np.zeros(8), "execution": {},
                "chunk_frames": [FRAME] * num_steps}

    def get_diagnostic_feedback(self):
        return {}

    def close(self, **kwargs):
        return ""


def test_runner_feeds_the_predictor_every_chunk_and_records_its_cost(tmp_path):
    env = ChunkEnv(chunks=6)
    client = FakeClient(GOOD, '{"subgoal": "press the button at <10, 20>"}')
    runner = AVOHarnessRunner(env_tool=env, runtime_mode="vlm_subgoal", module_path="none",
                              visual_verify=False, subgoal_predictor=predictor(client), artifact_dir=tmp_path)
    result = runner.run_episode("StopCube", 2, policy_seed=7)
    assert result["status"] == "success" and not result["oracle"] and result["runtime_mode"] == "vlm_subgoal"
    first, second = "pick up the cube at <128, 256>", "press the button at <2, 5>"
    assert [a.subgoal_prompt for a in env.actions] == [first] * 3 + [second] * 3
    assert {(a.step_budget, a.language_mode) for a in env.actions} == {(16, "symbolic")}
    assert [c["frames"] for c in result["vlm_subgoal"]["calls"]] == [1, 48]
    assert result["subgoal_predictor"]["model"] == "gemini-test"


def test_runner_reports_predictor_failure_as_infrastructure_error():
    runner = AVOHarnessRunner(env_tool=ChunkEnv(chunks=3), runtime_mode="vlm_subgoal", module_path="none",
                              visual_verify=False, subgoal_predictor=predictor(FakeClient(APIError(403))))
    result = runner.run_episode("StopCube")
    assert result["status"] == "infrastructure_error" and "call failed" in result["termination_reason"]
    assert result["vlm_subgoal"]["calls"][0]["error"]


@pytest.mark.parametrize("kwargs", [
    {"runtime_mode": "vlm_subgoal"},  # no predictor
    {"runtime_mode": "native", "subgoal_predictor": "p"},
    {"runtime_mode": "vlm_subgoal", "subgoal_predictor": "p", "oracle": True},
])
def test_runner_vlm_configuration_errors(kwargs):
    with pytest.raises(ValueError):
        AVOHarnessRunner(env_tool=ChunkEnv(1), module_path="none", **kwargs)


def test_runner_vlm_mode_refuses_a_tracker_module():
    with pytest.raises(ValueError, match="without a tracker"):
        AVOHarnessRunner(env_tool=ChunkEnv(1), module_path="avo_vla/modules/native_tracker.py",
                         runtime_mode="vlm_subgoal", subgoal_predictor="p")


# Arm I2-agent: every chunk, proprioception, forced function call.

S1 = {"description": "1. pick", "subgoal": "pick up the cube at <500, 1000>"}
S2 = {"description": "moved", "subgoal": "press the button at <10, 20>"}
STATE = {"eef": [0.1, -0.2, 0.3, 3.14159, 0.0, 1.5], "gripper_width": 0.08}


def call_reply(args, name="execute_subgoal"):
    from google.genai import types
    part = types.Part.from_function_call(name=name, args=args)
    return SimpleNamespace(text=None, function_calls=[SimpleNamespace(name=name, args=args)],
                           candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
                           usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20,
                                                          thoughts_token_count=7))


def agent(client, model="gemini-3-flash-preview", **kwargs):
    return vs.AgentSubgoalPredictor(client, model, sleep=lambda s: None, **kwargs)


def test_agent_answers_every_chunk_through_the_function_with_proprio():
    client = FakeClient(call_reply(S1), "no call", call_reply({"description": "x"}), call_reply(S2))
    p = agent(client)
    p.start("BinFill", "put two red cubes in the bin", [], shade(10))
    assert p.system_prompt.endswith(vs.AGENT_RULES.format(gripper=vs.AGENT_GRIPPER))
    p.observe_state(STATE)
    assert p.subgoal(0) == "pick up the cube at <128, 256>"
    first = client.requests[0]
    assert query(first) == "\n".join([
        vs.load_prompts().IMAGE_TEXT_QUERY.format(task_goal="put two red cubes in the bin"),
        "Current end-effector pose [x, y, z, roll, pitch, yaw]: [0.1000, -0.2000, 0.3000, 3.1416, 0.0000, 1.5000]",
        "Gripper finger opening: 0.0800 m (sum of both finger positions, each 0 to 0.04 m)"])
    assert images(first) == [10]
    config = first["config"]
    assert config.tools[0].function_declarations[0].name == "execute_subgoal"
    assert config.tool_config.function_calling_config.mode == "ANY"
    assert config.tool_config.function_calling_config.allowed_function_names == ["execute_subgoal"]
    # Called at count 16, unlike the upstream schedule; a text reply and a call without a subgoal
    # are parse failures that resend the same request.
    p.observe([shade(20)] * 16)
    p.observe_state({**STATE, "gripper_width": 0.02})
    assert p.subgoal(16) == "press the button at <2, 5>"
    assert len(client.requests) == 4 and all(r["contents"] == client.requests[1]["contents"] for r in client.requests[2:])
    contents = client.requests[-1]["contents"]
    assert [c.role for c in contents] == ["user", "model", "user", "user"]
    (result,) = contents[2].parts
    assert result.function_response.name == "execute_subgoal"
    assert result.function_response.response == {"result": "The subgoal was executed for 16 steps."}
    assert media(client.requests[-1]) == "video/mp4" and "0.0200 m" in query(client.requests[-1])
    calls = p.stats()["calls"]
    assert [c["parse_failures"] for c in calls] == [0, 2] and json.loads(calls[1]["reply"]) == S2
    assert calls[1]["proprio"]["gripper_width"] == 0.02 and calls[1]["frames"] == 16
    assert p.describe()["predictor"] == "agent_grounded_subgoal" and p.describe()["call_every_chunk"]


def test_agent_short_clips_go_as_their_last_frame_and_stick_tasks_have_no_gripper():
    client = FakeClient(call_reply(S1), call_reply(S1), call_reply(S1))
    p = agent(client)
    p.start("RouteStick", "goal", [shade(1)] * 20, shade(2))
    assert p.system_prompt.endswith(vs.AGENT_RULES.format(gripper=vs.AGENT_STICK))
    p.observe_state({"eef": [0.0] * 6, "gripper_width": None})
    p.subgoal(0)
    assert media(client.requests[0]) == "video/mp4" and "Gripper" not in query(client.requests[0])
    assert query(client.requests[0]).startswith(vs.load_prompts().DEMO_TEXT_QUERY.format(task_goal="goal"))
    p.observe([shade(v) for v in range(3, 17)])  # 14 frames: Gemini 3.x rejects the clip
    p.subgoal(14)
    assert images(client.requests[1]) == [16]
    p.subgoal(14)  # nothing new executed: the latest frame again
    assert images(client.requests[2]) == [16]
    p = agent(FakeClient(), model="gemini-2.5-pro")
    p.start("BinFill", "goal", [], shade(1))
    with pytest.raises(InfrastructureError, match="proprioception"):
        p.subgoal(0)


class ProprioEnv(ChunkEnv):
    def proprio(self):
        return {"eef": [self.current_step / 100] + [0.0] * 5, "gripper_width": 0.04}


def test_runner_asks_the_agent_every_chunk_with_the_latest_proprio():
    env = ProprioEnv(chunks=3)
    runner = AVOHarnessRunner(env_tool=env, runtime_mode="vlm_subgoal", module_path="none", visual_verify=False,
                              subgoal_predictor=agent(FakeClient(*[call_reply(S1)] * 3), model="gemini-test"))
    result = runner.run_episode("StopCube")
    assert result["status"] == "success"
    assert [(c["count"], c["proprio"]["eef"][0]) for c in result["vlm_subgoal"]["calls"]] == [(0, 0), (16, 0.16), (32, 0.32)]
    runner = AVOHarnessRunner(env_tool=ChunkEnv(chunks=3), runtime_mode="vlm_subgoal", module_path="none",
                              visual_verify=False, subgoal_predictor=agent(FakeClient(), model="gemini-test"))
    result = runner.run_episode("StopCube")
    assert result["status"] == "infrastructure_error" and "proprioception" in result["termination_reason"]


def test_skill_document_is_appended_to_the_system_prompt_and_hashed():
    client = FakeClient(GOOD)
    p = predictor(client, skill_docs={"BinFill": "  Grasp one cube at a time.  "})
    p.start("BinFill", "put two red cubes in the bin", [], FRAME)
    p.subgoal(0)
    assert client.requests[0]["config"].system_instruction.endswith(vs.SKILL_DOC_HEADER + "Grasp one cube at a time.\n")
    assert len(p.describe()["skill_docs_hash"]) == 64 and "skill_docs_hash" not in predictor(FakeClient()).describe()
    with pytest.raises(ValueError, match="skill document"):
        p.start("StopCube", "goal", [], FRAME)


def test_thinking_reaches_the_request_and_the_cli_parses_it():
    from avo_vla.main import parse_args, thinking_config
    client = FakeClient(GOOD)
    p = predictor(client, thinking={"thinking_budget": 128})
    p.start("BinFill", "goal", [], FRAME)
    p.subgoal(0)
    assert client.requests[0]["config"].thinking_config.thinking_budget == 128
    assert (thinking_config(None), thinking_config("512"), thinking_config("0"), thinking_config("low")) == (
        None, {"thinking_budget": 512}, {"thinking_budget": 0}, {"thinking_level": "low"})
    base = ["--dataset", "test", "--runtime_mode", "vlm_subgoal"]
    assert parse_args(base + ["--subgoal_view", "agent", "--subgoal_thinking", "low"]).subgoal_view == "agent"
    for bad in (base + ["--subgoal_view", "agent", "--subgoal_type", "simple"], ["--dataset", "test", "--skill_doc", "x.json"],
                ["--dataset", "test", "--subgoal_view", "agent"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


# Vertex stand-in for google.generativeai under the unmodified upstream GeminiModel.

@pytest.fixture
def upstream_api(monkeypatch):
    """load(client, **install_kwargs) -> a fresh upstream subgoal_prediction.gemini.api over the shim."""
    import importlib
    import sys
    import google
    from avo_vla.harness import generativeai_vertex as gv

    def ours(name):
        return name == "google.generativeai" or name.startswith("subgoal_prediction")
    saved = {k: v for k, v in sys.modules.items() if ours(k)}
    had, old = hasattr(google, "generativeai"), getattr(google, "generativeai", None)
    for k in saved:
        del sys.modules[k]
    monkeypatch.syspath_prepend(str(vs.UPSTREAM))

    if not vs.UPSTREAM.is_dir():
        pytest.skip('external robomme_policy_learning checkout not present')
    def load(client, **kwargs):
        gv.install(client, sleep=lambda s: None, **kwargs)
        gv.take_calls()
        return importlib.import_module("subgoal_prediction.gemini.api")
    yield load
    for k in [k for k in sys.modules if ours(k)]:
        del sys.modules[k]
    sys.modules.update(saved)
    if had:
        google.generativeai = old
    elif hasattr(google, "generativeai"):
        del google.generativeai


def gemini_model(api, tmp_path, task="VideoUnmask", goal="pick up the cube"):
    return api.GeminiModel(save_dir=str(tmp_path / "ep0"), task_id=task, model_name="gemini-2.5-pro",
                           task_goal=goal, subgoal_type="grounded_subgoal")


def test_upstream_gemini_model_runs_unchanged_over_the_vertex_shim(upstream_api, tmp_path):
    from avo_vla.harness import generativeai_vertex as gv
    client = FakeClient(GOOD, GOOD, APIError(429), GOOD)
    api = upstream_api(client)
    import google.generativeai as genai
    assert api.genai is gv and genai is gv
    m = gemini_model(api, tmp_path)
    response, points = m.call(m.prepare_input_data([FRAME] * 5, "q0", 0))
    assert response == {"subgoal": "pick up the cube at <128, 256>"} and points == [(128, 256)]
    first = client.requests[0]
    assert first["model"] == "gemini-2.5-pro" and first["config"].system_instruction == \
        vs.load_prompts().prompt_dict_grounded["VideoUnmask"].replace("<task_goal>", "pick up the cube")
    assert (first["config"].temperature, first["config"].thinking_config) == (None, None)
    assert [p.text for p in first["contents"][0].parts[:1]] == ["q0"] and media(first) == "video/mp4"
    m.call(m.prepare_input_data([FRAME], "q1", 48))
    assert [c.role for c in client.requests[1]["contents"]] == ["user", "model", "user"]
    assert media(client.requests[1]) == "image/png"
    m.call(m.prepare_input_data([FRAME] * 48, "q2", 96))
    assert len(client.requests) == 4 and len(m.chat.history) == 6
    assert [c["api_failures"] for c in gv.take_calls()] == [0, 0, 1] and gv.take_calls() == []


@pytest.mark.parametrize("script", [[APIError(400)], [APIError(503)] * 3])
def test_shim_failure_reaches_upstream_as_a_failed_call(upstream_api, tmp_path, script):
    from avo_vla.harness import generativeai_vertex as gv
    client = FakeClient(*script)
    m = gemini_model(upstream_api(client, max_attempts=3), tmp_path)
    assert m.call(m.prepare_input_data([FRAME], "q0", 0)) == (None, None)
    assert len(client.requests) == len(script) and m.chat.history == []
    assert "HTTP" in gv.take_calls()[0]["error"]


def test_shim_elides_clips_past_the_request_limit(upstream_api, tmp_path):
    from avo_vla.harness import generativeai_vertex as gv
    client = FakeClient(*[GOOD] * 5)
    m = gemini_model(upstream_api(client, max_videos=3), tmp_path)
    for i in range(5):
        m.call(m.prepare_input_data([FRAME] * 48, f"q{i}", 48 * i))

    def videos(contents):
        return sum(any(vs._is_video(x) for x in c.parts) for c in contents)
    assert [videos(r["contents"]) for r in client.requests] == [1, 2, 3, 3, 3]
    assert videos(m.chat.history) == 5
    assert [c["videos_elided"] for c in gv.take_calls()] == [0, 0, 0, 1, 2]


def test_shim_refuses_what_upstream_does_not_use(upstream_api):
    from avo_vla.harness import generativeai_vertex as gv
    upstream_api(FakeClient())
    with pytest.raises(TypeError, match="generation_config"):
        gv.GenerativeModel("m", generation_config={"temperature": 0})
    with pytest.raises(ValueError, match="empty"):
        gv.GenerativeModel("m").start_chat(history=["x"])
    with pytest.raises(ValueError, match="max_videos"):
        gv.install(FakeClient(), max_videos=1)

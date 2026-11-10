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

"""Claude-on-Vertex adapter: genai Contents in, Anthropic Messages out, genai-shaped response back."""
import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest

from avo_vla.agent.experiment_client import ExperimentClient
from avo_vla.harness import llm_clients as cv
from avo_vla.harness import interfaces as itf
from avo_vla.harness.vlm_subgoal import encode_media


def reply(text="ok", thinking=True, status=200, usage=None):
    content = ([{"type": "thinking", "thinking": "hmm", "signature": "s"}] if thinking else []) + [{"type": "text", "text": text}]
    data = {"content": content, "stop_reason": "end_turn",
            "usage": usage or {"input_tokens": 90, "cache_read_input_tokens": 10, "output_tokens": 30}}
    return SimpleNamespace(ok=status < 400, status_code=status, json=lambda: data, text="overloaded")


class FakeSession:
    def __init__(self, *replies):
        self.replies, self.posts = list(replies), []

    def post(self, url, json, timeout):
        self.posts.append({"url": url, "json": json, "timeout": timeout})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(*replies, **kwargs):
    return cv.ClaudeVertexClient(project="p", session=FakeSession(*replies), **kwargs)


def frames(n, value=0):
    return [np.full((32, 32, 3), (value + i) % 256, np.uint8) for i in range(n)]


def config(**kwargs):
    from google.genai import types
    return types.GenerateContentConfig(system_instruction="sys", **kwargs)


def user(*parts):
    from google.genai import types
    return types.Content(role="user", parts=list(parts))


def text(t):
    from google.genai import types
    return types.Part.from_text(text=t)


def media(frame_list):
    from google.genai import types
    data, mime = encode_media(frame_list)
    return types.Part.from_bytes(data=data, mime_type=mime)


def test_clip_becomes_frames_at_one_fps_plus_the_last():
    from PIL import Image
    # encode_media writes 30 fps: 70 frames -> frames 0, 30, 60 and 69.
    msgs = cv.to_messages([user(text("q"), media(frames(70, value=0)))])
    blocks = [b for g in msgs[0]["content"] for b in g]
    assert blocks[0] == {"type": "text", "text": "q"}
    assert blocks[1]["text"] == cv.CLIP_NOTE.format(n=4)
    images = [b for b in blocks if b["type"] == "image"]
    assert len(images) == 4 and all(b["source"]["media_type"] == "image/png" for b in images)
    means = [np.asarray(Image.open(io.BytesIO(base64.b64decode(b["source"]["data"])))).mean() for b in images]
    assert np.allclose(means, [0, 30, 60, 69], atol=3)  # mp4 is lossy


def test_roles_merge_thoughts_drop_and_function_calls_refuse():
    from google.genai import types
    thought = types.Part(text="secret", thought=True)
    contents = [user(text("a")), user(text("b")), types.Content(role="model", parts=[thought, text("r")]),
                user(media(frames(1)))]
    msgs, _ = cv.elide_images(cv.to_messages(contents))
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert [b["text"] for b in msgs[0]["content"]] == ["a", "b"] and msgs[1]["content"] == [{"type": "text", "text": "r"}]
    assert msgs[2]["content"][0]["type"] == "image"
    call = types.Content(role="model", parts=[types.Part.from_function_call(name="f", args={})])
    with pytest.raises(NotImplementedError):
        cv.to_messages([user(text("a")), call])


def test_images_past_the_limit_are_elided_oldest_first_after_the_first_message():
    from google.genai import types
    model = types.Content(role="model", parts=[text("r")])
    contents = [user(text("demo"), media(frames(1))), model]
    for i in range(4):
        contents += [user(text(f"t{i}"), media(frames(1)), media(frames(1))), model]
    contents.append(user(text("now"), media(frames(1))))
    msgs, elided = cv.elide_images(cv.to_messages(contents), max_images=6)
    assert elided == 4  # 10 images: turns t0 and t1 lose theirs, the demo keeps its image
    kinds = [[b["type"] if b["type"] == "image" else b["text"] for b in m["content"]] for m in msgs if m["role"] == "user"]
    note = cv.ELIDED_IMAGES.format(n=6)
    assert kinds[0] == ["demo", "image"] and kinds[1] == ["t0", note, note] and kinds[2] == ["t1", note, note]
    assert kinds[3] == ["t2", "image", "image"] and kinds[-1] == ["now", "image"]


def test_request_body_thinking_and_response_mapping():
    from google.genai import types
    c = client(reply("answer"))
    r = c.models.generate_content(model="claude-opus-4-20250514", contents=[user(text("q"))], config=config(
        thinking_config=types.ThinkingConfig(thinking_level="high"),
        http_options=types.HttpOptions(timeout=120_000)))
    post = c.session.posts[0]
    assert post["url"].endswith("/projects/p/locations/global/publishers/anthropic/models/claude-opus-4-20250514:rawPredict")
    assert post["url"].startswith("https://aiplatform.googleapis.com/") and post["timeout"] == 120
    body = post["json"]
    assert body["system"] == "sys" and body["max_tokens"] == cv.MAX_TOKENS
    assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "high"}
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
    assert r.text == "answer" and r.candidates[0].content.parts[0].text == "answer" and r.function_calls is None
    assert r.usage_metadata.prompt_token_count == 100 and r.usage_metadata.candidates_token_count == 30
    assert r.usage_metadata.thoughts_token_count is None
    c = client(reply())
    c.models.generate_content(model="claude-opus-4-20250514", contents=[user(text("q"))], config=config())
    assert "thinking" not in c.session.posts[0]["json"] and c.session.posts[0]["timeout"] == 300
    with pytest.raises(ValueError):
        cv._thinking(config(thinking_config=types.ThinkingConfig(thinking_budget=1024)))


def test_transport_errors_map_to_codes_the_harness_retries():
    import requests
    for failure, code, retry in ((reply(status=529), 503, True), (reply(status=429), 429, True),
                                 (reply(status=400), 400, False), (requests.Timeout(), 408, True),
                                 (requests.ConnectionError(), 503, True)):
        with pytest.raises(cv.ClaudeAPIError) as info:
            client(failure).models.generate_content(model="claude-opus-4-20250514", contents=[user(text("q"))], config=config())
        assert info.value.code == code and ExperimentClient._retryable(info.value) is retry


def test_direct_action_agent_runs_on_the_claude_client():
    c = client(reply('{"choice": "b"}'), reply('{"choice": "b"}'))
    a = itf.DirectActionAgent(c, "claude-opus-4-20250514", "multi_choice", sleep=lambda s: None,
                              thinking={"thinking_level": "low"})
    a.start("ButtonUnmask", "press the button", frames(20)[:-1], frames(1)[0])
    options = [{"label": "b", "action": "press the button", "need_parameter": False}]
    assert a.act({"options": options}) == {"choice": "b"}
    a.observe(frames(40))
    assert a.act({"options": options}) == {"choice": "b"}
    second = c.session.posts[1]["json"]
    assert second["output_config"] == {"effort": "low"} and [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert second["messages"][-1]["content"][1]["text"] == cv.CLIP_NOTE.format(n=3)  # 40 frames: 0, 30, 39
    stats = a.stats()
    assert stats["n_calls"] == 2 and stats["prompt_tokens"] == 200 and stats["output_tokens"] == 60


def test_make_model_client_routes_by_model_name(monkeypatch):
    with pytest.raises(ValueError):
        cv.make_model_client("claude-opus-4-20250514", "gemini", 60)
    with pytest.raises(ValueError):
        cv.make_model_client("gpt-4.1", "gemini", 60)
    monkeypatch.setattr(cv, "ClaudeVertexClient", lambda timeout: SimpleNamespace(endpoint={"provider": "vertex-anthropic"}))
    monkeypatch.setattr(cv, "OpenAIVertexClient", lambda timeout: SimpleNamespace(endpoint={"provider": "vertex-openai"}))
    assert cv.make_model_client("claude-opus-4-20250514", "vertex", 60)[1] == {"provider": "vertex-anthropic"}
    assert cv.make_model_client("gpt-4.1", "vertex", 60)[1] == {"provider": "vertex-openai"}


def test_openai_vertex_client_request_and_response():
    from google.genai import types
    data = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "hello world"}]}],
        "status": "completed",
        "usage": {"input_tokens": 20, "output_tokens": 16, "output_tokens_details": {"reasoning_tokens": 9}, "total_tokens": 36},
    }
    resp = SimpleNamespace(ok=True, status_code=200, json=lambda: data, text="")
    c = cv.OpenAIVertexClient(project="your-gcp-project", session=FakeSession(resp))
    r = c.models.generate_content(
        model="gpt-4.1",
        contents=[user(text("q")), types.Content(role="model", parts=[text("prev")]), user(text("next"))],
        config=config(thinking_config=types.ThinkingConfig(thinking_level="xhigh"),
                      http_options=types.HttpOptions(timeout=90_000)),
    )
    post = c.session.posts[0]
    assert post["url"] == "https://aiplatform.googleapis.com/v1/projects/your-gcp-project/locations/global/publishers/openai/v1/responses"
    assert post["timeout"] == 90
    body = post["json"]
    assert body["model"] == "gpt-4.1" and body["instructions"] == "sys" and body["stream"] is False
    assert body["max_output_tokens"] == cv.MAX_TOKENS and body["reasoning"] == {"effort": "xhigh"}
    assert body["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "q"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "prev"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "next"}]},
    ]
    assert r.text == "hello world"
    assert r.usage_metadata.prompt_token_count == 20
    assert r.usage_metadata.candidates_token_count == 16
    assert r.usage_metadata.thoughts_token_count == 9



def test_direct_anthropic_and_openai_clients_build_standard_requests():
    from google.genai import types
    a_client = cv.AnthropicClient(api_key="sk-ant-test", session=FakeSession(reply("direct-claude")))
    r_a = a_client.models.generate_content(
        model="claude-sonnet-4-20250514",
        contents=[user(text("ping"))],
        config=config(thinking_config=types.ThinkingConfig(thinking_level="low")),
    )
    assert r_a.text == "direct-claude"
    assert a_client.session.posts[0]["url"] == "https://api.anthropic.com/v1/messages"
    assert a_client.session.posts[0]["json"]["model"] == "claude-sonnet-4-20250514"

    oa_payload = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "direct-openai"}]}],
        "status": "completed",
        "usage": {"input_tokens": 12, "output_tokens": 8, "output_tokens_details": {"reasoning_tokens": 2}},
    }
    oa_resp = SimpleNamespace(ok=True, status_code=200, json=lambda: oa_payload, text="")
    o_client = cv.OpenAIClient(
        api_key="sk-proj-test",
        base_url="http://127.0.0.1:8000/v1",
        session=FakeSession(oa_resp),
    )
    r_o = o_client.models.generate_content(model="gpt-4.1", contents=[user(text("ping"))], config=config())
    assert r_o.text == "direct-openai"
    assert o_client.session.posts[0]["url"] == "http://127.0.0.1:8000/v1/responses"

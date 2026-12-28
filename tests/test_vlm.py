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
"""x_harness/harness/vlm.py: message conversion, image limits, the request and reply shapes of every provider, and
error handling, all with a fake transport (no test calls a live endpoint)."""
import base64
import json
import struct
import zlib

import numpy as np
import pytest

from x_harness.core.errors import InfrastructureError
from x_harness.harness import vlm as V

IMAGE = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
ANTHROPIC_REPLY = {"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "Hello "},
                               {"type": "text", "text": "robot"}],
                   "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 2,
                             "output_tokens": 7}, "stop_reason": "end_turn"}


class Post:
    """The transport: records every call and answers with the queued (status, body) or raises the queued error."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, url, headers, body, timeout):
        self.calls.append({"url": url, "headers": headers, "body": json.loads(json.dumps(body)), "timeout": timeout})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        status, data = reply
        return status, data if isinstance(data, str) else json.dumps(data)


def anthropic(post, **kw):
    kw.setdefault("sleep", lambda s: None)
    return V.AnthropicClient("claude-test", api_key="k", post=post, **kw)


def test_png_bytes_is_a_valid_png():
    data = V.png_bytes(IMAGE)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", data[16:24]) == (5, 4)
    length = struct.unpack(">I", data[33:37])[0]
    assert data[37:41] == b"IDAT"
    rows = np.frombuffer(zlib.decompress(data[41:41 + length]), np.uint8).reshape(4, 1 + 15)
    assert rows[:, 0].tolist() == [0] * 4 and rows[:, 1:].reshape(4, 5, 3).tolist() == IMAGE.tolist()
    for bad in (IMAGE.astype(np.float32), IMAGE[..., :2], IMAGE[0]):
        with pytest.raises(ValueError, match="uint8"):
            V.png_bytes(bad)


def test_clip_becomes_frames_at_one_per_second_plus_the_last():
    assert V.sample_video_frames(list(range(95)), fps=30) == [0, 30, 60, 90, 94]
    assert V.sample_video_frames(list(range(61)), fps=30) == [0, 30, 60] and V.sample_video_frames([], 30) == []
    assert V.sample_video_frames(list(range(5)), fps=30) == [0, 4]
    messages = V.normalize([{"video": [IMAGE] * 70, "fps": 30}, "what happened?"])
    assert len(messages) == 1 and [len(g) for g in messages[0]["groups"]] == [1 + 4, 1]
    assert messages[0]["groups"][0][0] == {"text": V.CLIP_NOTE.format(n=4)}
    assert all(b["mime"] == "image/png" for b in messages[0]["groups"][0][1:])


def test_roles_merge_and_parts_are_checked():
    messages = V.normalize([{"role": "user", "parts": ["a", IMAGE]}, {"role": "user", "parts": "b"},
                            {"role": "model", "parts": ["c"]}, {"role": "assistant", "parts": []},
                            {"role": "user", "parts": [{"jpeg": b"\xff\xd8"}, ""]}])
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [len(m["groups"]) for m in messages] == [3, 1, 1]
    assert messages[2]["groups"][0] == [{"image": b"\xff\xd8", "mime": "image/jpeg"}]
    assert V.normalize("hi") == [{"role": "user", "groups": [[{"text": "hi"}]]}]
    with pytest.raises(ValueError, match="unsupported part"):
        V.normalize([3.5])


def test_images_past_the_limit_are_elided_oldest_first_after_the_first_message():
    def turn(role, n, text):
        return {"role": role, "parts": [text] + [IMAGE] * n}
    messages = V.normalize([turn("user", 2, "first"), turn("assistant", 0, "ok"), turn("user", 2, "second"),
                            turn("assistant", 0, "ok"), turn("user", 2, "third")])
    out, elided = V.elide_images(messages, max_images=4)
    assert elided == 2 and sum("image" in b for m in out for b in m["blocks"]) == 4
    assert out[0]["blocks"][0] == {"text": "first"} and sum("image" in b for b in out[0]["blocks"]) == 2
    second = out[2]["blocks"]
    assert second[0] == {"text": "second"} and second[1] == {"text": V.ELIDED_IMAGES.format(n=4)}
    assert sum("image" in b for b in out[4]["blocks"]) == 2          # the newest images stay
    with pytest.raises(ValueError, match="first message alone carries 2 images"):
        V.elide_images(V.normalize([turn("user", 2, "first")]), max_images=1)
    assert V.elide_images(V.normalize(["x", IMAGE]), 4)[1] == 0


def test_anthropic_request_thinking_and_reply():
    post = Post((200, ANTHROPIC_REPLY))
    client = anthropic(post, max_tokens=1000, base_url="https://example.test/")
    reply = client.generate([{"role": "user", "parts": ["look", IMAGE]}, {"role": "assistant", "parts": ["ok"]},
                             {"role": "user", "parts": ["and now?"]}], system="You control a robot.", effort="high")
    call = post.calls[0]
    assert call["url"] == "https://example.test/v1/messages" and call["timeout"] == 300.0
    assert call["headers"] == {"x-api-key": "k", "anthropic-version": "2023-06-01", "content-type": "application/json"}
    body = call["body"]
    assert (body["model"], body["max_tokens"], body["system"]) == ("claude-test", 1000, "You control a robot.")
    assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "high"}
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    image = body["messages"][0]["content"][1]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png"
    assert base64.b64decode(image["source"]["data"]) == V.png_bytes(IMAGE)
    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.finish) == ("Hello robot", 17, 7, "end_turn")
    assert reply.provider == "anthropic" and reply.model == "claude-test" and reply.images_elided == 0
    plain = anthropic(Post((200, ANTHROPIC_REPLY)))
    plain.generate("hi", max_tokens=5, timeout=9)
    body = plain._post.calls[0]["body"]
    assert "thinking" not in body and "system" not in body and body["max_tokens"] == 5
    assert plain._post.calls[0]["timeout"] == 9.0
    with pytest.raises(ValueError, match="effort 'max'"):
        plain.generate("hi", effort="max")
    with pytest.raises(ValueError, match="nothing to send"):
        plain.generate([])
    assert "api_key" not in json.dumps(client.describe()) and client.describe()["provider"] == "anthropic"


def test_openai_responses_and_local_chat_requests():
    reply = {"output": [{"type": "reasoning", "content": None}, {"content": [{"type": "output_text", "text": "done"}]}],
             "usage": {"input_tokens": 3, "output_tokens": 4}, "status": "completed"}
    post = Post((200, reply))
    client = V.OpenAIClient("openai/gpt-test", api_key="k", post=post)
    out = client.generate([{"role": "user", "parts": ["look", IMAGE]}, {"role": "assistant", "parts": ["ok"]}],
                          system="sys", effort="xhigh")
    call = post.calls[0]
    assert call["url"] == "https://api.openai.com/v1/responses" and call["headers"]["Authorization"] == "Bearer k"
    body = call["body"]
    assert body["model"] == "gpt-test" and body["instructions"] == "sys" and body["reasoning"] == {"effort": "xhigh"}
    assert body["stream"] is False and "max_output_tokens" not in body and "store" not in body
    assert [c["type"] for c in body["input"][0]["content"]] == ["input_text", "input_image"]
    assert body["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")
    assert body["input"][1]["content"] == [{"type": "output_text", "text": "ok"}]
    assert (out.text, out.input_tokens, out.output_tokens, out.finish, out.provider) == ("done", 3, 4, "completed",
                                                                                         "openai")
    chat = {"choices": [{"message": {"content": "local says hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 2}}
    post = Post((200, chat))
    local = V.OpenAIClient("qwen-test", api="chat", post=post, base_url="http://127.0.0.1:8000/v1/")
    out = local.generate(["look", IMAGE], system="sys")
    call = post.calls[0]
    assert call["url"] == "http://127.0.0.1:8000/v1/chat/completions" and "Authorization" not in call["headers"]
    assert call["body"]["messages"][0] == {"role": "system", "content": "sys"}
    content = call["body"]["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "look"} and content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert (out.text, out.input_tokens, out.output_tokens, out.provider) == ("local says hi", 11, 2, "local")
    assert local.describe()["api"] == "chat"
    with pytest.raises(ValueError, match="api must be"):
        V.OpenAIClient("m", api="assistants", api_key="k")


def test_gemini_api_and_vertex_requests():
    reply = {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": "answer"}]},
                             "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 3}}
    post = Post((200, reply))
    out = V.GeminiClient("gemini-test", api_key="k", post=post).generate(
        [{"role": "user", "parts": ["look", IMAGE]}, {"role": "assistant", "parts": ["ok"]}], system="sys",
        effort="low", max_tokens=99)
    call = post.calls[0]
    assert call["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    assert call["headers"]["x-goog-api-key"] == "k" and "k" not in call["url"]
    body = call["body"]
    assert [c["role"] for c in body["contents"]] == ["user", "model"]
    assert body["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/png"
    assert body["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert body["generationConfig"] == {"maxOutputTokens": 99, "thinkingConfig": {"thinkingLevel": "low"}}
    assert (out.text, out.input_tokens, out.output_tokens, out.finish) == ("answer", 8, 3, "STOP")
    post = Post((200, reply))
    vertex = V.GeminiClient("gemini-test", vertex=True, project="proj", location="us-central1",
                            token_fn=lambda: "tok", post=post)
    assert vertex.generate("hi").provider == "vertex"
    call = post.calls[0]
    assert call["url"] == ("https://us-central1-aiplatform.googleapis.com/v1/projects/proj/locations/us-central1/"
                           "publishers/google/models/gemini-test:generateContent")
    assert call["headers"]["Authorization"] == "Bearer tok" and vertex.describe()["project"] == "proj"
    post = Post((200, reply))
    V.GeminiClient("gemini-test", vertex=True, project="proj", location="global", token_fn=lambda: "tok",
                   post=post).generate("hi")
    assert post.calls[0]["url"].startswith("https://aiplatform.googleapis.com/v1/projects/proj/locations/global/")


def test_errors_map_to_codes_and_only_transient_ones_are_retried():
    slept = []
    post = Post((529, "overloaded"), (429, "slow down"), (504, "gateway timeout"), (200, ANTHROPIC_REPLY))
    client = anthropic(post, retries=3, sleep=slept.append)
    assert client.generate("hi").text == "Hello robot" and len(post.calls) == 4 and len(slept) == 3
    assert all(0.9 <= s <= 60.0 for s in slept) and client.calls == 4
    post_408 = Post(V.VLMError(408, "timeout after 300s"), (200, ANTHROPIC_REPLY))
    with pytest.raises(V.VLMError) as exc_408:
        anthropic(post_408, retries=3).generate("hi")
    assert exc_408.value.code == 408 and not exc_408.value.retryable and len(post_408.calls) == 1
    post = Post((400, "bad request: " + "x" * 900))
    with pytest.raises(V.VLMError) as exc:
        anthropic(post).generate("hi")
    assert exc.value.code == 400 and not exc.value.retryable and len(post.calls) == 1 and len(str(exc.value)) < 520
    post = Post((529, "overloaded"))
    with pytest.raises(V.VLMError) as exc:
        anthropic(post, retries=2).generate("hi")
    assert exc.value.code == 503 and exc.value.retryable and len(post.calls) == 3      # 529 is reported as 503
    with pytest.raises(V.VLMError) as exc:
        anthropic(Post((200, "<html>not json</html>")), retries=0).generate("hi")
    assert exc.value.code == 502
    assert isinstance(exc.value, InfrastructureError)            # a model outage is never a policy failure


def test_http_post_reports_unreachable_servers_as_503():
    with pytest.raises(V.VLMError) as exc:
        V.http_post("http://127.0.0.1:9/v1/messages", {"Content-Type": "application/json"}, {}, 2)
    assert exc.value.code == 503


def test_provider_is_chosen_by_model_name_and_environment(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_CLOUD_PROJECT", V.MODEL_ENV,
                 V.PROVIDER_ENV, "OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    env = {}
    assert V.resolve_provider("claude-x", environ=env) == "anthropic"
    assert V.resolve_provider("gpt-x", environ=env) == V.resolve_provider("o3-x", environ=env) == "openai"
    assert V.resolve_provider("openai/gpt-x", environ=env) == "openai"
    assert V.resolve_provider("gemini-x", environ=env) == "gemini"
    assert V.resolve_provider("gemini-x", environ={"GOOGLE_CLOUD_PROJECT": "p"}) == "vertex"
    assert V.resolve_provider("gemini-x", environ={"GOOGLE_CLOUD_PROJECT": "p", "GEMINI_API_KEY": "k"}) == "gemini"
    assert V.resolve_provider("Qwen3.6-35B-A3B-FP8", environ=env) == "local"
    assert V.resolve_provider("claude-x", "local", environ=env) == "local"
    assert V.resolve_provider("claude-x", environ={V.PROVIDER_ENV: "vertex"}) == "vertex"
    with pytest.raises(ValueError, match="not one of"):
        V.resolve_provider("claude-x", "bedrock", environ=env)
    with pytest.raises(ValueError, match="no model"):
        V.make_vlm("anthropic")
    for provider, model in (("anthropic", "claude-x"), ("openai", "gpt-x"), ("gemini", "gemini-x"),
                            ("vertex", "gemini-x")):
        with pytest.raises(InfrastructureError, match="missing|needs a project"):
            V.make_vlm(provider, model)
    local = V.make_vlm("auto", "Qwen3.6-35B-A3B-FP8")            # a local server needs no key
    assert (local.provider, local.api, local.base_url) == ("local", "chat", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv(V.MODEL_ENV, "claude-from-env")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    client = V.make_vlm()
    assert isinstance(client, V.AnthropicClient) and client.model == "claude-from-env"


# ---------------------------------------------------------------- reply cache and scripted stand-in
def test_scripted_vlm_answers_in_order_and_records_requests():
    vlm = V.ScriptedVLM(["first", lambda contents, system: f"saw {V.request_text(contents)} / {system}"])
    assert vlm.generate("hello").text == "first"
    reply = vlm.generate(["look", IMAGE, "again"], system="sys")
    assert reply.text == "saw look\nagain / sys" and reply.provider == "scripted" and reply.output_tokens > 0
    assert [r["system"] for r in vlm.requests] == [None, "sys"] and vlm.calls == 2
    with pytest.raises(RuntimeError, match="2 replies and was called 3 times"):
        vlm.generate("more")
    always = V.ScriptedVLM(lambda contents, system: "same")
    assert [always.generate("a").text, always.generate("b").text] == ["same", "same"]
    with pytest.raises(TypeError):
        V.ScriptedVLM([3]).generate("x")


def test_request_key_covers_text_images_and_settings():
    base = V.request_key(["look", IMAGE], system="s", model="m", provider="p")
    assert base == V.request_key(["look", IMAGE.copy()], system="s", model="m", provider="p")
    other_image = IMAGE.copy()
    other_image[0, 0, 0] += 1
    different = [V.request_key(["look", other_image], system="s", model="m", provider="p"),
                 V.request_key(["look!", IMAGE], system="s", model="m", provider="p"),
                 V.request_key(["look", IMAGE], system="t", model="m", provider="p"),
                 V.request_key(["look", IMAGE], system="s", model="n", provider="p"),
                 V.request_key(["look", IMAGE], system="s", model="m", provider="p", effort="high")]
    assert len({base, *different}) == 6


def test_cached_vlm_answers_a_repeated_request_from_the_file(tmp_path):
    path = tmp_path / "cache" / "replies.jsonl"
    inner = V.ScriptedVLM(["one", "two"])
    vlm = V.CachedVLM(inner, path)
    first = vlm.generate(["q", IMAGE], system="s")
    again = vlm.generate(["q", IMAGE], system="s")
    assert (first.text, first.cached, again.text, again.cached) == ("one", False, "one", True)
    assert vlm.generate("another").text == "two" and (vlm.hits, vlm.misses, inner.calls) == (1, 2, 2)
    with open(path, "a") as f:
        f.write('{"key": "half-written')                           # a run killed in the middle of a write
    resumed = V.CachedVLM(V.ScriptedVLM([]), V.ReplyCache(path))    # a new process: no model call is needed
    assert resumed.generate(["q", IMAGE], system="s").text == "one" and len(resumed.cache) == 2
    assert resumed.describe()["cache"] == str(path)


def finished_cache(tmp_path):
    """(path, bytes) of a cache file as a finished run leaves it: the replies to "q1" and "q2", one line each."""
    path = tmp_path / "replies.jsonl"
    vlm = V.CachedVLM(V.ScriptedVLM(["one", "two"]), path)
    assert [vlm.generate("q1").text, vlm.generate("q2").text] == ["one", "two"]
    return path, path.read_bytes()


def test_a_reply_appended_after_a_half_written_line_survives_a_reopening(tmp_path):
    path, complete = finished_cache(tmp_path)
    path.write_bytes(complete + b'{"key": "half-written')            # a run killed in the middle of a write
    inner = V.ScriptedVLM(["three"])
    resumed = V.CachedVLM(inner, path)                               # a new process: the fragment is skipped
    assert len(resumed.cache) == 2 and resumed.generate("q3").text == "three" and inner.calls == 1
    written = path.read_bytes()                                      # the fragment keeps its bytes, on its own line
    assert written.startswith(complete + b'{"key": "half-written\n') and written.count(b"\n") == 4
    inner = V.ScriptedVLM([])
    reopened = V.CachedVLM(inner, path)                              # one more process: no model call is needed
    replies = [reopened.generate(q) for q in ("q1", "q2", "q3")]
    assert [(r.text, r.cached) for r in replies] == [("one", True), ("two", True), ("three", True)]
    assert inner.calls == 0 and (reopened.hits, reopened.misses, len(reopened.cache)) == (3, 0, 3)


def test_a_complete_record_without_its_newline_and_the_next_reply_both_survive(tmp_path):
    path, complete = finished_cache(tmp_path)
    path.write_bytes(complete[:-1])                                  # killed after a record, before its newline
    inner = V.ScriptedVLM(["three"])
    resumed = V.CachedVLM(inner, path)
    assert len(resumed.cache) == 2 and resumed.generate("q3").text == "three" and inner.calls == 1
    written = path.read_bytes()                                      # the new reply starts on a line of its own
    assert written.startswith(complete) and written.count(b"\n") == 3
    inner = V.ScriptedVLM([])
    reopened = V.CachedVLM(inner, path)
    replies = [reopened.generate(q) for q in ("q1", "q2", "q3")]
    assert [(r.text, r.cached) for r in replies] == [("one", True), ("two", True), ("three", True)]
    assert inner.calls == 0 and (reopened.hits, reopened.misses, len(reopened.cache)) == (3, 0, 3)


def test_a_cache_hit_on_an_interrupted_file_leaves_its_bytes_untouched(tmp_path):
    path, complete = finished_cache(tmp_path)
    for interrupted in (complete + b'{"key": "half-written', complete[:-1]):
        path.write_bytes(interrupted)
        modified = path.stat().st_mtime_ns
        inner = V.ScriptedVLM([])
        resumed = V.CachedVLM(inner, path)                           # opening and reading repair nothing
        replies = [resumed.generate(q) for q in ("q1", "q2")]
        assert [(r.text, r.cached) for r in replies] == [("one", True), ("two", True)] and inner.calls == 0
        assert path.read_bytes() == interrupted and path.stat().st_mtime_ns == modified


def test_reply_cache_starts_a_new_line_only_after_an_unterminated_last_line(tmp_path):
    a, b = (json.dumps({"key": k, "reply": {"text": k.upper()}}).encode() for k in "ab")
    appended = b"".join(json.dumps({"key": k, "reply": {"text": k.upper()}}).encode() + b"\n" for k in "mn")
    shapes = [(b"", b"", ""),                                        # an empty file: no blank first line
              (a + b"\n", b"", "a"),                                 # every line complete: appended as before
              (a, b"\n", "a"),                                       # one complete record without its newline
              (a[:9], b"\n", ""),                                    # one half-written line and nothing else
              (a + b"\n" + b[:9], b"\n", "a"),                       # several lines, the last one half-written
              (a + b"\n" + b, b"\n", "ab")]                          # several lines, the last one unterminated
    for i, (existing, separator, kept) in enumerate(shapes):
        path = tmp_path / f"shape_{i}.jsonl"
        path.write_bytes(existing)
        cache = V.ReplyCache(path)
        assert len(cache) == len(kept)
        for k in "mn":                                               # the second put follows a complete line
            cache.put(k, {"text": k.upper()})
        assert path.read_bytes() == existing + separator + appended
        reopened = V.ReplyCache(path)
        assert len(reopened) == len(kept) + 2
        assert all(reopened.get(k) == {"text": k.upper()} for k in kept + "mn")


def test_paper_models_are_listed_by_name_only():
    assert set(V.PAPER_VLMS) == {"flash", "sonnet", "opus", "argon", "astra", "flash-lite", "qwen-35b", "qwen-27b"}
    assert V.PAPER_VLMS["qwen-35b"][1] == "local"


def test_effort_passthrough_deadline_budget_cache_key_and_dict_part(monkeypatch, tmp_path):
    # Default effort via kwarg and XHARNESS_VLM_EFFORT flows into request payload & describe()
    post = Post((200, ANTHROPIC_REPLY))
    client = V.AnthropicClient("claude-test", api_key="k", effort="high", post=post)
    client.generate("hi")
    assert post.calls[0]["body"]["output_config"] == {"effort": "high"}
    assert client.describe()["effort"] == "high"

    monkeypatch.setenv(V.EFFORT_ENV, "medium")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    env_client = V.make_vlm("anthropic", "claude-test", post=Post((200, ANTHROPIC_REPLY)))
    assert env_client.effort == "medium"
    monkeypatch.delenv(V.EFFORT_ENV, raising=False)

    # CachedVLM distinguishes clients with different default effort (no cache collision)
    cache_path = tmp_path / "effort_cache.jsonl"
    p_low = Post((200, json.dumps({"content": [{"type": "text", "text": "low_ans"}]})))
    p_high = Post((200, json.dumps({"content": [{"type": "text", "text": "high_ans"}]})))
    c_low = V.CachedVLM(V.AnthropicClient("claude-test", api_key="k", effort="low", post=p_low), cache_path)
    c_high = V.CachedVLM(V.AnthropicClient("claude-test", api_key="k", effort="high", post=p_high), cache_path)
    assert c_low.generate("same prompt").text == "low_ans"
    assert c_high.generate("same prompt").text == "high_ans" and c_high.misses == 1

    # retries=0 override disables retries on a retryable 503
    p_503 = Post((503, "busy"), (200, ANTHROPIC_REPLY))
    with pytest.raises(V.VLMError) as exc:
        anthropic(p_503, retries=3).generate("hi", retries=0)
    assert exc.value.code == 503 and len(p_503.calls) == 1

    # Single-dict part inside content["parts"] is normalized without iterating dict keys
    norm = V.normalize([{"role": "user", "parts": {"text": "hello"}}])
    assert norm == [{"role": "user", "groups": [[{"text": "hello"}]]}]


def test_adc_token_wraps_google_auth_failures_as_infrastructure_error(monkeypatch):
    import sys
    import types

    class FakeDefaultCredentialsError(Exception):
        pass

    class FakeRefreshError(Exception):
        pass

    google_mod = types.ModuleType("google")
    auth_mod = types.ModuleType("google.auth")
    transport_mod = types.ModuleType("google.auth.transport")
    requests_mod = types.ModuleType("google.auth.transport.requests")
    requests_mod.Request = lambda: object()
    auth_mod.transport = transport_mod
    transport_mod.requests = requests_mod
    google_mod.auth = auth_mod
    for name, mod in (("google", google_mod), ("google.auth", auth_mod),
                      ("google.auth.transport", transport_mod), ("google.auth.transport.requests", requests_mod)):
        monkeypatch.setitem(sys.modules, name, mod)

    # 1. google.auth.default() failure -> InfrastructureError
    auth_mod.default = lambda scopes=None: (_ for _ in ()).throw(FakeDefaultCredentialsError("no ADC found"))
    with pytest.raises(InfrastructureError, match="FakeDefaultCredentialsError: no ADC found"):
        V.adc_token()

    # 2. creds.refresh() failure -> InfrastructureError
    class BadCreds:
        token = None

        def refresh(self, req):
            raise FakeRefreshError("token expired")

    auth_mod.default = lambda scopes=None: (BadCreds(), "proj")
    with pytest.raises(InfrastructureError, match="FakeRefreshError: token expired"):
        V.adc_token()


def test_public_api_defaults_openrouter_thinking_modes_and_thinking_tokens(monkeypatch, tmp_path):
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY", "OPENROUTER_BASE_URL",
                "ANTHROPIC_API_KEY", "GEMINI_API_KEY", V.MAX_TOKENS_ENV, V.EFFORT_ENV, V.PROVIDER_ENV):
        monkeypatch.delenv(var, raising=False)

    # 1. OpenAI Responses omits max_output_tokens & store unless passed; parses reasoning_tokens
    post = Post((200, {"output": [{"content": [{"type": "output_text", "text": "ok"}]}],
                       "usage": {"input_tokens": 5, "output_tokens": 12,
                                 "output_tokens_details": {"reasoning_tokens": 7}},
                       "status": "completed"}))
    oa = V.OpenAIClient("gpt-4o", api_key="k", store=False, max_tokens=2048, post=post)
    rep = oa.generate("hi")
    assert post.calls[0]["body"]["max_output_tokens"] == 2048 and post.calls[0]["body"]["store"] is False
    assert rep.thinking_tokens == 7

    # 2. OpenRouter preserves provider prefix, routes to /chat/completions, requires key, omits max_tokens by default
    with pytest.raises(InfrastructureError, match="OPENROUTER_API_KEY"):
        V.make_vlm("openrouter", "openai/gpt-4o")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    or_post = Post((200, {"choices": [{"message": {"content": "via or"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 4, "completion_tokens": 9,
                                    "completion_tokens_details": {"reasoning_tokens": 3}}}))
    or_client = V.make_vlm("openrouter", "openai/gpt-4o", post=or_post)
    or_rep = or_client.generate("hello")
    assert (or_client.provider, or_client.api) == ("openrouter", "chat")
    assert or_post.calls[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert or_post.calls[0]["body"]["model"] == "openai/gpt-4o"
    assert "max_tokens" not in or_post.calls[0]["body"]
    assert or_rep.text == "via or" and or_rep.thinking_tokens == 3

    # 3. Auto-routing honors OPENAI_BASE_URL / base_url / OPENROUTER_API_KEY
    assert V.resolve_provider("openai/gpt-4o", environ={"OPENAI_BASE_URL": "https://openrouter.ai/api/v1"}) == "openrouter"
    assert V.resolve_provider("claude-sonnet-4-20250514", base_url="https://openrouter.ai/api/v1", environ={}) == "openrouter"
    assert V.resolve_provider("gemini-2.5-flash", base_url="https://openrouter.ai/api/v1", environ={}) == "openrouter"
    assert V.resolve_provider("openai/gpt-4o", environ={"OPENROUTER_API_KEY": "k"}) == "openrouter"
    assert V.resolve_provider("openai/gpt-4o", environ={"OPENROUTER_API_KEY": "k", "OPENAI_API_KEY": "o"}) == "openai"
    assert V.resolve_provider("anthropic/claude-3.5-sonnet", environ={"OPENROUTER_API_KEY": "k"}) == "openrouter"
    assert V.resolve_provider("google/gemini-2.5-flash", environ={"OPENROUTER_API_KEY": "k"}) == "openrouter"
    assert V.resolve_provider("gpt-4o", environ={"OPENAI_BASE_URL": "http://127.0.0.1:11434/v1"}) == "local"
    assert V.resolve_provider("gpt-4o", environ={"OPENAI_BASE_URL": "https://api.openai.com/v1"}) == "openai"

    # 4. Anthropic defaults to 8192 max_tokens, uses budget thinking for Claude 3.7/4.x, adaptive for newer
    ap4 = Post((200, {"content": [{"type": "text", "text": "a4"}],
                      "usage": {"input_tokens": 2, "output_tokens": 6,
                                "output_tokens_details": {"thinking_tokens": 4}},
                      "stop_reason": "end_turn"}))
    c4 = V.AnthropicClient("claude-sonnet-4-20250514", api_key="k", effort="high", post=ap4)
    r4 = c4.generate("solve")
    assert ap4.calls[0]["body"]["thinking"] == {"type": "enabled", "budget_tokens": V.THINKING_BUDGETS["high"]}
    assert "output_config" not in ap4.calls[0]["body"]
    assert ap4.calls[0]["body"]["max_tokens"] > V.THINKING_BUDGETS["high"]
    assert r4.thinking_tokens == 4

    ap_plain = Post((200, ANTHROPIC_REPLY))
    V.AnthropicClient("claude-sonnet-4-20250514", api_key="k", post=ap_plain).generate("solve")
    assert ap_plain.calls[0]["body"]["max_tokens"] == V.DEFAULT_ANTHROPIC_MAX_TOKENS
    assert "thinking" not in ap_plain.calls[0]["body"]

    ap_override = Post((200, ANTHROPIC_REPLY))
    V.AnthropicClient("claude-opus-5-5", api_key="k", effort="low", thinking_mode="budget",
                      thinking_budget=2048, post=ap_override).generate("solve")
    assert ap_override.calls[0]["body"]["thinking"] == {"type": "enabled", "budget_tokens": 2048}

    # 5. Gemini 2.5 uses thinkingBudget; Gemini 3 uses thinkingLevel; omits generationConfig when empty
    gp25 = Post((200, {"candidates": [{"content": {"parts": [{"text": "g25"}]}, "finishReason": "STOP"}],
                       "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "thoughtsTokenCount": 11}}))
    rg25 = V.GeminiClient("gemini-2.5-pro", api_key="k", effort="medium", post=gp25).generate("hi")
    assert gp25.calls[0]["body"]["generationConfig"] == {"thinkingConfig": {"thinkingBudget": V.THINKING_BUDGETS["medium"]}}
    assert rg25.thinking_tokens == 11

    gp_empty = Post((200, {"candidates": [{"content": {"parts": [{"text": "g"}]}, "finishReason": "STOP"}], "usageMetadata": {}}))
    V.GeminiClient("gemini-2.0-flash", api_key="k", post=gp_empty).generate("hi")
    assert "generationConfig" not in gp_empty.calls[0]["body"]

    # 5b. GeminiClient supports custom base_url via make_vlm("gemini"|"auto"); vertex rejects base_url cleanly
    gp_proxy = Post((200, {"candidates": [{"content": {"parts": [{"text": "proxied"}]}, "finishReason": "STOP"}],
                           "usageMetadata": {}}))
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    g_proxy = V.make_vlm("gemini", model="gemini-2.5-flash", base_url="https://proxy.example/v1beta/", post=gp_proxy)
    assert g_proxy.generate("hi").text == "proxied"
    assert gp_proxy.calls[0]["url"] == "https://proxy.example/v1beta/models/gemini-2.5-flash:generateContent"
    assert g_proxy.describe()["base_url"] == "https://proxy.example/v1beta"
    g_auto = V.make_vlm("auto", model="gemini-2.5-flash", base_url="http://127.0.0.1:8080/v1", post=gp_proxy)
    assert isinstance(g_auto, V.GeminiClient) and g_auto.base_url == "http://127.0.0.1:8080/v1"
    with pytest.raises(ValueError, match="base_url is not supported for provider 'vertex'"):
        V.make_vlm("vertex", model="gemini-2.5-flash", base_url="https://proxy.example/v1", project="p")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # 6. XHARNESS_VLM_MAX_TOKENS sets default max_tokens; CachedVLM preserves thinking_tokens
    monkeypatch.setenv(V.MAX_TOKENS_ENV, "1234")
    p_env = Post((200, {"output": [{"content": [{"type": "output_text", "text": "env"}]}],
                        "usage": {"input_tokens": 1, "output_tokens": 2,
                                  "output_tokens_details": {"reasoning_tokens": 5}},
                        "status": "completed"}))
    cached = V.CachedVLM(V.OpenAIClient("gpt-4o", api_key="k", post=p_env), tmp_path / "c.jsonl")
    first = cached.generate("q")
    second = cached.generate("q")
    assert p_env.calls[0]["body"]["max_output_tokens"] == 1234
    assert first.thinking_tokens == 5 and second.cached is True and second.thinking_tokens == 5


def test_http_post_keepalive_reuse_stale_reconnect_and_proxy_fallback(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    for var in V._PROXY_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    V._close_http_pool()

    peer_ports = []
    close_on_call = {"target": None}
    calls = {"n": 0}

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            calls["n"] += 1
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            peer_ports.append(self.client_address[1])
            if close_on_call["target"] == calls["n"]:
                self.connection.close()
                self.close_connection = True
                return
            body = json.dumps({"ok": calls["n"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        s1, t1 = V.http_post(url, {"Content-Type": "application/json"}, {"a": 1}, 5.0)
        s2, t2 = V.http_post(url, {"Content-Type": "application/json"}, {"a": 2}, 5.0)
        assert s1 == 200 and s2 == 200 and json.loads(t2)["ok"] == 2
        assert peer_ports[0] == peer_ports[1]              # pooled keep-alive reused the same TCP socket

        # Simulate server abruptly dropping the pooled socket before replying: transparent single reconnect succeeds
        close_on_call["target"] = 3
        s3, t3 = V.http_post(url, {"Content-Type": "application/json"}, {"a": 3}, 5.0)
        assert s3 == 200 and json.loads(t3)["ok"] == 4
        assert peer_ports[-1] != peer_ports[0]

        # Proxy env vars fall back to _urllib_post
        used_urllib = []
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
        monkeypatch.setattr(V, "_urllib_post", lambda u, h, p, to: (used_urllib.append(u) or (200, '{"via":"urllib"}')))
        sp, tp = V.http_post(url, {"Content-Type": "application/json"}, {"a": 4}, 5.0)
        assert sp == 200 and json.loads(tp)["via"] == "urllib" and used_urllib == [url]
    finally:
        V._close_http_pool()
        srv.shutdown()
        srv.server_close()

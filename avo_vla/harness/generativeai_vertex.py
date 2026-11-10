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

"""Vertex stand-in for the slice of the legacy google.generativeai package that upstream RoboMME's
GeminiModel (robomme_policy_learning/examples/robomme/subgoal_prediction/gemini/api.py) calls.

The published GroundSG/SimpleSG+Gemini baselines ran that code against the Gemini Developer API
with an API key; we have Vertex only. install() puts this module in place of google.generativeai
before the upstream modules are imported, so every upstream code path stays as it is: prompts,
call schedule, frame buffer, media files, reply parsing, point rescaling, and a failed call ending
the episode as "error" for a later rerun. Only the transport changes:
- uploaded files are sent inline (Part.from_bytes) instead of through the File API;
- a transient API error (vlm_subgoal._retryable) is retried here with backoff before it reaches
  upstream as a failed call;
- once a request would carry more than max_videos clips, the older ones after the first are
  replaced by a note (vlm_subgoal.elide_videos): Vertex rejects more than 10 videos per request,
  verified for gemini-2.5-pro and gemini-3-flash-preview. The chat itself keeps every clip.
No generation config is set, as upstream sets none.
"""
import itertools
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from avo_vla.harness.vlm_subgoal import MAX_VIDEOS, _retryable, elide_videos

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".mp4": "video/mp4"}

_state = SimpleNamespace(client=None, max_attempts=8, max_videos=MAX_VIDEOS, sleep=time.sleep,
                         files={}, ids=itertools.count(), calls=[])


def install(client, max_attempts=8, max_videos=MAX_VIDEOS, sleep=time.sleep):
    """Serve `import google.generativeai` from this module, sending requests through `client`
    (a google.genai Client). Call before the upstream api module is imported."""
    if max_videos < 2:
        raise ValueError("max_videos must keep the first clip and the new one")
    _state.client, _state.max_attempts, _state.max_videos, _state.sleep = client, max_attempts, max_videos, sleep
    module = sys.modules[__name__]
    sys.modules["google.generativeai"] = module
    import google
    google.generativeai = module
    return module


def take_calls():
    """Per-request records since the last take: api_failures, videos_elided, latency, tokens, error."""
    calls, _state.calls = _state.calls, []
    return calls


def configure(**kwargs):
    """Upstream never calls it; credentials come from the installed client."""


class _File:
    def __init__(self, path):
        path = Path(path)
        self.name = f"files/{next(_state.ids)}"
        self.mime_type = MIME[path.suffix.lower()]
        self.data = path.read_bytes()
        self.state = SimpleNamespace(name="ACTIVE")


def upload_file(path, **kwargs):
    file = _File(path)
    _state.files[file.name] = file
    return file


def get_file(name):
    return _state.files[name]


def delete_file(name):
    _state.files.pop(name, None)


class GenerativeModel:
    def __init__(self, model_name, system_instruction=None, **kwargs):
        if kwargs:
            raise TypeError(f"Unsupported GenerativeModel arguments: {sorted(kwargs)}")
        self.model_name, self.system_instruction = model_name, system_instruction

    def start_chat(self, history=None):
        if history:
            raise ValueError("Only an empty starting history is supported")
        return ChatSession(self)


class ChatSession:
    """Legacy ChatSession semantics: a turn enters the history only once the model answered."""

    def __init__(self, model):
        self.model, self.history = model, []

    def send_message(self, content):
        from google.genai import types
        items = content if isinstance(content, (list, tuple)) else [content]
        parts = []
        for item in items:
            if isinstance(item, str):
                parts.append(types.Part.from_text(text=item))
            elif isinstance(item, _File):
                parts.append(types.Part.from_bytes(data=item.data, mime_type=item.mime_type))
            else:
                raise TypeError(f"Unsupported message part: {type(item).__name__}")
        user = types.Content(role="user", parts=parts)
        contents, elided = elide_videos([*self.history, user], _state.max_videos)
        config = types.GenerateContentConfig(
            system_instruction=self.model.system_instruction,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        record = {"model": self.model.model_name, "videos_elided": elided, "api_failures": 0}
        started = time.monotonic()
        while True:
            try:
                response = _state.client.models.generate_content(
                    model=self.model.model_name, contents=contents, config=config)
                break
            except Exception as exc:
                record["api_failures"] += 1
                if not _retryable(exc) or record["api_failures"] >= _state.max_attempts:
                    record["error"] = f"{type(exc).__name__}: {exc}"[:1000]
                    _state.calls.append(record)
                    raise
                _state.sleep(min(2 ** record["api_failures"], 60) * random.uniform(0.5, 1.5))
        candidates = getattr(response, "candidates", None) or []
        if candidates and candidates[0].content is not None:
            self.history += [user, candidates[0].content]
        usage = getattr(response, "usage_metadata", None)
        record.update(latency_sec=round(time.monotonic() - started, 3),
                      tokens={k: getattr(usage, k, None) for k in
                              ("prompt_token_count", "candidates_token_count", "thoughts_token_count")})
        _state.calls.append(record)
        return response

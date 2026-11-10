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

"""Explicit-model, bounded API calls shared by search and runtime perception."""
import json
import os
import random
import re
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path

from avo_vla.harness.contracts import InfrastructureError, RecoverableInfrastructureError

@dataclass
class ToolCall:
    name: str
    args: dict

@dataclass
class AgentResponse:
    text: str
    tool_calls: list = field(default_factory=list)

def parse_json(text):
    blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)
    for value in [text, *blocks]:
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
    raise ValueError("Expected a JSON object")

def _tool_call(call):
    if not isinstance(call, dict):
        return ToolCall(None, call)
    # Accept both documented args and the unambiguous flattened form.
    args = call.get("args", call.get("arguments"))
    if args is None:
        args = {k: v for k, v in call.items() if k != "name"}
    return ToolCall(call.get("name"), args)

def parse_tool_calls(text):
    """Calls from {"tool_calls": [...]} or a single {"tool_call": {...}}, in order."""
    try:
        obj = parse_json(text)
    except ValueError:
        return []
    calls = obj.get("tool_calls", obj.get("tool_call"))
    if calls is None:
        return []
    return [_tool_call(c) for c in (calls if isinstance(calls, list) else [calls])]

def native_tool_calls(response):
    """The first candidate's function_call parts in the text protocol's form."""
    candidates = getattr(response, "candidates", None) or []
    parts = (getattr(getattr(candidates[0], "content", None), "parts", None) or []) if candidates else []
    return [{"name": p.function_call.name, "args": dict(p.function_call.args or {})}
            for p in parts if getattr(getattr(p, "function_call", None), "name", None)]

class InvalidModelResponse(ValueError):
    """A completed request had no usable content; retry within the shared budget."""


class EmptyModelResponse(InvalidModelResponse):
    """No text and no native call, e.g. finish reason MALFORMED_FUNCTION_CALL."""


# Replaying pilot prompts that got MALFORMED_FUNCTION_CALL: 5/12 replies were malformed as sent,
# 4/29 with this trailing reminder (most others became native calls, which are converted), and
# 1/12 with the retry nudge.
FORMAT_REMINDER = ('Reply with one JSON object as text: {"tool_calls":[{"name":"TOOL_NAME","args":{...}}]}. '
                   "Native function calls cannot be executed here.")
RETRY_NUDGE = ("Your previous reply was a native function call, which this interface cannot execute. "
               'Reply with one JSON object as text: {"tool_calls":[{"name":"TOOL_NAME","args":{...}}]}.')


def with_trailing_text(contents, text):
    """contents with text after everything else, without touching the stored history."""
    from google.genai import types
    last = contents[-1] if contents else None
    if isinstance(last, types.Content):
        return [*contents[:-1], types.Content(role=last.role, parts=[*(last.parts or []), types.Part.from_text(text=text)])]
    return [*contents, text]


GENAI_PROVIDERS = ("gemini", "vertex")
PROVIDERS = ("gemini", "openai", "anthropic", "vertex")
MEDIA_RESOLUTIONS = {"low": "MEDIA_RESOLUTION_LOW", "medium": "MEDIA_RESOLUTION_MEDIUM", "high": "MEDIA_RESOLUTION_HIGH"}


def make_genai_client(provider, timeout, api_key_path="Gemini_Key.json"):
    """Return (client, endpoint, secret); secret is the API key to redact from errors, if any.

    gemini: Developer API key from GEMINI_API_KEY or api_key_path.
    vertex: Application Default Credentials against GOOGLE_CLOUD_PROJECT and
    GOOGLE_CLOUD_LOCATION (default "global"); no key is read or stored.
    """
    if provider not in GENAI_PROVIDERS:
        raise ValueError("Unsupported provider")
    from google import genai
    from google.genai import types
    http = types.HttpOptions(timeout=int(timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1))
    if provider == "vertex":
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
        if not project:
            raise InfrastructureError("Vertex provider needs GOOGLE_CLOUD_PROJECT")
        endpoint = {"provider": "vertex", "project": project, "location": location}
        return genai.Client(vertexai=True, project=project, location=location, http_options=http), endpoint, None
    key = os.environ.get("GEMINI_API_KEY")
    if not key and Path(api_key_path).is_file():
        key = Path(api_key_path).read_text().strip()
        if key.startswith("{"):
            record = json.loads(key)
            key = record.get("api_key") or record.get("GEMINI_API_KEY")
    if not key and provider == "gemini":
        raise InfrastructureError("Missing Gemini credentials")
    return (genai.Client(api_key=key, http_options=http) if key else None), {"provider": provider}, key


class ExperimentClient:
    manages_budget = True
    def __init__(self, model_name, budget=None, api_key_path="Gemini_Key.json", timeout=120, temperature=0.2, role="search", max_attempts=4, fallback_models=None, provider="gemini", media_resolution=None):
        self.model_name, self.budget, self.timeout = model_name, budget, timeout
        if not 1 <= max_attempts <= 8:
            raise ValueError("max_attempts must be between 1 and 8")
        if provider not in PROVIDERS:
            raise ValueError("Unsupported provider")
        if media_resolution is not None and media_resolution not in MEDIA_RESOLUTIONS:
            raise ValueError("Unsupported media resolution")
        self.provider = provider
        self.media_resolution = media_resolution
        self.models = list(dict.fromkeys([model_name, *(fallback_models or [])]))
        self.active_model = model_name
        self.last_model = None
        self.max_attempts = max_attempts
        self.temperature = temperature
        self.role = role
        self.last_error = None
        self.session_path = None
        self.history = []
        if provider in ("openai", "anthropic"):
            from avo_vla.harness.llm_clients import make_model_client
            self.client, self.endpoint, self._api_key = make_model_client(model_name, provider, timeout)
        else:
            self.client, self.endpoint, self._api_key = make_genai_client(provider, timeout, api_key_path)

    def query(self, prompt, images=None, system_prompt=None, **kwargs):
        from google.genai import types
        from PIL import Image
        import numpy as np
        contents = [Image.fromarray(img) if isinstance(img, np.ndarray) else img for img in (images or [])]
        contents.append(prompt)
        if self.session_path:
            from avo_vla.evolution.experiment_store import atomic_json
            paths = []
            for i, img in enumerate(images or []):
                path = self.session_path.parent / "conversation_images" / f"{len(self.history)}_{i}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, np.asarray(img), allow_pickle=False)
                paths.append(str(path))
            self.history.append({"role": "user", "text": prompt, "images": paths})
            atomic_json(self.session_path, self.history)
            contents = []
            from avo_vla.agent.context_memory import conversation_context
            selected, memory, summary = conversation_context(self.history)
            atomic_json(self.session_path.parent / "context_memory.json", memory)
            if memory['archived_messages']:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(
                    text="Persistent evidence memory (exact archived messages remain accessible with read_session): " + summary)]))
            import io
            image_start = max(0, len(self.history) - 16)
            for index, item in enumerate(selected, start=memory['recent_start']):
                parts = [types.Part.from_text(text=item['text'])]
                if index < image_start and item.get('images'):
                    parts.append(types.Part.from_text(text='Earlier images remain available via read_session at message ' + str(index)))
                for path in (item.get('images', []) if index >= image_start else []):
                    out = io.BytesIO()
                    Image.fromarray(np.load(path, allow_pickle=False)).save(out, format='PNG')
                    parts.append(types.Part.from_bytes(data=out.getvalue(), mime_type='image/png'))
                contents.append(types.Content(role=item['role'], parts=parts))
        validator = kwargs.get("validator")
        models = getattr(self, 'models', [self.model_name])
        preferred = getattr(self, 'active_model', self.model_name)
        models = [preferred, *[m for m in models if m != preferred]]
        empty = False
        for attempt in range(1, self.max_attempts * len(models) + 1):
            self._request_model = models[(attempt - 1) // self.max_attempts]
            self._request_provider = getattr(self, 'provider', 'gemini')
            local_attempt = (attempt - 1) % self.max_attempts + 1
            timeout = self.timeout
            if self.budget:
                self.budget.charge("model_calls", role=self.role)
                timeout = min(timeout, self.budget.remaining_seconds())
            response = None
            request = contents
            if kwargs.get("format_reminder"):
                request = with_trailing_text(contents, RETRY_NUDGE if empty else FORMAT_REMINDER)
            try:
                response = self._generate_content(
                    model=self._request_model, contents=request,
                    config=types.GenerateContentConfig(
                        temperature=self.temperature, system_instruction=system_prompt,
                        max_output_tokens=8192,
                        response_mime_type=kwargs.get("response_mime_type"),
                        response_schema=kwargs.get("response_schema"),
                        media_resolution=MEDIA_RESOLUTIONS.get(getattr(self, "media_resolution", None)),
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                        http_options=types.HttpOptions(timeout=max(1, int(timeout * 1000)),
                            retry_options=types.HttpRetryOptions(attempts=1)),
                    ))
                text = response.text or ""
                if not text.strip() and native_tool_calls(response):
                    # Past ~180k prompt tokens Gemini often answers the text tool protocol with
                    # native function_call parts and no text; they carry the same calls.
                    text = json.dumps({"tool_calls": native_tool_calls(response)}, default=str)
                if not text.strip():
                    raise EmptyModelResponse("Empty model response")
                if validator:
                    try:
                        validator(text)
                    except (ValueError, KeyError, TypeError, AttributeError) as exc:
                        raise InvalidModelResponse("Malformed model response: " + str(exc)) from exc
            except Exception as exc:
                empty = isinstance(exc, EmptyModelResponse)
                code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                retryable = self._retryable(exc) or (str(code) == "404" and self._request_model != models[-1])
                self.last_error = f"Model call failed ({self._request_model}): {self._safe_error(exc)}"
                charged = bool(self.budget)
                if charged and str(code) == "429":
                    # A quota rejection does no model work; charging it would make each search's
                    # budget depend on how many searches share the quota.
                    self.budget.refund("model_calls", 1, role=self.role)
                    charged = False
                self._record_attempt(attempt, response, exc, retryable, charged)
                if not retryable:
                    raise InfrastructureError(self.last_error) from exc
                if attempt == self.max_attempts * len(models):
                    raise RecoverableInfrastructureError(self.last_error) from exc
                # Jitter spreads concurrent shards that hit the same quota window.
                if str(code) == "429":
                    # Quota windows are per minute; four 429s inside 17 s ended a pilot turn.
                    delay = min(15 * 2 ** (local_attempt - 1), 60) * random.uniform(0.75, 1.25)
                else:
                    delay = min(2 ** local_attempt, 16) * random.uniform(0.5, 1.5)
                if self.budget:
                    delay = min(delay, self.budget.remaining_seconds())
                logging.getLogger(__name__).warning("%s; retry %s/%s in %.1fs", self.last_error, attempt + 1, self.max_attempts * len(models), delay)
                time.sleep(delay)
                if self.budget:
                    self.budget.check()
            else:
                self._record_attempt(attempt, response, charged=bool(self.budget))
                break
        self.active_model = models[(attempt - 1) // self.max_attempts]
        self.last_model = self._request_model
        self.last_error = None
        if self.session_path:
            self.history.append({"role": "model", "text": text, "images": [], "model_name": self.last_model, "routing_model": self.active_model, "provider": self._request_provider})
            atomic_json(self.session_path, self.history)
        return AgentResponse(text, parse_tool_calls(text))

    def _generate_content(self, model, contents, config):
        return self.client.models.generate_content(model=model, contents=contents, config=config)

    def _safe_error(self, exc):
        value = str(exc)
        if getattr(self, "_api_key", None):
            value = value.replace(self._api_key, "[REDACTED]")
        return value[:1000]

    @staticmethod
    def _retryable(exc):
        if isinstance(exc, InvalidModelResponse):
            return True
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code is not None:
            try:
                code = int(code)
            except (ValueError, TypeError):
                return False
            return code in {408, 429, 500, 502, 503, 504}
        import httpx
        return isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError))

    def _record_attempt(self, attempt, response, error=None, retryable=False, charged=False):
        # Persist metadata, never API credentials, request headers or image payloads.
        record = {"event": "model_attempt", "role": self.role, "model": getattr(self, "_request_model", self.model_name),
                  "provider": getattr(self, "_request_provider", "gemini"),
                  "endpoint": getattr(self, "endpoint", None),
                  "budget_unit": "api_request",
                  "charged": charged,
                  "attempt": attempt, "time": time.time(), "ok": error is None,
                  "retryable": retryable, "error_type": type(error).__name__ if error else None,
                  "error": self._safe_error(error) if error else None,
                  "status_code": getattr(error, "code", None) or getattr(error, "status_code", None)}
        if response is not None:
            record["candidates"] = [
                {"finish_reason": str(getattr(c, "finish_reason", None)),
                 "finish_message": getattr(c, "finish_message", None),
                 "parts": [{"text_length": len(getattr(p, "text", None) or ""),
                            "thought": bool(getattr(p, "thought", False)),
                            "function_call": bool(getattr(p, "function_call", None)),
                            "function_name": getattr(getattr(p, "function_call", None), "name", None)}
                           for p in (getattr(getattr(c, "content", None), "parts", None) or [])]}
                for c in (getattr(response, "candidates", None) or [])]
            record["block_reason"] = str(getattr(getattr(response, "prompt_feedback", None), "block_reason", None))
            usage = getattr(response, "usage_metadata", None)
            record["tokens"] = {k: getattr(usage, k, None) for k in
                                ("prompt_token_count", "candidates_token_count", "thoughts_token_count", "total_token_count")}
        if self.budget and hasattr(self.budget, "store"):
            self.budget.store.record(record)
        elif self.session_path:
            with (self.session_path.parent / "model_attempts.jsonl").open("a") as stream:
                stream.write(json.dumps(record, default=str) + "\n")

    def start_scene_session(self, scene_tag="", session_path=None):
        if session_path:
            self.session_path = Path(session_path)
            self.history = json.loads(self.session_path.read_text()) if self.session_path.exists() else []
            previous = next((m.get("routing_model", m.get("model_name")) for m in reversed(self.history) if m.get("routing_model", m.get("model_name")) in getattr(self,"models",[])), None)
            if previous: self.active_model = previous

    def reset_history(self):
        self.history = []
        self.session_path = None


JUDGMENT_SCHEMA = {
    "type": "OBJECT",
    "properties": {"judgment": {"type": "STRING", "enum": ["YES", "NO", "UNKNOWN"]},
                   "confidence": {"type": "NUMBER"}, "reason": {"type": "STRING"}},
    "required": ["judgment", "reason"],
}


class ExperimentVision:
    def __init__(self, client):
        self.client = client
        self.client.role = "vision"
        self.model_name = client.model_name

    def _query(self, prompt, images, validator=None, schema=None):
        return self.client.query(prompt, images=[i for i in images if i is not None],
            system_prompt="Describe only observable evidence. Report uncertainty; never assume an action succeeded.",
            validator=validator, response_mime_type="application/json" if validator else None,
            response_schema=schema).text

    def inspect(self, image, query):
        return self._query(query, [image])

    @staticmethod
    def _validate_judgment(text):
        obj = parse_json(text)
        if obj["judgment"].upper() not in {"YES", "NO", "UNKNOWN"}:
            raise ValueError("judgment must be YES, NO or UNKNOWN")

    def judge_subgoal(self, task_goal, subgoal, pre_front_img=None, post_front_img=None, wrist_img=None, criterion=None):
        try:
            text = self._query(
                f"Task: {task_goal}\nRequested action: {subgoal}\nCriterion: {criterion or subgoal}\n"
                "Images: before, after, wrist (when available). Judge physical completion, not intention. "
                'Return JSON {"judgment":"YES|NO|UNKNOWN","confidence":0.0,"reason":"visible evidence"}.',
                [pre_front_img, post_front_img, wrist_img], validator=self._validate_judgment,
                schema=JUDGMENT_SCHEMA)
        except RecoverableInfrastructureError as exc:
            if not isinstance(exc.__cause__, InvalidModelResponse):
                raise
            # The model answered but never in the required shape: no visual evidence either
            # way, which is UNKNOWN rather than an invalid rollout. Transport failures still raise.
            self.client.last_error = None
            return {"judgment": "UNKNOWN", "action_completed": False, "confidence": 0.0,
                    "reason": "Malformed model response after all attempts", "degraded": "malformed_response",
                    "model": getattr(self.client, "_request_model", None) or self.model_name}
        try:
            obj = parse_json(text)
            verdict = obj["judgment"].upper()
            if verdict not in ("YES", "NO", "UNKNOWN"):
                raise ValueError("Invalid judgment")
            return {**obj, "judgment": verdict, "action_completed": verdict == "YES", "model": self.client.last_model or self.model_name}
        except (ValueError, KeyError, AttributeError) as exc:
            self.client.last_error = f"Malformed visual judgment: {text[:160]}"
            raise InfrastructureError(self.client.last_error) from exc

    def verify(self, task_goal, subgoal, pre_front_img=None, post_front_img=None, wrist_img=None, criterion=None):
        return self.judge_subgoal(task_goal, subgoal, pre_front_img, post_front_img, wrist_img, criterion)

    def locate_all(self, image, queries):
        text = self._query("Locate these entities: " + json.dumps(queries) +
            '. Return JSON keyed by query, each {"detected":bool,"point":[y,x],"position":"description",'
            '"confidence":0.0}. Coordinates are normalized to 0..1000. If occluded or ambiguous use detected=false.',
            [image], validator=parse_json)
        try:
            return parse_json(text)
        except ValueError as exc:
            self.client.last_error = "Malformed localization response"
            raise InfrastructureError(self.client.last_error) from exc

    def locate(self, image, query):
        return self.locate_all(image, [query]).get(query, {"detected": False})

    def track_swap(self, before, after, initial, trajectory_frames=None):
        text = self._query(
            f"Track the entity initially described as {initial} through the chronological frames. "
            'Return JSON {"final_position":"description or unknown"}. Do not guess an identity from endpoints.',
            trajectory_frames or [before, after], validator=parse_json)
        try:
            return parse_json(text).get("final_position", "unknown")
        except ValueError as exc:
            self.client.last_error = "Malformed tracking response"
            raise InfrastructureError(self.client.last_error) from exc

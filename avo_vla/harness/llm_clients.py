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

"""Model-agnostic LLM/VLM transports behind a unified generate_content(model, contents, config) interface.

Supports:
- Standard Anthropic Messages API (`ANTHROPIC_API_KEY`, optional `ANTHROPIC_BASE_URL`)
- Standard OpenAI Responses / compatible HTTP APIs (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL` for OpenAI, vLLM, SGLang, LiteLLM, Ollama)
- Standard Gemini Developer API (`GEMINI_API_KEY`)
- Optional Google Cloud Vertex AI (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`)
"""
import base64
import hashlib
import io
import os
import tempfile
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

from avo_vla.harness.contracts import InfrastructureError

ANTHROPIC_API_VERSION = "2023-06-01"
ANTHROPIC_VERTEX_VERSION = "vertex-2023-10-16"
MAX_IMAGES = 100
MAX_TOKENS = 64000
CLIP_NOTE = "[Video clip sent as {n} frames: one per second from its start, then its last frame.]"
ELIDED_IMAGES = "[The images sent with this message are omitted: the endpoint accepts at most {n} images per request.]"
EFFORTS = ("low", "medium", "high")
OPENAI_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


class ClaudeAPIError(RuntimeError):
    """An HTTP or transport failure; .code follows the HTTP status the harness retries on."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


LLMAPIError = ClaudeAPIError


def clip_frames(data, cache=None):
    """PNG bytes of an mp4 clip's frames at 1 fps from t = 0, plus the last frame."""
    key = hashlib.sha256(data).hexdigest()
    if cache is not None and key in cache:
        cache.move_to_end(key)
        return cache[key]
    import imageio
    from PIL import Image
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "clip.mp4")
        with open(path, "wb") as f:
            f.write(data)
        reader = imageio.get_reader(path, format="ffmpeg")
        fps = float(reader.get_meta_data().get("fps") or 30.0)
        frames = [np.asarray(f) for f in reader]
        reader.close()
    if not frames:
        raise ValueError("video clip has no frames")
    picks = sorted({*range(0, len(frames), max(1, round(fps))), len(frames) - 1})
    out = []
    for i in picks:
        buf = io.BytesIO()
        Image.fromarray(frames[i]).save(buf, format="PNG")
        out.append(buf.getvalue())
    if cache is not None:
        cache[key] = out
        while len(cache) > 64:
            cache.popitem(last=False)
    return out


def _part_from_item(item):
    """Normalize PIL Image, numpy array, raw string, or genai Part."""
    from google.genai import types
    if isinstance(item, str):
        return types.Part.from_text(text=item)
    if isinstance(item, np.ndarray):
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(item).save(buf, format="PNG")
        return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")
    if hasattr(item, "save") and not hasattr(item, "inline_data"):
        buf = io.BytesIO()
        item.save(buf, format="PNG")
        return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")
    return item


def _normalize_contents(contents):
    from google.genai import types
    if isinstance(contents, str):
        return [types.Content(role="user", parts=[types.Part.from_text(text=contents)])]
    out = []
    loose = []
    for item in contents:
        if isinstance(item, types.Content):
            if loose:
                out.append(types.Content(role="user", parts=loose))
                loose = []
            out.append(item)
        else:
            loose.append(_part_from_item(item))
    if loose:
        out.append(types.Content(role="user", parts=loose))
    return out


def _image(data, mime):
    return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": base64.b64encode(data).decode()}}


def to_messages(contents, frame_cache=None):
    """genai Contents -> Anthropic messages grouped per part for image elision."""
    messages = []
    for content in _normalize_contents(contents):
        role = "assistant" if content.role == "model" else "user"
        groups = []
        for part in content.parts or []:
            if getattr(part, "function_call", None) or getattr(part, "function_response", None):
                raise NotImplementedError("function calling is not supported on the Anthropic path")
            if getattr(part, "thought", None):
                continue
            data = getattr(part, "inline_data", None)
            if data is not None:
                mime = data.mime_type or ""
                if mime.startswith("video/"):
                    frames = clip_frames(data.data, frame_cache)
                    groups.append([{"type": "text", "text": CLIP_NOTE.format(n=len(frames))},
                                   *(_image(f, "image/png") for f in frames)])
                elif mime.startswith("image/"):
                    groups.append([_image(data.data, mime)])
                else:
                    raise ValueError(f"unsupported media type {mime!r}")
            elif getattr(part, "text", None):
                groups.append([{"type": "text", "text": part.text}])
        if not groups:
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += groups
        else:
            messages.append({"role": role, "content": groups})
    return messages


def elide_images(messages, max_images=MAX_IMAGES):
    """Flatten groups into blocks; past max_images, groups with images after the first message are
    replaced oldest-first by a note. Returns (messages, images elided)."""
    def images(group):
        return sum(b["type"] == "image" for b in group)
    total = sum(images(g) for m in messages for g in m["content"])
    elided = 0
    for m in messages[1:]:
        for i, group in enumerate(m["content"]):
            if total <= max_images:
                break
            n = images(group)
            if n:
                m["content"][i] = [{"type": "text", "text": ELIDED_IMAGES.format(n=max_images)}]
                total, elided = total - n, elided + n
    if total > max_images:
        raise ValueError(f"first message alone carries {total} images (> {max_images})")
    return [{"role": m["role"], "content": [b for g in m["content"] for b in g]} for m in messages], elided


def _thinking(config):
    tc = getattr(config, "thinking_config", None)
    if tc is None:
        return {}
    if getattr(tc, "thinking_budget", None) is not None:
        raise ValueError("thinking_budget has no Anthropic equivalent; use thinking_level")
    level = getattr(tc, "thinking_level", None)
    level = getattr(level, "value", level)
    level = str(level).lower() if level is not None else None
    if level not in EFFORTS:
        raise ValueError(f"thinking_level {level!r} is not one of {EFFORTS}")
    return {"thinking": {"type": "adaptive"}, "output_config": {"effort": level}}


class AnthropicClient:
    """Direct Anthropic Messages API client (`ANTHROPIC_API_KEY`)."""

    def __init__(self, api_key=None, base_url=None, timeout=300, session=None, max_tokens=MAX_TOKENS,
                 max_images=MAX_IMAGES):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key and session is None:
            raise InfrastructureError("Missing Anthropic credentials (set ANTHROPIC_API_KEY)")
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        if session is None:
            import requests
            session = requests.Session()
            session.headers.update({
                "x-api-key": self.api_key,
                "anthropic-version": ANTHROPIC_API_VERSION,
                "content-type": "application/json",
            })
        self.session, self.timeout = session, timeout
        self.max_tokens, self.max_images = max_tokens, max_images
        self.endpoint = {"provider": "anthropic", "base_url": self.base_url,
                         "max_tokens": max_tokens, "max_images": max_images}
        self.frame_cache = OrderedDict()
        self.models = self

    def url(self, model=None):
        return f"{self.base_url}/v1/messages"

    def body(self, model, contents, config):
        messages, elided = elide_images(to_messages(contents, self.frame_cache), self.max_images)
        max_tok = getattr(config, "max_output_tokens", None) or self.max_tokens
        body = {"model": model, "max_tokens": max_tok, "messages": messages, **_thinking(config)}
        system = getattr(config, "system_instruction", None)
        if system:
            body["system"] = system if isinstance(system, str) else str(system)
        return body, elided

    def generate_content(self, model, contents, config=None):
        import requests
        body, elided = self.body(model, contents, config)
        http = getattr(config, "http_options", None)
        timeout = http.timeout / 1000 if http is not None and getattr(http, "timeout", None) else self.timeout
        try:
            r = self.session.post(self.url(model), json=body, timeout=timeout)
        except requests.Timeout as exc:
            raise ClaudeAPIError(408, f"timeout after {timeout:.0f}s") from exc
        except requests.ConnectionError as exc:
            raise ClaudeAPIError(503, f"connection error: {exc}") from exc
        if not r.ok:
            raise ClaudeAPIError(503 if r.status_code == 529 else r.status_code, r.text[:500])
        return to_response(r.json(), elided)


class ClaudeVertexClient:
    """Optional Vertex Anthropic rawPredict client (requires user GOOGLE_CLOUD_PROJECT)."""

    def __init__(self, timeout=300, project=None, location=None, session=None, max_tokens=MAX_TOKENS,
                 max_images=MAX_IMAGES):
        self.project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self.location = location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
        if not self.project:
            raise InfrastructureError("Vertex provider needs GOOGLE_CLOUD_PROJECT")
        if session is None:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession
            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            session = AuthorizedSession(credentials)
        self.session, self.timeout = session, timeout
        self.max_tokens, self.max_images = max_tokens, max_images
        self.endpoint = {"provider": "vertex-anthropic", "project": self.project, "location": self.location,
                         "max_tokens": max_tokens, "max_images": max_images}
        self.frame_cache = OrderedDict()
        self.models = self

    def url(self, model):
        host = "aiplatform.googleapis.com" if self.location == "global" else f"{self.location}-aiplatform.googleapis.com"
        return (f"https://{host}/v1/projects/{self.project}/locations/{self.location}"
                f"/publishers/anthropic/models/{model}:rawPredict")

    def body(self, contents, config):
        messages, elided = elide_images(to_messages(contents, self.frame_cache), self.max_images)
        body = {"anthropic_version": ANTHROPIC_VERTEX_VERSION, "max_tokens": self.max_tokens, "messages": messages,
                **_thinking(config)}
        system = getattr(config, "system_instruction", None)
        if system:
            body["system"] = system if isinstance(system, str) else str(system)
        return body, elided

    def generate_content(self, model, contents, config=None):
        import requests
        body, elided = self.body(contents, config)
        http = getattr(config, "http_options", None)
        timeout = http.timeout / 1000 if http is not None and getattr(http, "timeout", None) else self.timeout
        try:
            r = self.session.post(self.url(model), json=body, timeout=timeout)
        except requests.Timeout as exc:
            raise ClaudeAPIError(408, f"timeout after {timeout:.0f}s") from exc
        except requests.ConnectionError as exc:
            raise ClaudeAPIError(503, f"connection error: {exc}") from exc
        if not r.ok:
            raise ClaudeAPIError(503 if r.status_code == 529 else r.status_code, r.text[:500])
        return to_response(r.json(), elided)


def to_response(data, images_elided=0):
    """Anthropic Messages response -> the genai response fields the harness reads."""
    from google.genai import types
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    usage = data.get("usage") or {}
    prompt = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    content = types.Content(role="model", parts=[types.Part.from_text(text=text)])
    return SimpleNamespace(
        text=text, candidates=[SimpleNamespace(content=content, finish_reason=data.get("stop_reason"))],
        usage_metadata=SimpleNamespace(prompt_token_count=prompt, candidates_token_count=usage.get("output_tokens"),
                                       thoughts_token_count=None),
        function_calls=None, stop_reason=data.get("stop_reason"), images_elided=images_elided)


def _openai_image(data, mime):
    return {"type": "input_image", "image_url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}


def to_openai_input(contents, frame_cache=None):
    """genai Contents -> OpenAI Responses input messages (grouped per part for image elision)."""
    messages = []
    for content in _normalize_contents(contents):
        role = "assistant" if content.role == "model" else "user"
        text_type = "output_text" if role == "assistant" else "input_text"
        groups = []
        for part in content.parts or []:
            if getattr(part, "function_call", None) or getattr(part, "function_response", None):
                raise NotImplementedError("function calling is not supported on the OpenAI path")
            if getattr(part, "thought", None):
                continue
            data = getattr(part, "inline_data", None)
            if data is not None:
                mime = data.mime_type or ""
                if mime.startswith("video/"):
                    frames = clip_frames(data.data, frame_cache)
                    groups.append([{"type": "input_text", "text": CLIP_NOTE.format(n=len(frames))},
                                   *(_openai_image(f, "image/png") for f in frames)])
                elif mime.startswith("image/"):
                    groups.append([_openai_image(data.data, mime)])
                else:
                    raise ValueError(f"unsupported media type {mime!r}")
            elif getattr(part, "text", None):
                groups.append([{"type": text_type, "text": part.text}])
        if not groups:
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += groups
        else:
            messages.append({"role": role, "content": groups})
    return messages


def elide_openai_images(messages, max_images=MAX_IMAGES):
    """Flatten groups into blocks; past max_images, groups with images after the first message are
    replaced oldest-first by a note. Returns (messages, images elided)."""
    def images(group):
        return sum(b["type"] == "input_image" for b in group)
    total = sum(images(g) for m in messages for g in m["content"])
    elided = 0
    for m in messages[1:]:
        for i, group in enumerate(m["content"]):
            if total <= max_images:
                break
            n = images(group)
            if n:
                m["content"][i] = [{"type": "input_text", "text": ELIDED_IMAGES.format(n=max_images)}]
                total, elided = total - n, elided + n
    if total > max_images:
        raise ValueError(f"first message alone carries {total} images (> {max_images})")
    return [{"role": m["role"], "content": [b for g in m["content"] for b in g]} for m in messages], elided


def _openai_reasoning(config):
    tc = getattr(config, "thinking_config", None)
    if tc is None:
        return {}
    if getattr(tc, "thinking_budget", None) is not None:
        raise ValueError("thinking_budget has no OpenAI Responses equivalent; use thinking_level")
    level = getattr(tc, "thinking_level", None)
    level = getattr(level, "value", level)
    level = str(level).lower() if level is not None else None
    if level not in OPENAI_EFFORTS:
        raise ValueError(f"thinking_level {level!r} is not one of {OPENAI_EFFORTS}")
    return {"reasoning": {"effort": level}}


class OpenAIClient:
    """Standard OpenAI-compatible HTTP client (`OPENAI_API_KEY` + optional `OPENAI_BASE_URL`)."""

    def __init__(self, api_key=None, base_url=None, timeout=300, session=None, max_tokens=MAX_TOKENS,
                 max_images=MAX_IMAGES):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key and session is None:
            raise InfrastructureError("Missing OpenAI credentials (set OPENAI_API_KEY)")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if session is None:
            import requests
            session = requests.Session()
            session.headers.update({
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            })
        self.session, self.timeout = session, timeout
        self.max_tokens, self.max_images = max_tokens, max_images
        self.endpoint = {"provider": "openai", "base_url": self.base_url,
                         "max_tokens": max_tokens, "max_images": max_images}
        self.frame_cache = OrderedDict()
        self.models = self

    def url(self, model=None):
        return f"{self.base_url}/responses"

    def body(self, model, contents, config):
        messages, elided = elide_openai_images(to_openai_input(contents, self.frame_cache), self.max_images)
        clean_model = model.split("/", 1)[-1] if model.startswith("openai/") else model
        max_tok = getattr(config, "max_output_tokens", None) or self.max_tokens
        body = {"model": clean_model, "input": messages, "max_output_tokens": max_tok,
                "stream": False, **_openai_reasoning(config)}
        system = getattr(config, "system_instruction", None)
        if system:
            body["instructions"] = system if isinstance(system, str) else str(system)
        return body, elided

    def generate_content(self, model, contents, config=None):
        import requests
        body, elided = self.body(model, contents, config)
        http = getattr(config, "http_options", None)
        timeout = http.timeout / 1000 if http is not None and getattr(http, "timeout", None) else self.timeout
        try:
            r = self.session.post(self.url(model), json=body, timeout=timeout)
        except requests.Timeout as exc:
            raise ClaudeAPIError(408, f"timeout after {timeout:.0f}s") from exc
        except requests.ConnectionError as exc:
            raise ClaudeAPIError(503, f"connection error: {exc}") from exc
        if not r.ok:
            raise ClaudeAPIError(503 if r.status_code == 529 else r.status_code, r.text[:500])
        return to_openai_response(r.json(), elided)


class OpenAIVertexClient:
    """Optional Vertex OpenAI Responses client (requires user GOOGLE_CLOUD_PROJECT / OPENAI_VERTEX_PROJECT)."""

    def __init__(self, timeout=300, project=None, location=None, session=None, max_tokens=MAX_TOKENS,
                 max_images=MAX_IMAGES):
        self.project = project or os.environ.get("OPENAI_VERTEX_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self.location = location or os.environ.get("OPENAI_VERTEX_LOCATION") or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
        if not self.project:
            raise InfrastructureError("Vertex OpenAI provider needs OPENAI_VERTEX_PROJECT or GOOGLE_CLOUD_PROJECT")
        if session is None:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession
            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            session = AuthorizedSession(credentials)
        self.session, self.timeout = session, timeout
        self.max_tokens, self.max_images = max_tokens, max_images
        self.endpoint = {"provider": "vertex-openai", "project": self.project, "location": self.location,
                         "max_tokens": max_tokens, "max_images": max_images}
        self.frame_cache = OrderedDict()
        self.models = self

    def url(self, model=None):
        host = "aiplatform.googleapis.com" if self.location == "global" else f"{self.location}-aiplatform.googleapis.com"
        return (f"https://{host}/v1/projects/{self.project}/locations/{self.location}"
                f"/publishers/openai/v1/responses")

    def body(self, model, contents, config):
        messages, elided = elide_openai_images(to_openai_input(contents, self.frame_cache), self.max_images)
        clean_model = model.split("/", 1)[-1] if model.startswith("openai/") else model
        body = {"model": clean_model, "input": messages, "max_output_tokens": self.max_tokens,
                "stream": False, **_openai_reasoning(config)}
        system = getattr(config, "system_instruction", None)
        if system:
            body["instructions"] = system if isinstance(system, str) else str(system)
        return body, elided

    def generate_content(self, model, contents, config=None):
        import requests
        body, elided = self.body(model, contents, config)
        http = getattr(config, "http_options", None)
        timeout = http.timeout / 1000 if http is not None and getattr(http, "timeout", None) else self.timeout
        try:
            r = self.session.post(self.url(model), json=body, timeout=timeout)
        except requests.Timeout as exc:
            raise ClaudeAPIError(408, f"timeout after {timeout:.0f}s") from exc
        except requests.ConnectionError as exc:
            raise ClaudeAPIError(503, f"connection error: {exc}") from exc
        if not r.ok:
            raise ClaudeAPIError(503 if r.status_code == 529 else r.status_code, r.text[:500])
        return to_openai_response(r.json(), elided)


def to_openai_response(data, images_elided=0):
    """OpenAI Responses API payload -> the genai response fields the harness reads."""
    from google.genai import types
    text = "".join(
        c.get("text", "")
        for item in (data.get("output") or [])
        for c in (item.get("content") or [])
        if isinstance(c, dict) and c.get("type") in ("output_text", "text", None)
    )
    usage = data.get("usage") or {}
    prompt = usage.get("input_tokens") or 0
    candidates_tok = usage.get("output_tokens")
    thoughts_tok = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
    stop = data.get("status") or data.get("stop_reason")
    content = types.Content(role="model", parts=[types.Part.from_text(text=text)])
    return SimpleNamespace(
        text=text, candidates=[SimpleNamespace(content=content, finish_reason=stop)],
        usage_metadata=SimpleNamespace(prompt_token_count=prompt, candidates_token_count=candidates_tok,
                                       thoughts_token_count=thoughts_tok),
        function_calls=None, stop_reason=stop, images_elided=images_elided)


def make_model_client(model, provider="auto", timeout=300):
    """Return (client, endpoint, secret) for OpenAI, Anthropic, Gemini Developer API, or optional Vertex."""
    if provider == "auto":
        if model.startswith("claude-"):
            provider = "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "vertex"
        elif model.startswith(("gpt-", "o1-", "o3-", "o4-", "openai/")):
            provider = "openai" if os.environ.get("OPENAI_API_KEY") else "vertex"
        else:
            provider = "gemini" if os.environ.get("GEMINI_API_KEY") else "vertex"

    if provider == "anthropic":
        client = AnthropicClient(timeout=timeout)
        return client, client.endpoint, client.api_key
    if provider == "openai":
        client = OpenAIClient(timeout=timeout)
        return client, client.endpoint, client.api_key
    if model.startswith("claude-") and provider == "vertex":
        client = ClaudeVertexClient(timeout=timeout)
        return client, client.endpoint, None
    if model.startswith(("gpt-", "o1-", "o3-", "o4-", "openai/")) and provider == "vertex":
        client = OpenAIVertexClient(timeout=timeout)
        return client, client.endpoint, None
    if model.startswith("claude-"):
        raise ValueError(f"Unsupported provider {provider!r} for Claude model (use 'anthropic' or 'vertex')")
    if model.startswith(("gpt-", "o1-", "o3-", "o4-", "openai/")):
        raise ValueError(f"Unsupported provider {provider!r} for OpenAI model (use 'openai' or 'vertex')")
    from avo_vla.agent.experiment_client import make_genai_client
    return make_genai_client(provider, timeout)

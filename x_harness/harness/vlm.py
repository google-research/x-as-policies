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
"""One interface to the vision-language models that write, revise and rescue policy code.

    vlm = make_vlm("anthropic", model="<model id>")          # or "openai", "openrouter", "local", "gemini", "vertex", "auto"
    reply = vlm.generate(["Describe the scene.", image], system="You control a robot.", effort="high")
    reply.text, reply.input_tokens, reply.output_tokens, reply.latency_s

contents is a string, a list of parts (one user message), or a list of messages {"role": "user" | "assistant",
"parts": [...]}. A part is a string, an image (uint8 (H, W, 3) array, or {"png": bytes} / {"jpeg": bytes}), or a
video {"video": frames, "fps": f}, which is sent as one frame per second from its start plus its last frame.

Providers (standard library HTTP only; nothing is imported for a provider that is not used):
  openai      OpenAI Responses API                    OPENAI_API_KEY, OPENAI_BASE_URL
  local       any OpenAI-compatible chat server       OPENAI_BASE_URL (default http://127.0.0.1:8080/v1); for
              example vLLM, SGLang or Ollama serving an open-weight model; no key needed
  openrouter  OpenRouter OpenAI-compatible API        OPENROUTER_API_KEY (or OPENAI_API_KEY), OPENROUTER_BASE_URL
  anthropic   Anthropic Messages API                  ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL
  gemini      Gemini API                              GEMINI_API_KEY
  vertex      Gemini on Vertex AI                     GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, and application
              default credentials (needs google-auth) or GOOGLE_OAUTH_ACCESS_TOKEN

The model id is an argument or XHARNESS_VLM_MODEL; no model id is built in, because ids change faster than code
(PAPER_VLMS lists the models of the paper by name, for reference).

Two helpers keep runs cheap and repeatable:
  CachedVLM(client, ReplyCache(path))   stores every reply under a hash of its request, so a repeated request (a
                                        re-run, a resumed evolution) is answered from the file without a call
  ScriptedVLM(script)                   answers from a script and records what it was asked: the stand-in for a
                                        model in tests and in the zero-API examples
Endpoints accept a limited number of images per request: past max_images, the oldest image groups after the first
message are replaced by a note. HTTP failures raise VLMError with the status code; 429 and 5xx are retried with
backoff (within the call's timeout budget), while 408 timeouts are not retried. The request and reply shapes are
tested with a fake transport (tests/test_vlm.py); no test calls a live endpoint.
"""
import base64
import hashlib
import http.client
import json
import os
import random
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass

import numpy as np

from x_harness.core.errors import InfrastructureError

EFFORTS = ("low", "medium", "high")
OPENAI_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
MAX_IMAGES = 100
MAX_TOKENS = 64000
DEFAULT_ANTHROPIC_MAX_TOKENS = 8192
LOCAL_DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
ANTHROPIC_API_VERSION = "2023-06-01"
ANTHROPIC_THINKING_MODES = ("auto", "adaptive", "budget")
ANTHROPIC_BUDGET_PREFIXES = ("claude-3-7-", "claude-sonnet-4", "claude-opus-4", "claude-haiku-4")
THINKING_BUDGETS = {"low": 1024, "medium": 8192, "high": 24576}
CLIP_NOTE = "[Video clip sent as {n} frames: one per second from its start, then its last frame.]"
ELIDED_IMAGES = "[The images sent with this message are omitted: the endpoint accepts at most {n} images per request.]"
RETRY_CODES = (429, 500, 502, 503, 504)
MODEL_ENV, PROVIDER_ENV, EFFORT_ENV = "XHARNESS_VLM_MODEL", "XHARNESS_VLM_PROVIDER", "XHARNESS_VLM_EFFORT"
MAX_TOKENS_ENV = "XHARNESS_VLM_MAX_TOKENS"
# The models of the paper: short name -> (name in the paper, provider here, role). Pass the id your account or
# your local server exposes as model=...; the two Qwen names are the served open-weight models (FP8).
PAPER_VLMS = {
    "flash": ("Gemini 3.8 Flash", "gemini or vertex", "writes policy code in most studies"),
    "sonnet": ("Claude Sonnet 5.5", "anthropic", "writes policy code in most studies"),
    "opus": ("Claude Opus 5.5", "anthropic", "writes policy code in most studies"),
    "argon": ("Gemini 4 Argon", "gemini or vertex", "run-time tier study; pool candidates"),
    "astra": ("GPT-6 Astra", "openai", "selection-gate study; pool candidates"),
    "flash-lite": ("Gemini 3.5 Flash-Lite", "gemini or vertex", "in-loop sub-goals at the lighter model scale"),
    "qwen-35b": ("Qwen3.6-35B-A3B-FP8", "local", "local open-weight rescue, no API"),
    "qwen-27b": ("Qwen3.6-27B-FP8", "local", "local open-weight rescue, no API"),
}
PROVIDERS = ("openai", "local", "openrouter", "anthropic", "gemini", "vertex")


class VLMError(InfrastructureError):
    """An HTTP or transport failure of a model endpoint; .code is the HTTP status (408 timeout, 503 unreachable)."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = int(code)

    @property
    def retryable(self):
        return self.code in RETRY_CODES


@dataclass
class VLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    latency_s: float = 0.0
    finish: str = None
    images_elided: int = 0
    model: str = None
    provider: str = None
    cached: bool = False


# ---------------------------------------------------------------- parts
def png_bytes(image):
    """A PNG file of a uint8 (H, W, 3) image (standard library only)."""
    a = np.ascontiguousarray(image)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"an image must be uint8 (H, W, 3), got {a.dtype} {a.shape}")
    h, w = a.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def sample_video_frames(frames, fps=30.0):
    """One frame per second from the start of a clip, then its last frame."""
    n = len(frames)
    if n == 0:
        return []
    step = max(1, int(round(float(fps))))
    index = list(range(0, n, step))
    if index[-1] != n - 1:
        index.append(n - 1)
    return [frames[i] for i in index]


def _blocks(part):
    """One part as a group of provider-neutral blocks: {"text": str} or {"image": bytes, "mime": str}."""
    if isinstance(part, str):
        return [{"text": part}] if part else []
    if isinstance(part, np.ndarray):
        return [{"image": png_bytes(part), "mime": "image/png"}]
    if isinstance(part, dict):
        if "png" in part:
            return [{"image": bytes(part["png"]), "mime": "image/png"}]
        if "jpeg" in part:
            return [{"image": bytes(part["jpeg"]), "mime": "image/jpeg"}]
        if "video" in part:
            frames = sample_video_frames(part["video"], part.get("fps", 30.0))
            return [{"text": CLIP_NOTE.format(n=len(frames))}] + [b for f in frames for b in _blocks(f)]
        if "text" in part:
            return _blocks(part["text"])
    raise ValueError(f"unsupported part of type {type(part).__name__}")


def normalize(contents):
    """contents -> [{"role": "user" | "assistant", "groups": [[block, ...], ...]}], consecutive messages of one role
    merged. Each part is one group, the unit that image elision keeps or drops."""
    if isinstance(contents, str):
        contents = [contents]
    if not all(isinstance(c, dict) and "role" in c for c in contents):
        contents = [{"role": "user", "parts": list(contents)}]
    messages = []
    for content in contents:
        role = "assistant" if content["role"] in ("assistant", "model") else "user"
        parts = content.get("parts")
        parts = [parts] if isinstance(parts, (str, np.ndarray, dict)) else list(parts or [])
        groups = [g for g in (_blocks(p) for p in parts) if g]
        if not groups:
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["groups"] += groups
        else:
            messages.append({"role": role, "groups": groups})
    return messages


def elide_images(messages, max_images=MAX_IMAGES):
    """Past max_images, groups with images after the first message are replaced, oldest first, by a note.
    Returns (messages with their groups flattened into "blocks", number of images left out)."""
    def images(group):
        return sum("image" in b for b in group)
    total = sum(images(g) for m in messages for g in m["groups"])
    elided = 0
    for m in messages[1:]:
        for i, group in enumerate(m["groups"]):
            if total <= max_images:
                break
            n = images(group)
            if n:
                m["groups"][i] = [{"text": ELIDED_IMAGES.format(n=max_images)}]
                total, elided = total - n, elided + n
    if total > max_images:
        raise ValueError(f"the first message alone carries {total} images (more than {max_images})")
    return [{"role": m["role"], "blocks": [b for g in m["groups"] for b in g]} for m in messages], elided


def _b64(data):
    return base64.b64encode(data).decode()


_HTTP_POOL = {}
_HTTP_POOL_LOCK = threading.Lock()
_HTTP_POOL_MAX_PER_KEY = 4
_PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
_STALE_CONN_ERRORS = (http.client.RemoteDisconnected, http.client.BadStatusLine, http.client.CannotSendRequest,
                      ConnectionResetError, BrokenPipeError)


def _has_proxy_env():
    return any(os.environ.get(k) for k in _PROXY_ENV_VARS)


def _urllib_post(url, headers, payload, timeout):
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except TimeoutError as exc:
        raise VLMError(408, f"timeout after {timeout:.0f}s") from exc
    except (urllib.error.URLError, OSError) as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise VLMError(408, f"timeout after {timeout:.0f}s") from exc
        raise VLMError(503, f"connection error: {exc}") from exc


def _pool_get(key, timeout):
    with _HTTP_POOL_LOCK:
        bucket = _HTTP_POOL.get(key)
        if bucket:
            conn = bucket.pop()
            conn.timeout = timeout
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(timeout)
                except OSError:
                    conn.close()
                    return None, False
            return conn, True
    return None, False


def _pool_put(key, conn):
    with _HTTP_POOL_LOCK:
        bucket = _HTTP_POOL.setdefault(key, [])
        if len(bucket) < _HTTP_POOL_MAX_PER_KEY:
            bucket.append(conn)
            return
    try:
        conn.close()
    except OSError:
        pass


def _close_http_pool():
    """Close and clear all pooled keep-alive connections (used by tests and cleanup)."""
    with _HTTP_POOL_LOCK:
        conns = [c for bucket in _HTTP_POOL.values() for c in bucket]
        _HTTP_POOL.clear()
    for conn in conns:
        try:
            conn.close()
        except OSError:
            pass


def _new_conn(scheme, host, port, timeout):
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    return cls(host, port, timeout=timeout)


def http_post(url, headers, body, timeout):
    """(status, text) of one JSON POST using pooled keep-alive connections (urllib fallback when proxies are set).
    Timeouts are reported as 408 and unreachable servers as 503."""
    payload = json.dumps(body).encode()
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if _has_proxy_env() or scheme not in ("http", "https") or not parsed.hostname:
        return _urllib_post(url, headers, payload, timeout)
    host = parsed.hostname
    port = parsed.port or (443 if scheme == "https" else 80)
    target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    key = (scheme, host, port)
    req_headers = dict(headers)
    if not any(k.lower() == "connection" for k in req_headers):
        req_headers["Connection"] = "keep-alive"
    conn, reused = _pool_get(key, timeout)
    if conn is None:
        conn = _new_conn(scheme, host, port, timeout)
    for attempt in range(2):
        try:
            conn.request("POST", target, body=payload, headers=req_headers)
            response = conn.getresponse()
            status = response.status
            data = response.read()
            if response.will_close or conn.sock is None:
                conn.close()
            else:
                _pool_put(key, conn)
            return status, data.decode("utf-8", "replace")
        except _STALE_CONN_ERRORS as exc:
            try:
                conn.close()
            except OSError:
                pass
            if reused and attempt == 0:
                conn, reused = _new_conn(scheme, host, port, timeout), False
                continue
            raise VLMError(503, f"connection error: {exc}") from exc
        except TimeoutError as exc:
            try:
                conn.close()
            except OSError:
                pass
            raise VLMError(408, f"timeout after {timeout:.0f}s") from exc
        except (http.client.HTTPException, OSError) as exc:
            try:
                conn.close()
            except OSError:
                pass
            raise VLMError(503, f"connection error: {exc}") from exc


def _parse_max_tokens(value):
    if value is None:
        raw = os.environ.get(MAX_TOKENS_ENV)
        if not raw:
            return None
        value = raw
    try:
        tokens = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_tokens must be a positive integer, got {value!r}") from exc
    if tokens < 1:
        raise ValueError(f"max_tokens must be a positive integer, got {value!r}")
    return tokens


# ---------------------------------------------------------------- clients
class VLMClient:
    """Base of the provider clients. A subclass builds one request and reads one reply; generate() does the rest:
    normalizing the contents, image elision, retries and timing."""

    provider = ""
    efforts = EFFORTS

    def __init__(self, model=None, *, timeout=300.0, max_tokens=None, max_images=MAX_IMAGES, retries=2,
                 effort=None, post=http_post, sleep=time.sleep):
        self.model = model or os.environ.get(MODEL_ENV)
        if not self.model:
            raise ValueError(f"no model: pass model=... or set {MODEL_ENV}")
        self.timeout, self.max_tokens, self.max_images = float(timeout), _parse_max_tokens(max_tokens), int(max_images)
        self.retries, self._post, self._sleep = int(retries), post, sleep
        default_effort = effort if effort is not None else (os.environ.get(EFFORT_ENV) or None)
        self.effort = self._effort(default_effort)
        self.calls = 0

    def describe(self):
        """The endpoint without its secret, for run records."""
        out = {"provider": self.provider, "model": self.model, "max_tokens": self.max_tokens,
               "max_images": self.max_images}
        if self.effort is not None:
            out["effort"] = self.effort
        return out

    def request(self, messages, system, effort, max_tokens):
        """(url, headers, body) of one call."""
        raise NotImplementedError

    def parse(self, data):
        """{"text", "input_tokens", "output_tokens", "thinking_tokens", "finish"} of one reply."""
        raise NotImplementedError

    def _effort(self, effort):
        if effort is not None and effort not in self.efforts:
            raise ValueError(f"effort {effort!r} is not one of {self.efforts}")
        return effort

    def generate(self, contents, *, system=None, effort=None, max_tokens=None, timeout=None, retries=None):
        messages, elided = elide_images(normalize(contents), self.max_images)
        if not messages:
            raise ValueError("nothing to send")
        use_effort = self._effort(self.effort if effort is None else effort)
        use_tokens = self.max_tokens if max_tokens is None else _parse_max_tokens(max_tokens)
        url, headers, body = self.request(messages, system, use_effort, use_tokens)
        budget = float(timeout if timeout is not None else self.timeout)
        max_retries = self.retries if retries is None else int(retries)
        started, attempt = time.monotonic(), 0
        deadline = started + budget
        while True:
            remaining = budget if attempt == 0 else deadline - time.monotonic()
            if remaining <= 0:
                raise VLMError(408, f"timeout after {budget:.0f}s")
            self.calls += 1
            try:
                status, text = self._post(url, headers, body, remaining)
                if status != 200:
                    raise VLMError(503 if status == 529 else status, text[:500])
                try:
                    data = json.loads(text)
                except ValueError as exc:
                    raise VLMError(502, f"the reply is not JSON: {text[:200]}") from exc
                break
            except VLMError as exc:
                if not exc.retryable or attempt >= max_retries:
                    raise
                wait = min(60.0, 2.0 * 2 ** attempt) * (0.5 + random.random())
                left = deadline - time.monotonic()
                if left <= 0:
                    raise VLMError(408, f"timeout after {budget:.0f}s") from exc
                self._sleep(min(wait, left))
                attempt += 1
        return VLMResponse(latency_s=round(time.monotonic() - started, 3), images_elided=elided, model=self.model,
                           provider=self.provider, **self.parse(data))


class OpenAIClient(VLMClient):
    """OpenAI Responses API, or with api="chat" the chat-completions API that OpenRouter and local
    OpenAI-compatible servers (vLLM, SGLang, Ollama) implement."""

    provider = "openai"
    efforts = OPENAI_EFFORTS

    def __init__(self, model=None, *, api_key=None, base_url=None, api="responses", provider=None, store=None, **kw):
        super().__init__(model, **kw)
        if api not in ("responses", "chat"):
            raise ValueError("api must be 'responses' or 'chat'")
        if provider == "openrouter":
            api = "chat"
        self.api = api
        self.store = None if store is None else bool(store)
        if provider == "openrouter":
            self.api_key = (api_key if api_key is not None
                            else (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")))
            self.base_url = (base_url or os.environ.get("OPENROUTER_BASE_URL") or OPENROUTER_DEFAULT_BASE_URL).rstrip("/")
            if not self.api_key:
                raise InfrastructureError("missing OpenRouter credentials (set OPENROUTER_API_KEY)")
            self.provider = "openrouter"
        else:
            self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
            default = "https://api.openai.com/v1" if api == "responses" else LOCAL_DEFAULT_BASE_URL
            self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or default).rstrip("/")
            if api == "responses" and not self.api_key:
                raise InfrastructureError("missing OpenAI credentials (set OPENAI_API_KEY)")
            self.provider = provider or ("openai" if api == "responses" else "local")

    def describe(self):
        return dict(super().describe(), base_url=self.base_url, api=self.api)

    def request(self, messages, system, effort, max_tokens):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        model = (self.model.split("/", 1)[-1]
                 if (self.api == "responses" and self.model.startswith("openai/")) else self.model)
        if self.api == "chat":
            out = [{"role": "system", "content": str(system)}] if system else []
            for m in messages:
                out.append({"role": m["role"], "content": [
                    {"type": "text", "text": b["text"]} if "text" in b else
                    {"type": "image_url", "image_url": {"url": f"data:{b['mime']};base64,{_b64(b['image'])}"}}
                    for b in m["blocks"]]})
            body = {"model": model, "messages": out, "stream": False}
            if max_tokens is not None:
                body["max_tokens"] = max_tokens
            if effort:
                body["reasoning_effort"] = effort
            return f"{self.base_url}/chat/completions", headers, body
        out = []
        for m in messages:
            text_type = "output_text" if m["role"] == "assistant" else "input_text"
            out.append({"role": m["role"], "content": [
                {"type": text_type, "text": b["text"]} if "text" in b else
                {"type": "input_image", "image_url": f"data:{b['mime']};base64,{_b64(b['image'])}"}
                for b in m["blocks"]]})
        body = {"model": model, "input": out, "stream": False}
        if max_tokens is not None:
            body["max_output_tokens"] = max_tokens
        if self.store is not None:
            body["store"] = self.store
        if effort:
            body["reasoning"] = {"effort": effort}
        if system:
            body["instructions"] = str(system)
        return f"{self.base_url}/responses", headers, body

    def parse(self, data):
        usage = data.get("usage") or {}
        if self.api == "chat":
            choice = (data.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
            details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
            return {"text": content, "input_tokens": int(usage.get("prompt_tokens") or 0),
                    "output_tokens": int(usage.get("completion_tokens") or 0),
                    "thinking_tokens": int(details.get("reasoning_tokens") or 0),
                    "finish": choice.get("finish_reason")}
        text = "".join(c.get("text", "") for item in (data.get("output") or []) for c in (item.get("content") or [])
                       if isinstance(c, dict) and c.get("type") in ("output_text", "text", None))
        details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        return {"text": text, "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
                "thinking_tokens": int(details.get("reasoning_tokens") or 0),
                "finish": data.get("status") or data.get("stop_reason")}


class AnthropicClient(VLMClient):
    """Anthropic Messages API. An effort level turns on thinking (budget mode for Claude 3.7 / 4.x, adaptive otherwise)."""

    provider = "anthropic"

    def __init__(self, model=None, *, api_key=None, base_url=None, thinking_mode="auto", thinking_budget=None, **kw):
        super().__init__(model, **kw)
        if thinking_mode not in ANTHROPIC_THINKING_MODES:
            raise ValueError(f"thinking_mode must be one of {ANTHROPIC_THINKING_MODES}, got {thinking_mode!r}")
        self.thinking_mode = thinking_mode
        self.thinking_budget = None if thinking_budget is None else int(thinking_budget)
        if self.thinking_budget is not None and self.thinking_budget < 1:
            raise ValueError(f"thinking_budget must be a positive integer, got {thinking_budget!r}")
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise InfrastructureError("missing Anthropic credentials (set ANTHROPIC_API_KEY)")
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")

    def describe(self):
        return dict(super().describe(), base_url=self.base_url)

    def _use_budget_thinking(self):
        if self.thinking_mode == "budget":
            return True
        if self.thinking_mode == "adaptive":
            return False
        return self.model.startswith(ANTHROPIC_BUDGET_PREFIXES)

    def request(self, messages, system, effort, max_tokens):
        headers = {"x-api-key": self.api_key, "anthropic-version": ANTHROPIC_API_VERSION,
                   "content-type": "application/json"}
        out = [{"role": m["role"], "content": [
            {"type": "text", "text": b["text"]} if "text" in b else
            {"type": "image", "source": {"type": "base64", "media_type": b["mime"], "data": _b64(b["image"])}}
            for b in m["blocks"]]} for m in messages]
        effective_tokens = DEFAULT_ANTHROPIC_MAX_TOKENS if max_tokens is None else max_tokens
        body = {"model": self.model, "max_tokens": effective_tokens, "messages": out}
        if effort:
            if self._use_budget_thinking():
                budget = self.thinking_budget if self.thinking_budget is not None else THINKING_BUDGETS[effort]
                body["thinking"] = {"type": "enabled", "budget_tokens": budget}
                if max_tokens is None and body["max_tokens"] <= budget:
                    body["max_tokens"] = budget + 4096
            else:
                body.update(thinking={"type": "adaptive"}, output_config={"effort": effort})
        if system:
            body["system"] = str(system)
        return f"{self.base_url}/v1/messages", headers, body

    def parse(self, data):
        usage = data.get("usage") or {}
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        prompt = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                                 "cache_read_input_tokens"))
        details = usage.get("output_tokens_details") or {}
        return {"text": text, "input_tokens": int(prompt), "output_tokens": int(usage.get("output_tokens") or 0),
                "thinking_tokens": int(details.get("thinking_tokens") or 0),
                "finish": data.get("stop_reason")}


def adc_token():
    """An access token from application default credentials (needs google-auth and requests)."""
    try:
        import google.auth
        import google.auth.transport.requests
    except ImportError as exc:
        raise InfrastructureError("Vertex AI needs google-auth (pip install 'x-harness[vertex]') or "
                                  "GOOGLE_OAUTH_ACCESS_TOKEN") from exc
    try:
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google.auth.transport.requests.Request())
        return creds.token
    except Exception as exc:  # noqa: BLE001  (DefaultCredentialsError, RefreshError, network faults)
        raise InfrastructureError(f"Vertex AI credentials failed: {type(exc).__name__}: {exc}") from exc


class GeminiClient(VLMClient):
    """Gemini over REST: the Gemini API with a key, or Vertex AI with vertex=True (project, location and an
    access token from token_fn, GOOGLE_OAUTH_ACCESS_TOKEN or application default credentials)."""

    provider = "gemini"

    def __init__(self, model=None, *, api_key=None, base_url=None, vertex=False, project=None, location=None,
                 token_fn=None, **kw):
        super().__init__(model, **kw)
        self.vertex = bool(vertex)
        if self.vertex:
            if base_url:
                raise ValueError("base_url is not supported for provider 'vertex'; pass provider='gemini' or 'local'")
            self.provider = "vertex"
            self.project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
            self.location = location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
            if not self.project:
                raise InfrastructureError("Vertex AI needs a project (set GOOGLE_CLOUD_PROJECT)")
            self._token = token_fn or (lambda: os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN") or adc_token())
            self.api_key = None
            self.base_url = ""
        else:
            self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
            if not self.api_key:
                raise InfrastructureError("missing Gemini credentials (set GEMINI_API_KEY)")
            self.base_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")

    def describe(self):
        extra = {"project": self.project, "location": self.location} if self.vertex else {"base_url": self.base_url}
        return dict(super().describe(), **extra)

    def request(self, messages, system, effort, max_tokens):
        headers = {"Content-Type": "application/json"}
        if self.vertex:
            host = "aiplatform.googleapis.com" if self.location == "global" else \
                f"{self.location}-aiplatform.googleapis.com"
            url = (f"https://{host}/v1/projects/{self.project}/locations/{self.location}/publishers/google/models/"
                   f"{self.model}:generateContent")
            headers["Authorization"] = f"Bearer {self._token()}"
        else:
            url = f"{self.base_url}/models/{self.model}:generateContent"
            headers["x-goog-api-key"] = self.api_key
        out = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [
            {"text": b["text"]} if "text" in b else {"inlineData": {"mimeType": b["mime"], "data": _b64(b["image"])}}
            for b in m["blocks"]]} for m in messages]
        config = {}
        if max_tokens is not None:
            config["maxOutputTokens"] = max_tokens
        if effort:
            if self.model.startswith("gemini-2.5"):
                config["thinkingConfig"] = {"thinkingBudget": THINKING_BUDGETS[effort]}
            else:
                config["thinkingConfig"] = {"thinkingLevel": effort}
        body = {"contents": out}
        if config:
            body["generationConfig"] = config
        if system:
            body["systemInstruction"] = {"parts": [{"text": str(system)}]}
        return url, headers, body

    def parse(self, data):
        candidate = (data.get("candidates") or [{}])[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        usage = data.get("usageMetadata") or {}
        return {"text": "".join(p.get("text", "") for p in parts if not p.get("thought")),
                "input_tokens": int(usage.get("promptTokenCount") or 0),
                "output_tokens": int(usage.get("candidatesTokenCount") or 0),
                "thinking_tokens": int(usage.get("thoughtsTokenCount") or 0),
                "finish": candidate.get("finishReason")}


def _url_host(url):
    return (urllib.parse.urlparse(str(url)).hostname or "").lower() if url else ""


def resolve_provider(model, provider="auto", environ=None, *, base_url=None):
    """The provider of a model id: an explicit name, XHARNESS_VLM_PROVIDER, or by the id's prefix / base URL."""
    env = os.environ if environ is None else environ
    provider = provider if provider not in (None, "auto") else (env.get(PROVIDER_ENV) or "auto")
    if provider != "auto":
        if provider not in PROVIDERS:
            raise ValueError(f"provider {provider!r} is not one of {PROVIDERS}")
        return provider
    host = _url_host(base_url or env.get("OPENAI_BASE_URL"))
    is_openrouter = host == "openrouter.ai" or host.endswith(".openrouter.ai")
    if is_openrouter:
        return "openrouter"
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith(("gpt-", "o1-", "o3-", "o4-", "openai/")):
        if host and host != "api.openai.com":
            return "local"
        if model.startswith("openai/") and env.get("OPENROUTER_API_KEY") and not env.get("OPENAI_API_KEY"):
            return "openrouter"
        return "openai"
    if model.startswith("gemini-"):
        return "gemini" if env.get("GEMINI_API_KEY") or not env.get("GOOGLE_CLOUD_PROJECT") else "vertex"
    if "/" in model and not host and env.get("OPENROUTER_API_KEY"):
        return "openrouter"
    return "local"


def make_vlm(provider="auto", model=None, **kw):
    """A client for provider ("auto" picks by the model id; other ids go to a local OpenAI-compatible server)."""
    model = model or os.environ.get(MODEL_ENV)
    if not model:
        raise ValueError(f"no model: pass model=... or set {MODEL_ENV}")
    provider = resolve_provider(model, provider, base_url=kw.get("base_url"))
    if provider == "openai":
        return OpenAIClient(model, **kw)
    if provider == "local":
        return OpenAIClient(model, api="chat", **kw)
    if provider == "openrouter":
        return OpenAIClient(model, api="chat", provider="openrouter", **kw)
    if provider == "anthropic":
        return AnthropicClient(model, **kw)
    return GeminiClient(model, vertex=provider == "vertex", **kw)


# ---------------------------------------------------------------- reply cache and scripted stand-in
def request_text(contents):
    """The text parts of a request, joined: what a scripted reply or a test usually looks at."""
    return "\n".join(b["text"] for m in normalize(contents) for g in m["groups"] for b in g if "text" in b)


def request_key(contents, *, system=None, effort=None, max_tokens=None, model=None, provider=None):
    """sha256 of one request: its settings, the text of every part and the bytes of every image."""
    h = hashlib.sha256(json.dumps([provider, model, system, effort, max_tokens]).encode())
    for message in normalize(contents):
        h.update(b"\x00" + message["role"].encode())
        for group in message["groups"]:
            for block in group:
                if "text" in block:
                    h.update(b"\x01" + block["text"].encode())
                else:
                    h.update(b"\x02" + block["mime"].encode() + hashlib.sha256(block["image"]).digest())
    return h.hexdigest()


class ReplyCache:
    """Replies by request hash in one JSON-lines file. Append-only: the last line of a key wins, and a half-written
    last line (a killed run) is skipped. Reading changes nothing in the file; a put after a last line without its
    newline starts on a new line, so the new reply and a complete last record are both read back."""

    def __init__(self, path):
        self.path, self._replies = str(path), {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self._replies[row["key"]] = row["reply"]
                    except (ValueError, KeyError, TypeError):
                        continue

    def __len__(self):
        return len(self._replies)

    def get(self, key):
        return self._replies.get(key)

    def put(self, key, reply):
        self._replies[key] = reply
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        line = json.dumps({"key": key, "reply": reply}) + "\n"
        with open(self.path, "a+b") as f:
            if f.seek(0, os.SEEK_END) > 0:                 # checked at every put: another run may write here too
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    line = "\n" + line
            f.write(line.encode())


class CachedVLM:
    """A client whose replies are stored in a ReplyCache: a request seen before is answered from the file
    (reply.cached is True, no call is made). Wrap any client, ScriptedVLM included."""

    def __init__(self, client, cache):
        self.client, self.cache = client, cache if isinstance(cache, ReplyCache) else ReplyCache(cache)
        self.model, self.provider = client.model, client.provider
        self.hits = self.misses = 0

    def describe(self):
        return dict(self.client.describe(), cache=self.cache.path)

    def generate(self, contents, *, system=None, effort=None, max_tokens=None, timeout=None, retries=None):
        eff = getattr(self.client, "effort", None) if effort is None else effort
        tok = getattr(self.client, "max_tokens", None) if max_tokens is None else max_tokens
        key = request_key(contents, system=system, effort=eff, max_tokens=tok, model=self.model,
                          provider=self.provider)
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            return VLMResponse(cached=True, **hit)
        self.misses += 1
        kw = {"system": system, "effort": effort, "max_tokens": max_tokens, "timeout": timeout}
        if retries is not None:
            kw["retries"] = retries
        reply = self.client.generate(contents, **kw)
        self.cache.put(key, {"text": reply.text, "input_tokens": reply.input_tokens,
                             "output_tokens": reply.output_tokens, "thinking_tokens": reply.thinking_tokens,
                             "finish": reply.finish, "model": reply.model, "provider": reply.provider})
        return reply


class ScriptedVLM:
    """A stand-in for a model: no network, no key. script is a list of replies used in order, or one function used
    for every call; a reply is a string or a function (contents, system) -> string. requests records every call.
    Token counts are rough (characters / 4), so cost reports of examples have plausible shapes, not real numbers."""

    provider = "scripted"

    def __init__(self, script, model="scripted"):
        self.script = script if callable(script) else list(script)
        self.model, self.requests, self.calls = model, [], 0

    def describe(self):
        return {"provider": self.provider, "model": self.model}

    def generate(self, contents, *, system=None, effort=None, max_tokens=None, timeout=None, retries=None):
        self.requests.append({"contents": contents, "system": system, "effort": effort})
        if callable(self.script):
            reply = self.script
        elif self.calls < len(self.script):
            reply = self.script[self.calls]
        else:
            raise RuntimeError(f"ScriptedVLM has {len(self.script)} replies and was called {self.calls + 1} times")
        self.calls += 1
        text = reply(contents, system) if callable(reply) else reply
        if not isinstance(text, str):
            raise TypeError("a scripted reply must be a string")
        asked = len(request_text(contents)) + len(system or "")
        return VLMResponse(text=text, input_tokens=asked // 4, output_tokens=len(text) // 4, model=self.model,
                           provider=self.provider)

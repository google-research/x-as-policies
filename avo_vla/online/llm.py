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

"""One model endpoint for the e6 Track B arms: Gemini through google-genai, Claude through llm_clients.

ask() retries transient API errors and empty replies with the backoff of synthesize_trackers.generate; when
the attempts run out it raises InfrastructureError, so the episode is rerun instead of scored. Every call
is recorded (tag, attempts, latency, tokens) for the cost analysis.
"""
import random
import time

from avo_vla.harness.contracts import InfrastructureError

TOKEN_KEYS = ("prompt_token_count", "candidates_token_count", "thoughts_token_count")


def text_part(text):
    from google.genai import types
    return types.Part.from_text(text=text)


def image_part(data):
    from google.genai import types
    return types.Part.from_bytes(data=data, mime_type="image/png")


def user(parts):
    from google.genai import types
    return types.Content(role="user", parts=[text_part(p) if isinstance(p, str) else p for p in parts])


class OnlineLLM:
    def __init__(self, model, thinking=None, timeout=600, attempts=8, client=None, sleep=time.sleep):
        """thinking: a thinking_level such as "high", or None for the model default."""
        self.model, self.thinking, self.timeout, self.attempts, self.sleep = model, thinking, timeout, attempts, sleep
        if client is None:
            from avo_vla.harness.llm_clients import make_model_client
            client, self.endpoint, self.secret = make_model_client(model, "vertex", timeout)
        else:
            self.endpoint, self.secret = {"provider": "injected"}, None
        self.client = client
        self.reset()

    def describe(self):
        return {"model": self.model, "thinking": self.thinking, "timeout": self.timeout, "attempts": self.attempts,
                "endpoint": self.endpoint}

    def reset(self):
        self.calls = []

    def _safe(self, exc):
        value = f"{type(exc).__name__}: {exc}"
        return (value.replace(self.secret, "[REDACTED]") if self.secret else value)[:1000]

    def ask(self, contents, system, tag):
        """(reply text, reply Content to append to the chat) for genai contents."""
        from google.genai import types
        from avo_vla.agent.experiment_client import ExperimentClient
        config = types.GenerateContentConfig(
            system_instruction=system,
            **({"thinking_config": types.ThinkingConfig(thinking_level=self.thinking)} if self.thinking else {}))
        started, error = time.monotonic(), "empty reply"
        for attempt in range(1, self.attempts + 1):
            try:
                response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                text = (getattr(response, "text", None) or "").strip()
                if response.candidates and response.candidates[0].content and text:
                    usage = getattr(response, "usage_metadata", None)
                    self.calls.append({"tag": tag, "attempts": attempt, "latency_sec": round(time.monotonic() - started, 3),
                                       "tokens": {k: getattr(usage, k, None) for k in TOKEN_KEYS},
                                       "images_elided": getattr(response, "images_elided", 0) or 0})
                    return response.text, response.candidates[0].content
                error = "empty reply"
            except Exception as exc:
                error = self._safe(exc)
                if not ExperimentClient._retryable(exc):
                    self.calls.append({"tag": tag, "attempts": attempt, "error": error,
                                       "latency_sec": round(time.monotonic() - started, 3)})
                    raise InfrastructureError(f"Online model call failed ({self.model}): {error}") from exc
            if attempt < self.attempts:
                self.sleep(min(2 ** attempt, 60) * random.uniform(0.5, 1.5))
        self.calls.append({"tag": tag, "attempts": self.attempts, "error": error,
                           "latency_sec": round(time.monotonic() - started, 3)})
        raise InfrastructureError(f"Online model call failed ({self.model}) after {self.attempts} attempts: {error}")

    def stats(self):
        def total(key):
            return sum((c.get("tokens") or {}).get(key) or 0 for c in self.calls)
        answered = [c for c in self.calls if "error" not in c]
        return {**self.describe(), "n_calls": len(answered), "input_tokens": total("prompt_token_count"),
                "output_tokens": total("candidates_token_count"), "thought_tokens": total("thoughts_token_count"),
                "llm_sec": round(sum(c.get("latency_sec", 0.0) for c in self.calls), 3),
                "api_attempts": sum(c.get("attempts", 0) for c in self.calls), "calls": list(self.calls)}

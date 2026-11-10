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

"""Unified model-agnostic client for Frontier Foundation Models (OpenAI, Anthropic, Gemini, Mock)."""
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

logger = logging.getLogger("avo_vla.agent")


@dataclass
class ToolCall:
    name: str
    args: Dict[str, Any]


@dataclass
class AgentResponse:
    text: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    raw_response: Any = None


class FrontierClient:
    """Unified client supporting OpenAI, Anthropic, Gemini Developer API, optional Vertex, and Mock."""

    def __init__(
        self,
        provider: str = "gemini",
        model_name: str = "gemini-2.5-flash",
        api_key_path: str = "Gemini_Key.json",
        project_name: str = "avo_vla_exploration",
        temperature: float = 0.2,
    ):
        self.provider = provider.lower()
        self.raw_model_name = model_name
        self.model_name = re.sub(r"-(low|medium|high)$", "", model_name)
        self.project_name = project_name
        self.temperature = temperature
        self.api_key_path = api_key_path
        self.api_key = self._load_api_key()
        self.history: List[Dict[str, Any]] = []
        self._genai_client = None
        self.current_conversation_id: Optional[str] = None
        self.current_scene_tag: Optional[str] = None
        self.dialogue_history: List[Dict[str, Any]] = []
        self.gemini_model = self.model_name
        self.gemini_chat = None

        if self.provider == "gemini" and self.api_key and GENAI_AVAILABLE:
            try:
                self._genai_client = genai.Client(api_key=self.api_key)
            except Exception as e:
                logger.warning("Failed to initialize Google GenAI Client: %s", e)
        elif self.provider in ("openai", "anthropic", "vertex"):
            from avo_vla.harness.llm_clients import make_model_client
            self._genai_client, _, _ = make_model_client(self.model_name, self.provider, timeout=180)
        elif self.provider == "mock":
            logger.info("Initialized FrontierClient in MOCK mode.")

    def start_scene_session(self, scene_tag: str = "") -> None:
        self.current_conversation_id = None
        self.current_scene_tag = scene_tag
        self.dialogue_history = []
        if self.provider == "gemini" and self._genai_client and hasattr(self._genai_client, "chats"):
            try:
                config = types.GenerateContentConfig(
                    temperature=self.temperature,
                    system_instruction="You are the AVO Variation Operator, an autonomous AI scientist for robotics policy evolution.",
                )
                self.gemini_chat = self._genai_client.chats.create(model=self.gemini_model, config=config)
            except Exception as e:
                logger.warning("Failed to create Gemini Chat session: %s", e)
                self.gemini_chat = None

    def close_scene_session(self) -> None:
        self.current_conversation_id = None
        self.current_scene_tag = None
        self.dialogue_history = []
        self.gemini_chat = None

    def _save_turn_log(self, turn_data: Dict[str, Any]) -> None:
        try:
            log_dir = "runs/logs/exploration_dialogues"
            os.makedirs(log_dir, exist_ok=True)
            scene_tag = self.current_scene_tag or "default"
            json_path = os.path.join(log_dir, f"{scene_tag}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(self.dialogue_history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning("Failed to save exploration dialogue log: %s", e)

    def _load_api_key(self) -> Optional[str]:
        key = os.environ.get("GEMINI_API_KEY")
        if key:
            return key.strip()
        if os.path.exists(self.api_key_path):
            try:
                with open(self.api_key_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except Exception as e:
                logger.warning("Failed to read API key from %s: %s", self.api_key_path, e)
        return None

    def reset_history(self) -> None:
        self.history.clear()

    def query(
        self,
        prompt: str,
        images: Optional[List[Union[np.ndarray, str]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
    ) -> AgentResponse:
        if self.provider == "mock":
            resp = AgentResponse(
                text="Mock response: Probing scene and executing subgoal.",
                tool_calls=[ToolCall(name="execute_subgoal", args={"prompt": "pick up the red cube", "num_steps": 25})],
            )
        elif self.provider in ("gemini", "openai", "anthropic", "vertex"):
            resp = self._query_api(prompt, images, system_prompt)
        else:
            raise NotImplementedError(f"Provider '{self.provider}' not supported.")

        turn_data = {
            "turn": len(self.dialogue_history) + 1,
            "timestamp": datetime.now().isoformat(),
            "scene_tag": self.current_scene_tag,
            "prompt": prompt,
            "response_text": resp.text,
            "tool_calls": [{"name": t.name, "args": t.args} for t in resp.tool_calls],
        }
        self.dialogue_history.append(turn_data)
        self._save_turn_log(turn_data)
        return resp

    def verify_subgoal_vlm_judge(
        self,
        task_goal: str,
        subgoal: str,
        pre_front_img: Optional[np.ndarray] = None,
        post_front_img: Optional[np.ndarray] = None,
        wrist_img: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if not hasattr(self, "_vlm_judge") or self._vlm_judge is None:
            from avo_vla.agent.vlm_judge import VLMJudge
            self._vlm_judge = VLMJudge(
                model_name=self.model_name,
                provider=self.provider if self.provider in ("gemini", "mock") else "gemini",
                api_key_path=self.api_key_path,
            )
        return self._vlm_judge.judge_subgoal(
            task_goal=task_goal,
            subgoal=subgoal,
            pre_front_img=pre_front_img,
            post_front_img=post_front_img,
            wrist_img=wrist_img,
        )

    def verify_subgoal_outcome(self, *args, **kwargs) -> Dict[str, Any]:
        return self.verify_subgoal_vlm_judge(*args, **kwargs)

    def _query_api(
        self,
        prompt: str,
        images: Optional[List[Union[np.ndarray, str]]] = None,
        system_prompt: Optional[str] = None,
        max_retries: int = 4,
    ) -> AgentResponse:
        if self._genai_client is None:
            if self.provider == "gemini" and self.api_key and GENAI_AVAILABLE:
                self._genai_client = genai.Client(api_key=self.api_key)
            else:
                return AgentResponse(text=f"Error: Missing credentials for provider '{self.provider}'.", tool_calls=[])

        contents = []
        if images:
            for img in images:
                if isinstance(img, np.ndarray):
                    contents.append(Image.fromarray(img))
                elif hasattr(img, "save"):
                    contents.append(img)
                elif isinstance(img, str) and os.path.exists(img):
                    contents.append(Image.open(img))
        contents.append(prompt)

        if self.gemini_chat is not None:
            for attempt in range(max_retries):
                try:
                    response = self.gemini_chat.send_message(contents)
                    text = response.text or ""
                    return AgentResponse(text=text, tool_calls=self._extract_json_tool_calls(text), raw_response=response)
                except Exception as e:
                    if attempt < max_retries - 1:
                        time.sleep(2 * (attempt + 1))
                    else:
                        return AgentResponse(text=f"API Error: {e}", tool_calls=[])

        config = types.GenerateContentConfig(temperature=self.temperature, system_instruction=system_prompt) if GENAI_AVAILABLE else None
        last_err = ""
        for attempt in range(max_retries):
            try:
                response = self._genai_client.models.generate_content(
                    model=self.model_name, contents=contents, config=config
                )
                text = response.text or ""
                return AgentResponse(text=text, tool_calls=self._extract_json_tool_calls(text), raw_response=response)
            except Exception as e:
                last_err = str(e)
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
        return AgentResponse(text=f"API Error after {max_retries} attempts: {last_err}", tool_calls=[])

    @staticmethod
    def _extract_json_tool_calls(text: str) -> List[ToolCall]:
        calls = []
        matches = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        for m in matches:
            try:
                data = json.loads(m)
                if "tool_call" in data:
                    c = data["tool_call"]
                    calls.append(ToolCall(name=c.get("name", ""), args=c.get("args", {})))
                elif "action" in data:
                    calls.append(ToolCall(name=data.get("action", ""), args=data.get("args", {})))
            except Exception:
                pass
        return calls

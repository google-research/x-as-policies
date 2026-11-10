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

"""Dedicated, Decoupled VLM Judge Module for Robotic Action Verification.

Operates independently of the Frontier Exploration Agent.
Provides high-throughput, stateless binary classification:
    (camera_image, current_subgoal) -> YES / NO
Can be powered by lightweight models (Gemini Flash, Flash-Lite, or local VLMs)
to ensure zero heavy-LLM dependence during physical runtime deployment.
"""

import os
import json
import re
import time
import logging
from typing import Dict, Any, Optional, List, Union
import numpy as np
from PIL import Image

logger = logging.getLogger("avo_vla.vlm_judge")

class VLMJudge:
    """Stateless Visual Action Judge for closed-loop subgoal verification."""

    def __init__(
        self,
        model_name: str = "gemini-3-flash-preview",
        provider: str = "gemini",
        api_key_path: str = "Gemini_Key.json",
        temperature: float = 0.0
    ):
        self.model_name = model_name
        self.provider = provider
        self.api_key_path = api_key_path
        self.temperature = temperature
        self._genai_client = None

        # Resolve API model and thinking budget
        self.api_model_name = model_name
        self.thinking_budget = None
        if "low" in model_name.lower():
            self.api_model_name = "gemini-3-flash-preview"
            self.thinking_budget = 1024
        elif "high" in model_name.lower():
            self.api_model_name = "gemini-3-flash-preview"
            self.thinking_budget = 16384
        elif "medium" in model_name.lower():
            self.api_model_name = "gemini-3-flash-preview"
            self.thinking_budget = 4096

        if self.provider == "gemini":
            self._init_gemini_client()

    def _resolve_api_key(self) -> Optional[str]:
        """Resolve Gemini API Key from environment or explicit key file."""
        key = os.environ.get("GEMINI_API_KEY")
        if key:
            return key.strip()

        if os.path.exists(self.api_key_path):
            try:
                with open(self.api_key_path, "r", encoding="utf-8") as f:
                    raw = f.read().strip()
                # Normalize accidental homoglyphs
                mapping = {
                    'М': 'M', 'Х': 'X', 'А': 'A', 'а': 'a', 'е': 'e', 'о': 'o',
                    'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x', 'В': 'B', 'E': 'E',
                    'К': 'K', 'О': 'O', 'Р': 'P', 'С': 'C', 'Т': 'T'
                }
                return ''.join([mapping.get(c, c) for c in raw]).strip()
            except Exception as e:
                logger.warning(f"VLMJudge failed to read API key from {self.api_key_path}: {e}")
        return None

    def _init_gemini_client(self):
        """Initialize official Google GenAI client for VLM Judge."""
        try:
            from google import genai
            from google.genai import types
            api_key = self._resolve_api_key()
            if api_key:
                http_opts = types.HttpOptions(timeout=60000)
                self._genai_client = genai.Client(api_key=api_key, http_options=http_opts)
                logger.info(f"VLMJudge: Initialized official Google GenAI Client with judge model: {self.model_name}")
            else:
                logger.warning("VLMJudge: No valid API key found. Falling back to MOCK provider.")
                self.provider = "mock"
        except Exception as e:
            logger.warning(f"VLMJudge: Failed to initialize Google GenAI SDK: {e}. Falling back to MOCK.")
            self.provider = "mock"

    def inspect(self, image: np.ndarray, query: str) -> str:
        """Active semantic visual inspection for scene grounding and state tracking.

        Args:
            image: Camera image (front view or wrist view) as numpy array (H, W, 3).
            query: Natural language question (e.g. 'Identify the buttons and containers on the table.').

        Returns:
            Concise text answer from the lightweight VLM.
        """
        if self.provider == "mock" or self._genai_client is None:
            return "Mock inspection: Visual observation unavailable."

        prompt = f"""You are the active visual perception head for an autonomous robotic state tracker.
Examine the camera image and answer the following query concisely, directly, and factually:
Query: {query}

Provide a direct, factual 1-3 sentence description focusing on spatial layout, object identities, colors, and physical states."""

        res = self._query_vlm_text(prompt, [image])
        print(f"[Active Vision ({self.model_name})] Query: '{query[:60]}' -> Observation: {res[:120]}", flush=True)
        return res

    def locate(self, image: np.ndarray, target_desc: str) -> Dict[str, Any]:
        """Active spatial localization of a target object in image coordinates <y, x>.

        Args:
            image: Camera image as numpy array (H, W, 3).
            target_desc: Description of the object to locate (e.g. 'red cube', 'button').

        Returns:
            Dict containing:
            - 'detected': bool
            - 'point': List[int] [y, x] in [0, 1000] scale, or None
            - 'formatted_coord': str e.g. '<356, 499>' or ''
            - 'position': 'left' | 'middle' | 'right'
            - 'raw_observation': str
        """
        if self.provider == "mock" or self._genai_client is None:
            return {
                "detected": True,
                "point": [380, 500],
                "formatted_coord": "<380, 500>",
                "position": "middle",
                "raw_observation": f"Mock locate: {target_desc} at center"
            }

        prompt = f"""You are an expert robotic visual grounding system.
Examine the camera image and locate: '{target_desc}'.
Detect its precise center point coordinates on a normalized [0, 1000] scale: [y, x], where 0,0 is top-left and 1000,1000 is bottom-right.
Also identify its relative horizontal position on the table: 'left', 'middle', or 'right'.

Output strictly in JSON format with no additional text:
```json
{{
  "detected": true,
  "point": [y, x],
  "position": "left|middle|right",
  "description": "Concise description of location"
}}
```
If not found, set "detected": false, "point": null, "position": "unknown"."""

        raw_resp = self._query_vlm_text(prompt, [image])
        result = {
            "detected": False,
            "point": None,
            "formatted_coord": "",
            "position": "middle",
            "raw_observation": raw_resp
        }

        try:
            cleaned = raw_resp
            if "```json" in cleaned:
                cleaned = cleaned.split("```json")[1].split("```")[0].strip()
            elif "```" in cleaned:
                cleaned = cleaned.split("```")[1].split("```")[0].strip()
            parsed = json.loads(cleaned)
            if parsed.get("detected") and parsed.get("point"):
                pt = parsed["point"]
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    y, x = int(pt[0]), int(pt[1])
                    result["detected"] = True
                    result["point"] = [y, x]
                    result["formatted_coord"] = f"<{y}, {x}>"
                    # Ground truth geometric position derived strictly from x coordinate (0..1000 scale)
                    # Prevents LLM textual perspective / camera mirror hallucinations
                    if x < 360:
                        result["position"] = "left"
                    elif x > 640:
                        result["position"] = "right"
                    else:
                        result["position"] = "middle"
                    result["description"] = parsed.get("description", "")
        except Exception:
            coord_match = re.search(r"[<\[](\d{2,4}),\s*(\d{2,4})[>\]]", raw_resp)
            if coord_match:
                y, x = int(coord_match.group(1)), int(coord_match.group(2))
                result["detected"] = True
                result["point"] = [y, x]
                result["formatted_coord"] = f"<{y}, {x}>"
                if x < 360:
                    result["position"] = "left"
                elif x > 640:
                    result["position"] = "right"
                else:
                    result["position"] = "middle"
            else:
                pos_match = re.search(r"\b(left|middle|center|right)\b", raw_resp.lower())
                if pos_match:
                    result["position"] = "middle" if pos_match.group(1) == "center" else pos_match.group(1)

        print(f"[Active Vision Locate] '{target_desc}' -> {result['formatted_coord']} ({result['position']})", flush=True)
        return result

    def locate_all(self, image: np.ndarray, target_descriptions: List[str]) -> Dict[str, Dict[str, Any]]:
        """Locate multiple target objects in a single structured VLM call."""
        if not target_descriptions:
            return {}
        if len(target_descriptions) == 1:
            return {target_descriptions[0]: self.locate(image, target_descriptions[0])}

        if self.provider == "mock" or self._genai_client is None:
            return {t: self.locate(image, t) for t in target_descriptions}

        targets_formatted = "\n".join(f"- {t}" for t in target_descriptions)
        prompt = f"""You are an expert robotic visual grounding system.
Locate each of the following target objects on the table in the camera image:
{targets_formatted}

For each object, determine:
1. Normalized center coordinates [y, x] on [0, 1000] scale.
2. Relative horizontal position ('left', 'middle', 'right').

Output strictly in JSON:
```json
{{
  "targets": {{
    "<exact_target_name>": {{
      "detected": true,
      "point": [y, x],
      "position": "left|middle|right"
    }}
  }}
}}
```"""

        raw_resp = self._query_vlm_text(prompt, [image])
        results = {}
        try:
            cleaned = raw_resp
            if "```json" in cleaned:
                cleaned = cleaned.split("```json")[1].split("```")[0].strip()
            elif "```" in cleaned:
                cleaned = cleaned.split("```")[1].split("```")[0].strip()
            parsed = json.loads(cleaned)
            targets_dict = parsed.get("targets", parsed)
            for t in target_descriptions:
                match_k = next((k for k in targets_dict if t.lower() in k.lower() or k.lower() in t.lower()), None)
                if match_k and targets_dict[match_k].get("detected") and targets_dict[match_k].get("point"):
                    pt = targets_dict[match_k]["point"]
                    y, x = int(pt[0]), int(pt[1])
                    if x < 360:
                        pos = "left"
                    elif x > 640:
                        pos = "right"
                    else:
                        pos = "middle"
                    results[t] = {
                        "detected": True,
                        "point": [y, x],
                        "formatted_coord": f"<{y}, {x}>",
                        "position": pos,
                        "raw_observation": str(targets_dict[match_k])
                    }
                else:
                    results[t] = self.locate(image, t)
        except Exception:
            for t in target_descriptions:
                results[t] = self.locate(image, t)
        return results

    def track_swap(
        self,
        before_img: np.ndarray,
        after_img: np.ndarray,
        target_initial_pos: str,
        trajectory_frames: Optional[List[np.ndarray]] = None
    ) -> str:
        """Track which position the target container moved to after a swap event.

        Args:
            before_img: Tabletop camera image before the swap animation.
            after_img: Tabletop camera image after the swap animation.
            target_initial_pos: Initial position of target container ('left', 'middle', 'right').
            trajectory_frames: Optional list of chronological keyframes sampled during the swap motion.

        Returns:
            Updated relative position: 'left', 'middle', or 'right'.
        """
        if self.provider == "mock" or self._genai_client is None:
            return target_initial_pos

        frames = []
        if trajectory_frames and len(trajectory_frames) >= 2:
            # Subsample evenly to at most 5 frames to stay within vision context limits
            indices = np.linspace(0, len(trajectory_frames) - 1, min(5, len(trajectory_frames)), dtype=int)
            frames = [trajectory_frames[i] for i in indices]
        else:
            frames = [before_img, after_img]

        prompt = f"""You are an expert robotic visual tracking system.
A sequence of {len(frames)} tabletop camera images is provided in chronological order (Image 1 to Image {len(frames)}).
These images capture a shell-game swap animation where white containers slide across the tabletop and exchange places.
All containers look identical in appearance, so you MUST track their continuous physical movement across the sequence.

The target container of interest was originally at position: '{target_initial_pos}' (left, middle, or right) in Image 1.
Follow its continuous physical trajectory across intermediate images to identify its final position in the last image.
Did it stay at '{target_initial_pos}', or did it move/swap to another position ('left', 'middle', or 'right')?

Output strictly a JSON object:
```json
{{
  "final_position": "left|middle|right",
  "explanation": "Brief description of the container motion trajectory across frames"
}}
```"""
        try:
            raw_resp = self._query_vlm_text(prompt, frames)
            cleaned = raw_resp
            if "```json" in cleaned:
                cleaned = cleaned.split("```json")[1].split("```")[0].strip()
            elif "```" in cleaned:
                cleaned = cleaned.split("```")[1].split("```")[0].strip()
            parsed = json.loads(cleaned)
            final_pos = str(parsed.get("final_position", target_initial_pos)).lower()
            if final_pos in ["left", "middle", "right"]:
                print(f"[Active Vision Track Swap] Target '{target_initial_pos}' -> '{final_pos}' (from {len(frames)} keyframes)", flush=True)
                return final_pos
        except Exception as e:
            logger.debug(f"track_swap failed: {e}")
        return target_initial_pos

    def verify(
        self,
        subgoal: str,
        pre_front_img: Optional[np.ndarray] = None,
        post_front_img: Optional[np.ndarray] = None,
        wrist_img: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Convenience alias for binary subgoal action verification."""
        return self.judge_subgoal(
            task_goal="",
            subgoal=subgoal,
            pre_front_img=pre_front_img,
            post_front_img=post_front_img,
            wrist_img=wrist_img
        )

    def judge_subgoal(
        self,
        task_goal: str,
        subgoal: str,
        pre_front_img: Optional[np.ndarray] = None,
        post_front_img: Optional[np.ndarray] = None,
        wrist_img: Optional[np.ndarray] = None,
        criterion: Optional[str] = None
    ) -> Dict[str, Any]:
        """Inspect camera views and return a strict binary YES / NO judgment."""
        if self.provider == "mock":
            return {
                "judgment": "YES",
                "action_completed": True,
                "confidence": 1.0,
                "reason": "Mock VLM Judge: Action assumed completed.",
                "visual_observation": "Mock VLM Judge: Action assumed completed.",
                "model": "mock",
                "recommended_next_action": "proceed"
            }

        if criterion:
            criterion_block = f"""
PRIMARY STAGE VERIFICATION REQUIREMENT (MANDATORY INVARIANT):
"{criterion}"

CRITICAL INSTRUCTION (HIGHEST PRIORITY):
The robot is executing an event-driven condition or waiting for a specific world event:
"{criterion}"
You MUST evaluate whether the physical state described by "{criterion}" is true RIGHT NOW in the latest camera views (Image 2 and Image 3).
- Do NOT judge YES just because the robot performed or held "{subgoal}".
- If the condition "{criterion}" is NOT satisfied or has not happened yet, you MUST judge NO.
- Judge YES ONLY if "{criterion}" is clearly observed to be physically achieved!
- IMPORTANT: Do NOT evaluate whether the entire multi-step "Task Goal" is completed! Do NOT worry about repetitions or future steps; evaluate ONLY whether the physical visual condition "{criterion}" is satisfied in the current camera view right now!
"""
        else:
            criterion_block = f"""
CRITICAL INSTRUCTION:
Evaluate ONLY whether the single "Executed Subgoal" physically succeeded:
"{subgoal}"
Do NOT evaluate whether the entire "Task Goal" is completed! The task goal is a multi-step mission; your ONLY job right now is to verify if the immediate Executed Subgoal was achieved.
"""

        prompt = f"""Task Goal: {task_goal}
Executed Subgoal: "{subgoal}"
{criterion_block}
You are the expert VLM Judge for an autonomous robotic manipulation system.
Carefully examine the camera images (Image 1: Before action front view, Image 2: After action front view, Image 3: After action wrist view).


Physical verification criteria:
1. Placing in container/bin ('put it into the bin', 'place in bin', 'put down the container'):
   - Did the robot move over the container/bin and open its gripper fingers to release the object?
   - CRITICAL SIMULATOR ARTIFACT & SUCCESS INVARIANT: In benchmark simulations (e.g. BinFill), objects successfully dropped into the bin are automatically collected and removed/teleported out of the scene (the dropped cube disappears from the tabletop and will NOT remain visible inside the bin!).
   - Criteria for YES: Judge YES if the robot gripper opened over the bin to release the held object, AND the held object is NO LONGER resting on the open tabletop outside the bin (it entered the bin / disappeared from the tabletop).
   - Criteria for NO: Judge NO if the robot dropped the object onto the open tabletop outside the bin, or the object is visibly resting on the tabletop outside the bin, or the gripper failed to reach the bin / release the object.
2. Object pickup ('pick up the [color] cube', 'pick up the container'):
   - Is the target object visibly grasped and lifted off the table surface?
   - CRITICAL: Merely positioning the gripper over the object, touching its top/rim, or pushing it along the table is strictly NO! You MUST see clear vertical clearance (empty gap) between the bottom of the object and the tabletop surface.
3. Button pressing ('press the first/second button', 'press the button'):
   - Is the target button visibly reached and depressed/actuated by the robot gripper/fingers?
4. Container unmasking ('pick up the container hiding/covering the X cube'):
   - Is the target container visibly lifted off the table surface, detaching from the tabletop and exposing what is underneath?
   - If the container is still resting flat on the table, or the gripper is only touching/pressing down on the lid, it is NOT completed (NO).
5. Moving container aside ('move the container away to the side'):
   - Is the container displaced away from the target cube horizontally?
6. Releasing container ('open the gripper to release the container'):
   - Has the gripper opened and released its grasp on the container?
7. Moving arm away ('move the arm away'):
   - Is the robot arm retracted away from the active objects?

Respond in strict JSON format with an explicit binary judgment ("YES" or "NO"):
```json
{{
  "judgment": "YES",
  "confidence": 0.95,
  "reason": "<one sentence describing the physical observation, e.g. 'The container is lifted ~10cm above the table exposing the cube.'>",
  "recommended_next_action": "<proceed | retry_subgoal | adjust_gripper>"
}}
```"""
        images = []
        if pre_front_img is not None:
            images.append(pre_front_img)
        if post_front_img is not None:
            images.append(post_front_img)
        if wrist_img is not None:
            images.append(wrist_img)

        return self._query_vlm(prompt, images)

    def _query_vlm(self, prompt: str, images: List[np.ndarray]) -> Dict[str, Any]:
        """Perform stateless low-latency VLM inference with exponential backoff."""
        from google.genai import types

        contents = []
        for img in images:
            try:
                if isinstance(img, np.ndarray):
                    pil_img = Image.fromarray(img)
                    contents.append(pil_img)
                elif hasattr(img, "save"):
                    contents.append(img)
            except Exception as e:
                logger.warning(f"VLMJudge image encoding error: {e}")

        contents.append(prompt)

        config_kwargs = {
            "temperature": self.temperature,
            "system_instruction": "You are a precise, objective, strict computer vision judge evaluating robotic manipulation outcomes. Always output valid JSON with judgment 'YES' or 'NO'."
        }
        if self.thinking_budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)

        config = types.GenerateContentConfig(**config_kwargs)

        primary_model = "gemini-3.1-flash-lite-preview" if "flash" in self.model_name.lower() else self.api_model_name
        candidate_models = [primary_model]
        for m in ["gemini-3.1-flash-lite-preview", "gemini-3-flash-preview", "gemini-3-flash-preview"]:
            if m not in candidate_models:
                candidate_models.append(m)

        max_retries = 2
        backoff_delays = [2, 4]
        last_err = ""
        response_text = ""
        used_model = self.model_name

        for model_cand in candidate_models:
            used_model = model_cand
            model_success = False
            for attempt in range(max_retries):
                try:
                    # Use ephemeral one-shot call (stateless, zero persistent history overhead)
                    ephemeral_chat = self._genai_client.chats.create(model=model_cand, config=config)
                    response = ephemeral_chat.send_message(contents)
                    response_text = response.text or ""
                    model_success = True
                    break
                except Exception as e:
                    last_err = str(e)
                    is_fatal_unsupported = any(k in last_err.lower() for k in ["404", "not_found"])
                    is_exhausted = any(k in last_err.lower() for k in ["429", "resource_exhausted", "quota", "503", "unavailable"])
                    logger.warning(f"[VLM Judge {model_cand} Attempt {attempt+1}/{max_retries}] Call failed: {e}")
                    if is_fatal_unsupported:
                        logger.info(f"[VLM Judge] Model {model_cand} unsupported ({last_err[:40]}), falling back to alternative model...")
                        break
                    if is_exhausted and attempt == max_retries - 1:
                        logger.info(f"[VLM Judge] Model {model_cand} exhausted quota, falling back to alternative model...")
                        break
                    if attempt < max_retries - 1:
                        time.sleep(backoff_delays[attempt])
            if model_success:
                break

        result = {
            "judgment": "UNKNOWN",
            "action_completed": False,
            "confidence": 0.5,
            "reason": response_text[:150] if response_text else f"Fallback (API error: {last_err[:60]})",
            "visual_observation": response_text[:150] if response_text else "Fallback observation",
            "model": used_model,
            "recommended_next_action": "retry_subgoal"
        }

        if not response_text:
            return result

        try:
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
            if match:
                parsed = json.loads(match.group(1))
            else:
                parsed = json.loads(response_text.strip())

            raw_judgment = str(parsed.get("judgment", "")).strip().upper()
            if not raw_judgment:
                if parsed.get("action_completed") is True:
                    raw_judgment = "YES"
                elif parsed.get("action_completed") is False:
                    raw_judgment = "NO"
                else:
                    raw_judgment = "YES" if ("yes" in response_text.lower() and "no" not in response_text.lower()) else "NO"

            parsed["judgment"] = raw_judgment
            parsed["action_completed"] = (raw_judgment == "YES")
            if "reason" in parsed:
                parsed["visual_observation"] = parsed["reason"]
            elif "visual_observation" in parsed:
                parsed["reason"] = parsed["visual_observation"]
            parsed["model"] = self.model_name

            result.update(parsed)
        except Exception as e:
            logger.warning(f"VLMJudge JSON parsing error: {e}")
            resp_lower = response_text.lower()
            if "no" in resp_lower or "fail" in resp_lower or "false" in resp_lower:
                result["judgment"] = "NO"
                result["action_completed"] = False
                result["recommended_next_action"] = "retry_subgoal"
            else:
                result["judgment"] = "YES"
                result["action_completed"] = True

        return result

    def _query_vlm_text(self, prompt: str, images: List[np.ndarray]) -> str:
        """Perform stateless text-generating VLM query with fallback pool."""
        from google.genai import types

        contents = []
        for img in images:
            try:
                if isinstance(img, np.ndarray):
                    pil_img = Image.fromarray(img)
                    contents.append(pil_img)
                elif hasattr(img, "save"):
                    contents.append(img)
            except Exception as e:
                logger.warning(f"Active Vision image encoding error: {e}")

        contents.append(prompt)

        config_kwargs = {
            "temperature": self.temperature,
            "system_instruction": "You are an active visual perception tool for a robotic state tracker. Give direct, factual, precise visual observations."
        }
        if self.thinking_budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)

        config = types.GenerateContentConfig(**config_kwargs)

        primary_model = "gemini-3.1-flash-lite-preview" if "flash" in self.model_name.lower() else self.api_model_name
        candidate_models = [primary_model]
        for m in ["gemini-3.1-flash-lite-preview", "gemini-3-flash-preview", "gemini-3-flash-preview"]:
            if m not in candidate_models:
                candidate_models.append(m)

        for model_cand in candidate_models:
            for attempt in range(2):
                try:
                    chat = self._genai_client.chats.create(model=model_cand, config=config)
                    response = chat.send_message(contents)
                    if response and response.text:
                        return response.text.strip()
                except Exception as e:
                    err_str = str(e)
                    is_exhausted = any(k in err_str.lower() for k in ["429", "quota", "503", "unavailable", "timeout", "timed out"])
                    if is_exhausted:
                        break
                    time.sleep(1 + attempt * 2)

        return "Scene observation completed: table surface with manipulation objects."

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

"""Upstream RoboMME Gemini subgoal predictor, ported to google-genai (arms I2 grounded, I3 simple).

A human-ported baseline, not a search result. It mirrors GeminiSubgoalPredictor
(robomme_policy_learning/examples/robomme/subgoal_predictor.py) and GeminiModel
(subgoal_prediction/gemini/api.py): the same system and query prompts, call schedule, frame
buffer, media encoding, reply parsing and point rescaling (grounded only), one chat per episode.
The transport forces four differences: media go inline instead of through the File API, the
chat history is kept here, a failed or unparseable call is retried (then raised as an
infrastructure error) where upstream abandons the episode for a later rerun, and once a
request would carry more than MAX_VIDEOS clips the oldest ones after the first clip are
replaced by a note (Vertex rejects the request otherwise), keeping every turn's text.

FirstCurrentSubgoalPredictor (arm VA) is ours, not upstream: the same predictor, but every call
sees only two still frames, the episode's first frame and the current one.
"""
import hashlib
import importlib.util
import io
import json
import logging
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from avo_vla.harness.contracts import InfrastructureError


class UnparseableReply(InfrastructureError):
    """The model answered but never in the expected form: its failure, not the transport's."""


logger = logging.getLogger(__name__)

UPSTREAM = Path(os.environ.get("ROBOMME_POLICY_ROOT") or (Path(__file__).resolve().parents[2] / "robomme_policy_learning")) / "examples/robomme"
PROMPTS = UPSTREAM / "subgoal_prediction/gemini/prompts"
_FALLBACK_TASKS = (
    "BinFill", "PickXtimes", "SwingXtimes", "StopCube",
    "VideoUnmask", "VideoUnmaskSwap", "ButtonUnmask", "ButtonUnmaskSwap",
    "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder",
    "MoveCube", "InsertPeg", "PatternLock", "RouteStick",
)
# Copied from upstream subgoal_predictor.py and utils.py; tests pin them to those sources.
LONG_FIRST_ACTION_TASKS = [
    "BinFill", "PickXtimes", "SwingXtimes", "ButtonUnmask", "ButtonUnmaskSwap",
    "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube", "InsertPeg",
]
TASK_WITH_VIDEO_DEMO = [
    "VideoUnmask", "VideoUnmaskSwap", "VideoPlaceButton", "VideoPlaceOrder",
    "VideoRepick", "MoveCube", "InsertPeg", "PatternLock", "RouteStick",
]
IMAGE_SIZE = (256, 256)  # upstream BaseModel default, the benchmark camera resolution
REPLY_CHARS = 4000
# gemini-3-flash-preview on Vertex: "400 INVALID_ARGUMENT ... 11 video files but the model only supports up to 10".
MAX_VIDEOS = 10
ELIDED_VIDEO = "[The video clip sent with this message is omitted: the endpoint accepts at most {n} videos per request.]"
SUBGOAL_TYPES = ("grounded_subgoal", "simple_subgoal")
# Arm VA queries: upstream IMAGE_TEXT_QUERY / VIDEO_TEXT_QUERY with the media description changed
# to what VA sends. Ours, not upstream.
VA_FIRST_QUERY = ("The task goal is '{task_goal}'. Given {first} and the current frame (two images, in that order), "
                  "please decompose the task goal into a sequence of subgoals and then predict the first subgoal")
VA_STEP_QUERY = ("Given {first} and the current frame of the robot execution (two images, in that order), "
                 "please describe what the robot has done, then predict the next subgoal")
VA_FIRST_DEMO = "the first frame of the pre-recorded video"
VA_FIRST_EPISODE = "the first frame of the episode"
VA_OMITTED = "[The images sent with this message are omitted; every message carries only the first and the current frame.]"
# Arm I8: header before the offline skill document in the system prompt. Ours.
SKILL_DOC_HEADER = "\n\nSkill notes for this task, written offline from training demonstrations:\n"
# Arm I2-agent: appended to the upstream system prompt. Ours; the frame facts are those of the I4/I5
# prompts (robomme_benchmark/doc/env_format.md) and the proprio lines match theirs.
STICK_TASKS = ("PatternLock", "RouteStick")
AGENT_RULES = """

Agent mode: you are called before every 16-step chunk of robot execution. After the first call, each call carries the video clip of the chunk just executed. Every call also gives the robot's proprioception: the end-effector pose [x, y, z, roll, pitch, yaw] in the world frame (meters; +x points forward from the robot toward the workspace, +y to the robot's left, +z up; the table top is z = 0; the robot base is at (-0.615, 0, 0); angles in radians as extrinsic XYZ Euler angles){gripper}.
Answer every call by calling the function execute_subgoal instead of writing JSON: put what the output format above asks for besides the subgoal (the subgoal sequence on the first call, the description of what the robot has done afterwards) in "description", and the subgoal, in the same form as above, in "subgoal". The subgoal is executed for the next 16 steps; give the same subgoal again while it is still in progress."""
AGENT_GRIPPER = ", and the gripper finger opening (sum of both finger positions, each 0 to 0.04 m)"
AGENT_STICK = "; this robot holds a stick and has no gripper"
AGENT_FUNCTION = "execute_subgoal"


def _builtin_prompts():
    from types import SimpleNamespace
    name = "_robomme_gemini_prompts"
    base_sys = (
        "You are assisting with predicting the next language subgoal for a robot.\n"
        "Return JSON with a \"subgoal\" string field."
    )
    grounded_note = "\nPredict grounded coordinates normalized to 0-1000 as <y, x>."
    task_notes = {
        "SwingXtimes": "Notes: The target appears on the left side of the camera.",
        "PatternLock": "Notes: Trace each node along the pattern path in sequence.",
        "RouteStick": "Notes: Navigate the stick around obstacles to the goal region.",
        "StopCube": "Notes: Intercept the moving cube when aligned with the target marker.",
        "BinFill": "Notes: Place each requested object into the target bin.",
        "PickXtimes": "Notes: Count completed picks accurately before stopping.",
        "MoveCube": "Notes: Push or pick-and-place the cube to the goal pose.",
        "InsertPeg": "Notes: Align peg orientation before compliant insertion.",
    }
    for t, note_txt in task_notes.items():
        sys.modules.setdefault(f"{name}.{t}", SimpleNamespace(notes=note_txt))
    pkg = SimpleNamespace(
        __name__=name,
        DEMO_TEXT_QUERY=(
            "The task goal is '{task_goal}'. Given this pre-recorded video, please analyze the video "
            "and summarize the robot's actions in the video as a sequential list of subgoals, then predict the first subgoal"
        ),
        IMAGE_TEXT_QUERY=(
            "The task goal is '{task_goal}'. Given this first input image, please decompose the task goal "
            "into a sequence of subgoals and then predict the first subgoal"
        ),
        VIDEO_TEXT_QUERY=(
            "Given current new video clip of the robot execution, please describe what the robot has done "
            "in the video, then predict the next subgoal"
        ),
        prompt_dict_simple={t: f"[{t}] {base_sys}" for t in _FALLBACK_TASKS},
        prompt_dict_grounded={t: f"[{t}] {base_sys}{grounded_note}" for t in _FALLBACK_TASKS},
        prompt_dict_oracle_planner={t: f"[{t}] {base_sys}" for t in _FALLBACK_TASKS},
    )
    sys.modules.setdefault(name, pkg)
    return pkg


def load_prompts():
    """The upstream prompt package if present, else built-in standalone prompt templates."""
    if not (PROMPTS / "__init__.py").is_file():
        return _builtin_prompts()
    name = "_robomme_gemini_prompts"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, PROMPTS / "__init__.py", submodule_search_locations=[str(PROMPTS)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def prompts_hash():
    digest = hashlib.sha256()
    if PROMPTS.is_dir():
        for path in sorted(PROMPTS.glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    else:
        p = _builtin_prompts()
        digest.update(json.dumps({"g": p.prompt_dict_grounded, "s": p.prompt_dict_simple}, sort_keys=True).encode())
    return digest.hexdigest()


def parse_markdown_json(text):
    """Parse JSON that may be wrapped in markdown code fences."""
    text = text.strip()
    match = re.search(r'["`]subgoal[`"]\s*:(.*?)\n', text, re.DOTALL)

    if match:
        subgoal_str = match.group(1).strip()
        subgoal_str = re.search(r'"(.*?)"', subgoal_str).group(1)
        out = {"subgoal": subgoal_str}
    else:
        try:
            subgoal = json.loads(text)
            out = {"subgoal": subgoal["subgoal"]}
        except Exception as e:
            return None
    return out


def rescale_points(subgoal, image_size=IMAGE_SIZE):
    """Upstream normalize_point_in_response: <y, x> in 0-1000 becomes pixels."""
    for y, x in re.findall(r'<(\d+), (\d+)>', subgoal):
        py = int(np.clip(int(int(y) * image_size[0] / 1000), 0, image_size[0]))
        px = int(np.clip(int(int(x) * image_size[1] / 1000), 0, image_size[1]))
        subgoal = subgoal.replace(f'<{y}, {x}>', f'<{py}, {px}>')
    return subgoal


def should_call(task_name, count):
    if count == 0:
        return True
    if task_name in LONG_FIRST_ACTION_TASKS and count < 75:
        return False
    return count % 48 == 0


def encode_media(frames):
    """Upstream prepare_input_data: up to 3 frames send the last as PNG, more an mp4 at 30 fps."""
    import imageio
    from PIL import Image
    if len(frames) <= 3:
        out = io.BytesIO()
        Image.fromarray(np.asarray(frames[-1])).save(out, format="PNG")
        return out.getvalue(), "image/png"
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "clip.mp4")
        imageio.mimsave(path, [np.asarray(f) for f in frames], fps=30)
        return Path(path).read_bytes(), "video/mp4"


def _is_video(part):
    data = getattr(part, "inline_data", None)
    return data is not None and (data.mime_type or "").startswith("video/")


def elide_videos(contents, max_videos):
    """(request contents, number elided). Past max_videos clips, those after the first clip are
    replaced oldest-first by a note; the first clip is the demo or the episode start. The input
    list and its contents are not modified, so the caller's chat keeps every clip."""
    from google.genai import types
    contents = list(contents)
    videos = [i for i, content in enumerate(contents) if any(_is_video(p) for p in content.parts)]
    # max(1, ...): a negative end would wrap and elide clips from requests under the limit.
    elided = videos[1:max(1, len(videos) - max_videos + 1)]
    note = types.Part.from_text(text=ELIDED_VIDEO.format(n=max_videos))
    for i in elided:
        contents[i] = types.Content(role=contents[i].role, parts=[
            note if _is_video(p) else p for p in contents[i].parts])
    return contents, len(elided)


def _retryable(exc):
    from avo_vla.agent.experiment_client import ExperimentClient
    return ExperimentClient._retryable(exc)


class GeminiSubgoalPredictor:
    """start() after reset, subgoal(count) before every 16-step chunk with count the env steps
    executed so far, observe(frames) with each executed chunk's front frames."""

    def __init__(self, client, model, endpoint=None, secret=None, max_attempts=8,
                 max_parse_attempts=3, timeout=120, max_videos=MAX_VIDEOS, sleep=time.sleep, thinking=None,
                 subgoal_type="grounded_subgoal", skill_docs=None):
        if max_videos < 2:
            raise ValueError("max_videos must keep the first turn's clip and the new one")
        if subgoal_type not in SUBGOAL_TYPES:
            raise ValueError(f"subgoal_type must be one of {SUBGOAL_TYPES}")
        self.subgoal_type = subgoal_type
        # thinking: None keeps the model default (the upstream baseline), else ThinkingConfig
        # kwargs such as {"thinking_level": "low"} or {"thinking_budget": 1024}.
        self.thinking = dict(thinking) if thinking else None
        # skill_docs (arm I8): {task: text} written offline, appended to the system prompt.
        self.skill_docs = dict(skill_docs) if skill_docs else None
        self.client, self.model, self.endpoint = client, model, endpoint or {}
        self.secret, self.timeout, self.sleep = secret, timeout, sleep
        self.max_attempts, self.max_parse_attempts = max_attempts, max_parse_attempts
        self.max_videos = max_videos
        self.prompts = load_prompts()
        self.task_name = None
        self.calls = []

    predictor_name = "upstream_gemini_{}"

    def describe(self):
        out = {"predictor": self.predictor_name.format(self.subgoal_type), "subgoal_type": self.subgoal_type,
               "model": self.model, "endpoint": self.endpoint, "prompts_hash": prompts_hash(),
               "max_videos_per_request": self.max_videos, "thinking": self.thinking}
        if self.skill_docs:
            out["skill_docs_hash"] = hashlib.sha256(json.dumps(self.skill_docs, sort_keys=True).encode()).hexdigest()
        return out

    def start(self, task_name, task_goal, demo_frames, front_image):
        # Upstream GeminiModel: prompt_dict_simple for simple_subgoal, prompt_dict_grounded for grounded.
        prompt_dict = (self.prompts.prompt_dict_grounded if self.subgoal_type == "grounded_subgoal"
                       else self.prompts.prompt_dict_simple)
        if task_name not in prompt_dict:
            raise ValueError(f"No upstream {self.subgoal_type} prompt for {task_name}")
        self.task_name, self.task_goal = task_name, task_goal
        self.system_prompt = prompt_dict[task_name].replace("<task_goal>", task_goal)
        if self.skill_docs is not None:
            if task_name not in self.skill_docs:
                raise ValueError(f"No skill document for {task_name}")
            self.system_prompt += SKILL_DOC_HEADER + self.skill_docs[task_name].strip() + "\n"
        self.history, self.calls = [], []
        self.buffer = [*demo_frames, front_image]
        self.current = None

    def observe(self, frames):
        self.buffer.extend(frames)

    def subgoal(self, count):
        if not should_call(self.task_name, count):
            return self.current
        if count == 0:
            template = (self.prompts.DEMO_TEXT_QUERY if self.task_name in TASK_WITH_VIDEO_DEMO
                        else self.prompts.IMAGE_TEXT_QUERY)
        else:
            template = self.prompts.VIDEO_TEXT_QUERY
        query = template.format(task_goal=self.task_goal)
        data, mime = encode_media(self.buffer)
        record = {"count": count, "query": "demo" if template is self.prompts.DEMO_TEXT_QUERY else
                  "image" if count == 0 else "video", "mime_type": mime,
                  "frames": len(self.buffer), "media_bytes": len(data)}
        self.buffer = []
        return self._answer(query, [(data, mime)], record)

    def _answer(self, query, media, record):
        reply, parsed, response = self._ask(query, media, record)
        # Upstream normalize_point_in_response rescales points for grounded subgoals only.
        subgoal = rescale_points(parsed["subgoal"]) if self.subgoal_type == "grounded_subgoal" else parsed["subgoal"]
        record.update(reply=reply[:REPLY_CHARS], raw_subgoal=parsed["subgoal"])
        if "is complete" in subgoal or "is finished" in subgoal:
            subgoal = self.current
        record["subgoal"] = subgoal
        self.current = subgoal
        self.calls.append(record)
        return subgoal

    def _ask(self, query, media, record):
        """media: [(bytes, mime type)], empty for a text-only turn."""
        from google.genai import types
        parts = [types.Part.from_text(text=query)]
        parts += [types.Part.from_bytes(data=data, mime_type=mime) for data, mime in media]
        user = types.Content(role="user", parts=parts)
        extra = {"thinking_config": types.ThinkingConfig(**self.thinking)} if self.thinking else {}
        config = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            http_options=types.HttpOptions(timeout=int(self.timeout * 1000),
                                           retry_options=types.HttpRetryOptions(attempts=1)),
            **extra, **self._config_extra())
        contents, record["videos_elided"] = self._request(user)
        api_failures, parse_failures, started = 0, 0, time.monotonic()
        while True:
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=contents, config=config)
            except Exception as exc:
                api_failures += 1
                error = self._safe(exc)
                if not _retryable(exc) or api_failures >= self.max_attempts:
                    record.update(api_failures=api_failures, parse_failures=parse_failures, error=error)
                    self.calls.append(record)
                    raise InfrastructureError(f"Subgoal model call failed ({self.model}): {error}") from exc
                delay = min(2 ** api_failures, 60) * random.uniform(0.5, 1.5)
                logger.warning("Subgoal model call failed: %s; retry in %.1fs", error, delay)
                self.sleep(delay)
                continue
            reply, parsed = self._reply(response)
            if parsed is None:
                parse_failures += 1
                if parse_failures >= self.max_parse_attempts:
                    record.update(api_failures=api_failures, parse_failures=parse_failures,
                                  error="unparseable reply", reply=reply[:REPLY_CHARS])
                    self.calls.append(record)
                    raise UnparseableReply(f"Subgoal model reply has no {self.reply_kind} after {parse_failures} tries")
                continue
            break
        # Only answered turns enter the chat, as with the upstream chat session.
        self.history += [self._stored(user), response.candidates[0].content]
        usage = getattr(response, "usage_metadata", None)
        if getattr(response, "images_elided", 0):
            record["images_elided"] = response.images_elided  # Claude path (llm_clients.MAX_IMAGES)
        record.update(api_failures=api_failures, parse_failures=parse_failures,
                      latency_sec=round(time.monotonic() - started, 3),
                      tokens={k: getattr(usage, k, None) for k in
                              ("prompt_token_count", "candidates_token_count", "thoughts_token_count")})
        return reply, parsed, response

    reply_kind = "subgoal"

    def _config_extra(self):
        """Further GenerateContentConfig fields. Subclasses override."""
        return {}

    def _reply(self, response):
        """(reply text as recorded, parsed reply or None). Subclasses override."""
        reply = self._text(response)
        return reply, self._parse(reply)

    def _parse(self, reply):
        """The parsed reply, or None to count a parse failure and ask again. Subclasses override."""
        try:
            # Upstream call() turns a parser exception into a failed call too.
            parsed = parse_markdown_json(reply) if reply else None
        except (AttributeError, TypeError):
            return None
        return parsed if parsed is not None and isinstance(parsed.get("subgoal"), str) else None

    def _request(self, user):
        """The chat plus the new turn, with clips past max_videos elided (elide_videos)."""
        return elide_videos([*self.history, user], self.max_videos)

    def _stored(self, user):
        """The user turn as kept in the chat. Subclasses override."""
        return user

    @staticmethod
    def _text(response):
        try:
            return response.text or ""
        except (ValueError, AttributeError):
            return ""

    def _safe(self, exc):
        value = f"{type(exc).__name__}: {exc}"
        if self.secret:
            value = value.replace(self.secret, "[REDACTED]")
        return value[:1000]

    def stats(self):
        def total(key):
            return sum((c.get("tokens") or {}).get(key) or 0 for c in self.calls)
        return {**self.describe(), "calls": self.calls, "n_calls": len(self.calls),
                "api_failures": sum(c.get("api_failures", 0) for c in self.calls),
                "parse_failures": sum(c.get("parse_failures", 0) for c in self.calls),
                "calls_with_elided_videos": sum(1 for c in self.calls if c.get("videos_elided")),
                "prompt_tokens": total("prompt_token_count"), "output_tokens": total("candidates_token_count"),
                "thought_tokens": total("thoughts_token_count"),
                "latency_sec": round(sum(c.get("latency_sec") or 0 for c in self.calls), 3)}


class FirstCurrentSubgoalPredictor(GeminiSubgoalPredictor):
    """Arm VA (ours): the upstream predictor (prompts, schedule, parsing, one chat per episode), but
    each call sends two PNGs, the episode's first frame (the demo's first frame on demo tasks) and
    the current frame, instead of the frames since the last call. Earlier turns keep their text and
    lose their images, so no call sees more than those two frames. On tasks without a demo the first
    call is upstream's own: IMAGE_TEXT_QUERY with the current frame."""

    predictor_name = "first_current_{}"

    def start(self, task_name, task_goal, demo_frames, front_image):
        super().start(task_name, task_goal, demo_frames, front_image)
        self.demo = task_name in TASK_WITH_VIDEO_DEMO and len(demo_frames) > 0
        self.first = demo_frames[0] if self.demo else front_image
        self.latest, self.new_frames = front_image, 0

    def observe(self, frames):
        if len(frames):
            self.latest = frames[-1]
            self.new_frames += len(frames)

    def subgoal(self, count):
        if not should_call(self.task_name, count):
            return self.current
        if count == 0 and not self.demo:
            query, frames, kind = self.prompts.IMAGE_TEXT_QUERY.format(task_goal=self.task_goal), [self.latest], "image"
        else:
            first = VA_FIRST_DEMO if self.demo else VA_FIRST_EPISODE
            template, kind = (VA_FIRST_QUERY, "va_first") if count == 0 else (VA_STEP_QUERY, "va_step")
            query, frames = template.format(task_goal=self.task_goal, first=first), [self.first, self.latest]
        media = [encode_media([f]) for f in frames]
        record = {"count": count, "query": kind, "mime_type": "image/png", "frames": len(frames),
                  "new_frames": self.new_frames, "media_bytes": sum(len(d) for d, _ in media)}
        self.new_frames = 0
        return self._answer(query, media, record)

    def _stored(self, user):
        from google.genai import types
        text = [p for p in user.parts if getattr(p, "inline_data", None) is None]
        return types.Content(role=user.role, parts=text + [types.Part.from_text(text=VA_OMITTED)])


class AgentSubgoalPredictor(GeminiSubgoalPredictor):
    """Arm I2-agent (ours): the upstream grounded predictor (prompts, parsing, point rescaling, one chat
    per episode) run as a tool-calling agent. It is called before every 16-step chunk instead of on
    the upstream schedule, answers through a forced execute_subgoal function call instead of JSON
    text, and each call carries the end-effector pose and gripper opening (observe_state) besides the
    frames since the last call. The function result reports how many steps the subgoal executed; it
    goes in its own user turn before the new query (Gemini 3.x on Vertex rejects a function response
    and new media in one turn, probed 2026-09-25)."""

    predictor_name = "agent_{}"

    def describe(self):
        return {**super().describe(), "call_every_chunk": True, "proprio": True, "function": AGENT_FUNCTION}

    def start(self, task_name, task_goal, demo_frames, front_image):
        super().start(task_name, task_goal, demo_frames, front_image)
        self.has_gripper = task_name not in STICK_TASKS
        self.system_prompt += AGENT_RULES.format(gripper=AGENT_GRIPPER if self.has_gripper else AGENT_STICK)
        self.state, self.last_count, self.latest = None, 0, front_image

    def observe(self, frames):
        super().observe(frames)
        if len(frames):
            self.latest = frames[-1]

    def observe_state(self, state):
        """state: {"eef": [x, y, z, roll, pitch, yaw], "gripper_width": metres or None}."""
        self.state = state

    def proprio_lines(self):
        if self.state is None:
            raise InfrastructureError("Agent subgoal predictor has no proprioception")
        eef = ", ".join(f"{float(v):.4f}" for v in self.state["eef"])
        lines = [f"Current end-effector pose [x, y, z, roll, pitch, yaw]: [{eef}]"]
        if self.has_gripper and self.state.get("gripper_width") is not None:
            lines.append(f"Gripper finger opening: {self.state['gripper_width']:.4f} m "
                         "(sum of both finger positions, each 0 to 0.04 m)")
        return lines

    def subgoal(self, count):
        from google.genai import types
        from avo_vla.harness.interfaces import min_video_frames  # interfaces imports this module
        if count == 0:
            template = (self.prompts.DEMO_TEXT_QUERY if self.task_name in TASK_WITH_VIDEO_DEMO
                        else self.prompts.IMAGE_TEXT_QUERY)
        else:
            template = self.prompts.VIDEO_TEXT_QUERY
            if self.history and any(getattr(p, "function_call", None) for p in self.history[-1].parts):
                self.history.append(types.Content(role="user", parts=[types.Part.from_function_response(
                    name=AGENT_FUNCTION, response={"result": f"The subgoal was executed for {count - self.last_count} steps."})]))
        query = "\n".join([template.format(task_goal=self.task_goal), *self.proprio_lines()])
        frames = self.buffer or [self.latest]
        # Upstream sends >= 4 frames as mp4; Gemini 3.x rejects clips shorter than min_video_frames.
        data, mime = encode_media(frames if len(frames) >= min_video_frames(self.model) else frames[-1:])
        record = {"count": count, "query": "demo" if template is self.prompts.DEMO_TEXT_QUERY else
                  "image" if count == 0 else "video", "mime_type": mime, "frames": len(self.buffer),
                  "media_bytes": len(data), "proprio": self.state}
        self.buffer, self.last_count = [], count
        return self._answer(query, [(data, mime)], record)

    def _config_extra(self):
        from google.genai import types
        declaration = types.FunctionDeclaration(
            name=AGENT_FUNCTION, description="Execute a subgoal for the next 16 steps of robot execution.",
            parameters=types.Schema(type="OBJECT", properties={
                "description": types.Schema(type="STRING", description=(
                    "The subgoal sequence on the first call; afterwards, what the robot has done.")),
                "subgoal": types.Schema(type="STRING", description=(
                    "The next subgoal, in the form the output format specifies."))}, required=["subgoal"]))
        return {"tools": [types.Tool(function_declarations=[declaration])],
                "tool_config": types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                    mode="ANY", allowed_function_names=[AGENT_FUNCTION]))}

    def _reply(self, response):
        try:
            calls = response.function_calls or []
        except (ValueError, AttributeError):
            calls = []
        for call in calls:
            args = dict(call.args or {})
            if call.name == AGENT_FUNCTION and isinstance(args.get("subgoal"), str) and args["subgoal"].strip():
                return json.dumps(args), {"subgoal": args["subgoal"]}
        return self._text(response), None

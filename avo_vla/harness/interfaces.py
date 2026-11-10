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

"""Direct-action interfaces: the VLM itself emits RoboMME actions, no VLA in the loop.

One agent loop (the chat, media and retry handling of GeminiSubgoalPredictor) with a pluggable
reply parser and executor per interface:

- multi_choice (plan arm I1): {"choice", "point"} executed by the benchmark's oracle planner.
  It reads ground truth, so it is a privileged upper bound and not leaderboard-legal
  (robomme_benchmark/doc/submission/model_example.md). RoboMME Tab. 11 uses this setting. I1's
  prompts are ours and task-agnostic. Upstream publishes per-task oracle-planner prompts
  (prompt_dict_oracle_planner in robomme_policy_learning) but no script that drives them; arm
  I1-up (UpstreamOracleAgent) runs those.
- waypoint (I4): one absolute key pose per turn, reached by the benchmark's motion planner.
- ee_pose (I5): a chunk of absolute poses per turn, one control step each through IK.

task_notes="upstream" (arm I4-notes and kin) appends the notes block of the upstream prompt for
the task to our task-agnostic system prompt.

Poses are world-frame xyz + extrinsic-XYZ rpy + gripper (1 open, -1 closed), per
robomme_benchmark/doc/env_format.md; the stick tasks have no gripper and take 6 values.
"""
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from avo_vla.harness.contracts import InfrastructureError
from avo_vla.harness.vlm_subgoal import (IMAGE_SIZE, REPLY_CHARS, TASK_WITH_VIDEO_DEMO, GeminiSubgoalPredictor,
                                         UnparseableReply, encode_media, load_prompts)
from avo_vla.harness.vlm_subgoal import prompts_hash as upstream_prompts_hash

STICK_TASKS = ("PatternLock", "RouteStick")
TASK_NOTES = (None, "upstream")
# Ours: the header before the upstream notes (task_notes="upstream") and the line listing the
# actions available now, appended to each upstream query in arm I1-up as I1's queries list them.
TASK_NOTES_HEADER = ("\n\nNotes on this task from the RoboMME authors' prompt (they may describe actions in words; "
                     "still reply in the format above):\n")
UPSTREAM_OPTIONS = "Actions available now:\n{options}"


def min_video_frames(model):
    """Shortest clip sent as video; shorter ones go as their last frame. Upstream encode_media sends
    >= 4 frames as mp4, which gemini-2.5-* accepts. Gemini 3.x on Vertex rejects mp4 clips of <= 14
    frames at 30 fps with 400 INVALID_ARGUMENT and accepts >= 15 (probed 2026-09-24)."""
    return 15 if model.startswith("gemini-3") else 4


SYSTEM = """You control a Franka Panda robot arm in a tabletop simulation. Task: {task_goal}
You see the front camera. The episode is revealed incrementally: the first message may carry a demonstration video, and after each of your actions you receive the video of its execution.
{rules}
Reply with one JSON object and nothing else."""

FRAME_RULES = """Coordinates are in the world frame, in meters: +x points forward from the robot toward the workspace, +y to the robot's left, +z up. The table top is z = 0 and the origin is the table-top center where task objects spawn. The robot base is at (-0.615, 0, 0). The front camera faces the robot: in its image +x points toward the bottom edge and +y toward the right edge. Orientation is roll, pitch, yaw in radians as extrinsic XYZ Euler angles; the current values are given each turn and are unwrapped, so they may exceed +-pi."""

LOCATE_RULES = """Before acting you may ask where points of the latest front-camera image are in the world: reply {{"locate": [[y, x], ...]}} with 1 to {locate_points} points normalized to 0-1000 (y from the top edge, x from the left edge). You get the world xyz of the visible surface at each point and then reply again. At most {locate_rounds} such requests per turn."""

RULES = {
    "multi_choice": """Each turn you receive the high-level actions available now, each with a label. Choose one. If the action needs a location, also give "point": [y, x], the target on the latest front-camera image, normalized to 0-1000 (y from the top edge, x from the left edge). A planner executes the chosen action.
Reply format: {"choice": "<label>", "point": [y, x]} (omit "point" when the action needs none).""",
    "waypoint": FRAME_RULES + """
Each turn you receive the current end-effector pose. Give the next key pose; a motion planner moves the end effector there.
Reply format: {pose_format}""",
    "ee_pose": FRAME_RULES + """
Each turn you receive the current end-effector pose. Give a sequence of 1 to {max_poses} absolute end-effector poses; each becomes the arm's target for one control step through inverse kinematics. An unreachable pose ends the episode.
Reply format: {{"poses": [{pose_item}, ...]}}""",
}


def pose_format(has_gripper):
    return ('{"pose": [x, y, z, roll, pitch, yaw, gripper]} with gripper 1 = open, -1 = closed'
            if has_gripper else '{"pose": [x, y, z, roll, pitch, yaw]} (this robot holds a stick and has no gripper)')


def extract_json(reply):
    """The first JSON object in a reply, fenced or bare, else None."""
    if not reply:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", reply, re.DOTALL)
    text = fenced.group(1) if fenced else reply
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _finite(values, n):
    if not isinstance(values, list) or len(values) != n:
        return None
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(v) for v in out) else None


def _pose(values, has_gripper):
    out = _finite(values, 7 if has_gripper else 6)
    if out is None or (has_gripper and out[6] == 0):
        return None
    if has_gripper:
        out[6] = 1.0 if out[6] > 0 else -1.0
    return np.asarray(out, dtype=np.float64)


def parse_multi_choice(reply, context, image_size=IMAGE_SIZE):
    """{"choice": label, "point": [y, x] in 0-1000} -> the env command dict with pixel [y, x]."""
    obj = extract_json(reply)
    choice = obj.get("choice") if obj else None
    if not isinstance(choice, str) or not choice.strip():
        return None
    option = next((o for o in context.get("options") or []
                   if str(o.get("label", "")).strip().lower() == choice.strip().lower()), None)
    return _command(option, obj.get("point"), image_size)


def _command(option, point, image_size):
    """The env command for an option, with the 0-1000 [y, x] point as pixels when it needs one."""
    if option is None:
        return None
    command = {"choice": option["label"]}
    if option.get("need_parameter"):
        point = _finite(point, 2)
        if point is None or not all(0 <= v <= 1000 for v in point):
            return None
        command["point"] = [int(np.clip(int(point[0] * image_size[0] / 1000), 0, image_size[0] - 1)),
                            int(np.clip(int(point[1] * image_size[1] / 1000), 0, image_size[1] - 1))]
    return command


def _action_key(text):
    return " ".join(str(text).lower().split()).strip(" .")


def parse_upstream_oracle(reply, context, image_size=IMAGE_SIZE):
    """Upstream oracle-planner reply {..., "subgoal": {"action": text, "point": [y, x] or null}} -> the
    env command dict. The action text is matched against the options available now (their texts are
    the upstream ones, robomme_env/utils/vqa_options.py); a bare label is accepted too."""
    obj = extract_json(reply)
    if obj is None and reply:
        # The upstream format says `otherwise None`, which models copy into their JSON.
        obj = extract_json(re.sub(r"\bNone\b", "null", reply))
    subgoal = obj.get("subgoal") if obj else None
    if isinstance(subgoal, str):
        subgoal = {"action": subgoal}
    if not isinstance(subgoal, dict) or not isinstance(subgoal.get("action"), str):
        return None
    key, options = _action_key(subgoal["action"]), context.get("options") or []
    option = (next((o for o in options if _action_key(o.get("action", "")) == key), None)
              or next((o for o in options if _action_key(o.get("label", "")) == key), None))
    return _command(option, subgoal.get("point"), image_size)


def upstream_notes(task_name):
    """The notes block of the upstream prompt module for a task."""
    module = sys.modules.get(f"{load_prompts().__name__}.{task_name}")
    notes = getattr(module, "notes", None)
    if not isinstance(notes, str) or not notes.strip():
        raise ValueError(f"No upstream notes for {task_name}")
    return notes.strip()


def parse_waypoint(reply, context):
    obj = extract_json(reply)
    return _pose(obj.get("pose"), context.get("has_gripper", True)) if obj else None


def parse_ee_pose(reply, context):
    obj = extract_json(reply)
    poses = obj.get("poses") if obj else None
    if not isinstance(poses, list) or not 1 <= len(poses) <= context["max_poses"]:
        return None
    out = [_pose(p, context.get("has_gripper", True)) for p in poses]
    return None if any(p is None for p in out) else out


@dataclass(frozen=True)
class Locate:
    """A request for the world xyz of image points; pixels are (row, col) on the front image."""
    normalized: list
    pixels: list


def parse_locate(reply, context, image_size=IMAGE_SIZE):
    obj = extract_json(reply)
    points = obj.get("locate") if obj else None
    if not isinstance(points, list) or not 1 <= len(points) <= context["locate_points"]:
        return None
    normalized = [_finite(p, 2) for p in points]
    if any(p is None or not all(0 <= v <= 1000 for v in p) for p in normalized):
        return None
    pixels = [(int(np.clip(int(y * image_size[0] / 1000), 0, image_size[0] - 1)),
               int(np.clip(int(x * image_size[1] / 1000), 0, image_size[1] - 1))) for y, x in normalized]
    return Locate(normalized, pixels)


def located_text(request, xyz, final):
    lines = ["World xyz (m) of the visible surface at each point:"]
    for (y, x), p in zip(request.normalized, xyz):
        where = "no depth there" if p is None else "[" + ", ".join(f"{v:.3f}" for v in p) + "]"
        lines.append(f"  [{y:g}, {x:g}] -> {where}")
    lines.append("No more locate requests this turn; give your action." if final else "Give your action or another locate request.")
    return "\n".join(lines)


@dataclass(frozen=True)
class InterfaceSpec:
    name: str
    action_space: str
    parse: Callable
    privileged: bool
    leaderboard_legal: bool


INTERFACES = {
    "multi_choice": InterfaceSpec("multi_choice", "multi_choice", parse_multi_choice, True, False),
    "waypoint": InterfaceSpec("waypoint", "waypoint", parse_waypoint, False, True),
    "ee_pose": InterfaceSpec("ee_pose", "ee_pose", parse_ee_pose, False, True),
}


def prompts_hash():
    return hashlib.sha256(json.dumps([SYSTEM, FRAME_RULES, RULES, LOCATE_RULES], sort_keys=True).encode()).hexdigest()


def _jsonable(action):
    if isinstance(action, np.ndarray):
        return [round(float(v), 4) for v in action]
    if isinstance(action, list):
        return [_jsonable(a) for a in action]
    return action


class DirectActionAgent(GeminiSubgoalPredictor):
    """start() after reset, act(state) for each decision, observe(frames) with the frames it produced.
    state: {"eef": 6 floats, "gripper_width": meters or None, "options": list (multi_choice)}."""

    reply_kind = "valid action"

    def __init__(self, client, model, interface, max_poses=16, timeout=300, locate_rounds=0, locate_points=8,
                 task_notes=None, **kwargs):
        # 300 s: gemini-3-flash-preview at default thinking spent 173 s (6.8k thought tokens) on one waypoint.
        super().__init__(client, model, timeout=timeout, **kwargs)
        if interface not in INTERFACES:
            raise ValueError(f"Unknown interface {interface}; expected one of {sorted(INTERFACES)}")
        if task_notes not in TASK_NOTES:
            raise ValueError(f"task_notes must be one of {TASK_NOTES}")
        self.spec, self.max_poses, self.task_notes = INTERFACES[interface], max_poses, task_notes
        # The pixel-to-world helper is not part of RoboMME, so it is off by default and runs as a labeled
        # variant (locate_rounds > 0, e.g. 2); pose interfaces only.
        self.locate_rounds = locate_rounds if self.spec.name != "multi_choice" else 0
        self.locate_points = locate_points

    def describe(self):
        return {"predictor": f"direct_{self.spec.name}", "model": self.model, "endpoint": self.endpoint,
                "prompts_hash": prompts_hash(), "thinking": self.thinking,
                "max_videos_per_request": self.max_videos, "action_space": self.spec.action_space,
                "privileged": self.spec.privileged, "leaderboard_legal": self.spec.leaderboard_legal,
                "max_poses": self.max_poses if self.spec.name == "ee_pose" else None,
                "locate_rounds": self.locate_rounds, "locate_points": self.locate_points if self.locate_rounds else None,
                "task_notes": self.task_notes,
                "upstream_prompts_hash": upstream_prompts_hash() if self.task_notes else None}

    def start(self, task_name, task_goal, demo_frames, front_image):
        self.task_name, self.task_goal = task_name, task_goal
        self.has_gripper = task_name not in STICK_TASKS
        rules = RULES[self.spec.name]
        if self.spec.name == "waypoint":
            rules = rules.replace("{pose_format}", pose_format(self.has_gripper))
        elif self.spec.name == "ee_pose":
            item = "[x, y, z, roll, pitch, yaw, gripper]" if self.has_gripper else "[x, y, z, roll, pitch, yaw]"
            rules = rules.format(max_poses=self.max_poses, pose_item=item)
            if self.has_gripper:
                rules += "\nThe gripper value is 1 = open, -1 = closed."
            else:
                rules += "\nThis robot holds a stick and has no gripper."
        if self.locate_rounds:
            rules += "\n" + LOCATE_RULES.format(locate_points=self.locate_points, locate_rounds=self.locate_rounds)
        self.system_prompt = SYSTEM.format(task_goal=task_goal, rules=rules)
        if self.task_notes == "upstream":
            self.system_prompt += TASK_NOTES_HEADER + upstream_notes(task_name) + "\n"
        self.history, self.calls, self.turn = [], [], 0
        self.buffer = [*demo_frames, front_image]
        self.current = None

    def query(self, state):
        lines = [f"Turn {self.turn}."]
        if self.spec.name == "multi_choice":
            lines.append("Available actions:")
            for o in state.get("options") or []:
                need = " (needs a point)" if o.get("need_parameter") else ""
                lines.append(f"  {o.get('label')}: {o.get('action')}{need}")
        else:
            eef = ", ".join(f"{v:.4f}" for v in state["eef"])
            lines.append(f"Current end-effector pose [x, y, z, roll, pitch, yaw]: [{eef}]")
            if self.has_gripper and state.get("gripper_width") is not None:
                lines.append(f"Gripper finger opening: {state['gripper_width']:.4f} m "
                             "(sum of both finger positions, each 0 to 0.04 m)")
        return "\n".join(lines)

    def act(self, state, locate=None):
        """locate: pixels [(row, col), ...] on the latest front image -> world xyz or None each.
        Each locate round is a text-only chat turn with its own call record."""
        self._context = {**state, "has_gripper": self.has_gripper, "max_poses": self.max_poses,
                         "locate_points": self.locate_points}
        query = self.query(state)
        if self.buffer:
            self.latest = self.buffer[-1]
        else:
            # The previous action executed nothing (a hold on a stick task): resend the latest frame.
            query += "\nYour previous action executed nothing; the robot did not move."
        media = self.buffer if len(self.buffer) >= min_video_frames(self.model) else [self.latest]
        data, mime = encode_media(media)
        record = {"turn": self.turn, "round": 0, "mime_type": mime, "frames": len(self.buffer), "media_bytes": len(data)}
        self.buffer = []
        rounds = 0
        while True:
            self._locate_open = locate is not None and rounds < self.locate_rounds
            reply, action, _ = self._ask(query, [(data, mime)] if data is not None else [], record)
            record.update(query=query, reply=reply[:REPLY_CHARS])
            if not isinstance(action, Locate):
                record["action"] = _jsonable(action)
                self.calls.append(record)
                break
            rounds += 1
            xyz = locate(action.pixels)
            record.update(locate_pixels=[list(p) for p in action.pixels], located=xyz)
            self.calls.append(record)
            query, data, mime = located_text(action, xyz, rounds >= self.locate_rounds), None, None
            record = {"turn": self.turn, "round": rounds, "frames": 0, "media_bytes": 0}
        self.turn += 1
        self.current = action
        return action

    def _parse(self, reply):
        if getattr(self, "_locate_open", False):
            request = parse_locate(reply, self._context)
            if request is not None:
                return request
        return self.spec.parse(reply, self._context)


class UpstreamOracleAgent(DirectActionAgent):
    """Arm I1-up: I1's loop and oracle-planner execution, prompted like upstream's grounded and simple
    predictors but with the oracle-planner prompts: system prompt prompt_dict_oracle_planner[task],
    first query DEMO_TEXT_QUERY or IMAGE_TEXT_QUERY, then VIDEO_TEXT_QUERY. Ours: each query also
    lists the actions available now (UPSTREAM_OPTIONS), as I1's queries do, and the reply's action
    text is matched to one of them (parse_upstream_oracle)."""

    def __init__(self, client, model, **kwargs):
        if kwargs.get("task_notes"):
            raise ValueError("The upstream oracle-planner prompts already carry the task notes")
        super().__init__(client, model, "multi_choice", **kwargs)
        self.spec = InterfaceSpec("multi_choice", "multi_choice", parse_upstream_oracle, True, False)

    def describe(self):
        return {**super().describe(), "predictor": "direct_multi_choice_upstream_oracle",
                "prompt_set": "upstream_oracle", "prompts_hash": upstream_oracle_hash()}

    def start(self, task_name, task_goal, demo_frames, front_image):
        super().start(task_name, task_goal, demo_frames, front_image)
        prompts = self.prompts.prompt_dict_oracle_planner
        if task_name not in prompts:
            raise ValueError(f"No upstream oracle-planner prompt for {task_name}")
        self.system_prompt = prompts[task_name].replace("<task_goal>", task_goal)

    def query(self, state):
        if self.turn == 0:
            template = (self.prompts.DEMO_TEXT_QUERY if self.task_name in TASK_WITH_VIDEO_DEMO
                        else self.prompts.IMAGE_TEXT_QUERY)
        else:
            template = self.prompts.VIDEO_TEXT_QUERY
        options = "\n".join(f"- {o.get('action')}" + (" (needs a point)" if o.get("need_parameter") else "")
                            for o in state.get("options") or [])
        return template.format(task_goal=self.task_goal) + "\n" + UPSTREAM_OPTIONS.format(options=options)


def upstream_oracle_hash():
    return hashlib.sha256((upstream_prompts_hash() + UPSTREAM_OPTIONS).encode()).hexdigest()


def _frames(obs):
    value = obs.get("front_rgb_list") if isinstance(obs, dict) else None
    return [] if value is None else list(value)


def gripper_width(obs):
    """Sum of the two finger joint positions (RoboMME gripper_state_list), or None when absent.
    A fully closed empty gripper reads 0, like the stick tasks' zeros; callers tell those apart by
    task (DirectActionAgent.has_gripper)."""
    value = obs.get("gripper_state_list")
    value = value[-1] if isinstance(value, list) and value else value
    g = np.asarray(value if value is not None else [], dtype=np.float64).reshape(-1)
    return None if g.size == 0 else round(float(g.sum()), 4)


# One implementation shared with the I6-fm tracker packages, which bundle avo_vla/modules/camera.py.
from avo_vla.modules.camera import pixel_to_world, world_to_pixel  # noqa: E402,F401


HOLD_POSITION_M, HOLD_ROTATION_RAD = 0.002, 0.02


def is_hold(pose, eef):
    """A waypoint at the current pose. RoboMME's waypoint wrapper cannot plan a zero-length move
    (screw planning fails and the RRT* fallback raises UnboundLocalError), so such a waypoint ends
    the episode; moves of 2 mm and rotation-only moves execute (scripts/probe_waypoint_moves.py)."""
    if eef is None:
        return False
    pose, eef = np.asarray(pose, dtype=np.float64), np.asarray(eef, dtype=np.float64).reshape(-1)[:6]
    turn = np.abs((pose[3:6] - eef[3:6] + np.pi) % (2 * np.pi) - np.pi)
    return bool(np.linalg.norm(pose[:3] - eef[:3]) < HOLD_POSITION_M and turn.max() < HOLD_ROTATION_RAD)


def _find_wrapper(env, name):
    while env is not None:
        if type(env).__name__ == name:
            return env
        env = getattr(env, "env", None)
    return None


def waypoint_gripper_only(env, gripper):
    """Execute a hold waypoint as the waypoint wrapper's own gripper tail without the move, returning
    a step tuple like MultiStepDemonstrationWrapper.step, or None when there is nothing to execute
    (stick tasks have no gripper)."""
    from robomme.robomme_env.utils import planner_denseStep
    wrapper = _find_wrapper(env, "MultiStepDemonstrationWrapper")
    if wrapper is None or wrapper.env.unwrapped.spec.id in STICK_TASKS:
        return None
    planner = wrapper._get_planner()
    batch = (planner_denseStep.close_gripper if gripper < 0 else planner_denseStep.open_gripper)(planner)
    steps = [] if isinstance(batch, int) else wrapper._batch_to_steps(batch)
    if not steps:
        return None
    obs, reward, terminated, truncated, info = planner_denseStep.to_step_batch(steps)
    take = wrapper._take_last_step_value
    return obs, take(reward), take(terminated), take(truncated), wrapper._flatten_info_batch(info)


def _executed_nothing(flag):
    """True for the empty step batch (torch.empty(0)) returned when an action runs no control step."""
    return (hasattr(flag, "numel") and flag.numel() == 0) or (isinstance(flag, np.ndarray) and flag.size == 0)


class DirectActionRunner:
    """Runs one RoboMME episode with the VLM choosing every action through a DirectActionAgent.
    The episode ends on the env's own success, fail, timeout or error status, or at max_turns.
    max_steps is the official control-step budget (1300), which the env enforces for every action
    space; max_turns defaults to max_steps so that it binds only on turns that execute nothing."""

    def __init__(self, agent, dataset="val", max_steps=1300, max_turns=None, builder=None,
                 gripper_only=waypoint_gripper_only):
        self.agent, self.dataset, self.max_steps = agent, dataset, max_steps
        self.max_turns = max_steps if max_turns is None else max_turns
        self.builder, self.gripper_only = builder, gripper_only

    def _builder(self, task_name):
        if self.builder is not None:
            return self.builder(task_name, self.agent.spec.action_space)
        from robomme.env_record_wrapper import BenchmarkEnvBuilder
        return BenchmarkEnvBuilder(env_id=task_name, dataset=self.dataset, action_space=self.agent.spec.action_space,
                                   gui_render=False, max_steps=self.max_steps)

    @staticmethod
    def _last(obs, key):
        value = obs.get(key)
        return value[-1] if isinstance(value, list) and value else value

    def _state(self, obs, info):
        eef = self._last(obs, "eef_state_list")
        return {"eef": [float(v) for v in np.asarray(eef).reshape(-1)[:6]] if eef is not None else [0.0] * 6,
                "gripper_width": gripper_width(obs), "options": info.get("available_multi_choices")}

    def _locator(self, obs, info):
        """pixels -> world xyz from the latest front depth, or None when the obs carries no camera data."""
        depth, extrinsic = self._last(obs, "front_depth_list"), self._last(obs, "front_camera_extrinsic_list")
        intrinsic = info.get("front_camera_intrinsic")
        if intrinsic is not None:
            self._intrinsic = intrinsic
        intrinsic = getattr(self, "_intrinsic", None)
        if depth is None or extrinsic is None or intrinsic is None:
            return None
        return lambda pixels: pixel_to_world(pixels, depth, intrinsic, extrinsic)

    def run_episode(self, task_name, episode_id):
        spec, started = self.agent.spec, time.monotonic()
        camera = bool(self.agent.locate_rounds)
        self._intrinsic = None
        env = self._builder(task_name).make_env_for_episode(
            episode_id, include_available_multi_choices=spec.name == "multi_choice", include_front_depth=camera,
            include_front_camera_extrinsic=camera, include_front_camera_intrinsic=camera)
        from avo_vla.tools.env_tools import hold_render_context
        hold_render_context(env)
        result = {"task": task_name, "episode_id": episode_id, "dataset": self.dataset, "interface": spec.name,
                  "agent": self.agent.describe(), "success": False, "status": "turn_budget_exhausted",
                  "turns": 0, "env_steps": 0, "holds": 0, "noops": 0}
        try:
            obs, info = env.reset()
            goal = info.get("task_goal")
            goal = goal[0] if isinstance(goal, list) else goal
            frames = _frames(obs)
            self.agent.start(task_name, goal, frames[:-1], frames[-1])
            result["task_goal"] = goal
            for _ in range(self.max_turns):
                locate = self._locator(obs, info) if camera else None
                action = self.agent.act(self._state(obs, info), locate=locate)
                result["turns"] += 1
                done = False
                for step in (action if spec.name == "ee_pose" else [action]):
                    if spec.name == "waypoint" and is_hold(step, self._last(obs, "eef_state_list")):
                        result["holds"] += 1
                        held = self.gripper_only(env, step[6] if len(step) > 6 else 1.0)
                        if held is None:
                            break
                        obs, _, terminated, truncated, info = held
                    else:
                        if spec.name == "waypoint" and len(step) == 6:
                            # The waypoint wrapper takes 7 values even on stick tasks and ignores the gripper there.
                            step = [*step, 1.0]
                        new_obs, _, terminated, truncated, new_info = env.step(step)
                        if _executed_nothing(terminated):
                            # A multi-choice option that runs no control step returns an empty batch
                            # (OraclePlannerDemonstrationWrapper.step); the next query says it executed nothing.
                            result["noops"] += 1
                            info = {**info, "available_multi_choices": new_info.get(
                                "available_multi_choices", info.get("available_multi_choices"))}
                            break
                        obs, info = new_obs, new_info
                    result["env_steps"] += 1
                    new = _frames(obs)
                    if new:
                        self.agent.observe(new)
                    status = info.get("status")
                    if status == "error":
                        result.update(status="env_error", error=str(info.get("error_message"))[:500])
                        done = True
                    elif terminated or truncated or status in ("success", "fail", "timeout"):
                        result["status"] = status or ("terminated" if terminated else "truncated")
                        done = True
                    if done:
                        break
                if done:
                    break
            result["success"] = result["status"] == "success"
        except UnparseableReply as exc:
            # The model answered without a valid action: scored as a failure.
            result.update(status="invalid_reply", success=False, error=str(exc)[:1000])
        except InfrastructureError as exc:
            # A model call that failed after its retries: the protocol reruns the episode rather
            # than scoring it (the benchmark evaluation protocol).
            result.update(status="infra_error", success=False, error=str(exc)[:1000])
        finally:
            result["vlm"] = self.agent.stats()
            result["wall_sec"] = round(time.monotonic() - started, 1)
            env.close()
        return result

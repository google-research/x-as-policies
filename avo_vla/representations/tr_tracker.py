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

"""Fixed teleo-reactive interpreter (e5 arm X-TR): runs the RULES and Program that program.py defines."""
import numpy as np

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

from .kinematics import eef_position, gripper_opening
from .program import RULES, Program

CAMERA = ("front_depth", "front_camera_intrinsic", "front_camera_extrinsic")
# Left out of ctx["execution"], so that no rule can depend on a count.
COUNTS = ("infer_count", "chunk_lengths", "history_updates", "primitive_steps")
ALWAYS = "always_true"
RESERVED = ("start", "update_beliefs", "on_rule_timeout")


def context(goal, obs, vision_tool, states, frames):
    states = [np.asarray(s, dtype=float).reshape(-1) for s in states if s is not None]
    return {"task_goal": goal, "robot_state": states[-1] if states else None, "vision_tool": vision_tool,
            "eef": np.array([eef_position(s) for s in states], dtype=float).reshape(-1, 3),
            "gripper": np.array([gripper_opening(s) for s in states], dtype=float),
            "frames": [f for f in frames if f is not None], "front_image": obs.get("front_image"),
            "wrist_image": obs.get("wrist_image"), **{k: obs[k] for k in CAMERA if k in obs},
            "execution": {k: v for k, v in dict(obs.get("execution") or {}).items() if k not in COUNTS}}


def method(name):
    return isinstance(name, str) and name not in RESERVED and callable(getattr(Program, name, None))


def check_rules(rules):
    """Raises ValueError unless rules is a valid RULES for Program."""
    if not isinstance(rules, list) or not rules:
        raise ValueError("RULES is a non-empty list of (name, predicate, act, max_consecutive) tuples")
    if not (callable(getattr(Program, "start", None)) and callable(getattr(Program, "update_beliefs", None))):
        raise ValueError("Program must define start(task_goal, ctx) and update_beliefs(ctx)")
    names = set()
    for rule in rules:
        if not (isinstance(rule, tuple) and len(rule) == 4):
            raise ValueError(f"each rule is a (name, predicate, act, max_consecutive) tuple, got {rule!r}")
        name, predicate, act, limit = rule
        if not isinstance(name, str) or name in names:
            raise ValueError(f"rule names must be distinct strings, got {name!r}")
        names.add(name)
        if predicate != ALWAYS and not method(predicate):
            raise ValueError(f"rule {name!r}: predicate {predicate!r} is not a Program method or {ALWAYS!r}")
        if not method(act):
            raise ValueError(f"rule {name!r}: act {act!r} is not a Program method")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"rule {name!r}: max_consecutive must be an int >= 1, got {limit!r}")
    if rules[-1][1] != ALWAYS:
        raise ValueError(f"the last rule's predicate must be {ALWAYS!r}")


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        check_rules(RULES)
        self.program, self.goal, self.ctx = None, "", {}
        self.last, self.run, self.timeouts = None, 0, 0

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        obs = dict(initial_obs or {})
        self.program, self.goal = Program(), task_goal
        self.last, self.run, self.timeouts = None, 0, 0
        self.ctx = context(task_goal, obs, vision_tool, [obs.get("robot_state")], [obs.get("front_image")])
        self.program.start(task_goal, {**self.ctx, "first_frame": obs.get("first_frame"),
                                       "demo_frames": list(obs.get("demo_frames") or [])})
        self.program.update_beliefs(self.ctx)

    def timed_out(self, name):
        self.timeouts += 1
        hook = getattr(self.program, "on_rule_timeout", None)
        if callable(hook):
            hook(name, self.ctx)

    def get_action(self):
        for i, (name, predicate, act, limit) in enumerate(RULES):
            if predicate != ALWAYS and not bool(getattr(self.program, predicate)(self.ctx)):
                continue
            if name == self.last and self.run >= limit:
                self.timed_out(name)
                if i < len(RULES) - 1:
                    continue  # fall through to the next applicable rule
                self.run = 0
            self.run = self.run + 1 if name == self.last else 1
            self.last = name
            action = getattr(self.program, act)(self.ctx)
            if not isinstance(action, ExecutionAction):
                raise ValueError(f"act {act!r} must return an ExecutionAction, got {type(action)}")
            return action
        raise AssertionError("unreachable: the last rule always applies")

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        obs = dict(outcome or {})
        self.ctx = context(self.goal, obs, vision_tool, list(obs.get("chunk_states") or [obs.get("robot_state")]),
                           list(obs.get("chunk_frames") or [obs.get("front_image")]))
        self.program.update_beliefs(self.ctx)

    def get_context_summary(self):
        return f"rule {self.last} ({self.run} in a row); {self.timeouts} rule timeouts"

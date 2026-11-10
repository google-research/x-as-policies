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

"""Fixed behavior-tree interpreter (e5 arm X-BT): ticks the TREE that program.py builds from bt.py nodes."""
import numpy as np

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

from .bt import Action, Condition, Fallback, MemorySequence, Retry, Sequence, Timeout
from .kinematics import eef_position, gripper_opening
from .program import TREE, Program

CAMERA = ("front_depth", "front_camera_intrinsic", "front_camera_extrinsic")
# Left out of ctx["execution"], so that no predicate can depend on a count.
COUNTS = ("infer_count", "chunk_lengths", "history_updates", "primitive_steps")
RESERVED = ("start", "observe")
SUCCESS, FAILURE, RUNNING = "SUCCESS", "FAILURE", "RUNNING"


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


def check_tree(node):
    """Raises ValueError unless node is a tree of bt.py nodes over Program methods."""
    kind = str(type(node)).split("'")[1].rsplit(".", 1)[-1]  # the class name, without dunder access
    if not isinstance(node, (Sequence, Retry, Timeout, Condition, Action)):
        raise ValueError(f"TREE may contain only bt.py nodes, got {kind}")
    for field in {Retry: ("max_attempts",), Timeout: ("chunks",), Action: ("chunks",)}.get(type(node), ()):
        if type(getattr(node, field)) is not int or getattr(node, field) < 1:
            raise ValueError(f"{kind}: {field} is required and must be an int >= 1")
    for field in {Condition: ("predicate",), Action: ("act", "done_if", "fail_if")}.get(type(node), ()):
        if not (field == "fail_if" and node.fail_if is None) and not method(getattr(node, field)):
            raise ValueError(f"{kind}: {field} must name a Program method, got {getattr(node, field)!r}")
    if isinstance(node, Sequence) and not node.children:
        raise ValueError(f"{kind} needs at least one child")
    for child in node.children if isinstance(node, Sequence) else [node.child] if hasattr(node, "child") else []:
        check_tree(child)


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        if not (callable(getattr(Program, "start", None)) and callable(getattr(Program, "observe", None))):
            raise ValueError("Program must define start(task_goal, ctx) and observe(ctx)")
        check_tree(TREE)
        self.program, self.goal, self.ctx = None, "", {}
        self.mem, self.prev, self.tick_id, self.root, self.root_ends, self.timeouts = {}, {}, 0, None, 0, 0

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        obs = dict(initial_obs or {})
        self.program, self.goal = Program(), task_goal
        self.mem, self.prev, self.tick_id, self.root, self.root_ends, self.timeouts = {}, {}, 0, None, 0, 0
        self.ctx = context(task_goal, obs, vision_tool, [obs.get("robot_state")], [obs.get("front_image")])
        self.program.start(task_goal, {**self.ctx, "first_frame": obs.get("first_frame"),
                                       "demo_frames": list(obs.get("demo_frames") or [])})
        self.program.observe(self.ctx)

    def tick(self, node):
        m = self.mem.setdefault(id(node), self.prev.get(id(node), {"n": 0}))  # per-node counter, see get_action
        if isinstance(node, Sequence):  # also MemorySequence and Fallback; m["n"] = child to resume at
            proceed = FAILURE if isinstance(node, Fallback) else SUCCESS
            for i in range(m["n"] if isinstance(node, MemorySequence) else 0, len(node.children)):
                status = self.tick(node.children[i])
                if status != proceed:
                    m["n"] = i if status == RUNNING else 0
                    return status
            m["n"] = 0
            return proceed
        if isinstance(node, Retry):  # m["n"] = failed attempts so far
            status = self.tick(node.child)
            while status == FAILURE and m["n"] + 1 < node.max_attempts:
                m["n"], status = m["n"] + 1, self.tick(node.child)
            m["n"] = m["n"] if status == RUNNING else 0
            return status
        if isinstance(node, Timeout):  # m["n"] = consecutive RUNNING ticks
            status = FAILURE if m["n"] >= node.chunks else self.tick(node.child)
            self.timeouts += m["n"] >= node.chunks
            m["n"] = m["n"] + 1 if status == RUNNING else 0
            return status
        if isinstance(node, Condition):
            return SUCCESS if getattr(self.program, node.predicate)(self.ctx) else FAILURE
        done = bool(getattr(self.program, node.done_if)(self.ctx))  # Action; m["n"] = consecutive actions emitted
        failed = not done and node.fail_if is not None and bool(getattr(self.program, node.fail_if)(self.ctx))
        if done or failed or m["n"] >= node.chunks:
            m["n"], self.timeouts = 0, self.timeouts + (not (done or failed))
            return SUCCESS if done else FAILURE
        action = getattr(self.program, node.act)(self.ctx)
        if not isinstance(action, ExecutionAction):
            raise ValueError(f"act {node.act!r} must return an ExecutionAction, got {type(action)}")
        m["n"], self.action = m["n"] + 1, action
        return RUNNING

    def get_action(self):
        # A node that was not ticked in the previous tick starts again from a zero counter.
        self.tick_id, self.prev, self.mem = self.tick_id + 1, self.mem, {}
        self.action = None
        self.root = self.tick(TREE)  # sets self.action when an Action runs
        if self.root == RUNNING:
            return self.action
        self.root_ends += 1
        return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="symbolic")

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        obs = dict(outcome or {})
        self.ctx = context(self.goal, obs, vision_tool, list(obs.get("chunk_states") or [obs.get("robot_state")]),
                           list(obs.get("chunk_frames") or [obs.get("front_image")]))
        self.program.observe(self.ctx)

    def get_context_summary(self):
        return f"tick {self.tick_id}: root {self.root}; {self.root_ends} actionless root ends; {self.timeouts} timeouts"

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

"""Fixed graph interpreter (e4 factor B): runs the GRAPH and Program that program.py defines."""
import numpy as np

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

from .kinematics import eef_position, gripper_opening
from .program import GRAPH, Program

TOOLS = ("policy", "move", "press", "end")
MOTION_EXTRA = ()
MOTION_KEYS = {"move": ("target", "gripper", "yaw", "step_budget") + MOTION_EXTRA,
               "press": ("target", "yaw", "step_budget") + MOTION_EXTRA}
CAMERA = ("front_depth", "front_camera_intrinsic", "front_camera_extrinsic")
# Left out of ctx["execution"], so that no transition can depend on a count.
COUNTS = ("infer_count", "chunk_lengths", "history_updates", "primitive_steps")
RESERVED = ("start", "observe")


def method(name):
    return isinstance(name, str) and name not in RESERVED and callable(getattr(Program, name, None))


def check_graph(graph):
    """Raises ValueError unless graph is a valid GRAPH for Program."""
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    if not isinstance(nodes, dict) or not nodes or set(graph) != {"start", "nodes"} or graph["start"] not in nodes:
        raise ValueError("GRAPH is {'start': <node name>, 'nodes': {<name>: <node>, ...}}")
    if not (callable(getattr(Program, "start", None)) and callable(getattr(Program, "observe", None))):
        raise ValueError("Program must define start(task_goal, ctx) and observe(ctx)")
    edges = {}
    for name, node in nodes.items():
        tool = node.get("tool") if isinstance(node, dict) else None
        if tool not in TOOLS:
            raise ValueError(f"node {name!r}: tool must be one of {TOOLS}")
        if tool == "end":
            if set(node) != {"tool"}:
                raise ValueError(f"end node {name!r} takes no other keys")
            edges[name] = []
            continue
        if set(node) != {"tool", "act", "on_success", "on_failure", "on_timeout"}:
            raise ValueError(f"node {name!r} needs exactly the keys tool, act, on_success, on_failure, on_timeout")
        if not method(node["act"]):
            raise ValueError(f"node {name!r}: act {node['act']!r} is not a Program method")
        for kind in ("on_success", "on_failure"):
            if not isinstance(node[kind], list) or not node[kind]:
                raise ValueError(f"node {name!r}: {kind} must be a non-empty list of edges")
            for edge in node[kind]:
                if not (isinstance(edge, dict) and set(edge) == {"if", "to"} and method(edge["if"]) and edge["to"] in nodes):
                    raise ValueError(f"node {name!r}: each {kind} edge is {{'if': <Program method>, 'to': <node>}}, got {edge!r}")
        timeout = node["on_timeout"]
        if not (isinstance(timeout, dict) and set(timeout) == {"chunks", "to"} and type(timeout["chunks"]) is int
                and timeout["chunks"] >= 1 and timeout["to"] in nodes):
            raise ValueError(f"node {name!r}: on_timeout is {{'chunks': <int >= 1>, 'to': <node>}}, got {timeout!r}")
        edges[name] = [e["to"] for kind in ("on_success", "on_failure") for e in node[kind]] + [timeout["to"]]
    seen, todo = {graph["start"]}, [graph["start"]]
    while todo:
        for nxt in edges[todo.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    if seen != set(nodes):
        raise ValueError(f"nodes not reachable from start: {sorted(set(nodes) - seen)}")
    done = {n for n, node in nodes.items() if node["tool"] == "end"}
    grew = True
    while grew:
        grew = False
        for n in nodes:
            if n not in done and any(nxt in done for nxt in edges[n]):
                done.add(n)
                grew = True
    if done != set(nodes):
        raise ValueError(f"nodes that cannot reach an end node: {sorted(set(nodes) - done)}")


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        check_graph(GRAPH)
        self.nodes = GRAPH["nodes"]
        self.program, self.goal, self.ctx = None, "", {}
        self.node, self.count, self.path = GRAPH["start"], 0, [GRAPH["start"]]

    def context(self, obs, vision_tool, states, frames):
        states = [np.asarray(s, dtype=float).reshape(-1) for s in states if s is not None]
        ctx = {"task_goal": self.goal, "robot_state": states[-1] if states else None,
               "eef": np.array([eef_position(s) for s in states], dtype=float).reshape(-1, 3),
               "gripper": np.array([gripper_opening(s) for s in states], dtype=float),
               "frames": [f for f in frames if f is not None],
               "front_image": obs.get("front_image"), "wrist_image": obs.get("wrist_image"),
               "execution": {k: v for k, v in dict(obs.get("execution") or {}).items() if k not in COUNTS},
               "vision_tool": vision_tool}
        ctx.update({k: obs[k] for k in CAMERA if k in obs})
        return ctx

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        obs = dict(initial_obs or {})
        self.program, self.goal = Program(), task_goal
        self.node, self.count, self.path = GRAPH["start"], 0, [GRAPH["start"]]
        self.ctx = self.context(obs, vision_tool, [obs.get("robot_state")], [obs.get("front_image")])
        self.program.start(task_goal, {**self.ctx, "first_frame": obs.get("first_frame"),
                                       "demo_frames": list(obs.get("demo_frames") or [])})

    def get_action(self):
        node = self.nodes[self.node]
        if node["tool"] == "end":
            return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="symbolic")
        args = getattr(self.program, node["act"])(self.ctx)
        if node["tool"] == "policy":
            if args is not None and not isinstance(args, str):
                raise ValueError(f"act {node['act']!r} of a policy node must return a subgoal string or None")
            return ExecutionAction(subgoal_prompt=args, step_budget=16, language_mode="symbolic")
        keys = MOTION_KEYS[node["tool"]]
        if not isinstance(args, dict) or "step_budget" not in args or not set(args) <= set(keys):
            raise ValueError(f"act {node['act']!r} of a {node['tool']} node must return a dict with step_budget "
                             f"and keys from {keys}")
        return ExecutionAction(control=node["tool"], language_mode="symbolic", **args)

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        obs = dict(outcome or {})
        self.ctx = self.context(obs, vision_tool, list(obs.get("chunk_states") or [obs.get("robot_state")]),
                                list(obs.get("chunk_frames") or [obs.get("front_image")]))
        self.program.observe(self.ctx)
        node = self.nodes[self.node]
        if node["tool"] == "end":
            return
        self.count += 1
        target = next((e["to"] for kind in ("on_success", "on_failure") for e in node[kind]
                       if bool(getattr(self.program, e["if"])(self.ctx))), None)
        if target is None and self.count >= node["on_timeout"]["chunks"]:
            target = node["on_timeout"]["to"]
        if target is not None:
            self.node, self.count = target, 0
            self.path = (self.path + [target])[-20:]

    def get_context_summary(self):
        return f"node {self.node} ({self.count} actions in it); path {' > '.join(self.path[-8:])}"

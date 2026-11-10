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

"""AGM-ref: agent-written reference arm after AGM (arXiv 2608.29537), zero model calls at test time.

A subgoal sequence parsed from the instruction alone, worded as the benchmark's simple subgoals, a
progress pointer, and a gripper-width check on every executed step, over the frozen
symbolic-simple-subgoal VLA. Covers the two Counting tasks whose subgoals AGM anchors to gripper
events (PickXtimes, BinFill); on SwingXtimes and StopCube AGM follows the base policy.

MODE "grasp": pick -> place only after a steady grasp on an object, lifted; place -> next pick only
after the gripper reopens; closing on nothing while carrying (object lost) returns to the pick subgoal.
MODE "count" (attempt-counting variant): pick -> place on any steady close, lifted, place -> next
pick on reopening, without checking what is held.
"Lifted" follows the benchmark's pick-up check (object z > 0.05 while grasped,
subgoal_evaluate_func.is_obj_pickup), applied to the tool center point from forward kinematics.
"""
import math
import re

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

MODE = "grasp"
CHUNK = 16
LIFT_Z = 0.05
# Franka Panda modified-DH rows (a_{i-1}, d_i, alpha_{i-1}), flange plus tool center point last; the
# robot base sits on the table plane (z = 0) of the benchmark world frame.
PANDA_DH = ((0, 0.333, 0), (0, 0, -math.pi / 2), (0, 0.316, math.pi / 2), (0.0825, 0, math.pi / 2),
            (-0.0825, 0.384, -math.pi / 2), (0, 0, math.pi / 2), (0.088, 0, math.pi / 2), (0, 0.2104, 0))
NUMBERS = {w: i + 1 for i, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
# One finger position, robot_state[7]. Train demos: 0.040 open, 0.0183 on a cube, 0.000 closed on nothing.
OPEN = 0.035
HOLD_LO, HOLD_HI = 0.008, 0.030
STEADY = 3  # consecutive steps within 1 mm of each other


def tcp_height(joints):
    """World z (m) of the tool center point from the 7 joint angles."""
    T = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    for i, (a, d, alpha) in enumerate(PANDA_DH):
        theta = float(joints[i]) if i < 7 else 0.0
        ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
        link = ((ct, -st, 0.0, a), (st * ca, ct * ca, -sa, -sa * d), (st * sa, ct * sa, ca, ca * d), (0.0, 0.0, 0.0, 1.0))
        T = [[sum(T[r][k] * link[k][c] for k in range(4)) for c in range(4)] for r in range(4)]
    return T[2][3]


def pickxtimes_stages(goal):
    m = re.search(r"pick up the (\w+) cube and place it on the target(?:, repeating this (?:pick-and-place )?action (\w+) times)?", goal)
    if not m:
        return None
    color, n = m.group(1), NUMBERS.get(m.group(2), 1) if m.group(2) else 1
    stages = []
    for i in range(min(n, len(ORDINALS))):
        stages += [("pick", f"pick up the {color} cube for the {ORDINALS[i]} time"),
                   ("place", f"place the {color} cube onto the target")]
    return stages + [("press", "press the button to stop")]


def binfill_stages(goal):
    m = re.search(r"put (.+?) into the bin", goal)
    if not m:
        return None
    counts = re.findall(r"(\w+) (red|blue|green) cubes?", m.group(1))
    if not counts:
        return None
    stages = []
    for word, color in counts:
        for i in range(min(NUMBERS.get(word, 1), len(ORDINALS))):
            stages += [("pick", f"pick up the {ORDINALS[i]} {color} cube"), ("place", "put it into the bin")]
    return stages + [("press", "press the button")]


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        self.set_task("")

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        self.goal = task_goal or ""
        self.stages = pickxtimes_stages(self.goal) or binfill_stages(self.goal) or []
        self.index = 0
        self.fingers = []  # the last STEADY finger readings
        self.events = []

    def _steady(self):
        return len(self.fingers) == STEADY and max(self.fingers) - min(self.fingers) < 1e-3

    def _advance(self, delta, why):
        self.index = max(0, min(len(self.stages) - 1, self.index + delta))
        self.events.append(f"{why}->{self.index}")
        del self.events[:-8]

    def _observe(self, state):
        finger = float(state[7])
        self.fingers = (self.fingers + [finger])[-STEADY:]
        if not self.stages:
            return
        kind = self.stages[self.index][0]
        steady = self._steady()
        if kind == "pick":
            closed = HOLD_LO <= finger <= HOLD_HI if MODE == "grasp" else finger <= HOLD_HI
            if steady and closed and tcp_height(state) > LIFT_Z:
                self._advance(1, "grasp" if MODE == "grasp" else "close")
        elif kind == "place":
            if finger > OPEN:
                self._advance(1, "release")
            elif MODE == "grasp" and steady and finger < HOLD_LO:
                self._advance(-1, "lost")

    def get_action(self):
        subgoal = self.stages[self.index][1] if self.stages else None
        return ExecutionAction(subgoal_prompt=subgoal, step_budget=CHUNK, language_mode="symbolic",
                               notes=self.get_context_summary())

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        states = outcome.get("chunk_states") or ([outcome["robot_state"]] if outcome.get("robot_state") is not None else [])
        for state in states:
            if state is not None and len(state) > 7:
                self._observe(state)

    def get_context_summary(self):
        if not self.stages:
            return "no parsed subgoals; policy follows the task goal"
        return f"stage {self.index + 1}/{len(self.stages)} {self.stages[self.index][1]!r}; events {self.events}"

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
"""The structure of the paper's printed policy-code example, on the mock benchmark.

The paper prints (shortened) the program a model evolved for a peg-insertion task: it looks once, phrases two
sub-goals for the base policy, runs the first until the gripper reads "holding" (with one retry), then runs the
second. This file keeps that structure and changes only what the mock benchmark needs: the object names; sub-goals
that name a 3D point (the mock policy reaches for "[x, y, z]" in its instruction and keeps its gripper closed while
the instruction says "grasping"); step counts within the mock's 8-step limit for one policy action; and one
gripper action at the end, because the mock policy lets go a step early when it is told to carry.
"""


class Program:
    def set_task(self, instruction, obs, vision):
        front_cam = obs["cameras"]["front"]
        sg = vision.get_scene_graph(
            front_cam["rgb"], front_cam["depth"],
            front_cam["K"], front_cam["T_w2c"],
            ["red cube", "green pad"], threshold=0.15)
        found = {o["label"]: o["xyz"] for o in sg["objects"]}
        cube = found.get("red cube", [0.0, 0.0, 0.02])
        self.pad = found.get("green pad", [0.0, 0.0, 0.0])
        self.subgoal_pick = (f"pick up the cube by grasping it at "
                             f"[{cube[0]:.3f}, {cube[1]:.3f}, 0.020]")
        self.subgoal_place = (f"keep grasping the cube and carry it to "
                              f"[{self.pad[0]:.3f}, {self.pad[1]:.3f}, 0.030]")
        self.phase = "PICK"
        self.pick_actions = 0
        self.held_confirmed = False

    def get_action(self):
        if self.phase == "PICK":
            self.pick_actions += 1
            return {"control": "policy", "steps": 8,
                    "instruction": self.subgoal_pick}
        elif self.phase == "PLACE":
            return {"control": "policy", "steps": 4,
                    "instruction": self.subgoal_place}
        elif self.phase == "RELEASE":
            return {"control": "gripper", "value": 1.0}
        return {"control": "done"}

    def update_step(self, outcome, obs, vision):
        tcp = obs.get("tcp", {})
        opening = tcp.get("gripper_opening_m", 0.08)
        if tcp.get("holding", False) or \
           (0.005 <= opening <= 0.05):
            self.held_confirmed = True
        if self.phase == "PICK":
            if self.held_confirmed:
                self.phase = "PLACE"
            elif self.pick_actions < 2:
                pass
            else:
                self.phase = "PLACE"
        elif self.phase == "PLACE":
            x, y, _ = tcp["xyz"]
            if abs(x - self.pad[0]) < 0.015 and abs(y - self.pad[1]) < 0.015:
                self.phase = "RELEASE"
        elif self.phase == "RELEASE":
            self.phase = "DONE"

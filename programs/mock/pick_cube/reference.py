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
"""pick_cube with perception tools and motion primitives only: no base policy is called.

One look at the start gives the cube and the pad in 3D (vision.get_scene_graph); four actions do the rest. The
gripper check after closing is what a real program needs too: when nothing is held, it looks again and retries once.
"""


def find(obs, vision, phrases):
    camera = obs["cameras"]["front"]
    graph = vision.get_scene_graph(camera["rgb"], camera["depth"], camera["K"], camera["T_w2c"], phrases)
    return {o["label"]: o["xyz"] for o in graph["objects"]}


class Program:
    def set_task(self, instruction, obs, vision):
        self.retries = 0
        self.plan_from(find(obs, vision, ["red cube", "green pad"]))

    def plan_from(self, found):
        cube, pad = found.get("red cube"), found.get("green pad")
        if cube is None or pad is None:
            self.plan = []                  # nothing to act on: say done and let the episode fail visibly
            return
        self.pad = pad
        self.plan = [{"control": "move", "xyz": [cube[0], cube[1], 0.02], "note": "over the cube"},
                     {"control": "gripper", "value": -1.0, "note": "grasp"},
                     {"control": "move", "xyz": [pad[0], pad[1], 0.03], "note": "over the pad"},
                     {"control": "gripper", "value": 1.0, "note": "release"}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        grasped = outcome["control"] == "gripper" and outcome.get("note") == "grasp"
        if grasped and not obs["tcp"]["holding"] and self.retries < 1:
            self.retries += 1
            self.plan = [{"control": "gripper", "value": 1.0, "note": "open again"}]
            found = find(obs, vision, ["red cube"])
            found["green pad"] = self.pad
            open_again = self.plan
            self.plan_from(found)
            self.plan = open_again + self.plan

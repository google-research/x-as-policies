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
"""button_unmask_swap: the memory the base policy lacks, in a few lines of state.

The cube is in view only before the first step. The program remembers where it was, waits one step for the two
covers to swap, and then goes for the cover that is now far from that place: the cover that hid the cube moved away
with it. The base policy alone follows what it sees and picks the wrong cover.
"""


def look(obs, vision, phrase):
    camera = obs["cameras"]["front"]
    return vision.get_scene_graph(camera["rgb"], camera["depth"], camera["K"], camera["T_w2c"], [phrase])["objects"]


class Program:
    def set_task(self, instruction, obs, vision):
        seen = look(obs, vision, "red cube")
        self.first = seen[0]["xyz"] if seen else None           # the memory: where the cube was
        self.target, self.stage = None, "wait"

    def get_action(self):
        if self.first is None or self.stage == "end":
            return {"control": "done"}
        if self.stage == "wait":
            return {"control": "hold", "steps": 1, "note": "let the covers swap"}
        if self.stage == "move":
            return {"control": "move", "xyz": [self.target[0], self.target[1], 0.025], "note": "over the cover"}
        return {"control": "gripper", "value": -1.0, "note": "lift the cover"}

    def update_step(self, outcome, obs, vision):
        if self.stage == "wait":
            covers = look(obs, vision, "yellow cover")
            if not covers:
                self.stage = "end"
                return
            first = self.first
            self.target = max(covers, key=lambda o: (o["xyz"][0] - first[0]) ** 2 + (o["xyz"][1] - first[1]) ** 2)["xyz"]
            self.stage = "move"
        elif self.stage == "move":
            self.stage = "close"
        else:
            self.stage = "end"

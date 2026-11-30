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
"""push_to_goal with motion primitives: come down behind the block, then slide it onto the pad.

A move that passes low through the block carries it along (the mock's contact rule), so two moves are enough.
"""


class Program:
    def set_task(self, instruction, obs, vision):
        camera = obs["cameras"]["front"]
        graph = vision.get_scene_graph(camera["rgb"], camera["depth"], camera["K"], camera["T_w2c"],
                                       ["blue block", "green pad"])
        found = {o["label"]: o["xyz"] for o in graph["objects"]}
        block, pad = found.get("blue block"), found.get("green pad")
        self.plan = []
        if block is not None and pad is not None:
            self.plan = [{"control": "move", "xyz": [block[0], block[1], 0.03], "note": "at the block"},
                         {"control": "move", "xyz": [pad[0], pad[1], 0.03], "note": "push to the pad"}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        pass

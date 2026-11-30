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
"""Policy code for the mock benchmark, used by the runner, rescue and evolution tests."""

# the policy alone: what the base policy does without any harness
POLICY_ALONE = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.instruction = instruction

    def get_action(self):
        return {"control": "policy", "instruction": self.instruction, "steps": 8}

    def update_step(self, outcome, obs, vision):
        pass
'''

# pick_cube with perception tools and motion primitives only. SIDE: "any", "left" (cube x < 0) or "right"; on the
# other side it gives up at once. MIN_Y: on the left it also needs the cube's y above this. HALFWAY: carry the cube
# only half of the way (more task progress, no success).
PICK = '''
SIDE, MIN_Y, HALFWAY = %(side)r, %(min_y)r, %(halfway)r


class Program:
    def set_task(self, instruction, obs, vision):
        cam = obs["cameras"]["front"]
        graph = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red cube", "green pad"])
        found = {o["label"]: o["xyz"] for o in graph["objects"]}
        self.plan = []
        cube, goal = found.get("red cube"), found.get("green pad")
        if cube is None or goal is None:
            return
        left = cube[0] < 0
        works = SIDE == "any" or (SIDE == "left" and left) or (SIDE == "right" and not left) or (
            SIDE == "right_and_some_left" and (not left or cube[1] > MIN_Y))
        if not works and not HALFWAY:
            return
        end = goal if works else [(cube[0] + goal[0]) / 2, (cube[1] + goal[1]) / 2, 0.0]
        self.plan = [{"control": "move", "xyz": [cube[0], cube[1], 0.02]}, {"control": "gripper", "value": -1.0},
                     {"control": "move", "xyz": [end[0], end[1], 0.03]}, {"control": "gripper", "value": 1.0}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        pass
'''

# button_unmask_swap. TRACK True: remember where the cube was, wait for the swap, and go for the cover that moved
# away from that place. TRACK False: go straight to where the cube was seen (wrong after the swap).
SWAP = '''
TRACK = %(track)r


def look(obs, vision, phrase):
    cam = obs["cameras"]["front"]
    return vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], [phrase])["objects"]


class Program:
    def set_task(self, instruction, obs, vision):
        seen = look(obs, vision, "red cube")
        self.first = seen[0]["xyz"] if seen else None
        self.target, self.stage = self.first, "wait"

    def get_action(self):
        if self.first is None or self.stage == "end":
            return {"control": "done"}
        if self.stage == "wait":
            return {"control": "hold", "steps": 1}
        if self.stage == "move":
            return {"control": "move", "xyz": [self.target[0], self.target[1], 0.025]}
        return {"control": "gripper", "value": -1.0}

    def update_step(self, outcome, obs, vision):
        if outcome["control"] == "rescue":          # a rescue handed control back: nothing left to do here
            self.stage = "end"
        elif self.stage == "wait":
            if TRACK:
                covers = look(obs, vision, "yellow cover")
                if covers:
                    self.target = max(covers, key=lambda o: (o["xyz"][0] - self.first[0]) ** 2
                                      + (o["xyz"][1] - self.first[1]) ** 2)["xyz"]
            self.stage = "move"
        elif self.stage == "move":
            self.stage = "close"
        else:
            self.stage = "end"
'''


def pick(side="any", min_y=0.0, halfway=False):
    return PICK % {"side": side, "min_y": min_y, "halfway": halfway}


def swap(track=True):
    return SWAP % {"track": track}


def fenced(source, rationale="Rationale.", notes=None):
    """A model reply that carries a program."""
    fence = "`" * 3
    head = rationale + ("\nNOTES:\n" + notes if notes else "")
    return f"{head}\n{fence}python\n{source.strip()}\n{fence}\n"

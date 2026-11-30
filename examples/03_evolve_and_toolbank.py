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
"""Evolution under the selection gate, a tool bank around frozen code, and skill cards.

    python examples/03_evolve_and_toolbank.py

A scripted stand-in plays the model (no API key): it "writes" the programs below in order. With a real model, pass
xh.make_vlm(...) wrapped in xh.CachedVLM instead; nothing else changes.

Part 1 evolves pick_cube and shows every decision of the gate: a candidate that breaks too many solved episodes is
rejected, the next round is shown that candidate with what it fixed and broke, and a candidate with at most two
regressions and more successes is accepted.
Part 2 keeps a failing program frozen and evolves a tool bank around it instead.
Part 3 turns an accepted program's helper into a skill card for other tasks.
"""
import tempfile
from pathlib import Path

import x_harness as xh
from x_harness.harness.vlm import request_text
from x_harness.tools.tool_bank import BANK_TEXT

FENCE = "`" * 3

# A pick_cube program in four variants. WORKS_ON: where the cube must be for the program to act.
PICK = '''
WORKS_ON, MIN_Y = %(works_on)r, %(min_y)r


def find(obs, vision, phrases):
    cam = obs["cameras"]["front"]
    graph = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], phrases)
    return {o["label"]: o["xyz"] for o in graph["objects"]}


EXPORT_SKILLS = {"find": "find(obs, vision, phrases) -> {phrase: [x, y, z]} from the front camera's scene graph"}
SKILL_NOTE = "Look once at the start; the cube and the pad do not move until the gripper moves them."


class Program:
    def set_task(self, instruction, obs, vision):
        found = find(obs, vision, ["red cube", "green pad"])
        cube, pad = found["red cube"], found["green pad"]
        left = cube[0] < 0
        acts = WORKS_ON == "any" or (WORKS_ON == "left" and left) or (
            WORKS_ON == "right and some left" and (not left or cube[1] > MIN_Y))
        self.plan = [] if not acts else [
            {"control": "move", "xyz": [cube[0], cube[1], 0.02]}, {"control": "gripper", "value": -1.0},
            {"control": "move", "xyz": [pad[0], pad[1], 0.03]}, {"control": "gripper", "value": 1.0}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        pass
'''


def pick(works_on, min_y=0.0):
    return PICK % {"works_on": works_on, "min_y": min_y}


def reply(source, rationale):
    return f"{rationale}\n{FENCE}python\n{source.strip()}\n{FENCE}\n"


def part_1(out):
    print("Part 1: evolving pick_cube under the selection gate (10 training episodes)")
    script = [reply(pick("left"), "First draft."),
              reply(pick("right and some left", 0.04), "Handle cubes on the right."),
              reply(pick("right and some left", 0.03), "Keep the right side, repair most of the left."),
              reply(pick("any"), "No side condition at all.")]
    model = xh.ScriptedVLM(script)
    loop = xh.EvolutionLoop(xh.make_benchmark("mock"), "pick_cube", model, start="draft", out=str(out), rounds=8)
    result = loop.run()
    for entry in result["history"]:
        if entry["round"] == 0:
            print(f"  round 0  start from the first draft: {entry['scores']['draft']['successes']}/10 solved")
        else:
            after = entry.get("after", {})
            print(f"  round {entry['round']}  {entry['verdict']:<21} {after.get('successes', '-')}/10 solved, "
                  f"fixed {len(entry['fixed'])}, broke {len(entry['regressed'])}")
    shown = request_text(model.requests[2]["contents"])
    print("  the round after the rejection was shown the rejected candidate:",
          "THE CANDIDATE OF ROUND 1 (REJECTED)" in shown)
    print(f"  frozen: {out.name} with an entry in FROZEN.json ({result['manifest']['scores']['final']})")
    assert [e["verdict"] for e in result["history"][1:]] == ["rejected_regressions", "promoted", "promoted"]
    return result["source"]


def part_2():
    print("Part 2: a tool bank evolved around a frozen program (button_unmask_swap)")
    benchmark = xh.make_benchmark("mock")
    frozen = '''
class Program:
    def set_task(self, instruction, obs, vision):
        cam = obs["cameras"]["front"]
        seen = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red cube"])["objects"]
        self.plan = [{"control": "hold", "steps": 1},
                     {"control": "move", "xyz": [seen[0]["xyz"][0], seen[0]["xyz"][1], 0.025]},
                     {"control": "gripper", "value": -1.0}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        pass
'''
    bank = '''
def look(obs, vision, phrase):
    cam = obs["cameras"]["front"]
    return vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], [phrase])["objects"]


def init_episode(instruction, obs, vision):
    seen = look(obs, vision, "red cube")
    return {"first": seen[0]["xyz"] if seen else None, "vision": vision}


def expand_action(action, obs, state):
    covers = look(obs, state["vision"], "yellow cover") if action["control"] == "move" else []
    if not covers or state["first"] is None:
        return action
    first = state["first"]
    moved = max(covers, key=lambda o: (o["xyz"][0] - first[0]) ** 2 + (o["xyz"][1] - first[1]) ** 2)
    return dict(action, xyz=[moved["xyz"][0], moved["xyz"][1], 0.025])
'''
    alone = xh.evaluate(benchmark, frozen, "button_unmask_swap", benchmark.seeds("train"))
    model = xh.ScriptedVLM([reply("def init_episode(instruction, obs, vision):\n    return {}", "An empty bank."),
                            reply(bank, "Redirect the move to the cover that moved away.")])
    loop = xh.EvolutionLoop(
        benchmark, "button_unmask_swap", model, start="draft",
        make_host=lambda source, form: xh.BankedHost(xh.ProgramHost(frozen), xh.ToolBank(source)),
        context_text=BANK_TEXT + "\n\n" + benchmark.describe() + "\n\nThe fixed policy code:\n" + frozen)
    result = loop.run()
    print(f"  the frozen program alone: {alone['successes']}/10; with the evolved tool bank: "
          f"{result['evaluation']['successes']}/10 (the program's text is unchanged)")
    assert alone["successes"] == 0 and result["evaluation"]["successes"] == 10


def part_3(source, directory):
    print("Part 3: a skill card from the accepted program, shown to another task")
    library = xh.SkillCardLibrary(directory / "skill_cards.json")
    library.add_from_program(source, task="pick_cube", evidence={"split": "train", "successes": 10, "episodes": 10})
    text = library.prompt_text("push_to_goal")
    print("  " + "\n  ".join(text.splitlines()[:6]))
    assert "def find(obs, vision, phrases)" in text and library.prompt_text("pick_cube") == ""


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = part_1(tmp / "pick_cube" / "scripted.py")
        part_2()
        part_3(source, tmp)


if __name__ == "__main__":
    main()

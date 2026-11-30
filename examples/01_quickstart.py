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
"""Quickstart: the base policy alone, frozen policy code, and a rescue, on a CPU in a few seconds.

    python examples/01_quickstart.py

Needs numpy only: no GPU, no simulator, no API key. The built-in mock benchmark stands in for a robot, its mock
policy for a VLA, and a scripted stand-in for the model that would rescue a failing episode.

Part 1: a memory task. The base policy follows what it sees and fails; a few lines of frozen policy code that
remember one position solve it, with no model call at test time (the Offline tier).
Part 2: a program with a bug (it grasps too high). Offline it fails every episode. In the Semi-online tier the
watchdog notices the empty gripper, and a model takes over for a few turns.
"""
import json
from pathlib import Path

import numpy as np

import x_harness as xh
from x_harness.harness.rescue import PRESETS
from x_harness.harness.vlm import request_text
from x_harness.tools.metric_depth import pixel_ray

PROGRAMS = Path(__file__).resolve().parents[1] / "programs" / "mock"
SEEDS = [1000, 1001, 1002, 1003, 1004]                  # training seeds; test seeds need allow_test=True

# pick_cube with a bug: it comes down to 0.10 m instead of 0.02 m, so the gripper closes on nothing.
BUGGY = '''
class Program:
    def set_task(self, instruction, obs, vision):
        cam = obs["cameras"]["front"]
        graph = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red cube", "green pad"])
        found = {o["label"]: o["xyz"] for o in graph["objects"]}
        cube, pad = found["red cube"], found["green pad"]
        self.plan = [{"control": "move", "xyz": [cube[0], cube[1], 0.10]},
                     {"control": "gripper", "value": -1.0},
                     {"control": "move", "xyz": [pad[0], pad[1], 0.15]},
                     {"control": "gripper", "value": 1.0}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        pass
'''


def scripted_rescuer(benchmark):
    """A stand-in for the rescue model. Like a model, it gets the prompt and the camera image and answers with one
    action per turn. It finds the red and the green blob in the image and, having no depth, places them on the
    table plane (z = 0) along the pixel's ray, as the metric-depth tools do for a camera without depth."""
    camera = benchmark.make_episode("pick_cube", SEEDS[0]).observe()["cameras"]["front"]
    K, T_w2c = camera["K"], camera["T_w2c"]

    def on_table(image, color):
        blob = xh.ColorPerception().post("detect", {"image": image, "text": [color]})[0]
        origin, direction = pixel_ray(blob["centroid"], K, T_w2c)
        point = origin + (-origin[2] / direction[2]) * direction
        return [round(float(point[0]), 3), round(float(point[1]), 3)]

    def reply(contents, system):
        text = request_text(contents)
        image = next(part for part in contents if isinstance(part, np.ndarray))
        if "Answer yes or no" in text:
            return "no"
        turn = int(text.split("Turn ")[1].split(" of")[0])
        if turn == 1:
            return json.dumps({"control": "gripper", "value": 1.0})
        if turn == 2:
            x, y = on_table(image, "red")
            return "The gripper closed above the cube. " + json.dumps({"control": "move", "xyz": [x, y, 0.02]})
        if turn == 3:
            return json.dumps({"control": "gripper", "value": -1.0})
        if turn == 4:
            x, y = on_table(image, "green")
            return json.dumps({"control": "move", "xyz": [x, y, 0.03]})
        return json.dumps({"control": "gripper", "value": 1.0})
    return xh.ScriptedVLM(reply)


def main():
    benchmark = xh.make_benchmark("mock")
    print("Part 1: button_unmask_swap, a memory task (5 training episodes)")
    for label, name in (("base policy alone", "policy_alone.py"), ("frozen policy code, Offline", "reference.py")):
        source, _ = xh.load_frozen(PROGRAMS / "button_unmask_swap" / name)
        report = xh.evaluate(benchmark, source, "button_unmask_swap", SEEDS)
        latency = report["episodes"][0]["latency"]["get_action"]["median_ms"]
        print(f"  {label:<30} {report['successes']}/{report['n']} solved, model calls "
              f"{sum(r['vlm_calls'] for r in report['episodes'])}, a decision takes {latency:.3f} ms")

    print("Part 2: pick_cube with a program that grasps too high (5 training episodes)")
    offline = xh.evaluate(benchmark, BUGGY, "pick_cube", SEEDS)
    print(f"  {'Offline':<30} {offline['successes']}/{offline['n']} solved")
    rescued = xh.evaluate(benchmark, BUGGY, "pick_cube", SEEDS, tier="semi_online", vlm=scripted_rescuer(benchmark),
                          rescue_options={"thresholds": PRESETS["mock"]})
    first = rescued["episodes"][0]["rescue"]
    print(f"  {'Semi-online (scripted model)':<30} {rescued['successes']}/{rescued['n']} solved; trigger "
          f"{first['triggers'][0]['trigger']!r}, {first['turns']} model turns per episode")
    assert offline["successes"] == 0 and rescued["successes"] == len(SEEDS)
    print("Next: examples/02_custom_policy_tool.py, or `xharness run --program programs/mock/pick_cube/reference.py`")


if __name__ == "__main__":
    main()

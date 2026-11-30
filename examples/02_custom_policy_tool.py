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
"""Plug in your own base policy and your own tool.

    python examples/02_custom_policy_tool.py

Three things, each a few lines:
  1. a base policy is any object with predict(obs, instruction), or just a function;
  2. the same policy behind an HTTP server (POST /act), as a policy on a GPU machine would be;
  3. a tool is a registered function; policy code calls it as vision.<name>(...), and the model that writes policy
     code sees it in its prompt.
"""
from pathlib import Path

import numpy as np

import x_harness as xh
from x_harness.policies.transports import serve_policy_http

PROGRAMS = Path(__file__).resolve().parents[1] / "programs" / "mock"
SEEDS = [1000, 1001, 1002, 1003, 1004]


# ---- 1. a base policy: a function from an observation and an instruction to an action ------------------------
def slow_reacher(obs, instruction):
    """A reacher with a third of the mock policy's gain. obs["state"] = [x, y, z, gripper_open, holding, target
    x, y, z]; an action is [dx, dy, dz, gripper_open] (the mock benchmark's convention)."""
    state = np.asarray(obs["state"], dtype=float)
    tcp, holding, target = state[:3], state[4] > 0.5, state[5:8]
    step = np.clip((target - tcp) * 0.2, -0.03, 0.03)
    near = np.linalg.norm(target - (tcp + step)) < 0.032
    over_goal = np.linalg.norm(target[:2] - (tcp + step)[:2]) < 0.02
    gripper_open = 1.0 if (holding and over_goal) or (not holding and not near) else 0.0
    return [step[0], step[1], step[2], gripper_open]


# ---- 3. a tool: registered once, then part of `vision` and of the prompt ---------------------------------------
@xh.register_tool(category="geometry")
def nearest_object(objects, xyz):
    """The object of a scene graph nearest to a point [x, y, z], or None for an empty list."""
    if not objects:
        return None
    return min(objects, key=lambda o: sum((a - b) ** 2 for a, b in zip(o["xyz"], xyz)))


USES_THE_TOOL = '''
class Program:
    def set_task(self, instruction, obs, vision):
        cam = obs["cameras"]["front"]
        graph = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red cube", "green pad"])
        hand = obs["tcp"]["xyz"]
        first = vision.nearest_object(graph["objects"], hand)            # the custom tool
        self.note = "nearest to the gripper: " + first["label"]
        self.instruction = instruction

    def get_action(self):
        return {"control": "policy", "instruction": self.instruction, "steps": 8, "note": self.note}

    def update_step(self, outcome, obs, vision):
        pass
'''


def solved(benchmark, source=None):
    source = source or xh.load_frozen(PROGRAMS / "pick_cube" / "policy_alone.py")[0]
    report = xh.evaluate(benchmark, source, "pick_cube", SEEDS)
    return f"{report['successes']}/{report['n']}", report


def main():
    print("1. The mock policy and a custom policy function, each alone on pick_cube:")
    print(f"   built-in mock policy   {solved(xh.make_benchmark('mock'))[0]}")
    slow, report = solved(xh.make_benchmark("mock", policy=slow_reacher))
    steps = sorted(r["steps"] for r in report["episodes"])
    print(f"   slow_reacher function  {slow}   (slower: {steps[0]} to {steps[-1]} of 24 steps per episode)")

    print("2. The built-in policy behind an HTTP server, used through its address:")
    server = serve_policy_http(xh.MockPolicy(), port=0, background=True)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        print(f"   {url}   {solved(xh.make_benchmark('mock', policy=url))[0]}")
    finally:
        server.shutdown()
        server.server_close()

    print("3. A registered tool is part of `vision` and of the prompt a model reads:")
    benchmark = xh.make_benchmark("mock")
    score, report = solved(benchmark, USES_THE_TOOL)
    note = report["episodes"][0]["diagnostics"]["actions"][0]["action"]["note"]
    line = next(text for text in benchmark.make_vision().describe().splitlines() if "nearest_object" in text)
    print(f"   program with vision.nearest_object: {score}; its note: {note!r}")
    print(f"   prompt line: {line.strip()}")
    assert score == "5/5" and "nearest_object(objects, xyz)" in line


if __name__ == "__main__":
    main()

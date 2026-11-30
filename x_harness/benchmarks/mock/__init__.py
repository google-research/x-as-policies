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
"""The built-in mock benchmark: three tabletop tasks in pure numpy, for running everything on a CPU.

    benchmark = make_benchmark("mock")                 # with the mock base policy
    benchmark = make_benchmark("mock", policy=None)    # perception tools and motion primitives only
    benchmark = make_benchmark("mock", policy=my_fn)   # any policy (x_harness/policies/adapters.py)

Perception is the color stand-in (x_harness.tools.ColorPerception): vision.detect(image, "red cube") finds red
pixels. See env.py for the world and its rules, contract.py for the actions.
"""
from x_harness.benchmarks.base import STATUS_VERIFIED, Benchmark, BenchmarkSpec, object_scene_graph
from x_harness.policies.adapters import make_policy
from x_harness.tools.vision import ColorPerception, Vision

from . import contract
from .tasks import TASKS, TEST_SEEDS, TRAIN_SEEDS

SPEC = BenchmarkSpec(
    name="mock", display_name="Mock tabletop (built in)", robot="point gripper", engine="pure numpy",
    cameras=("front",), depth="rendered depth", controls=contract.CONTROLS["point_gripper"],
    train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=0,
    status=STATUS_VERIFIED, requires=(), setup="Nothing to install.", example_tasks=tuple(TASKS),
    notes="A toy world for tests, examples and development; not one of the paper's benchmarks.")

DESCRIBE = """The robot is a point gripper over a table (a toy world). The world frame is in metres: origin at the
table centre, x to the right, y away from the camera, z up; the table top is z = 0 and objects are about 0.02 m
high. One camera, obs["cameras"]["front"]: {"rgb": uint8 (96, 96, 3), "depth": int16 millimetres, "K": 3x3,
"T_w2c": 4x4}. obs["tcp"] is {"xyz", "gripper_command" (+1 open, -1 closed), "gripper_opening_m" (0.08 open,
0.02 closed on the cube, 0 closed on nothing), "holding"}.
Actions (each move, gripper command, hold step or policy step costs one env step; the budget is 24):
- {"control": "move", "xyz": [x, y, z], "gripper"?}: moves the gripper to xyz, within x and y in [-0.45, 0.45] and
  z in [-0.02, 0.55]; outside, the outcome status is "unreachable" and nothing moves.
- {"control": "gripper", "value": g}: g > 0 opens, otherwise closes. Closing within 0.045 m of the cube grasps it;
  a held cube moves with the gripper; opening drops it onto the table.
- {"control": "policy", "instruction": text, "steps": n} with n from 1 to 8: the base policy drives for n steps. It
  reaches for what is visible now; an instruction containing "[x, y, z]" makes it reach for that point instead.
- {"control": "hold", "steps": n} with n from 1 to 10; {"control": "done"} ends the episode.
The outcome of an action is {"control", "status" ("reached", "unreachable" or "done"), "steps", "env_step",
"success", "tcp_xyz", "holding"}."""


def scene_graph(detections, image, depth, K, T_w2c, n_points=0, keep_masks=False):
    """The 3D objects on the mock table (integer pixel centres, as the mock camera renders them)."""
    return object_scene_graph(detections, image, depth, K, T_w2c, n_points=n_points, keep_masks=keep_masks,
                              in_workspace=lambda xyz: bool(abs(xyz[0]) <= 0.5 and abs(xyz[1]) <= 0.5
                                                            and xyz[2] >= -0.02),
                              max_major_m=0.30, half_pixel=False)


class MockBenchmark(Benchmark):
    spec = SPEC

    def __init__(self, policy="mock", *, image_size=96, allow_test=False, test_log=None):
        super().__init__(allow_test=allow_test, test_log=test_log)
        self.policy, self.image_size = make_policy(policy), int(image_size)

    def tasks(self):
        return list(TASKS)

    def _episode(self, task, seed):
        from .env import MockEpisode
        return MockEpisode(task, seed, policy=self.policy, image_size=self.image_size)

    def make_vision(self, task=None):
        return Vision(ColorPerception(), scene_graph_fn=scene_graph)

    def describe(self, task=None):
        return DESCRIBE

    def task_instruction(self, task):
        return TASKS[task]["instruction"] if task in TASKS else None

    def max_policy_steps(self, task=None):
        return contract.MAX_POLICY_STEPS


def make(**options):
    return MockBenchmark(**options)

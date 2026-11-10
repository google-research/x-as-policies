#!/usr/bin/env python3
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

"""Example 01 — 60-Second End-to-End Quickstart (Zero GPU / Zero Simulator Install).

Demonstrates the complete X-as-Policy thesis in < 2 seconds on CPU using the built-in
calibrated 3D RGB-D tabletop simulator (`MockTabletopEnv`):
  1. Frozen Native Policy (`VLA-P0`) on reactive `pick_cube` vs occluded `button_unmask_swap`;
  2. Compiled Policy Structure (`X = CoRo`) + 3D RGB-D ToolBox (`T`) + Policy Residual;
  3. Development-only 3-way Adaptive Router (`G*`) selecting the optimal arm per task.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import x_harness as xh

# ---------------------------------------------------------------------------
# Candidate Policy Structure X (`CoRo` style stateful residual program)
# ---------------------------------------------------------------------------

PICK_CUBE_RESIDUAL_SOURCE = """
class Program:
    def start(self, task_goal, obs):
        self.phase = "locate_and_pick"
        self.goal_xyz = None

    def act(self, obs):
        tb = obs["toolbox"]
        cam = obs["cameras"]["front"]
        if self.goal_xyz is None:
            pad = tb.detect_color_blob_3d(cam, (40, 195, 70))
            self.goal_xyz = pad["xyz"] if pad["ok"] else [0.11, -0.02, 0.02]

        if self.phase == "locate_and_pick":
            cube = tb.detect_color_blob_3d(cam, (220, 40, 40))
            target = cube["xyz"] if cube["ok"] else [0.0, 0.0, 0.02]
            self.phase = "grasp"
            return {"control": "move_ee", "xyz": [target[0], target[1], 0.02], "note": "align_above_cube"}
        if self.phase == "grasp":
            self.phase = "carry_to_goal"
            return {"control": "gripper", "value": 0.0, "note": "grasp_cube"}
        if self.phase == "carry_to_goal":
            self.phase = "release"
            return {"control": "move_ee", "xyz": [self.goal_xyz[0], self.goal_xyz[1], 0.025], "note": "move_to_goal"}
        if self.phase == "release":
            self.phase = "finish"
            return {"control": "gripper", "value": 1.0, "note": "release_cube"}
        return {"control": "done"}
"""

BUTTON_SWAP_RESIDUAL_SOURCE = """
class Program:
    "Tracks the 3D position of the target cube at step 0 and propagates the container swap."

    def start(self, task_goal, obs):
        tb = obs["toolbox"]
        cam = obs["cameras"]["front"]
        det = tb.detect_color_blob_3d(cam, (220, 40, 40))
        # Working memory: record initial 3D slot before covers drop & swap at step 1!
        self.initial_xy = det["xyz"][:2] if det["ok"] else [0.10, 0.03]
        self.phase = "wait_for_swap"

    def act(self, obs):
        if self.phase == "wait_for_swap":
            self.phase = "approach_tracked_cover"
            return {"control": "hold", "steps": 1, "note": "observe_cover_swap"}
        if self.phase == "approach_tracked_cover":
            # After symmetric swap across table origin, tracked cover moves to (-x0, -y0)
            swapped_xyz = [-self.initial_xy[0], -self.initial_xy[1], 0.025]
            self.phase = "lift_cover"
            return {"control": "move_ee", "xyz": swapped_xyz, "note": "move_to_tracked_slot"}
        if self.phase == "lift_cover":
            self.phase = "done"
            return {"control": "gripper", "value": 0.0, "note": "grasp_tracked_cover"}
        return {"control": "done"}
"""


def main() -> int:
    pipe = xh.HarnessPipeline(benchmark="mock", policy="mock_reaching", representation="coro")
    dev_seeds = [100, 101, 102, 103]
    test_seeds = [0, 1, 2, 3, 4, 5]

    tasks_and_bundles = [
        ("pick_cube", xh.CandidateBundle("coro_pick", "coro", PICK_CUBE_RESIDUAL_SOURCE)),
        ("button_unmask_swap", xh.CandidateBundle("coro_swap_memory", "coro", BUTTON_SWAP_RESIDUAL_SOURCE)),
    ]

    print("=" * 84)
    print(" X-as-Policy 60-Second Closed-Loop Quickstart (3D RGB-D MockTabletopEnv)")
    print("=" * 84)
    print(f"{'Task':22s} | {'Native Policy':15s} | {'Compiled X (CoRo)':19s} | {'X-Adaptive Gate':16s}")
    print("-" * 84)

    for task, bundle in tasks_and_bundles:
        dev_native = pipe.run_episodes(task=task, agent="native_policy", seeds=dev_seeds)
        dev_compiled = pipe.run_episodes(task=task, agent=bundle, seeds=dev_seeds)
        decision = pipe.route(
            task=task,
            sr_dev_policy=dev_native.success_rate,
            sr_dev_compiled=dev_compiled.success_rate,
        )

        test_native = pipe.run_episodes(task=task, agent="native_policy", seeds=test_seeds)
        test_compiled = pipe.run_episodes(task=task, agent=bundle, seeds=test_seeds)
        print(
            f"{task:22s} | "
            f"{test_native.success_rate * 100:6.1f}% ({test_native.successes}/{test_native.episodes})  | "
            f"{test_compiled.success_rate * 100:6.1f}% ({test_compiled.successes}/{test_compiled.episodes})    | "
            f"-> {decision.selected_mode}"
        )

    print("-" * 84)
    print("Tip: Next, inspect `examples/02_custom_policy_and_tool.py` to plug in your own VLA & tools!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

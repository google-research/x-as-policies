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

"""Example 02 — Add Your Own Base Policy (pi), Embodied Tool (T), and Hybrid Agent.

Copy-paste starter template showing external developers how to:
  1. Plug in a custom VLA / PyTorch / heuristic controller via `@xh.register_policy`;
  2. Serve it over HTTP (`serve_policy_http`) & query it via `HTTPPolicyClient`;
  3. Add a new 3D RGB-D perception primitive via `@xh.register_tool` (auto-generating LLM prompt docs);
  4. Combine both inside a custom closed-loop `@xh.register_agent`.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import x_harness as xh


# 1. Plug in a Custom Base Policy (15 lines)
@xh.register_policy("my_proportional_vla")
class MyProportionalVLA(xh.BasePolicy):
    """Example custom policy computing smooth 3D velocity chunks toward subgoal coordinates."""

    name = "my_proportional_vla"
    action_dim = 4
    chunk_size = 4

    def predict(self, observation: xh.Observation | dict[str, Any], instruction: str) -> np.ndarray:
        obs = observation.to_dict() if isinstance(observation, xh.Observation) else observation
        tcp = np.asarray(obs.get("tcp_xyz", [0.0, 0.0, 0.15]), dtype=np.float64)
        # Parse target [x, y, z] passed by our high-level agent's subgoal prompt
        import re

        m = re.search(r"\[([^\]]+)\]", instruction)
        target = np.array([float(v) for v in m.group(1).split(",")[:3]]) if m else tcp
        grip = 0.0 if "grasp" in instruction.lower() else 1.0
        step_delta = np.clip((target - tcp) * 0.75, -0.08, 0.08)
        return np.tile(np.append(step_delta, grip), (self.chunk_size, 1))


# 2. Register a Custom 3D Perception Tool (auto-synced to ToolBox & Sandbox RPC!)
@xh.register_tool(category="custom_perception")
def locate_pick_and_place_targets(camera_frame: xh.CameraFrame) -> dict[str, Any]:
    """Detect both the red object and green goal pad in world 3D metres from a single RGB-D frame."""
    cube = xh.ToolBox().detect_color_blob_3d(camera_frame, (220, 40, 40))
    goal = xh.ToolBox().detect_color_blob_3d(camera_frame, (40, 195, 70))
    return {"ok": bool(cube["ok"] and goal["ok"]), "cube_xyz": cube.get("xyz"), "goal_xyz": goal.get("xyz")}


# 3. Build a Hybrid Agent combining the Custom 3D Tool + Custom Base Policy
@xh.register_agent("my_hybrid_pick_agent")
class MyHybridPickAgent(xh.BaseAgent):
    """Uses `locate_pick_and_place_targets` for 3D grounding and delegates motion to `BasePolicy`."""

    name = "my_hybrid_pick_agent"

    def __init__(self, toolbox: xh.ToolBox | None = None) -> None:
        self.toolbox = toolbox or xh.ToolBox()
        self.stage = 0
        self.cube_xyz = [0.0, 0.0, 0.02]
        self.goal_xyz = [0.1, 0.0, 0.02]

    def reset(self, task_goal: str, initial_obs: xh.Observation) -> None:
        self.stage = 0
        res = self.toolbox.locate_pick_and_place_targets(initial_obs.cameras["front"])
        if res["ok"]:
            self.cube_xyz = res["cube_xyz"]
            self.goal_xyz = res["goal_xyz"]

    def act(self, obs: xh.Observation) -> xh.PrimitiveAction:
        self.stage += 1
        if self.stage == 1:
            c = [self.cube_xyz[0], self.cube_xyz[1], 0.02]
            return xh.PrimitiveAction("call_vla", {"steps": 6, "instruction": f"reach {c} and grasp"})
        if self.stage == 2:
            return xh.PrimitiveAction("gripper", {"value": 0.0})
        if self.stage == 3:
            g = [self.goal_xyz[0], self.goal_xyz[1], 0.025]
            return xh.PrimitiveAction("move_ee", {"xyz": g})
        if self.stage == 4:
            return xh.PrimitiveAction("gripper", {"value": 1.0})
        return xh.PrimitiveAction("done")


def main() -> int:
    toolbox = xh.ToolBox()
    print(toolbox.describe_for_prompt())
    print()

    # Verify serving our custom policy over local HTTP and connecting via HTTPPolicyClient!
    server = xh.serve_policy_http("my_proportional_vla", host="127.0.0.1", port=0, background=True)
    host, port = server.server_address
    try:
        http_client = xh.HTTPPolicyClient(url=f"http://{host}:{port}", action_dim=4)
        pipe = xh.HarnessPipeline(benchmark="mock", policy=http_client, toolbox=toolbox)
        summary = pipe.run_episodes(task="pick_cube", agent=MyHybridPickAgent(toolbox), seeds=[0, 1, 2, 3])
        print(f"Custom HTTP Policy + Custom 3D Tool Success Rate: {summary.success_rate * 100:.1f}% ({summary.successes}/{summary.episodes})")
        assert summary.success_rate == 1.0
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

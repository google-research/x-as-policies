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

"""Canonical Task Subgoal Ontologies for RoboMME Benchmark.

Directly extracted from and synchronized with the official RoboMME training and evaluation
definitions (robomme_policy_learning/examples/robomme/subgoal_prediction/gemini/prompts/).

These ontologies define the exact natural language vocabulary that MME-VLA was fine-tuned
to condition on, preventing out-of-distribution language drift.
"""

from typing import Dict, Any, List

TASK_ONTOLOGIES: Dict[str, Dict[str, Any]] = {
    "buttonunmask": {
        "canonical_subgoals": [
            "press the button",
            "press the button at <y, x>",
            "move to the top of the container to prepare",
            "pick up the container that hides the [color] cube",
            "pick up the container at <y, x> that hides the [color] cube",
            "put down the container"
        ],
        "notes": (
            "1. Press the button first ('press the button' or 'press the button at <y, x>') to trigger container deployment.\n"
            "2. Pre-Pose Alignment: Smooth curved container rims cause parallel grippers to slip when approached at an angle. "
            "Using the canonical pre-pose subgoal 'move to the top of the container to prepare' (budget: 30-40 steps) aligns the gripper vertically directly above the rim, maximizing grip friction and preventing slip-off.\n"
            "3. Visual Spatial Grounding: At t=0 before containers drop, all cubes are 100% visible and exposed! "
            "Use vision_tool.inspect(initial_obs['front_image'], ...) in set_task(...) to identify the <y, x> pixel coordinates or spatial position (left/middle/right) of the target colored cube.\n"
            "4. Grounded Target Selection: Use 'pick up the container at <y, x> that hides the [color] cube' so the low-level policy grasps the exact target container without blind 33% guessing.\n"
            "5. If multiple containers are requested, put down the first container before picking up the second."
        ),
        "typical_step_budgets": {
            "press the button": 35,
            "move to the top of the container to prepare": 35,
            "pick up the container": 120,
            "put down the container": 50
        }
    },
    "buttonunmaskswap": {
        "canonical_subgoals": [
            "press the first button",
            "press the first button at <y, x>",
            "press the second button",
            "press the second button at <y, x>",
            "move to the top of the container to prepare",
            "pick up the container that hides the [color] cube",
            "pick up the container at <y, x> that hides the [color] cube",
            "put down the container"
        ],
        "notes": (
            "1. Press the first button, then press the second button.\n"
            "2. Swap Settlement Lock: After pressing the second button, the containers will execute a dynamic sliding swap animation across the table for ~150 environment steps (until step ~214). "
            "DO NOT prematurely transition or advance to pick while containers are in motion! "
            "Assign step_budget=220-250 to 'press the second button' (or an idle settlement stage) to hold the robot stationary until all container motion completely settles!\n"
            "3. Pre-Pose Alignment: Smooth curved container rims cause parallel grippers to slip when approached at an angle. "
            "Using 'move to the top of the container to prepare' (budget: 30-40 steps) aligns the gripper vertically directly above the rim before grasping.\n"
            "4. Dynamic Swapping & Post-Motion Re-Grounding: Because containers swap positions, coordinates from t=0 become stale! "
            "After container motion ceases (step_idx >= 200), re-ground the target container dynamically via `vision_tool.locate` in `update_step(...)` or track post-swap relative spatial clauses (left/middle/right).\n"
            "5. Put down the container if multiple containers requested."
        ),
        "typical_step_budgets": {
            "press the first button": 35,
            "press the second button": 220,
            "move to the top of the container to prepare": 35,
            "pick up the container": 120,
            "put down the container": 50
        }
    },
    "stopcube": {
        "canonical_subgoals": [
            "move to the top of the button to prepare",
            "remain static",
            "press the button to stop the cube on the target"
        ],
        "notes": (
            "1. The cube moves continuously along a trajectory passing a purple circular target disk.\n"
            "2. Count the number of times the cube reaches the target ('first', 'second', 'third', 'fourth', 'fifth').\n"
            "3. Move to the top of the button to prepare first (budget: 35 steps, advance_on='STEP_BUDGET').\n"
            "4. For waiting passes, do NOT guess fixed step numbers! Use Event-Driven Wait: `wait_until=True, advance_on='WAIT_UNTIL', step_budget=25, verification_criterion='The moving cube reaches or passes the purple circular target disk.'`.\n"
            "5. Press the button directly when the target pass condition is met."
        ),
        "typical_step_budgets": {
            "move to the top of the button to prepare": 35,
            "remain static": 25,
            "press the button to stop the cube on the target": 45
        }
    },
    "patternlock": {
        "canonical_subgoals": [
            "move forward",
            "move backward",
            "move left",
            "move right",
            "move forward-left",
            "move forward-right",
            "move backward-left",
            "move backward-right"
        ],
        "notes": (
            "1. Coordinate Transformation: The robot base frame is the origin. Front camera looks AT the robot.\n"
            "   - 'move forward' = gripper moves away from robot base (appears moving backward in front camera).\n"
            "   - 'move backward' = gripper moves toward robot base (appears moving forward in front camera).\n"
            "   - 'move left' = gripper moves to the right in front camera.\n"
            "   - 'move right' = gripper moves to the left in front camera.\n"
            "2. Step Budgeting: Keep step budgets small (8-15 steps) to prevent colliding with pin obstacles.\n"
            "3. When the subgoal target disk is reached, it will turn red."
        ),
        "typical_step_budgets": {
            "directional_movement": 10
        }
    },
    "pickhighlight": {
        "canonical_subgoals": [
            "press the button",
            "pick up the highlighted cube, which is [color]",
            "pick up the first highlighted cube, which is [color]",
            "place the cube onto the table",
            "pick up the second highlighted cube, which is [color]"
        ],
        "notes": (
            "1. Press the button first; cubes with white highlighted areas underneath will be illuminated.\n"
            "2. Use active vision inspection (vision_tool.inspect) on the front image to ground which colors are highlighted.\n"
            "3. If only 1 target cube (easy mode): the subgoal is 'pick up the highlighted cube, which is [color]'. DO NOT place it on the table; picking it up immediately completes the task!\n"
            "4. If multiple target cubes: pick the first cube, then 'place the cube onto the table', then pick the next cube. NEVER place the final target cube."
        ),
        "typical_step_budgets": {
            "press the button": 35,
            "pick up the highlighted cube": 100,
            "place the cube onto the table": 50
        }
    },
    "binfill": {
        "canonical_subgoals": [
            "pick up the [color] cube",
            "put it into the bin",
            "press the button"
        ],
        "notes": (
            "1. Sequentially pick the requested colored cubes from the table and deposit them into the bin.\n"
            "2. The canonical subgoal for depositing into the bin is EXACTLY: 'put it into the bin'.\n"
            "3. When all requested items are in the bin, the canonical subgoal to terminate is EXACTLY: 'press the button'.\n"
            "4. Do NOT press the button prematurely before all requested cubes are in the bin."
        ),
        "typical_step_budgets": {
            "pick up the [color] cube": 100,
            "put it into the bin": 80,
            "press the button": 35
        }
    },
    "pickxtimes": {
        "canonical_subgoals": [
            "pick up the [color] cube",
            "pick up the [color] cube for the [idx] time",
            "place the [color] cube onto the target",
            "press the button"
        ],
        "notes": (
            "1. For single repetition: 'pick up the [color] cube', then 'place the [color] cube onto the target', then 'press the button'.\n"
            "2. For multiple repetitions: 'pick up the [color] cube for the [idx] time' (e.g. 'first', 'second'), then 'place the [color] cube onto the target'.\n"
            "3. After exactly X repetitions are complete, the terminating subgoal is EXACTLY: 'press the button'."
        ),
        "typical_step_budgets": {
            "pick up the [color] cube": 100,
            "place the [color] cube onto the target": 80,
            "press the button": 35
        }
    }
}

def get_task_ontology(task_name: str) -> Dict[str, Any]:
    """Retrieve canonical benchmark ontology for a given task family."""
    clean_name = task_name.lower().replace("_", "").replace("-", "")
    # 1. Exact match first
    if clean_name in TASK_ONTOLOGIES:
        return TASK_ONTOLOGIES[clean_name]
    # 2. Sort by length descending to prioritize more specific composite task names (e.g. buttonunmaskswap over buttonunmask)
    for k in sorted(TASK_ONTOLOGIES.keys(), key=len, reverse=True):
        if k in clean_name or clean_name in k:
            return TASK_ONTOLOGIES[k]
    # Fallback generic
    return {
        "canonical_subgoals": [],
        "notes": "Follow simulator feedback and task goal intent.",
        "typical_step_budgets": {"default": 25}
    }

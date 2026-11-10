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

"""Upgraded WorkingMemoryTracker for 'ButtonUnmaskSwap' Task Family (Scene 3 - Attempt 29).

Implements robust DeclarativeStateMachine using exact canonical RoboMME subgoals,
precise multi-stage sequencing with pre-pose vertical alignment, dynamic swap re-grounding,
generous step budgets for sliding animation settlement, and explicit verification criteria.
"""

from typing import Dict, Any, Optional, List
import numpy as np
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction
from avo_vla.modules.state_machine import DeclarativeStateMachine, StageSpec

class WorkingMemoryTracker(DeclarativeStateMachine):
    """Memory tracker for ButtonUnmaskSwap using DeclarativeStateMachine and relative spatial clauses."""

    def __init__(self):
        super().__init__(
            stage_specs=[
                StageSpec(
                    name="press_first_btn",
                    action_template="press the first button",
                    step_budget=50,
                    advance_on="STEP_BUDGET"
                ),
                StageSpec(
                    name="press_second_btn",
                    action_template="press the second button",
                    step_budget=230,  # Generous budget to allow sliding swap animation to completely settle
                    advance_on="STEP_BUDGET"
                ),
                StageSpec(
                    name="pre_pose",
                    action_template="move to the top of the container{target.spatial_clause} to prepare",
                    step_budget=45,
                    loop_over="targets",
                    advance_on="STEP_BUDGET"
                ),
                StageSpec(
                    name="pick_container",
                    action_template="pick up the container{target.spatial_clause} that hides the {target.color} cube",
                    step_budget=140,  # Extended budget for reliable grasp and lift
                    loop_over="targets",
                    verification_criterion="The container is lifted completely off the tabletop surface with clear vertical gap underneath, exposing the cube."
                ),
                StageSpec(
                    name="put_down",
                    action_template="put down the container",
                    step_budget=60,
                    loop_over="targets",
                    condition="not_last_target",
                    verification_criterion="The container is successfully placed back down onto the table surface."
                )
            ],
            task_family="ButtonUnmaskSwap"
        )
        self.grounded_scene_info: str = ""

    def set_task(
        self,
        task_goal: str,
        initial_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        """Initialize task goal, targets, and perform active vision grounding at t=0 with safe numpy retrieval."""
        super().set_task(task_goal, initial_obs, vision_tool)
        self.grounded_scene_info = ""

        front_img = None
        if initial_obs is not None:
            fi = initial_obs.get('front_image')
            wi = initial_obs.get('wrist_image')
            if fi is not None and isinstance(fi, np.ndarray):
                front_img = fi
            elif wi is not None and isinstance(wi, np.ndarray):
                front_img = wi

        if vision_tool is not None and front_img is not None and isinstance(front_img, np.ndarray):
            try:
                self.grounded_scene_info = vision_tool.inspect(
                    front_img,
                    "Identify initial cube colors under containers (left, middle, right) before container drop/swap."
                )
            except Exception:
                self.grounded_scene_info = ""

    def update_step(
        self,
        step_idx: int,
        subgoal: str,
        outcome: Dict[str, Any],
        notes: str = "",
        current_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        """Delegate to parent state machine update logic with robust visual verification."""
        super().update_step(step_idx, subgoal, outcome, notes, current_obs, vision_tool)

    def should_verify_step(self) -> bool:
        """Always return True to enforce closed-loop verification at every stage."""
        return True

    def get_context_summary(self) -> str:
        """Provide concise context summary."""
        base_summary = super().get_context_summary() if hasattr(super(), 'get_context_summary') else f"Task: {self.task_goal}"
        return f"{base_summary} | Grounding: {self.grounded_scene_info[:60]}"

# Backwards compatibility alias
SpatialTracker = WorkingMemoryTracker

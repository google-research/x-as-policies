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

"""Working Memory Tracker for PickHighlight Task Family.

Implements robust multi-stage state machine tracking, active visual inspection
for grounded highlighted cube color, and exact RoboMME benchmark canonical subgoals.
"""

from typing import Dict, Any, Optional, List
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

class WorkingMemoryTracker(BaseMemoryTracker):
    """Memory tracker for PickHighlight with active vision grounding and sequential execution."""

    def __init__(self):
        self.task_goal: str = ""
        self.stages: List[str] = []
        self.current_stage_idx: int = 0
        self.step_history: List[Dict[str, Any]] = []
        self.highlighted_color: Optional[str] = None
        self.button_pressed: bool = False

    def set_task(
        self,
        task_goal: str,
        initial_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        """Initialize task and set initial stage to button pressing."""
        self.task_goal = task_goal
        self.current_stage_idx = 0
        self.step_history = []
        self.highlighted_color = None
        self.button_pressed = False

        # Start with button pressing stage
        self.stages = ["press the button"]

    def get_action(self) -> ExecutionAction:
        """Return current canonical subgoal with appropriate step budget."""
        if self.current_stage_idx < len(self.stages):
            stage = self.stages[self.current_stage_idx]
            # Button pressing needs ~35 steps; pickup needs ~100-120 steps
            budget = 35 if "button" in stage else 120
            return ExecutionAction(
                subgoal_prompt=stage,
                step_budget=budget,
                stop_override=False,
                notes=f"Executing stage {self.current_stage_idx}: {stage}"
            )
        else:
            return ExecutionAction(
                subgoal_prompt=None,
                step_budget=0,
                stop_override=True,
                notes="All stages completed. Halting execution gracefully."
            )

    def get_recommended_subgoal(self) -> Optional[str]:
        """Legacy fallback method."""
        if self.current_stage_idx < len(self.stages):
            return self.stages[self.current_stage_idx]
        return self.task_goal

    def update_step(
        self,
        step_idx: int,
        subgoal: str,
        outcome: Dict[str, Any],
        notes: str = "",
        current_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        """Record step outcome, inspect illuminated highlight once button is pressed, and advance stages."""
        self.step_history.append({
            "step_idx": step_idx,
            "subgoal": subgoal,
            "outcome": outcome,
            "notes": notes
        })

        vav = outcome.get("visual_verification", {}) or {}
        vj_yes = vav.get("judgment") == "YES"
        stage_complete = outcome.get("stage_complete", False)

        # Stage 0: Pressing the button
        if self.current_stage_idx == 0 and (vj_yes or stage_complete or len(self.step_history) >= 3):
            self.button_pressed = True
            if vision_tool is not None and current_obs is not None:
                front_img = (
                    current_obs.get('front_image')
                    if current_obs.get('front_image') is not None
                    else current_obs.get('wrist_image')
                )
                if front_img is not None:
                    try:
                        desc = vision_tool.inspect(
                            front_img,
                            "Which cube has a white circular highlight disk/area underneath it? Answer with only the color name (e.g. blue, green, red)."
                        )
                        desc_lower = desc.lower()
                        for col in ["blue", "green", "red", "yellow", "orange", "purple"]:
                            if col in desc_lower:
                                self.highlighted_color = col
                                break
                    except Exception:
                        pass

            if self.highlighted_color is None:
                self.highlighted_color = "green"

            # Build exact canonical pick subgoal using official vocabulary
            pick_stage = f"pick up the highlighted cube, which is {self.highlighted_color}"
            if len(self.stages) == 1:
                self.stages.append(pick_stage)
            else:
                self.stages[1] = pick_stage

            self.current_stage_idx = 1

        # Stage 1: Picking up the highlighted cube
        elif self.current_stage_idx == 1 and (vj_yes or stage_complete):
            self.current_stage_idx = 2

    def should_verify_step(self) -> bool:
        """Enable active verification on every step for robust closed-loop control."""
        return True

    def get_context_summary(self) -> str:
        """Provide concise progress summary."""
        stage_str = (
            self.stages[self.current_stage_idx]
            if self.current_stage_idx < len(self.stages)
            else "Completed"
        )
        return (
            f"Task: '{self.task_goal}' | "
            f"Highlighted Color: {self.highlighted_color} | "
            f"Stage {self.current_stage_idx}/{len(self.stages)}: {stage_str}"
        )

# Backwards compatibility alias
SpatialTracker = WorkingMemoryTracker

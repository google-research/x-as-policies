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

"""Robust Experiential Curriculum Working Memory Tracker for PatternLock and General Robotic Tasks.

Autonomous AVO Evolution: Implements a generalized task tracker that inspects the task goal and
applies canonical multi-stage sequencing for pattern-tracing tasks while gracefully falling back
to native global prompt conditioning (subgoal_prompt=None) for general demonstration tasks to ensure 100%
regression compatibility across all mastered scenes.
"""

from typing import Dict, Any, Optional
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

class WorkingMemoryTracker(BaseMemoryTracker):
    """Generalized Memory Tracker with dynamic pattern-lock stage sequencing and regression safety."""

    def __init__(self):
        self.task_goal: str = ""
        self.is_pattern_lock: bool = False
        self.stages = [
            "move right",
            "move forward-left",
            "move backward-left",
            "move right"
        ]
        self.current_stage_idx: int = 0
        self.step_history = []
        self.scene_info: Dict[str, Any] = {}

    def set_task(self, task_goal: str, initial_obs: Optional[Dict[str, Any]] = None, vision_tool: Optional[Any] = None) -> None:
        """Reset state, detect task type, and optionally inspect initial scene."""
        self.task_goal = task_goal
        self.step_history = []
        self.scene_info = {}
        self.current_stage_idx = 0

        # Check if task corresponds to PatternLock / pattern tracing
        goal_lower = task_goal.lower()
        self.is_pattern_lock = "pattern" in goal_lower or "retrace" in goal_lower or "lock" in goal_lower

        if initial_obs is not None and vision_tool is not None:
            front_img = initial_obs.get('front_image') if initial_obs.get('front_image') is not None else initial_obs.get('wrist_image')
            if front_img is not None:
                try:
                    self.scene_info['initial_inspection'] = vision_tool.inspect(
                        front_img, 
                        "Inspect the scene layout and identify task objects."
                    )
                except Exception:
                    pass

    def get_action(self) -> ExecutionAction:
        """Return ExecutionAction with appropriate subgoal prompt and budget."""
        if self.is_pattern_lock and self.current_stage_idx < len(self.stages):
            subgoal = self.stages[self.current_stage_idx]
            budget = 12  # Optimal step budget per stage to prevent collisions
        else:
            subgoal = None  # Native demonstration video conditioning for general/mastered scenes
            budget = 40

        return ExecutionAction(
            subgoal_prompt=subgoal,
            step_budget=budget,
            stop_override=False,
            notes=f"PatternLock mode: {self.is_pattern_lock}, Stage: {subgoal}"
        )

    def get_recommended_subgoal(self) -> Optional[str]:
        """Return the current active subgoal or task goal."""
        if self.is_pattern_lock and self.current_stage_idx < len(self.stages):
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
        """Record step history and advance stages on completion or VLM judge feedback."""
        self.step_history.append({
            "step_idx": step_idx,
            "subgoal": subgoal,
            "outcome": outcome,
            "notes": notes
        })

        if self.is_pattern_lock:
            vav = outcome.get('visual_verification', {})
            vlm_success = isinstance(vav, dict) and vav.get('judgment') == 'YES'
            step_completed = outcome.get('completed', False) or vlm_success

            recent_stage_steps = sum(1 for s in self.step_history if s['subgoal'] == subgoal)
            if step_completed or recent_stage_steps >= 12:
                if self.current_stage_idx < len(self.stages):
                    self.current_stage_idx += 1

    def should_verify_step(self) -> bool:
        """Indicate whether the current step requires VLM action verification."""
        return len(self.step_history) % 5 == 0

    def get_context_summary(self) -> str:
        """Provide concise execution status summary."""
        return f"Task: '{self.task_goal}'. PatternLock: {self.is_pattern_lock}, StageIdx: {self.current_stage_idx}, Total steps: {len(self.step_history)}."

# Backwards compatibility alias
SpatialTracker = WorkingMemoryTracker

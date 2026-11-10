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

"""Autonomous Policy-Native Working Memory Tracker for StopCube.

StopCube is a continuous dynamic visual tracking task where the cube moves rapidly
across the table and passes the target disk. The underlying perceptual memory VLA model
(perceptual-framesamp-modul) was trained end-to-end on streaming visual history with
the global task goal, achieving 48% baseline accuracy in native execution.

This tracker provides policy-native continuous execution, steering the policy directly
with the canonical task goal and streaming history, avoiding disruptive joint freezes
or high-latency remote VLM polling loops during dynamic motion.
"""

from typing import Dict, Any, Optional
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction


class WorkingMemoryTracker(BaseMemoryTracker):
    """Policy-Native working memory tracker for StopCube sequential task execution."""

    def __init__(self):
        super().__init__()
        self.task_goal: str = ""
        self.step_count: int = 0
        self.max_subgoals: int = 40

    def set_task(
        self,
        task_goal: str,
        initial_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        self.task_goal = task_goal
        self.step_count = 0

    def get_action(self) -> ExecutionAction:
        return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="native")

    def update_step(self, step_idx: int, subgoal: str, outcome: Dict[str, Any], **kwargs) -> None:
        self.step_count += 1

    def get_context_summary(self) -> str:
        return f"StopCube Task: '{self.task_goal}' (Step {self.step_count}/{self.max_subgoals})"

    def should_verify_step(self) -> bool:
        """Dynamic continuous task: bypass remote VLM polling during high-speed cube transit."""
        return False


# Backwards compatibility alias
SpatialTracker = WorkingMemoryTracker

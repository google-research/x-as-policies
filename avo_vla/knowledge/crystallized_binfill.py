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

"""Upgraded WorkingMemoryTracker for BinFill Task Family.

Implements a robust multi-stage state machine using DeclarativeStateMachine
with canonical vocabulary, precise step budgeting, safe image extraction, and closed-loop VLM judge verification
to ensure successful execution of multi-object bin filling and button pressing without regression.
"""

from typing import Dict, Any, Optional
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction
from avo_vla.modules.state_machine import DeclarativeStateMachine, StageSpec


class WorkingMemoryTracker(DeclarativeStateMachine):
    """Memory tracker for BinFill task family using DeclarativeStateMachine.
    
    Decomposes compound instructions into canonical in-distribution subgoals:
    - 'pick up the [color] cube'
    - 'put it into the bin'
    - 'press the button to stop'
    """

    def __init__(self):
        super().__init__(
            stage_specs=[
                # Step 1: Pick up the requested colored cube using pure canonical vocabulary without OOD coordinates
                StageSpec(
                    name="pick_cube",
                    action_template="pick up the {target.color} cube",
                    step_budget=120,
                    loop_over="targets",
                    verification_criterion="The target cube is securely grasped and successfully lifted off the tabletop by the robot gripper."
                ),
                # Step 2: Deposit the cube into the bin using exact canonical subgoal vocabulary
                StageSpec(
                    name="put_in_bin",
                    action_template="put it into the bin",
                    step_budget=120,
                    loop_over="targets",
                    verification_criterion="The cube held by the robot is successfully placed and released inside the bin."
                ),
                # Step 3: Press the button after all cubes are deposited (with STEP_BUDGET advancement for spring button)
                StageSpec(
                    name="press_btn",
                    action_template="press the button to stop",
                    step_budget=50,
                    condition="has_terminal_button",
                    advance_on="STEP_BUDGET",
                    verification_criterion="The robot successfully reaches and presses the button to stop."
                )
            ],
            task_family="BinFill"
        )

    def set_task(
        self,
        task_goal: str,
        initial_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        """Initialize the task goal and run base state machine setup with safe image extraction."""
        super().set_task(task_goal, initial_obs=initial_obs, vision_tool=vision_tool)

        # Safe image extraction avoiding boolean evaluation of numpy arrays
        if vision_tool is not None and initial_obs is not None:
            front_img = initial_obs.get('front_image') if initial_obs.get('front_image') is not None else initial_obs.get('wrist_image')
            if front_img is not None:
                _ = vision_tool.inspect(front_img, "Identify all cubes, their colors, precise spatial positions, bin location, and the white button.")

    def should_verify_step(self) -> bool:
        """Verify pick and place stages closed-loop; press_btn advances on STEP_BUDGET."""
        return True

    def get_context_summary(self) -> str:
        """Provide detailed execution summary."""
        current_stage = self.get_current_stage_name() if hasattr(self, "get_current_stage_name") else "unknown"
        return f"BinFill Task: '{self.task_goal}'. Current Stage: {current_stage}."


# Backwards compatibility alias
SpatialTracker = WorkingMemoryTracker

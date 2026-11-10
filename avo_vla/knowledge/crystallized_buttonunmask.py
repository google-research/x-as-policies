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

"""Autonomous Working Memory Tracker for ButtonUnmask benchmark task.

Using DeclarativeStateMachine with topological spatial grounding at t=0,
vertical pre-pose alignment, and non-punitive button completion to ensure
flawless container pickup without blind guessing or false-negative retries.
"""

from typing import Dict, Any, Optional, List
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction
from avo_vla.modules.state_machine import DeclarativeStateMachine, StageSpec

class WorkingMemoryTracker(DeclarativeStateMachine):
    """Memory tracker for ButtonUnmask task with declarative spatial state machine."""

    def __init__(self):
        super().__init__(
            stage_specs=[
                StageSpec(
                    name="press_btn",
                    action_template="press the button",
                    step_budget=50,
                    advance_on="STEP_BUDGET",
                    condition="has_initial_button",
                    verification_criterion="The button is depressed."
                ),
                StageSpec(
                    name="pre_pose",
                    action_template="move to the top of the container{target.spatial_clause} to prepare",
                    step_budget=60,
                    loop_over="targets",
                    advance_on="STEP_BUDGET"
                ),
                StageSpec(
                    name="pick_container",
                    action_template="pick up the container{target.spatial_clause} that hides the {target.color} cube",
                    step_budget=160,
                    loop_over="targets",
                    verification_criterion="The container is lifted completely off the tabletop surface with clear vertical gap underneath, exposing what is hidden below."
                ),
                StageSpec(
                    name="putdown",
                    action_template="put down the container",
                    step_budget=50,
                    loop_over="targets",
                    condition="not_last_target"
                )
            ],
            task_family="ButtonUnmask"
        )

SpatialTracker = WorkingMemoryTracker

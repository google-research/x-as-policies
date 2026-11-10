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

"""Fixed reference: preserve native conditioning with a 100-step decision interval."""
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

class WorkingMemoryTracker(BaseMemoryTracker):
    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        self.task_goal = task_goal
        self.steps = 0

    def get_action(self):
        return ExecutionAction(step_budget=100)

    def update_step(self, step_idx, subgoal, outcome, **kwargs):
        self.steps += outcome.get("executed_steps", 0)

    def get_context_summary(self):
        return f"Executed {self.steps} steps"

    def should_verify_step(self):
        return False

SpatialTracker = WorkingMemoryTracker

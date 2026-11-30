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
"""The base policy alone on the mock benchmark: the task instruction, a chunk at a time, until the episode ends.

This is the baseline every harness is compared with ("VLA alone"). It solves the tasks whose target is in view
and fails the memory task, where the target is hidden after the first step.
"""


class Program:
    def set_task(self, instruction, obs, vision):
        self.instruction = instruction

    def get_action(self):
        return {"control": "policy", "instruction": self.instruction, "steps": 8}

    def update_step(self, outcome, obs, vision):
        pass

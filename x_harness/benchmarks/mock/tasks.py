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
"""The task table of the built-in mock benchmark (standard library only)."""

TRAIN_SEEDS = tuple(range(1000, 1010))
TEST_SEEDS = tuple(range(20))
HORIZON = 24

TASKS = {
    "pick_cube": dict(robot="point_gripper", horizon=HORIZON,
                      instruction="Pick up the red cube and place it onto the green goal pad."),
    "push_to_goal": dict(robot="point_gripper", horizon=HORIZON,
                         instruction="Push the blue block onto the green goal pad."),
    "button_unmask_swap": dict(robot="point_gripper", horizon=HORIZON,
                               instruction="Observe the red target cube at step 0, track its cover across the swap, "
                                           "and lift the cover hiding the cube."),
}

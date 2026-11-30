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
"""RoboDojo task facts (standard library only). A specification: no simulator code ships with this package.

The paper evaluates 42 RoboDojo tasks on five skill axes (AXES). Their names and layouts live in the RoboDojo
checkout, so TASKS is empty here; PAPER_EXAMPLES names four tasks the paper's figures show, for orientation only.

Seeds, as the paper uses them: test episodes are the official seed 0 with layouts 0-19; training uses RoboDojo's own
training layouts, seeds >= 100 (5 per task for the main results, 20 in the run-time tier and selection-gate
studies). TRAIN_SEEDS below is that range of 20; TEST_SEEDS are the layout indices.
"""

AXES = {"memory": 6, "precision": 8, "long_horizon": 8, "open": 8, "generalization": 12}
PAPER_TASK_COUNT = sum(AXES.values())
PAPER_EXAMPLES = {"align_blocks": "open", "pour_by_language": "open", "play_tic_tac_toe": "long_horizon",
                  "play_Xylophone": "precision"}
TASKS = {}
TRAIN_SEEDS = tuple(range(100, 120))
TEST_SEEDS = tuple(range(20))

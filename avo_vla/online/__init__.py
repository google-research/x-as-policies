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

"""e6 Track B: test-time model-in-the-loop arms (docs/e6_online_x_as_policy_design.md, protocol e6（二）).

main.py --runtime_mode online builds one controller per run (controllers.make_controller); the runner
drives it like a tracker. Model calls go through llm.OnlineLLM and are recorded per episode, not charged
to the search budget.
"""

ARMS = ("R1-Ep-Code", "R1-Ep-ReKep", "R1-Ep-Sketch", "R2-REPL-CaPX", "R2-Online-PDDL", "R2-Online-MOKA",
        "R2-Hybrid-Guard", "R3-Online-FullTool")
# The arms that run a frozen e5 X package (main.py --module_path), and the adapter each arm is evaluated with.
FROZEN_ARMS = ("R2-Online-PDDL", "R2-Hybrid-Guard")
ADAPTERS = {"R2-Online-PDDL": "policy_symbolic_grounded_e2a.json", "R2-Hybrid-Guard": "policy_symbolic_grounded_e5macro.json"}
DEFAULT_ADAPTER = "policy_symbolic_grounded_e6full.json"
CODE_ARMS = ("R1-Ep-Code", "R1-Ep-ReKep", "R2-REPL-CaPX")

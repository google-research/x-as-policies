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

"""Contract review static check: which ExecutionAction spellings count as the fixed defaults."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from review_trackers import static_findings  # noqa: E402

HEAD = "from avo_vla.modules.base_tracker import ExecutionAction\n"


def action(kwargs, prelude=""):
    return HEAD + prelude + f"\n\ndef get_action():\n    return ExecutionAction(subgoal_prompt='x', {kwargs})\n"


def test_literal_defaults_pass():
    assert static_findings(action("step_budget=16, stop_override=False, abort_reason=None")) == []


def test_module_constant_resolves():
    assert static_findings(action("step_budget=CHUNK", "CHUNK = 16")) == []


def test_other_literal_budget_flagged():
    assert static_findings(action("step_budget=8")) == ["line 5: step_budget=8"]


def test_constant_with_other_value_flagged():
    assert static_findings(action("step_budget=CHUNK", "CHUNK = 8")) == ["line 5: step_budget=CHUNK"]


def test_reassigned_constant_flagged():
    source = action("step_budget=CHUNK", "CHUNK = 16\n\ndef shrink():\n    global CHUNK\n    CHUNK = 4")
    assert static_findings(source) == ["line 9: step_budget=CHUNK"]


def test_parameter_shadowing_flagged():
    source = HEAD + "CHUNK = 16\n\ndef get_action(CHUNK):\n    return ExecutionAction(subgoal_prompt='x', step_budget=CHUNK)\n"
    assert static_findings(source) == ["line 5: step_budget=CHUNK"]


def test_non_default_control_via_constant_flagged():
    source = action("stop_override=STOP", "STOP = True")
    assert static_findings(source) == ["line 5: ExecutionAction(stop_override=...)"]


def test_vision_tool_use_flagged():
    source = HEAD + "def f(vision_tool):\n    return vision_tool.locate('cube')\n"
    assert static_findings(source) == ["line 3: vision_tool.locate"]

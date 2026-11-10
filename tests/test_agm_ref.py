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

"""AGM-ref: goal parsing into benchmark simple subgoals and gripper-event stage switching."""
import types
from pathlib import Path

import numpy as np

import avo_vla.modules.agm_ref as agm
from avo_vla.evolution.code_verifier import CodeVerifier
from avo_vla.modules.reference_grounded import tcp_height

SOURCE = Path(agm.__file__).read_text()
OPEN, HELD, EMPTY = 0.04, 0.0183, 0.0
# Joint angles with the tool center point 2.5 cm (on the table) and 11.8 cm (lifted) above the table.
LOW = [0, 0.55, 0, -2.2, 0, 2.75, 0.785]
HIGH = [0, 0.35, 0, -2.2, 0, 2.55, 0.785]


def variant(mode):
    """The deployed count variant is this file with only the MODE line changed."""
    source = SOURCE.replace('MODE = "grasp"', f'MODE = "{mode}"')
    module = types.ModuleType(f"agm_{mode}")
    exec(compile(source, f"agm_{mode}.py", "exec"), module.__dict__)
    return module, source


def chunk(tracker, fingers, joints=HIGH):
    states = [np.concatenate([joints, [f]]).astype(np.float32) for f in fingers]
    tracker.update_step(0, None, {"executed_steps": len(states), "chunk_states": states, "robot_state": states[-1]})
    return tracker.get_action().subgoal_prompt


def test_goal_parsing_matches_benchmark_subgoals():
    one = agm.pickxtimes_stages("pick up the red cube and place it on the target, then press the button to stop")
    assert [s for _, s in one] == ["pick up the red cube for the first time", "place the red cube onto the target",
                                   "press the button to stop"]
    for goal in ("pick up the blue cube and place it on the target, repeating this action three times, then press the button to stop",
                 "pick up the blue cube and place it on the target, repeating this pick-and-place action three times, then press the button to stop"):
        stages = agm.pickxtimes_stages(goal)
        assert len(stages) == 7 and stages[4][1] == "pick up the blue cube for the third time"
    stages = agm.binfill_stages("put two red cubes, one blue cube and three green cubes into the bin, then press the button to stop")
    picks = [s for k, s in stages if k == "pick"]
    assert picks == ["pick up the first red cube", "pick up the second red cube", "pick up the first blue cube",
                     "pick up the first green cube", "pick up the second green cube", "pick up the third green cube"]
    assert stages[1] == ("place", "put it into the bin") and stages[-1] == ("press", "press the button")
    assert agm.binfill_stages("put one green cube into the bin and press the button to stop")[0][1] == "pick up the first green cube"


def test_tcp_height_matches_reference_kinematics():
    rng = np.random.default_rng(0)
    for joints in [LOW, HIGH, *rng.uniform(-2, 2, size=(5, 7))]:
        assert abs(agm.tcp_height(joints) - tcp_height(joints)) < 1e-9
    assert agm.tcp_height(LOW) < agm.LIFT_Z < agm.tcp_height(HIGH)


def test_pick_waits_for_lift():
    for mode in ("grasp", "count"):
        t = variant(mode)[0].WorkingMemoryTracker()
        t.set_task("pick up the red cube and place it on the target, repeating this action two times, then press the button to stop")
        assert chunk(t, [OPEN] + [HELD] * 15, LOW) == "pick up the red cube for the first time"  # grasped, not lifted
        assert chunk(t, [HELD] * 3, HIGH) == "place the red cube onto the target"


def test_grasp_mode_switches_on_held_grasp_release_and_loss():
    t = agm.WorkingMemoryTracker()
    t.set_task("pick up the red cube and place it on the target, repeating this action two times, then press the button to stop")
    assert t.get_action().subgoal_prompt == "pick up the red cube for the first time"
    assert chunk(t, [OPEN, 0.02, EMPTY, EMPTY, EMPTY, EMPTY, 0.02, OPEN]) == "pick up the red cube for the first time"
    assert chunk(t, [OPEN, 0.03, 0.022, HELD, HELD, HELD]) == "place the red cube onto the target"
    assert chunk(t, [HELD, 0.01, EMPTY, EMPTY, EMPTY]) == "pick up the red cube for the first time"  # dropped it
    assert chunk(t, [0.03, OPEN, 0.03, HELD, HELD, HELD, HELD, 0.03, OPEN]) == "pick up the red cube for the second time"
    assert chunk(t, [HELD] * 4 + [OPEN]) == "press the button to stop"
    assert chunk(t, [EMPTY] * 16, LOW) == "press the button to stop"
    t.set_task(t.goal)
    assert t.get_action().subgoal_prompt == "pick up the red cube for the first time" and t.events == []


def test_count_mode_counts_attempts():
    module, _ = variant("count")
    t = module.WorkingMemoryTracker()
    t.set_task("put one red cube into the bin, then press the button to stop")
    assert chunk(t, [OPEN, 0.02, EMPTY, EMPTY, EMPTY]) == "put it into the bin"  # empty close still counts
    assert chunk(t, [EMPTY, 0.02, OPEN]) == "press the button"


def test_generic_goal_and_verifier():
    t = agm.WorkingMemoryTracker()
    t.set_task("complete the instructed manipulation", {"robot_state": np.zeros(8)})
    action = t.get_action()
    action.validate()
    assert action.subgoal_prompt is None and action.language_mode == "symbolic"
    chunk(t, [EMPTY] * 16)
    for mode in ("grasp", "count"):
        ok, error = CodeVerifier.validate_syntax(variant(mode)[1])
        assert ok, error

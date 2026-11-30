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
"""The four-hook tool bank: each hook's effect on a fixed program, and how a bad bank is reported."""
import numpy as np
import pytest

from x_harness.core.errors import ProgramError
from x_harness.program.host import AuditError, ProgramHost
from x_harness.tools import ColorPerception, Vision
from x_harness.tools.tool_bank import BANK_TEXT, HOOKS, MAX_EXTRA_ACTIONS, BankedHost, ToolBank

PROGRAM = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.n, self.seen = 0, []
        self.found = [d["label"] for d in vision.detect(obs["image"], ["red block", "green pad"])]

    def get_action(self):
        self.n += 1
        return {"control": "move", "xyz": [0.0, 0.0, 0.1 * self.n]} if self.n < 3 else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        self.seen.append((outcome["control"], outcome["i"], obs["t"]))
'''
IMAGE = np.full((32, 32, 3), 200, np.uint8)
IMAGE[4:10, 4:10] = (220, 40, 40)
IMAGE[20:28, 12:28] = (40, 195, 70)


def run(bank_source, steps=12):
    """Drive the program with a bank: [actions], the program instance, the bank."""
    host = BankedHost(ProgramHost(PROGRAM), ToolBank(bank_source))
    host.new()
    vision = Vision(ColorPerception())
    host.call("set_task", "stack", {"image": IMAGE, "t": 0}, vision)
    actions = []
    for i in range(1, steps + 1):
        vision.start_window()
        action = host.call("get_action")
        actions.append(action)
        host.call("update_step", {"control": action["control"], "status": "done", "i": i}, {"t": i}, vision)
        if action["control"] == "done":
            break
    return actions, host.host.program, host.bank


def test_empty_bank_changes_nothing():
    actions, program, bank = run("")
    assert [a["control"] for a in actions] == ["move", "move", "done"]
    assert program.seen == [("move", 1, 1), ("move", 2, 2), ("done", 3, 3)]
    assert program.found == ["green pad", "red block"] and bank.hooks == {} and set(bank.calls) == set(HOOKS)
    assert "init_episode" in BANK_TEXT and "on_step" in BANK_TEXT


def test_detection_refinement_and_episode_state():
    actions, program, bank = run('''
def init_episode(instruction, obs, vision):
    return {"want": "red", "task": instruction}

def refine_detections(detections, query, state):
    return [d for d in detections if state["want"] in d["label"]]
''')
    assert program.found == ["red block"] and bank.calls["init_episode"] == 1 and bank.calls["refine_detections"] == 1


def test_action_expansion_runs_every_part_and_the_program_sees_the_last_outcome():
    actions, program, bank = run('''
def expand_action(action, obs, state):
    if action["control"] != "move":
        return action
    above = dict(action, xyz=[action["xyz"][0], action["xyz"][1], action["xyz"][2] + 0.1], note="approach")
    return [above, action]
''')
    assert [a.get("note", a["control"]) for a in actions] == ["approach", "move", "approach", "move", "done"]
    assert program.seen == [("move", 2, 2), ("move", 4, 4), ("done", 5, 5)]


def test_per_step_hook_adds_actions_the_program_does_not_see():
    actions, program, bank = run('''
def init_episode(instruction, obs, vision):
    return {"retried": False}

def on_step(outcome, obs, state):
    if outcome["control"] == "move" and not state["retried"]:
        state["retried"] = True
        return [{"control": "gripper", "value": -1.0}, {"control": "hold", "steps": 2}]
''')
    assert [a["control"] for a in actions] == ["move", "gripper", "hold", "move", "done"]
    # the program is told about its own move (step 1), with the observation after the two extra actions (t = 3)
    assert program.seen == [("move", 1, 3), ("move", 4, 4), ("done", 5, 5)]


def test_extra_actions_are_capped():
    actions, _, _ = run('''
def on_step(outcome, obs, state):
    return [{"control": "hold", "steps": 1}] * 50
''', steps=40)
    holds = [a["control"] for a in actions[1:1 + MAX_EXTRA_ACTIONS + 1]]
    assert holds == ["hold"] * MAX_EXTRA_ACTIONS + ["move"]


@pytest.mark.parametrize("source, error, match", [
    ("import os\n", AuditError, "import of 'os'"),
    ("def on_step(outcome):\n    return None\n", ProgramError, "on_step must be a function of 3 parameters"),
    ("on_step = 3\n", ProgramError, "on_step must be a function"),
    ("x = 1 / 0\n", ProgramError, "ZeroDivisionError"),
])
def test_a_bad_bank_is_refused_at_load(source, error, match):
    with pytest.raises(error, match=match):
        ToolBank(source)


@pytest.mark.parametrize("source, match", [
    ("def init_episode(instruction, obs, vision):\n    return 3\n", "init_episode must return a dict"),
    ("def refine_detections(detections, query, state):\n    return 'none'\n", "must return a list of detections"),
    ("def expand_action(action, obs, state):\n    return [1, 2]\n", "must return an action dict"),
    ("def on_step(outcome, obs, state):\n    return {}['missing']\n", "tool_bank.py on_step: KeyError"),
])
def test_a_failing_hook_is_a_program_error(source, match):
    with pytest.raises(ProgramError, match=match):
        run(source)


def test_banked_host_keeps_the_host_interface():
    host = BankedHost(ProgramHost(PROGRAM), ToolBank(""))
    plain = ProgramHost(PROGRAM)
    assert host.form == "freeform" and host.source == PROGRAM and host.sha256 != plain.sha256
    assert host.sha256 != BankedHost(plain, ToolBank("x = 1\n")).sha256            # the bank is part of the identity
    host.new()
    assert host.latency().keys() == {"load"} and host.stuck is None


def test_tool_bank_refines_scene_graph_caps_expand_and_clears_queue_on_rescue_handback():
    # 1. refine_detections applies on vision.get_scene_graph() too
    sg_prog = '''
class Program:
    def set_task(self, instruction, obs, vision):
        cam = obs["cam"]
        self.objs = [o["label"] for o in vision.get_scene_graph(
            cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red block", "green pad"])["objects"]]
    def get_action(self):
        return {"control": "done"}
    def update_step(self, outcome, obs, vision):
        pass
'''
    K = np.array([[110.0, 0.0, 48.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]])
    R_cam = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_cam, -R_cam @ np.array([0.0, 0.0, 0.9])
    rgb = np.full((96, 96, 3), (205, 208, 214), np.uint8)
    depth = np.full((96, 96), 900, np.int16)
    rgb[30:40, 50:60], depth[30:40, 50:60] = (220, 40, 40), 850
    rgb[70:80, 20:36], depth[70:80, 20:36] = (40, 195, 70), 860
    cam = {"rgb": rgb, "depth": depth, "K": K, "T_w2c": T}
    bank_src = '''
def refine_detections(detections, query, state):
    return [d for d in detections if "red" in d["label"]]
'''
    host = BankedHost(ProgramHost(sg_prog), ToolBank(bank_src))
    host.new()
    vision = Vision(ColorPerception())
    host.call("set_task", "stack", {"cam": cam}, vision)
    assert host.host.program.objs == ["red block"] and host.bank.calls["refine_detections"] == 1

    # 2. expand_action return length is capped at 1 + MAX_EXTRA_ACTIONS
    actions, _, _ = run('''
def expand_action(action, obs, state):
    if action["control"] == "move":
        return [{"control": "hold", "steps": 1}] * 50
    return action
''', steps=40)
    first_chunk = actions[:1 + MAX_EXTRA_ACTIONS + 1]
    assert [a["control"] for a in first_chunk] == ["hold"] * (1 + MAX_EXTRA_ACTIONS) + ["hold"]
    # Verify only 1 + MAX_EXTRA_ACTIONS came from the first move before the second move ran
    actions2, prog2, _ = run('''
def expand_action(action, obs, state):
    if action["control"] == "move":
        return [{"control": "hold", "steps": 1, "note": str(i)} for i in range(50)]
    return action
''', steps=40)
    assert prog2.seen[0][1] == 1 + MAX_EXTRA_ACTIONS

    # 3. Rescue handback clears stale queued expansion actions and forwards directly to wrapped program
    handback_bank = '''
def expand_action(action, obs, state):
    if action["control"] == "move":
        return [action, {"control": "hold", "steps": 1}, {"control": "hold", "steps": 1}]
    return action
'''
    hb = BankedHost(ProgramHost(PROGRAM), ToolBank(handback_bank))
    hb.new()
    v = Vision(ColorPerception())
    hb.call("set_task", "stack", {"image": IMAGE, "t": 0}, v)
    first = hb.call("get_action")
    assert first["control"] == "move" and len(hb.queue) == 2
    hb.call("update_step", {"control": "rescue", "status": "handback", "i": 99}, {"t": 99}, v)
    assert hb.queue == [] and hb.host.program.seen[-1] == ("rescue", 99, 99)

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
"""One runnable program per code form, driven through ProgramHost on a tiny point-reaching world."""
import numpy as np
import pytest

from x_harness.core.errors import ProgramError
from x_harness.program import forms
from x_harness.program.host import AuditError, ProgramHost


class World:
    """A point that moves to where it is told. The task is done when it has been at the goal with the gripper
    closed; obs carries the keys a program needs."""

    GOAL = (0.30, 0.10, 0.05)

    def __init__(self):
        self.xyz, self.closed, self.steps, self.log = np.zeros(3), False, 0, []

    def obs(self):
        return {"tcp": {"xyz": self.xyz.copy(), "closed": self.closed}, "goal": list(self.GOAL),
                "controls": ("move", "gripper", "hold", "policy"), "xyz_bounds": ((-1, 1), (-1, 1), (0, 1)),
                "remaining_steps": 30 - self.steps}

    def execute(self, action):
        self.steps += 1
        self.log.append(action["control"])
        if action["control"] == "move":
            self.xyz = np.asarray(action["xyz"], dtype=float)
        elif action["control"] == "gripper":
            self.closed = action["value"] < 0
        return {"control": action["control"], "status": "ok"}

    @property
    def success(self):
        return self.closed and float(np.linalg.norm(self.xyz - np.asarray(self.GOAL))) < 0.01


def run(source, form, max_actions=12):
    host, world = ProgramHost(source, form=form), World()
    host.new()
    host.call("set_task", "reach the goal and close", world.obs(), None)
    while not world.success and world.steps < max_actions:
        outcome = world.execute(host.call("get_action"))
        host.call("update_step", outcome, world.obs(), None)
    return world, host


HELPERS = '''
    def at_goal(self, ctx):
        tcp, goal = ctx["tcp"]["xyz"], ctx["goal"]
        return max(abs(float(a) - float(b)) for a, b in zip(tcp, goal)) < 0.01

    def closed(self, ctx):
        return bool(ctx["tcp"]["closed"])

    def go(self, ctx):
        return {"control": "move", "xyz": list(ctx["goal"])}

    def close(self, ctx):
        return {"control": "gripper", "value": -1.0}
'''

FREEFORM = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.obs = obs

    def get_action(self):
        tcp, goal = self.obs["tcp"]["xyz"], self.obs["goal"]
        if max(abs(float(a) - float(b)) for a, b in zip(tcp, goal)) >= 0.01:
            return {"control": "move", "xyz": list(goal)}
        return {"control": "gripper", "value": -1.0}

    def update_step(self, outcome, obs, vision):
        self.obs = obs
'''

CORO = '''
class Program:
    def __init__(self, instruction, ctx):
        self.instruction = instruction

    def run(self, ctx):
        ctx = yield {"control": "move", "xyz": list(ctx["goal"])}
        while not ctx["tcp"]["closed"]:
            ctx = yield {"control": "gripper", "value": -1.0}
'''

RULES = '''
RULES = [("finish", "ready", "wait", 3),
         ("grasp", "at_goal", "close", 2),
         ("approach", "always_true", "go", 4)]


class Program:
    def start(self, instruction, ctx):
        self.seen = 0

    def update_beliefs(self, ctx):
        self.seen += 1

    def ready(self, ctx):
        return self.at_goal(ctx) and self.closed(ctx)

    def wait(self, ctx):
        return {"control": "hold", "steps": 1}
''' + HELPERS

BT = '''
class Program:
    def start(self, instruction, ctx):
        pass

    def observe(self, ctx):
        pass
''' + HELPERS + '''

TREE = MemorySequence(Action("go", done_if="at_goal", actions=3),
                      Retry(Action("close", done_if="closed", actions=2), 2))
'''
BAD_TREE = BT.replace("TREE = MemorySequence(", "TREE = tuple([").replace("actions=2), 2))", "actions=2), 2)])")

PDDL = '''
GOAL = ["at_goal", "closed"]
OPERATORS = [
    {"name": "approach", "pre": [], "add": ["at_goal"], "del": [], "cost": 1.0, "act": "go", "max_actions": 3},
    {"name": "grasp", "pre": ["at_goal"], "add": ["closed"], "del": [], "cost": 1.0, "act": "close",
     "max_actions": 2},
    {"name": "blind_grasp", "pre": [], "add": ["closed"], "del": [], "cost": 9.0, "act": "close", "max_actions": 2},
]


class Program:
    def start(self, instruction, ctx):
        pass

    def observe(self, ctx):
        pass

    def get_predicates(self, ctx):
        return [name for name in ("at_goal", "closed") if (self.at_goal(ctx) if name == "at_goal" else self.closed(ctx))]
''' + HELPERS

REKEP = '''
STAGES = [
    {"name": "approach", "mode": "move", "cost": "distance", "done": "near", "actions": 3, "on_timeout": "END"},
    {"name": "grasp", "mode": "gripper", "value": -1.0, "done": "is_closed", "actions": 2, "on_timeout": "END"},
]


class Program:
    def start(self, instruction, ctx):
        self.goal = [float(v) for v in ctx["goal"]]

    def update_keypoints(self, ctx):
        self.is_closed_now = bool(ctx["tcp"]["closed"])
        return {"goal": self.goal}

    def distance(self, point, keypoints):
        return float(sum((float(a) - float(b)) ** 2 for a, b in zip(point, keypoints["goal"])))

    def near(self, tcp, keypoints):
        return max(abs(float(a) - float(b)) for a, b in zip(tcp["xyz"], keypoints["goal"])) < 0.01

    def is_closed(self, tcp, keypoints):
        return bool(tcp["closed"])
'''

PROGRAMS = {"freeform": FREEFORM, "coro": CORO, "rules": RULES, "bt": BT, "pddl": PDDL, "rekep": REKEP}


def test_there_is_a_program_and_a_guide_for_every_form():
    assert set(PROGRAMS) == set(forms.FORMS) == set(forms.GUIDE)
    assert all(isinstance(text, str) and "class Program" in text for text in forms.GUIDE.values())


@pytest.mark.parametrize("form", forms.FORMS)
def test_each_form_solves_the_task(form):
    world, host = run(PROGRAMS[form], form)
    assert world.success, (form, world.log)
    assert world.log[0] == "move" and world.log[-1] == "gripper" and len(world.log) <= 3
    assert host.form == form


def test_aliases():
    assert forms.canonical("tr") == "rules" and forms.canonical("FREE") == "freeform"
    world, host = run(RULES, "tr")
    assert world.success and host.form == "rules"
    with pytest.raises(ValueError, match="unknown form"):
        forms.canonical("flowchart")


def test_a_finished_program_idles():
    host = ProgramHost(CORO, form="coro")
    world = World()
    host.call("set_task", "x", world.obs(), None)
    host.call("get_action")
    world.closed = True
    host.call("update_step", {}, world.obs(), None)
    assert host.call("get_action") == forms.IDLE and host.call("get_action") == forms.IDLE
    assert host.call("get_action") is not forms.IDLE          # a copy: a caller cannot change the constant


def test_rules_time_out_and_fall_through():
    source = RULES.replace('("grasp", "at_goal", "close", 2)', '("grasp", "at_goal", "wait", 2)')
    world, host = run(source, "rules", max_actions=8)
    # approach, then "grasp" (which only waits) twice, then it is skipped and "approach" acts again
    assert world.log[:4] == ["move", "hold", "hold", "move"] and host.program.timeouts >= 1


def test_pddl_penalizes_a_stalled_operator():
    source = PDDL.replace('"act": "close",\n     "max_actions": 2', '"act": "go",\n     "max_actions": 2')
    world, host = run(source, "pddl", max_actions=8)
    assert world.success and host.program.stalls == 1          # "grasp" stalls, the costly "blind_grasp" closes


def test_bt_root_end_idles_and_counts():
    world, host = run(BT, "bt")
    assert world.success
    assert host.call("get_action") == forms.IDLE and host.program.root_ends == 1


def test_rekep_clips_to_the_benchmark_bounds_and_carries_the_arm():
    source = REKEP.replace('"cost": "distance"', '"target": "far"').replace(
        '"value": -1.0,', '"value": -1.0, "arm": "left",') + '''
    def far(self, tcp, keypoints):
        return [5.0, -5.0, -5.0]
'''
    host, world = ProgramHost(source, form="rekep"), World()
    host.call("set_task", "x", world.obs(), None)
    action = host.call("get_action")
    assert action == {"control": "move", "note": "stage approach", "xyz": [1.0, -1.0, 0.0]}
    world.xyz = np.asarray(World.GOAL)
    host.call("update_step", {}, world.obs(), None)
    assert host.call("get_action") == {"control": "gripper", "note": "stage grasp", "arm": "left", "value": -1.0}


def test_rekep_refuses_a_mode_the_robot_lacks():
    source = REKEP.replace('"mode": "move", "cost": "distance"', '"mode": "pick", "cost": "distance"')
    host = ProgramHost(source, form="rekep")
    with pytest.raises(ProgramError, match="are not controls of this robot"):
        host.call("set_task", "x", World().obs(), None)


@pytest.mark.parametrize("form, source, needle", [
    ("coro", CORO.replace("ctx = yield", "ctx ="), "must be a generator function"),
    ("rules", RULES.replace('"ready", "wait", 3', '"ready", "wait", 1 + 2'), "must be a literal"),
    ("rules", RULES.replace('"ready", "wait", 3', '"missing", "wait", 3'), "must be a method defined in Program"),
    ("rules", RULES.replace("return self.at_goal(ctx) and self.closed(ctx)",
                            "self.flag = True\n        return True"), "assigns self.flag"),
    ("rules", RULES + "\nCOPY = RULES\n", "bound exactly once"),
    ("rekep", REKEP.replace('"done": "near"', '"done": "start"'), "must be a method defined in Program"),
])
def test_the_static_form_check_refuses(form, source, needle):
    problems = forms.form_problems(source, form)
    assert any(needle in p for p in problems), problems
    with pytest.raises(AuditError):
        ProgramHost(source, form=form)


def test_a_predicate_may_not_read_a_counter():
    source = RULES.replace("return self.at_goal(ctx) and self.closed(ctx)", "return self.seen > 3")
    assert any("reads the counter self.seen" in p for p in forms.form_problems(source, "rules"))


@pytest.mark.parametrize("form, source, needle", [
    ("rules", RULES.replace('"always_true", "go", 4', '"at_goal", "go", 4'), "last rule's predicate"),
    ("bt", BT.replace('Action("go", done_if="at_goal", actions=3)', 'Action("go", done_if="at_goal")'),
     "actions is required"),
    ("bt", BAD_TREE, "only the predefined nodes"),
    ("pddl", PDDL.replace('"cost": 9.0', '"cost": 0'), "each operator is"),
    ("rekep", REKEP.replace('"actions": 3', '"actions": 0'), "is malformed"),
    ("rekep", REKEP.replace('"on_timeout": "END"}', '"on_timeout": "nowhere"}', 1), "is malformed"),
])
def test_the_interpreter_refuses_a_bad_structure_at_load(form, source, needle):
    host = ProgramHost(source, form=form)
    with pytest.raises(ProgramError, match=needle):
        host.new()


def test_structured_forms_are_audited_like_any_program():
    with pytest.raises(AuditError, match="import of 'os'"):
        ProgramHost("import os\n" + RULES, form="rules")


def test_freeform_has_no_form_rules_and_bt_nodes_are_predefined_only_for_bt():
    assert forms.form_problems(FREEFORM, "freeform") == [] and forms.form_problems(BT, "bt") == []
    assert set(forms.predefined("bt")) == {"Sequence", "MemorySequence", "Fallback", "Retry", "Timeout", "Condition",
                                           "Action"}
    assert forms.predefined("rules") == {}


def test_all_six_forms_run_against_real_mock_benchmark_and_action_contract():
    from x_harness.benchmarks import make_benchmark
    from x_harness.harness.evolution import FORM_WRAPPERS
    from x_harness.harness.runner import evaluate

    bench = make_benchmark("mock")
    assert forms.IDLE["steps"] == 1
    assert bench.make_episode("pick_cube", 1000).execute(forms.IDLE)["status"] == "reached"
    for form in forms.FORMS:
        src = FORM_WRAPPERS[form] % ("pick up the red cube and place it on the green pad", 8) if form == "rekep" \
            else FORM_WRAPPERS[form] % 8
        res = evaluate(bench, src, "pick_cube", [1000, 1001], form=form)
        assert res["successes"] == 2, (form, res)


def test_rekep_supports_robomme_none_vlabench_long_instruction_move_both_and_requires_bimanual_arm():
    # RoboMME policy stage with instruction=None and VLABench 350-char instruction
    for instr in (None, "a" * 350):
        src = f'''
STAGES = [
    {{"name": "p", "mode": "policy", "instruction": {instr!r}, "steps": 4, "done": "never", "actions": 2,
      "on_timeout": "END"}},
]
class Program:
    def start(self, instruction, ctx):
        pass
    def update_keypoints(self, ctx):
        return {{}}
    def never(self, tcp, keypoints):
        return False
'''
        host = ProgramHost(src, form="rekep")
        host.call("set_task", "x", World().obs(), None)
        act = host.call("get_action")
        assert act["control"] == "policy" and act["instruction"] == instr and act["steps"] == 4

    # RoboTwin move_both and explicit ProgramError when bimanual cost stage omits "arm"
    bimanual_obs = {
        "tcp": {"left": {"xyz": [0.0, 0.0, 0.1]}, "right": {"xyz": [0.2, 0.0, 0.1]}},
        "controls": ("move", "move_both", "gripper", "hold"),
        "xyz_bounds": ((-1, 1), (-1, 1), (0, 1)),
        "remaining_steps": 20,
    }
    both_src = '''
STAGES = [
    {"name": "both", "mode": "move_both",
     "left": {"target": "t_left", "gripper": -1.0},
     "right": {"target": "t_right", "yaw_deg": 15.0},
     "done": "never", "actions": 2, "on_timeout": "END"},
]
class Program:
    def start(self, instruction, ctx):
        pass
    def update_keypoints(self, ctx):
        return {}
    def t_left(self, tcp, keypoints):
        return [0.1, 0.2, 0.3]
    def t_right(self, tcp, keypoints):
        return [0.4, 0.5, 0.6]
    def never(self, tcp, keypoints):
        return False
'''
    host = ProgramHost(both_src, form="rekep")
    host.call("set_task", "x", bimanual_obs, None)
    act = host.call("get_action")
    assert act["control"] == "move_both"
    assert act["left"] == {"xyz": [0.1, 0.2, 0.3], "gripper": -1.0}
    assert act["right"] == {"xyz": [0.4, 0.5, 0.6], "yaw_deg": 15.0}

    no_arm_src = '''
STAGES = [
    {"name": "bad", "mode": "move", "cost": "cost_fn", "done": "never", "actions": 2, "on_timeout": "END"},
]
class Program:
    def start(self, instruction, ctx):
        pass
    def update_keypoints(self, ctx):
        return {}
    def cost_fn(self, point, keypoints):
        return float(sum(v * v for v in point))
    def never(self, tcp, keypoints):
        return False
'''
    host = ProgramHost(no_arm_src, form="rekep")
    host.call("set_task", "x", bimanual_obs, None)
    with pytest.raises(ProgramError, match="needs 'arm'"):
        host.call("get_action")

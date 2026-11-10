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

"""e5-X interpreters (avo_vla/representations/{coro,tr,bt,pddl,rekep}_tracker.py and bt.py) and their static check
avo_vla/evolution/structure_check.py, against the semantics registered in the benchmark evaluation protocol (e5 entry, 2026-10-02 16:18)."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "avo_vla/evolution"))

import synthesize_trackers as st  # noqa: E402
from structure_check import structure_findings  # noqa: E402
from avo_vla.evolution.code_verifier import CodeVerifier  # noqa: E402
from avo_vla.evolution.packages import load_module, write_package  # noqa: E402

TEXTS = ROOT / "avo_vla/representations"
CONFIG = ROOT / "avo_vla/config/policy_symbolic_grounded_e2a.json"
STRUCTURES = ("coro", "tr", "bt", "pddl", "rekep")
# Test kinematics: robot_state = [x, y, z, gripper, f4, f5, f6, f7]; the flags drive the test programs.
FAKE_KINEMATICS = '''import numpy as np


def eef_position(state):
    return np.asarray(state, dtype=float)[:3]


def gripper_opening(state):
    return float(state[3])
'''
IMPORT = "from avo_vla.modules.base_tracker import ExecutionAction\n"
ACT = '''

def act(name):
    return ExecutionAction(subgoal_prompt=name, step_budget=16, language_mode="symbolic")
'''
CTX_METHODS = "".join(f'''
    def f{i}(self, ctx):
        return ctx["robot_state"][{i}] > 0
''' for i in (4, 5, 6, 7)) + "".join(f'''
    def {a}(self, ctx):
        return act("{a}")
''' for a in "abcd")
K = [[100.0, 0.0, 128.0], [0.0, 100.0, 128.0], [0.0, 0.0, 1.0]]
E = [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0]]
CAM = {"front_image": np.zeros((256, 256, 3), np.uint8), "front_depth": np.zeros((256, 256, 1), np.int16),
       "front_camera_intrinsic": np.array(K), "front_camera_extrinsic": np.array(E)}


def state(*flags):
    s = np.array([0.0, 0.0, 0.3, 0.04, 0.0, 0.0, 0.0, 0.0])
    s[list(flags)] = 1.0
    return s


def package(tmp_path, structure, program, kinematics=FAKE_KINEMATICS):
    files = {"tracker.py": (TEXTS / f"{structure}_tracker.py").read_text(), "program.py": program,
             "kinematics.py": kinematics, "camera.py": st.CAMERA.read_text()}
    if structure == "bt":
        files["bt.py"] = (TEXTS / "bt.py").read_text()
    return write_package(tmp_path / f"{structure}{len(list(tmp_path.iterdir()))}", files)


def make(tmp_path, structure, program):
    return load_module(package(tmp_path, structure, program)).WorkingMemoryTracker()


def run(tmp_path, structure, program, steps, obs=None):
    """set_task with the first flags, then get_action / update_step over the flag sets; (tracker, actions)."""
    t = make(tmp_path, structure, program)
    t.set_task("do the task", initial_obs={"robot_state": state(*steps[0]), **(obs or {})})
    actions = []
    for i, flags in enumerate(steps):
        if i:
            t.update_step(i, None, {"robot_state": state(*flags), **(obs or {})})
        actions.append(t.get_action())
        actions[-1].validate()
    return t, actions


def subgoals(actions):
    return [a.subgoal_prompt for a in actions]


# --- programs --------------------------------------------------------------------------------------------------

RULES = [("done", "f4", "a", 1), ("lift", "f5", "b", 2), ("grasp", "f6", "c", 3), ("approach", "always_true", "d", 2)]


def tr_program(rules=RULES, body=""):
    return IMPORT + ACT + f"\nRULES = {rules!r}\n" + '''

class Program:
    def start(self, task_goal, ctx):
        self.timeouts = []

    def update_beliefs(self, ctx):
        pass

    def on_rule_timeout(self, name, ctx):
        self.timeouts.append(name)
''' + CTX_METHODS + body


def bt_program(tree, body="", imports="Action, Condition, Fallback, MemorySequence, Retry, Sequence, Timeout"):
    return IMPORT + f"\nfrom .bt import {imports}\n" + ACT + f"\nTREE = {tree}\n" + '''

class Program:
    def start(self, task_goal, ctx):
        pass

    def observe(self, ctx):
        pass
''' + CTX_METHODS + body


OPERATORS = [{"name": "grasp", "pre": [], "add": ["holding"], "del": [], "cost": 1, "act": "a", "max_chunks": 2},
             {"name": "lift", "pre": ["holding"], "add": ["lifted"], "del": [], "cost": 1, "act": "b", "max_chunks": 2},
             {"name": "push_up", "pre": [], "add": ["lifted"], "del": [], "cost": 5, "act": "c", "max_chunks": 3}]
PREDICATES = '''        s = ctx["robot_state"]
        return [name for name, i in (("holding", 4), ("lifted", 5)) if s[i] > 0]
'''


def pddl_program(goal=("lifted",), operators=OPERATORS, predicates=PREDICATES, body=""):
    return IMPORT + ACT + f"\nGOAL = {list(goal)!r}\nOPERATORS = {operators!r}\n" + '''

class Program:
    def start(self, task_goal, ctx):
        self.stalled = []

    def observe(self, ctx):
        pass

    def on_operator_stalled(self, name, ctx):
        self.stalled.append(name)

    def get_predicates(self, ctx):
''' + predicates + CTX_METHODS + body


STAGES = [{"name": "approach", "mode": "primitive_move", "cost": "approach_cost", "done": "f4", "chunks": 2,
           "on_timeout": "approach", "step_budget": 40, "gripper": 1.0},
          {"name": "grasp", "mode": "vla_grounded", "target": "cube_point", "done": "f5", "fail": "f6",
           "on_fail": "approach", "chunks": 3, "on_timeout": "approach", "subgoal": "pick up the cube at {point}"},
          {"name": "press", "mode": "primitive_press", "target": "button_point", "done": "f7", "chunks": 2,
           "on_timeout": "grasp", "step_budget": 30, "yaw": 0.5}]
COST = "float(np.sum((p - kp['cube'] - [0.012, 0.0, 0.04]) ** 2))"


def rekep_program(stages=STAGES, cost=COST, cube="[0.1, 0.0, 0.05]", body=""):
    return "import numpy as np\n" + f"\nSTAGES = {stages!r}\n" + '''

class Program:
    def start(self, task_goal, ctx):
        self.calls = 0

    def update_keypoints(self, ctx):
        self.calls += 1
        self.flags = ctx["robot_state"][4:8]
        return {"cube": CUBE, "button": [0.0, 0.2, 0.05]}

    def approach_cost(self, p, kp):
        return COST

    def cube_point(self, ee, kp):
        return kp["cube"]

    def button_point(self, ee, kp):
        return kp["button"]
'''.replace("CUBE", cube).replace("COST", cost) + "".join(f'''
    def f{i}(self, ee, grip, kp):
        return self.flags[{i - 4}] > 0
''' for i in (4, 5, 6, 7)) + body


CORO = IMPORT + '''

class Program:
    def __init__(self, task_goal, ctx):
        self.goal = task_goal
        self.seen = []

    def run(self, ctx):
        ctx = yield ExecutionAction(subgoal_prompt="reach", step_budget=16, language_mode="symbolic")
        self.seen.append(float(ctx["robot_state"][4]))
        for _ in range(3):
            if ctx["robot_state"][4] > 0:
                break
            ctx = yield ExecutionAction(control="move", gripper=-1.0, step_budget=6, language_mode="symbolic")
        yield ExecutionAction(subgoal_prompt="lift", step_budget=16, language_mode="symbolic")
'''
BT_TREE = ('Fallback(Condition("f4"), Sequence(Retry(Action("a", done_if="f5", fail_if="f6", chunks=2), 2), '
           'Timeout(Action("b", done_if="f7", chunks=5), 3)))')
VALID = {"coro": CORO, "tr": tr_program(), "bt": bt_program(BT_TREE), "pddl": pddl_program(), "rekep": rekep_program()}


# --- Coro ------------------------------------------------------------------------------------------------------

def test_coro_sends_the_new_ctx_and_idles_after_the_generator_returns(tmp_path):
    t, actions = run(tmp_path, "coro", CORO, [()])
    assert subgoals(actions) == ["reach"] and "suspended at program.py line" in t.get_context_summary()
    t, actions = run(tmp_path, "coro", CORO, [(), (), (4,), (), ()])
    assert subgoals(actions) == ["reach", None, "lift", None, None]
    assert actions[1].control == "move" and actions[1].gripper == -1.0 and actions[3].control == "policy"
    assert t.program.seen == [0.0] and t.get_context_summary() == "run() finished; 3 actions yielded"


def test_coro_rejects_a_non_generator_run_and_non_action_yields(tmp_path):
    t = make(tmp_path, "coro", CORO.replace("    def run(self, ctx):", "    def run(self, ctx):\n        return []\n"
                                            "\n    def unused(self, ctx):"))
    with pytest.raises(ValueError, match="generator"):
        t.set_task("g", initial_obs={"robot_state": state()})
    t = make(tmp_path, "coro", CORO.replace('ExecutionAction(subgoal_prompt="reach", step_budget=16, '
                                            'language_mode="symbolic")', '"reach"'))
    t.set_task("g", initial_obs={"robot_state": state()})
    with pytest.raises(ValueError, match="ExecutionAction"):
        t.get_action()


# --- TR --------------------------------------------------------------------------------------------------------

def test_tr_first_applicable_rule_wins(tmp_path):
    t, actions = run(tmp_path, "tr", tr_program(), [(6,), (5, 6), (4, 5, 6)])
    assert subgoals(actions) == ["c", "b", "a"]
    assert t.get_context_summary() == "rule done (1 in a row); 0 rule timeouts"


def test_tr_timeout_calls_the_hook_and_falls_through(tmp_path):
    t, actions = run(tmp_path, "tr", tr_program(), [(6,)] * 5)
    assert subgoals(actions) == ["c", "c", "c", "d", "c"] and t.program.timeouts == ["grasp"]


def test_tr_last_rule_still_executes_after_its_timeout(tmp_path):
    t, actions = run(tmp_path, "tr", tr_program(), [()] * 5)
    assert subgoals(actions) == ["d"] * 5 and t.program.timeouts == ["approach", "approach"] and t.timeouts == 2


@pytest.mark.parametrize("rules", [RULES[:-1], [("x", "f4", "start", 1)] + RULES[-1:], [("x", "f4", "a", 0)] + RULES[-1:],
                                   [("x", "f4", "a", 1), ("x", "always_true", "d", 1)], [("x", "nope", "a", 1)] + RULES[-1:],
                                   [], [["x", "always_true", "d", 1]]])
def test_tr_rejects_malformed_rules(tmp_path, rules):
    with pytest.raises(ValueError):
        make(tmp_path, "tr", tr_program(rules))


# --- BT --------------------------------------------------------------------------------------------------------

def test_bt_sequence_is_preemptive_and_memory_sequence_resumes(tmp_path):
    children = 'Action("a", done_if="f4", chunks=9), Action("b", done_if="f5", chunks=9)'
    _, actions = run(tmp_path, "bt", bt_program(f"Sequence({children})"), [(), (4,), ()])
    assert subgoals(actions) == ["a", "b", "a"]
    _, actions = run(tmp_path, "bt", bt_program(f"MemorySequence({children})"), [(), (4,), ()])
    assert subgoals(actions) == ["a", "b", "b"]


def test_bt_root_end_without_an_action_idles(tmp_path):
    t, actions = run(tmp_path, "bt", bt_program('Fallback(Condition("f4"), Action("a", done_if="f5", chunks=9))'),
                     [(), (4,), (5,)])
    assert subgoals(actions) == ["a", None, None] and actions[1].control == "policy"
    assert t.get_context_summary() == "tick 3: root SUCCESS; 2 actionless root ends; 0 timeouts"


def test_bt_action_chunks_fail_and_retry_reticks_in_the_same_tick(tmp_path):
    t, actions = run(tmp_path, "bt", bt_program('Retry(Action("a", done_if="f4", chunks=2), 2)'), [()] * 6)
    assert subgoals(actions) == ["a", "a", "a", "a", None, "a"] and t.timeouts == 2 and t.root == "RUNNING"


def test_bt_timeout_fails_after_consecutive_running_ticks(tmp_path):
    t, actions = run(tmp_path, "bt", bt_program('Timeout(Action("a", done_if="f4", chunks=9), 2)'), [()] * 4)
    assert subgoals(actions) == ["a", "a", None, "a"] and t.timeouts == 1


def test_bt_counter_restarts_when_a_node_was_not_ticked(tmp_path):
    tree = 'Fallback(Sequence(Condition("f4"), Action("a", done_if="f6", chunks=2)), Action("b", done_if="f7", chunks=9))'
    _, actions = run(tmp_path, "bt", bt_program(tree), [(4,), (), (4,), (4,), (4,)])
    assert subgoals(actions) == ["a", "b", "a", "a", "b"]


def test_bt_fail_if_fails_and_done_if_wins(tmp_path):
    tree = 'Fallback(Action("a", done_if="f4", fail_if="f5", chunks=9), Action("b", done_if="f6", chunks=9))'
    _, actions = run(tmp_path, "bt", bt_program(tree), [(), (5,), (4, 5)])
    assert subgoals(actions) == ["a", "b", None]


@pytest.mark.parametrize("tree", ['Retry(Action("a", done_if="f4", chunks=2), 0)', 'Action("a", done_if="f4")',
                                  'Condition("start")', "Sequence()", 'Action("a", done_if="nope", chunks=1)', "3",
                                  'Timeout(Condition("f4"), 1.5)', 'Action("a", done_if="f4", fail_if="observe", chunks=1)'])
def test_bt_rejects_malformed_trees(tmp_path, tree):
    with pytest.raises(ValueError):
        make(tmp_path, "bt", bt_program(tree))


# --- PDDL ------------------------------------------------------------------------------------------------------

def test_pddl_runs_the_first_operator_of_a_cheapest_plan(tmp_path):
    t, actions = run(tmp_path, "pddl", pddl_program(), [(), (4,), (4, 5)])
    assert subgoals(actions) == ["a", "b", None] and t.noplan == 0


def test_pddl_stalled_operator_is_penalized_until_the_state_changes(tmp_path):
    t, actions = run(tmp_path, "pddl", pddl_program(), [()] * 6)
    assert subgoals(actions) == ["a", "a", "c", "c", "c", "a"]
    assert t.program.stalled == ["grasp", "push_up"] and t.stalls == 2 and t.penalty == {"grasp": 100.0, "push_up": 100.0}
    t, actions = run(tmp_path, "pddl", pddl_program(), [(), (), (), (4,), ()])
    assert subgoals(actions) == ["a", "a", "c", "b", "a"] and t.penalty == {}


def test_pddl_hook_that_changes_the_state_avoids_the_penalty(tmp_path):
    program = pddl_program(predicates='        return ["holding"] if self.stalled else []\n')
    t, actions = run(tmp_path, "pddl", program, [()] * 3)
    assert subgoals(actions) == ["a", "a", "b"] and t.penalty == {} and t.stalls == 1


def test_pddl_unreachable_goal_idles_and_is_counted(tmp_path):
    t, actions = run(tmp_path, "pddl", pddl_program(goal=("lifted", "never")), [()])
    assert subgoals(actions) == [None] and "1 steps without a plan" in t.get_context_summary()


@pytest.mark.parametrize("change", [{"cost": 0}, {"act": "start"}, {"act": "nope"}, {"max_chunks": 0}, {"name": "lift"},
                                    {"pre": "holding"}, {"extra": 1}])
def test_pddl_rejects_malformed_operators(tmp_path, change):
    with pytest.raises(ValueError):
        make(tmp_path, "pddl", pddl_program(operators=[{**OPERATORS[0], **change}] + OPERATORS[1:]))


def test_pddl_rejects_an_empty_goal(tmp_path):
    with pytest.raises(ValueError):
        make(tmp_path, "pddl", pddl_program(goal=()))


# --- ReKep -----------------------------------------------------------------------------------------------------

def test_rekep_stages_move_on_done_fail_and_timeout(tmp_path):
    steps = [(), (), (), (4,), (6,), (4,), (4, 5), (4, 5), (4, 5), (7,)]
    t, actions = run(tmp_path, "rekep", rekep_program(), steps, obs=CAM)
    for i in (0, 1, 2, 4):
        assert actions[i].control == "move" and actions[i].step_budget == 40 and actions[i].gripper == 1.0
        assert actions[i].target == pytest.approx([0.11, 0.0, 0.09], abs=1e-9)
    for i in (3, 5):
        assert actions[i].subgoal_prompt == "pick up the cube at <128, 139>" and actions[i].control == "policy"
    for i in (6, 7, 8):
        assert actions[i].control == "press" and actions[i].target == [0.0, 0.2, 0.05] and actions[i].yaw == 0.5
    assert actions[9].subgoal_prompt is None and actions[9].control == "policy" and t.program.calls == 10
    assert t.get_context_summary() == ("stage END (0 actions in it); path approach > grasp > approach > grasp > press > "
                                       "grasp > press > END; transitions {'done': 5, 'fail': 1, 'timeout': 2}")


def test_rekep_vla_grounded_stage_idles_without_camera_fields(tmp_path):
    t, actions = run(tmp_path, "rekep", rekep_program(), [(4,)])
    assert subgoals(actions) == [None] and t.get_context_summary().startswith("stage grasp (0 actions in it)")


def test_rekep_projected_point_is_clipped_to_the_image(tmp_path):
    _, actions = run(tmp_path, "rekep", rekep_program(cube="[5.0, -5.0, 0.05]"), [(4,)], obs=CAM)
    assert actions[0].subgoal_prompt == "pick up the cube at <255, 255>"


@pytest.mark.parametrize("cost,cube,flags", [("np.inf", "[0.1, 0.0, 0.05]", ()), ("np.nan", "[0.1, 0.0, 0.05]", ()),
                                             (COST, "[np.nan, 0.0, 0.05]", (4,))])
def test_rekep_rejects_non_finite_points(tmp_path, cost, cube, flags):
    with pytest.raises(ValueError):
        run(tmp_path, "rekep", rekep_program(cost=cost, cube=cube), [flags], obs=CAM)


@pytest.mark.parametrize("change", [{"target": "cube_point"}, {"on_timeout": "nowhere"}, {"chunks": 0},
                                    {"mode": "fly"}, {"step_budget": None}, {"step_budget": 301}, {"gripper": 2.0},
                                    {"fail": "f6"}, {"done": "update_keypoints"}, {"subgoal": "go"}, {"name": "grasp"}])
def test_rekep_rejects_malformed_stages(tmp_path, change):
    stage = {k: v for k, v in {**STAGES[0], **change}.items() if v is not None}
    with pytest.raises(ValueError):
        make(tmp_path, "rekep", rekep_program(stages=[stage] + STAGES[1:]))


# --- structure check -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("structure", STRUCTURES)
def test_valid_programs_pass_the_structure_check(structure):
    assert structure_findings(VALID[structure], structure) == []


def test_bt_aliases_are_resolved():
    program = bt_program('A("a", done_if="f4", chunks=1)', imports="Action as A")
    assert structure_findings(program, "bt") == []


HELPER = '''
    def helper(self, ctx):
        self.cache = 1
        return True
'''
COUNTER = '''
    def tick(self, ctx):
        self.n += 1
'''


@pytest.mark.parametrize("structure,program,message", [
    ("tr", tr_program() + "\nRULES = RULES\n", "RULES must be bound exactly once"),
    ("tr", tr_program(body="\n    def size(self, ctx):\n        return len(RULES)\n"), "RULES must be bound exactly once"),
    ("tr", tr_program().replace("RULES = [", "N = 2\nRULES = [(\"x\", \"f4\", \"a\", N), "), "RULES must be a literal"),
    ("tr", tr_program([("x", "nope", "a", 1)] + RULES), "predicate 'nope' must be a method defined in Program"),
    ("tr", tr_program([("x", "f4", "start", 1)] + RULES), "act 'start' must be a method defined in Program"),
    ("tr", tr_program().replace('return ctx["robot_state"][4] > 0', "self.seen = 1\n        return True"),
     "predicate 'f4' assigns self.seen"),
    ("tr", tr_program(body=HELPER).replace('return ctx["robot_state"][4] > 0', "return self.helper(ctx)"),
     "predicate 'f4' assigns self.cache (in helper)"),
    ("tr", tr_program(body=COUNTER).replace('return ctx["robot_state"][4] > 0', "return self.n > 2"),
     "predicate 'f4' reads the counter self.n"),
    ("tr", tr_program().replace("def update_beliefs", "def update_belief"), "Program must define update_beliefs"),
    ("bt", bt_program('Sequence([Action("a", done_if="f4", chunks=1)])'), "children are positional"),
    ("bt", bt_program('make("a")'), "TREE may call only the bt.py constructors"),
    ("bt", bt_program("Sequence(X)"), "TREE may contain only bt.py constructor calls and literals"),
    ("bt", bt_program('Action("a", done_if="f4", chunks=1)') + "\nAction = None\n", "must not define or rebind Action"),
    ("bt", bt_program('Action("a", done_if="f4", chunks=1)', body="\n\ndef Condition(p):\n    return p\n"),
     "must not define or rebind Condition"),
    ("bt", bt_program('Condition("nope")'), "predicate 'nope' must be a method defined in Program"),
    ("bt", bt_program('Action("observe", done_if="f4", chunks=1)'), "act 'observe' must be a method defined in Program"),
    ("bt", bt_program('Action("a", "f4", "f5", 1)').replace('return ctx["robot_state"][5] > 0', "self.x = 1"),
     "predicate 'f5' assigns self.x"),
    ("bt", bt_program('Action(*["a"])'), "no *args or **kwargs in TREE"),
    ("pddl", pddl_program(predicates="        self.last = 1\n        return []\n"), "predicate 'get_predicates' assigns self.last"),
    ("pddl", pddl_program(operators=[{**OPERATORS[0], "act": "nope"}]), "act 'nope' must be a method defined in Program"),
    ("pddl", pddl_program().replace("GOAL = ['lifted']", "GOAL = list(['lifted'])"), "GOAL must be a literal"),
    ("rekep", rekep_program(body="\n    def bad(self, p, kp):\n        self.best = p\n        return 0.0\n")
     .replace("'cost': 'approach_cost'", "'cost': 'bad'"), "predicate 'bad' assigns self.best"),
    ("rekep", rekep_program().replace("return self.flags[0] > 0", "return self.calls > 3"),
     "predicate 'f4' reads the counter self.calls"),
    ("rekep", rekep_program().replace("'done': 'f7'", "'done': 'start'"), "predicate 'start' must be a method"),
    ("coro", CORO.replace("ctx = yield ", "ctx = ").replace("            ctx = yield", "            ctx =")
     .replace("        yield ExecutionAction", "        return ExecutionAction"), "must be a generator function"),
    ("coro", CORO.replace("    def run(self, ctx):\n", "    def run(self, ctx):\n        def inner():\n            yield 1\n"
                          "        return inner()\n\n    def old(self, ctx):\n"), "must be a generator function"),
    ("coro", CORO.replace("def __init__", "def setup"), "Program must define __init__"),
    ("coro", CORO.replace("class Program", "class Prog"), "define class Program once"),
    ("tr", "RULES = [", "syntax error"),
])
def test_structure_check_reports_violations(structure, program, message):
    findings = structure_findings(program, structure)
    assert any(message in f for f in findings), findings


def test_coro_may_assign_self_anywhere():
    assert structure_findings(CORO.replace("self.seen.append(", "self.last = 0\n        self.seen.append("), "coro") == []


def test_structure_check_cli(tmp_path):
    good, bad = tmp_path / "good.py", tmp_path / "bad.py"
    good.write_text(VALID["pddl"])
    bad.write_text(VALID["pddl"] + "\nGOAL = []\n")
    script = ROOT / "avo_vla/evolution/structure_check.py"
    ok = subprocess.run([sys.executable, str(script), "--structure", "pddl", str(good)], capture_output=True, text=True)
    fail = subprocess.run([sys.executable, str(script), "--structure", "pddl", str(good), str(bad)],
                          capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip().endswith("ok")
    assert fail.returncode == 1 and "GOAL must be bound exactly once" in fail.stdout


# --- preflight -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("structure", STRUCTURES)
def test_interpreters_pass_the_preflight_with_the_real_kinematics(tmp_path, structure):
    entry = package(tmp_path, structure, VALID[structure], kinematics=st.kinematics_source("PickXtimes"))
    assert CodeVerifier.verify_package(entry, st.capabilities(CONFIG)) == (True, None)


@pytest.mark.parametrize("name", ["coro_tracker.py", "tr_tracker.py", "bt_tracker.py", "pddl_tracker.py",
                                  "rekep_tracker.py", "bt.py"])
def test_interpreter_sources_are_short(name):
    lines = (TEXTS / name).read_text().splitlines()
    while lines and (lines[0].startswith("#") or not lines[0].strip()):
        lines.pop(0)
    assert len(lines) < 120 and max(len(line) for line in lines) <= 120


# --- synthesis (synthesize_trackers.py --structure) --------------------------------------------------------------

DIGEST = [{"episode": "episode_0", "difficulty": "easy", "fail_recover_mode": None, "demo_video_steps": 0,
           "execution_steps": 10, "completed": True,
           "segments": [{"grounded": "press the button at <70, 80>", "start": 0, "end": 9, "xyz_start": [0, 0, 0.1],
                         "xyz_end": [0, 0, 0.02], "min_z": 0.02, "gripper_start": 0.08, "gripper_end": 0.08}]}]
FM_SERVER = {"detector": "test-detector", "default_threshold": 0.1, "max_detections": 10, "default_stride": 4}


def e2a_request(**kw):
    return st.build_request("BinFill", DIGEST, ["put one red cube into the bin"], "fm-probe", FM_SERVER, primitives=True, **kw)


@pytest.mark.parametrize("structure", STRUCTURES)
def test_block_embeds_the_interpreter_and_keeps_literal_braces(structure):
    block = st.x_block(structure)
    source = (TEXTS / f"{structure}_tracker.py").read_text().strip()
    assert block.count(source) == 1 and block.startswith("Program structure.")
    rest = block.replace(source, "").replace((TEXTS / "bt.py").read_text().strip(), "")
    assert not st.X_FIELD.search(rest) and "{init}" not in rest and "{timing}" not in rest
    assert ((TEXTS / "bt.py").read_text().strip() in block) == (structure == "bt")
    assert block.count("{point}") == st.X_BLOCKS[structure].count("{point}") + source.count("{point}")
    assert st.X_INIT[structure][1] in block


@pytest.mark.parametrize("structure", STRUCTURES)
def test_structure_request_is_the_e2a_request_plus_the_block_and_the_edits(structure):
    base, text = e2a_request(), e2a_request(structure=structure)
    block = st.x_block(structure)
    assert text.count(st.prim_tools() + "\n\n" + block) == 1
    undone = text.replace("\n\n" + block, "", 1)
    for old, new in st.x_edits(structure):
        assert undone.count(new) == 1 and base.count(old) == 1
        undone = undone.replace(new, old)
    assert undone == base
    assert len(st.x_edits(structure)) == 1 + (structure == "bt")
    assert ("makes a new Program(task_goal, init_ctx) in every set_task" in text) == (structure == "coro")


def test_structure_hashes_differ_and_requests_without_the_flag_are_unchanged():
    assert len({st.x_sha256(s) for s in STRUCTURES}) == 5 and st.x_sha256("tr") == st.x_sha256("tr")
    assert e2a_request(structure=None) == e2a_request()


@pytest.mark.parametrize("kw", [{"guard": True}, {"e4": "N"}])
def test_structure_refuses_guard_and_e4(kw):
    with pytest.raises(AssertionError):
        e2a_request(structure="tr", **kw)


def test_structure_refuses_a_request_without_primitives():
    with pytest.raises(AssertionError):
        st.build_request("BinFill", DIGEST, ["g"], "fm-probe", FM_SERVER, structure="tr")


@pytest.mark.parametrize("structure", STRUCTURES)
def test_structure_package_last_line_and_filename(structure):
    files = st.package_files("BinFill", "X = 1\n", "fm-probe", structure=structure)
    assert set(files) == {"program.py", "tracker.py", "kinematics.py", "camera.py"} | ({"bt.py"} if structure == "bt" else set())
    assert files["tracker.py"] == (TEXTS / f"{structure}_tracker.py").read_text() and files["program.py"] == "X = 1\n"
    asked = st.last_line("probe result\n" + st.LAST_LINE, SimpleNamespace(e4="", structure=structure))
    assert asked == "probe result\n" + st.GRAPH_LAST_LINE
    assert st.last_line("r\n" + st.LAST_LINE, SimpleNamespace(e4="")) == "r\n" + st.LAST_LINE
    assert set(st.package_files("BinFill", "X", "fm-probe")) == {"tracker.py", "kinematics.py", "camera.py"}


def test_run_checks_reports_the_structure_check_before_the_preflight(tmp_path):
    entry = package(tmp_path, "pddl", VALID["pddl"] + "\nGOAL = []\n", kinematics=st.kinematics_source("BinFill"))
    error, replay = st.run_checks(entry, "BinFill", st.capabilities(CONFIG), ["g"], [0], structure="pddl")
    assert error.startswith("Structure check of program.py:\n") and "GOAL must be bound exactly once" in error
    assert replay is None


@pytest.mark.parametrize("structure", STRUCTURES)
def test_review_passes_the_interpreters_and_flags_changed_ones(structure):
    import review_trackers as rt
    files = st.package_files("BinFill", VALID[structure], "fm-probe", structure=structure)
    sources = {k: v for k, v in files.items() if k not in ("kinematics.py", "camera.py")}
    assert all(rt.static_findings(s, primitives=True) == [] for s in sources.values())
    assert rt.structure_review(sources, structure) == []
    changed = rt.structure_review({**sources, "tracker.py": sources["tracker.py"] + "\n"}, structure)
    assert changed == [f"tracker.py differs from avo_vla/representations/{structure}_tracker.py"]
    broken = rt.structure_review({**sources, "program.py": "x = 1\n"}, structure)
    assert broken and all(f.startswith("program.py structure: ") for f in broken)


@pytest.mark.parametrize("flags,message", [(["--structure", "tr"], "--structure goes with --primitives"),
                                           (["--primitives", "--structure", "tr", "--fsm_norm"], "does not go with the e4"),
                                           (["--primitives", "--structure", "tr", "--guard"], "does not go with the e4")])
def test_cli_refuses_bad_structure_flags(flags, message):
    out = subprocess.run([sys.executable, str(ROOT / "scripts/synthesize_trackers.py"), "--digest", "none.json", "--out_dir",
                          "none", "--variant", "fm-probe", "--fm_url", "http://localhost:1", *flags],
                         capture_output=True, text=True)
    assert out.returncode == 2 and message in out.stderr

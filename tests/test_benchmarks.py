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
"""The benchmark interface: specs and registry, the shared action check, the mock benchmark, the simulator adapter
(with a stand-in simulator package), the facts texts, the template, and the two benchmarks that cannot start here."""
import importlib
import sys
import textwrap

import numpy as np
import pytest

from x_harness.benchmarks import (BUILT_IN, STATUS_ADAPTER, STATUS_REPLAY, STATUS_SPEC, STATUS_VERIFIED, ActionContract,
                                  BenchmarkSpec, check_requirements, get_spec, list_specs, make_benchmark,
                                  register_benchmark)
from x_harness.benchmarks import base as B
from x_harness.benchmarks.sim import SimBenchmark, describe_from_facts
from x_harness.core.errors import InfrastructureError, ProgramError, SplitViolation
from x_harness.policies import POLICY_CATALOG

SIMS = ("libero", "maniskill", "robocasa", "robomme", "robotwin", "simpler", "vlabench")


# ---------------------------------------------------------------- specs and registry
def test_every_built_in_benchmark_has_an_honest_spec():
    specs = {s.name: s for s in list_specs()}
    assert tuple(specs) == BUILT_IN and len(specs) == 10
    assert specs["mock"].status == STATUS_VERIFIED and specs["robodojo"].status == STATUS_SPEC
    assert specs["real_yam"].status == STATUS_REPLAY and all(specs[n].status == STATUS_ADAPTER for n in SIMS)
    assert sum(s.paper_tasks for s in specs.values()) == 267                 # the paper's task count
    assert {n: specs[n].paper_tasks for n in SIMS + ("robodojo",)} == {
        "libero": 40, "maniskill": 14, "robocasa": 50, "robomme": 16, "robotwin": 50, "simpler": 6, "vlabench": 49,
        "robodojo": 42}
    keys = {p.key for p in POLICY_CATALOG}
    for spec in specs.values():
        assert not set(spec.train_seeds) & set(spec.test_seeds), spec.name
        assert set(spec.policies) <= keys, spec.name
    assert specs["maniskill"].policies == () and "policy" not in specs["maniskill"].controls


@pytest.mark.parametrize("name", BUILT_IN)
def test_example_tasks_exist_and_task_tables_import_without_a_simulator(name):
    spec = get_spec(name)
    tasks = importlib.import_module(f"x_harness.benchmarks.{name}.tasks").TASKS
    assert set(spec.example_tasks) <= set(tasks) and spec.shipped_tasks == len(tasks)
    importlib.import_module(f"x_harness.benchmarks.{name}.contract")
    if name in SIMS:
        assert all("robot" in t and "instruction" in t for t in tasks.values())
        assert make_benchmark(name).tasks() == list(tasks)


def test_requirements_are_checked_without_importing_anything():
    assert check_requirements("mock") == {"name": "mock", "status": STATUS_VERIFIED, "ok": True, "missing": [],
                                          "setup": "Nothing to install."}
    libero = check_requirements("libero")
    assert not libero["ok"] and "libero" in libero["missing"] and "LIBERO" in libero["setup"]
    assert not check_requirements("robodojo")["ok"]                          # a specification never runs
    assert "libero.libero" not in sys.modules
    with pytest.raises(KeyError, match="no benchmark 'nope'"):
        get_spec("nope")
    with pytest.raises(KeyError, match="no benchmark 'nope'"):
        make_benchmark("nope")
    with pytest.raises(ValueError, match="status must be one of"):
        BenchmarkSpec("x", "X", "r", "e", (), "d", (), (), (), 0, 0, "works on my machine")


# ---------------------------------------------------------------- the shared action check
def test_action_contract_options():
    plain = ActionContract({"arm": ("move", "policy", "hold", "done")}, ((0, 1), (0, 1), (0, 1)),
                           max_policy_steps=9, policy_instruction_max=20, max_hold_steps=4)
    assert plain.validate({"control": "move", "xyz": [0.5, 1, 0], "yaw_deg": 10}, "arm") == {
        "control": "move", "note": "", "xyz": [0.5, 1.0, 0.0], "yaw_deg": 10.0}
    for bad, match in (({"control": "move", "xyz": [2, 0, 0]}, "x=2.000 is outside"),
                       ({"control": "hold", "steps": 5}, r"int steps in \[1, 4\]"),
                       ({"control": "policy", "instruction": "x" * 21, "steps": 1}, "1 to 20 characters"),
                       ({"control": "policy", "instruction": None, "steps": 1}, "instruction string"),
                       ({"control": "pick", "xyz": [0, 0, 0]}, "control must be one of"),
                       ({"control": "move", "xyz": [0, 0, 0], "arm": "left"}, "does not take"),
                       ("move", "expected a dict")):
        with pytest.raises(ProgramError, match=match):
            plain.validate(bad, "arm")
    optional = ActionContract({"arm": ("policy",)}, ((0, 1),) * 3, instruction_optional=True)
    assert optional.validate({"control": "policy", "instruction": None, "steps": 3}, "arm")["instruction"] is None
    two = ActionContract({"pair": ("move", "move_both", "done")}, ((0, 1),) * 3, two_arm=True)
    assert two.validate({"control": "move", "arm": "left", "xyz": [0, 0, 0]}, "pair")["arm"] == "left"
    both = two.validate({"control": "move_both", "left": {"xyz": [0, 0, 0]}, "right": {"xyz": [1, 1, 1],
                                                                                         "gripper": -1}}, "pair")
    assert both["right"] == {"xyz": [1.0, 1.0, 1.0], "gripper": -1.0}
    with pytest.raises(ProgramError, match=r"move needs \['arm'\]"):
        two.validate({"control": "move", "xyz": [0, 0, 0]}, "pair")
    with pytest.raises(ProgramError, match="move_both right xyz x=3.000 is outside"):
        two.validate({"control": "move_both", "left": {"xyz": [0, 0, 0]}, "right": {"xyz": [3, 0, 0]}}, "pair")
    per_robot = ActionContract({"a": ("move",), "b": ("move",)}, {"a": ((0, 1),) * 3, "b": ((5, 6),) * 3})
    assert per_robot.validate({"control": "move", "xyz": [5.5, 5.5, 5.5]}, "b")["xyz"] == [5.5, 5.5, 5.5]
    with pytest.raises(ProgramError, match="outside"):
        per_robot.validate({"control": "move", "xyz": [5.5, 5.5, 5.5]}, "a")


def test_simpler_bounds_follow_the_robot_and_libero_condition_is_an_argument(monkeypatch):
    from x_harness.benchmarks.libero import tasks as libero
    from x_harness.benchmarks.simpler import contract as simpler
    from x_harness.benchmarks.simpler import perception
    google = {"control": "move", "xyz": [0.6, 0.0, 0.85]}
    assert simpler.validate_action(google, "google_robot_static")["xyz"] == [0.6, 0.0, 0.85]
    with pytest.raises(ProgramError, match="xyz x=0.600 is outside"):
        simpler.validate_action(google, "widowx")
    assert perception.FAMILY_MIN_Z == {"bridge": -0.15, "google": 0.45}
    for name in ("LIBERO_COND", "LB_COND", "SIM_UNIT", "VB_UNIT"):           # no module reads these any more
        monkeypatch.setenv(name, "nonsense")
    for module in ("libero.tasks", "simpler.tasks", "vlabench.tasks"):
        importlib.reload(importlib.import_module(f"x_harness.benchmarks.{module}"))
    assert libero.tasks_for("task")["libero_goal_t8"]["instruction"] == "put the wine bottle on the plate"
    assert libero.tasks_for("swap") == libero.TASKS == libero.tasks_for("std")
    with pytest.raises(ValueError, match="condition must be one of"):
        libero.tasks_for("other")
    assert len(importlib.import_module("x_harness.benchmarks.vlabench.tasks").TASKS) == 50


@pytest.mark.parametrize("focal", [100.0, 10000.0])
def test_scene_graph_yaw_is_stable_when_the_principal_variances_tie(focal):
    mask = np.zeros((16, 16), bool)
    mask[2:14, 2:14] = True
    det = {"mask": mask, "label": "block", "score": 1.0, "box": [2, 2, 14, 14]}
    image = np.zeros((16, 16, 3), np.uint8)
    depth = np.full(mask.shape, 1000, np.int16)

    def yaw(fy):
        K = np.array([[focal, 0, 8], [0, fy, 8], [0, 0, 1]])
        graph = B.object_scene_graph([det], image, depth, K, np.eye(4), in_workspace=lambda xyz: True,
                                     max_major_m=1.0)
        return graph["objects"][0]["yaw_deg"]

    assert yaw(focal) == 0.0
    assert yaw(focal * (1 - 1e-14)) == 0.0
    assert abs(yaw(focal * (1 - 1e-7))) == 90.0       # a distinct major axis, even at small scale


# ---------------------------------------------------------------- the mock benchmark
def test_mock_episode_runs_through_the_unified_interface():
    bench = make_benchmark("mock")
    assert bench.tasks() == ["pick_cube", "push_to_goal", "button_unmask_swap"] and bench.seeds("train")[0] == 1000
    episode = bench.make_episode("pick_cube", 1000)
    obs, vision = episode.observe(), bench.make_vision("pick_cube")
    cam = obs["cameras"]["front"]
    assert cam["rgb"].shape == (96, 96, 3) and cam["depth"].dtype == np.int16 and obs["remaining_steps"] == 24
    assert obs["controls"] == ["move", "gripper", "policy", "hold", "done"] and not obs["tcp"]["holding"]
    graph = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red cube", "green pad"])
    found = {o["label"]: o["xyz"] for o in graph["objects"]}
    assert np.allclose(found["red cube"], episode.sim.cube_xyz, atol=0.004)        # vision alone locates the cube
    assert np.allclose(found["green pad"][:2], episode.sim.goal_xyz[:2], atol=0.004)
    x, y, _ = found["red cube"]
    gx, gy, _ = found["green pad"]
    outcomes = [episode.execute(a) for a in ({"control": "move", "xyz": [x, y, 0.02]},
                                             {"control": "gripper", "value": -1, "note": "grasp"},
                                             {"control": "move", "xyz": [gx, gy, 0.03]},
                                             {"control": "gripper", "value": 1})]
    assert [o["status"] for o in outcomes] == ["reached"] * 4 and outcomes[1]["holding"] and outcomes[1]["note"]
    assert episode.success and episode.over and episode.steps == 4
    report = episode.diagnostics()
    assert report["success"] and report["progress"] == 1.0 and len(report["actions"]) == 4
    with pytest.raises(ProgramError, match="the episode is over"):
        episode.execute({"control": "hold", "steps": 1})


def test_mock_contract_and_infrastructure_faults_are_told_apart():
    episode = make_benchmark("mock", policy=None).make_episode("push_to_goal", 1001)
    assert episode.execute({"control": "move", "xyz": [0.9, 0.0, 0.1]})["status"] == "unreachable"   # valid, not reachable
    with pytest.raises(ProgramError, match="x=5.000 is outside"):
        episode.execute({"control": "move", "xyz": [5.0, 0.0, 0.1]})
    with pytest.raises(ProgramError, match=r"int steps in \[1, 8\]"):
        episode.execute({"control": "policy", "instruction": "go", "steps": 9})
    with pytest.raises(InfrastructureError, match="without a base policy"):
        episode.execute({"control": "policy", "instruction": "go", "steps": 2})
    assert episode.steps == 1                                                    # refused actions cost nothing

    def broken(obs, instruction):
        raise InfrastructureError("policy server down")
    with pytest.raises(InfrastructureError, match="policy server down"):
        make_benchmark("mock", policy=broken).make_episode("pick_cube", 1000).execute(
            {"control": "policy", "instruction": "go", "steps": 1})


def test_mock_policy_alone_solves_the_visible_tasks_and_fails_the_memory_task():
    bench = make_benchmark("mock")
    result = {}
    for task in bench.tasks():
        wins = 0
        for seed in bench.seeds("train"):
            episode = bench.make_episode(task, seed)
            while not episode.over:
                episode.execute({"control": "policy", "instruction": episode.instruction, "steps": 8})
            wins += episode.success
        result[task] = wins
    assert result["pick_cube"] >= 8 and result["button_unmask_swap"] == 0, result


def test_test_split_is_guarded_and_gives_no_diagnostics(tmp_path):
    with pytest.raises(SplitViolation, match="allow_test"):
        make_benchmark("mock").make_episode("pick_cube", 0, split="test")
    with pytest.raises(SplitViolation, match="is a test seed, asked for as train"):
        make_benchmark("mock").make_episode("pick_cube", 0)
    log = tmp_path / "access.jsonl"
    episode = make_benchmark("mock", allow_test=True, test_log=log).make_episode("pick_cube", 0, split="test")
    with pytest.raises(SplitViolation, match="diagnostics are not available"):
        episode.diagnostics()
    assert '"seed": 0' in log.read_text()
    with pytest.raises(KeyError, match="has no task 'fly'"):
        make_benchmark("mock").make_episode("fly", 1000)


# ---------------------------------------------------------------- the simulator adapter, with a stand-in package
FAKE = {
    "__init__": "",
    "tasks": '''
        TRAIN_SEEDS, TEST_SEEDS = (1000, 1001), (0, 1)
        TASKS = {"lift": dict(robot="arm", instruction="generic lift", horizon=5)}
    ''',
    "contract": '''
        from x_harness.benchmarks.base import ActionContract
        XYZ_BOUNDS = ((0.0, 1.0),) * 3
        CONTROLS = {"arm": ("move", "policy", "done")}
        CONTRACT = ActionContract(CONTROLS, XYZ_BOUNDS)
        def validate_action(action, robot):
            return CONTRACT.validate(action, robot)
    ''',
    "perception": '''
        def scene_graph(detections, image, depth, K, T_w2c, n_points=0, keep_masks=False):
            return {"objects": [d["label"] for d in detections], "relations": []}
    ''',
    "facts": '''
        def scene(meta): return f"A stand-in arm on task {meta['task']}."
        def control_lines(meta): return ["- move", "- policy", "- done"]
        def bounds(meta): return "Positions within the unit cube."
        def camera_keys(meta): return '{"front": ...}'
        def tcp_keys(meta): return '{"xyz"}.'
        def outcome(meta): return '- "status".'
    ''',
    "env": '''
        import numpy as np
        LOG = []
        class Env:
            closed = False
            def __init__(self, task, hide_success, options):
                self.task, self.hide_success, self.options = task, hide_success, options
            def close(self):
                self.closed = True
        def make_env(task, hide_success=False, **options):
            LOG.append(("make_env", task, hide_success, options))
            return Env(task, hide_success, options)
        class Episode:
            instruction = "lift the red block (this episode's own wording)"
            def __init__(self, env, task, seed, video=False):
                if seed == 1001:
                    raise RuntimeError("renderer crashed")
                self.env, self.task, self.seed, self.robot = env, task, seed, "arm"
                self.budget, self.steps, self.success, self.done_called, self.renders, self.actions = 5, 0, False, False, 0, []
            @property
            def over(self):
                return self.success or self.done_called or self.steps >= self.budget
            def camera_names(self):
                return ["front", "hand"]
            def camera(self, name):
                self.renders += 1
                return {"rgb": np.zeros((4, 4, 3), np.uint8), "depth": np.ones((4, 4), np.int16), "K": np.eye(3),
                        "T_w2c": np.eye(4)[:3], "name": name}
            def tcp_state(self):
                return {"xyz": [0.1, 0.2, 0.3], "holding": False}
            def meta(self):
                return {"robot": "arm", "cameras": ["front", "hand"]}
            def summary(self):
                return {"task": self.task, "seed": self.seed, "success": self.success, "steps": self.steps}
            def execute(self, action):
                self.actions.append(action)
                if action["control"] == "policy":
                    return {"status": "done", "steps": 2, "policy_url": getattr(self, "policy_url", None)}
                if action["xyz"][0] == 1.0 if "xyz" in action else False:
                    raise ZeroDivisionError("physics blew up")
                self.steps += 1
                self.done_called = action["control"] == "done"
                self.success = self.done_called
                return {"control": action["control"], "status": "reached", "steps": 1}
    ''',
}


@pytest.fixture
def fake_sim(tmp_path, monkeypatch):
    package = tmp_path / "fakesim"
    package.mkdir()
    for name, source in FAKE.items():
        (package / f"{name}.py").write_text(textwrap.dedent(source))
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [m for m in sys.modules if m == "fakesim" or m.startswith("fakesim.")]:
        del sys.modules[name]
    spec = BenchmarkSpec("fakesim", "Fake simulator", "arm", "none", ("front", "hand"), "fake depth",
                         ("move", "policy", "done"), (1000, 1001), (0, 1), 1, 0, STATUS_ADAPTER,
                         setup="pip install fakesim")

    class FakeSim(SimBenchmark):
        package = "fakesim"
    FakeSim.spec = spec
    yield FakeSim
    for name in [m for m in sys.modules if m == "fakesim" or m.startswith("fakesim.")]:
        del sys.modules[name]


def test_sim_adapter_wraps_a_simulator_package(fake_sim, monkeypatch):
    monkeypatch.delenv("XHARNESS_PERCEPTION_URL", raising=False)
    bench = fake_sim(policy="http://127.0.0.1:9", hide_success=True, condition="swap")
    assert bench.tasks() == ["lift"] and "fakesim.env" not in sys.modules          # nothing heavy imported yet
    episode = bench.make_episode("lift", 1000)
    env_log = sys.modules["fakesim.env"].LOG
    assert env_log == [("make_env", "lift", True, {"condition": "swap"})]
    assert episode.instruction.startswith("lift the red block") and episode.budget == 5 and not episode.over
    obs = episode.observe()
    assert list(obs["cameras"]) == ["front", "hand"] and episode.raw.renders == 0   # cameras render on first read
    assert obs["cameras"]["hand"]["name"] == "hand" and obs["cameras"]["hand"] is obs["cameras"]["hand"]
    assert episode.raw.renders == 1 and "top" not in obs["cameras"]
    assert obs["controls"] == ["move", "policy", "done"] and obs["xyz_bounds"] == [[0.0, 1.0]] * 3
    assert obs["remaining_steps"] == 5 and obs["tcp"]["xyz"] == [0.1, 0.2, 0.3]
    with pytest.raises(ProgramError, match="outside"):
        episode.execute({"control": "move", "xyz": [2, 0, 0]})
    assert episode.raw.actions == []                                                # refused before the simulator
    out = episode.execute({"control": "policy", "instruction": "lift", "steps": 2})
    assert out == {"status": "done", "steps": 2, "policy_url": "http://127.0.0.1:9", "control": "policy",
                   "action": {"control": "policy", "note": "", "instruction": "lift", "steps": 2}, "note": ""}
    with pytest.raises(InfrastructureError, match="the simulator failed during 'move': ZeroDivisionError"):
        episode.execute({"control": "move", "xyz": [1.0, 0, 0]})
    assert episode.execute({"control": "done"})["status"] == "reached" and episode.success and episode.over
    assert episode.diagnostics() == {"task": "lift", "seed": 1000, "success": True, "steps": 1,
                                     "actions": episode.raw.actions}
    assert episode.describe().startswith("A stand-in arm on task lift.") and "- policy" in episode.describe()
    bench.make_episode("lift", 1000)
    assert len(env_log) == 1                                                        # one env per task, reused
    with pytest.raises(InfrastructureError, match="cannot start lift seed 1001: RuntimeError: renderer crashed"):
        bench.make_episode("lift", 1001)
    env = bench._envs["lift"]
    bench.close()
    assert env.closed and bench._envs == {}


def test_sim_adapter_vision_and_missing_simulator(fake_sim, monkeypatch):
    monkeypatch.delenv("XHARNESS_PERCEPTION_URL", raising=False)

    class Backend:
        def post(self, route, payload):
            return [{"label": "block", "score": 0.9, "box": [0, 0, 1, 1], "centroid": [0, 0]}]
    image, depth = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4), np.int16)
    vision = fake_sim(perception=Backend()).make_vision("lift")
    assert vision.get_scene_graph(image, depth, np.eye(3), np.eye(4), ["block"]) == {"objects": ["block"],
                                                                                    "relations": []}
    with pytest.raises(InfrastructureError, match="no perception backend"):
        fake_sim().make_vision("lift").detect(image, "block")
    with pytest.raises(TypeError, match="address of a policy server"):
        fake_sim(policy=lambda obs, text: [0.0])
    with pytest.raises(SplitViolation):
        fake_sim().make_episode("lift", 0)
    libero = make_benchmark("libero")
    with pytest.raises(InfrastructureError, match=r"libero: the simulator is not importable .* Install LIBERO"):
        libero.make_episode("libero_10_t1", 1000)
    assert "Franka Panda" in libero.describe() and '{"control": "pick"' in libero.describe()


META = {
    "libero": {"task": "libero_10_t1", "robot": "panda"},
    "maniskill": {"task": "StackCube-v1", "robot": "panda_wristcam", "cameras": ["base", "hand"]},
    "robocasa": {"task": "OpenDrawer", "robot": "panda_omron"},
    "robomme": {"task": "InsertPeg", "robot": "panda_wristcam"},
    "robotwin": {"task": "lift_pot", "robot": "aloha_agilex", "table_top_z": 0.74},
    "simpler": {"task": "google_coke", "robot": "google_robot_static", "family": "google",
                "camera_poses": {"front": {"xyz": [0.1, 0.2, 0.9], "fx": 425.0, "hw": [512, 640]}}},
    "vlabench": {"task": "t1_select_book", "robot": "franka",
                 "camera_poses": {"front": {"xyz": [0.0, 1.2, 1.4], "fovy_deg": 45.0, "hw": [256, 256]}}},
}


@pytest.mark.parametrize("name", SIMS)
def test_facts_of_every_simulator_package_make_a_complete_text(name):
    facts = importlib.import_module(f"x_harness.benchmarks.{name}.facts")
    contract = importlib.import_module(f"x_harness.benchmarks.{name}.contract")
    text = describe_from_facts(facts, META[name])
    robot = META[name]["robot"]
    assert text.count('{"control": "') >= len(contract.CONTROLS[robot]) and "Positions are [x, y, z]" in text
    lo, hi = (contract.bounds_of(robot) if hasattr(contract, "bounds_of") else contract.XYZ_BOUNDS)[2]
    assert f"z in [{lo:g}, {hi:g}]" in text                                          # the text states the code's bounds
    assert "{" + "angles}" not in text and "obs[\"tcp\"] is" in text


# ---------------------------------------------------------------- template, RoboDojo, Real YAM
def test_template_is_a_working_policy_driven_benchmark():
    from x_harness.benchmarks import _template
    bench = _template.make(policy=lambda obs, instruction: [obs["state"][1]])        # the policy heads for the goal
    episode = bench.make_episode("reach_mark", 1000)
    while not episode.over and abs(episode.observe()["tcp"]["xyz"][0] - episode.observe()["goal_x"]) > 0.02:
        episode.execute({"control": "policy", "instruction": episode.instruction, "steps": 5})
    assert episode.execute({"control": "done"})["success"] and episode.diagnostics()["distance_to_goal"] <= 0.02
    idle = _template.make().make_episode("reach_mark", 1001)
    assert not idle.execute({"control": "done"})["success"]                           # done without moving fails
    with pytest.raises(InfrastructureError, match="without a base policy"):
        _template.make().make_episode("reach_mark", 1002).execute({"control": "policy", "instruction": "x",
                                                                   "steps": 1})
    register_benchmark("template_copy", "x_harness.benchmarks._template:make", "x_harness.benchmarks._template:SPEC")
    try:
        assert make_benchmark("template_copy").spec.name == "template" and get_spec("template_copy").paper_tasks == 0
    finally:
        del B._REGISTRY["template_copy"]


def test_robodojo_is_a_specification_only():
    from x_harness.benchmarks.robodojo import contract, tasks
    assert tasks.PAPER_TASK_COUNT == 42 and tasks.TASKS == {} and min(tasks.TRAIN_SEEDS) >= 100
    assert contract.validate_action({"control": "policy", "steps": 250}) == {
        "control": "policy", "steps": 250, "targets": None, "note": ""}
    move = {"control": "move", "targets": {"left_x": 0.3}}
    assert contract.validate_action(move)["targets"] == {"left_x": 0.3}
    with pytest.raises(ProgramError, match="unknown target 'left_x'"):
        contract.validate_action(move, labels=("right_x",))
    with pytest.raises(ProgramError, match="outside"):
        contract.validate_action(move, labels=("left_x",), bounds={"left_x": (0.5, 1.0)})
    for bad in ({"control": "policy", "steps": 251}, {"control": "move", "targets": {}},
                {"control": "hold", "steps": 2, "targets": {"a": 1}}, {"control": "done"}):
        with pytest.raises(ProgramError):
            contract.validate_action(bad)
    with pytest.raises(InfrastructureError, match="simulator adapter is not shipped"):
        make_benchmark("robodojo").make_episode("align_blocks", 100)


def test_real_yam_points_to_its_own_runner():
    bench = make_benchmark("real_yam")
    assert bench.tasks() == ["two_bin", "bean_scoop"] and "prompt" in bench.describe()
    with pytest.raises(InfrastructureError, match="--execute-motion and a typed"):
        bench.make_episode("two_bin", 0)


@pytest.mark.parametrize("name", SIMS)
def test_every_simulator_episode_defines_its_instruction(name):
    """The env modules cannot be imported here (they import the simulator), so the source is read instead."""
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "x_harness" / "benchmarks" / name
    tree = ast.parse((root / "env.py").read_text())
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name.endswith("Episode")]
    assert classes, name
    names = {f.name for c in classes for f in c.body if isinstance(f, ast.FunctionDef)}
    assert "instruction" in names and {"execute", "camera", "tcp_state", "summary", "meta"} <= names, names
    if name in ("libero", "robomme"):
        assert "close" in names, f"{name}.Episode must define close() to avoid WebSocket leaks"


@pytest.mark.parametrize("name", SIMS)
def test_sim_benchmark_describe_and_build_context_work_offline(name):
    from x_harness.harness.context import build_context
    bench = make_benchmark(name)
    task = bench.tasks()[0]
    text = bench.describe(task)
    assert "Positions are [x, y, z]" in text and "Actions:" in text and "build an episode" not in text
    ctx = build_context(bench, task)
    assert "== THE ROBOT AND ITS ACTIONS ==" in ctx and "build an episode" not in ctx
    instr = bench.task_instruction(task)
    if instr:
        assert f"Instruction: {instr}" in ctx
    if name == "robomme":
        assert 'obs["demo_frames"]' in text and "Episode end:" in text


def test_sim_episode_done_failed_demo_frames_sim_error_and_contract_guards(fake_sim):
    from x_harness.harness.runner import run_episode
    from x_harness.program.host import ProgramHost
    bench = fake_sim(policy="http://127.0.0.1:9")
    ep = bench.make_episode("lift", 1000)
    ep.raw.demo_frames = [np.zeros((4, 4, 3), np.uint8)]
    assert len(ep.observe()["demo_frames"]) == 1

    # done_called and failed properties propagate cleanly to runner status
    ep.raw.done_called = True
    assert ep.done_called is True
    ep.raw.failed = True
    assert ep.failed is True
    ep.raw.steps = ep.raw.budget
    ep.raw.success = False
    res = run_episode(ProgramHost(
        "class Program:\n"
        "    def set_task(self, i, o, v): pass\n"
        "    def get_action(self): return {'control': 'done'}\n"
        "    def update_step(self, oc, o, v): pass\n"), ep, bench.make_vision("lift"))
    assert res["status"] == "failed"

    # raw.sim_error raises InfrastructureError instead of scoring 0%
    ep2 = bench.make_episode("lift", 1000)
    orig_exec = ep2.raw.execute

    def crash_sim(action):
        ep2.raw.sim_error = "MuJoCo NaN"
        return orig_exec(action)

    ep2.raw.execute = crash_sim
    with pytest.raises(InfrastructureError, match="MuJoCo NaN"):
        ep2.execute({"control": "policy", "instruction": "lift", "steps": 1})

    # ActionContract rejects gripper value=None and falsy non-string note; Benchmark.seeds validates split
    mock = make_benchmark("mock")
    with pytest.raises(ProgramError, match="value must be a number"):
        mock.make_episode("pick_cube", 1000).execute({"control": "gripper", "value": None})
    for bad_note in (0, False, []):
        with pytest.raises(ProgramError, match="note must be a string"):
            mock.make_episode("pick_cube", 1000).execute({"control": "done", "note": bad_note})
    with pytest.raises(ValueError, match="split must be"):
        mock.seeds("validation")


def test_simpler_template_and_robodojo_edge_cases():
    from x_harness.benchmarks import _template
    from x_harness.benchmarks.simpler import facts as simpler_facts
    from x_harness.benchmarks.simpler import perception as simpler_perc

    # simpler.make_vision() without task argument defaults cleanly to bridge family
    simpler = make_benchmark("simpler")
    assert simpler.make_vision() is not None
    assert simpler_facts.CODE_NUMBERS["perception"]["FAMILY_MIN_Z"] == simpler_perc.FAMILY_MIN_Z
    assert "z = 0.45" in simpler_facts.sg_drop({"family": "google"})
    assert "z = -0.15" in simpler_facts.sg_drop({"family": "bridge"})

    # _template handles 2-D (N, D) policy chunks via first_action()
    bench = _template.make(policy=lambda obs, instruction: np.array([[obs["state"][1]], [0.0]]))
    ep = bench.make_episode("reach_mark", 1000)
    out = ep.execute({"control": "policy", "instruction": ep.instruction, "steps": 2})
    assert out["status"] == "reached" and out["steps"] == 2

    # robodojo enforces SplitGuard before raising external-checkout InfrastructureError
    rd = make_benchmark("robodojo")
    with pytest.raises(SplitViolation):
        rd.make_episode("align_blocks", 0, split="test")
    with pytest.raises(SplitViolation):
        rd.make_episode("align_blocks", 99999, split="train")


def test_libero_vla_fallbacks_without_openpi_client(monkeypatch):
    import builtins
    import threading
    from websockets.sync.server import serve as ws_serve
    from x_harness.benchmarks.libero import primitives as LP
    from x_harness.policies.transports import msgpack_numpy

    real_import = builtins.__import__

    def block_optional(name, *a, **k):
        if name.split(".")[0] in ("openpi_client", "PIL"):
            raise ModuleNotFoundError(f"blocked {name}", name=name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", block_optional)

    # 1. Pure-NumPy resize_with_pad_uint8 fallback produces exact uint8 (224, 224, 3) with zero padding
    sq = np.full((256, 256, 3), 200, dtype=np.uint8)
    out_sq = LP.resize_with_pad_uint8(sq, 224, 224)
    assert out_sq.shape == (224, 224, 3) and out_sq.dtype == np.uint8 and int(out_sq.min()) == 200

    rect = np.ones((128, 256, 3), dtype=np.float32) * 0.5
    out_rect = LP.resize_with_pad_uint8(rect, 224, 224)
    assert out_rect.shape == (224, 224, 3) and out_rect.dtype == np.uint8
    assert int(out_rect[0].max()) == 0 and int(out_rect[-1].max()) == 0         # letterbox padded top & bottom
    assert 120 <= int(out_rect[112, 112, 0]) <= 135

    # 2. VLAClient connects and exchanges msgpack chunks over WebSocket using msgpack fallback (no openpi_client)
    packb, unpackb = msgpack_numpy()

    def handler(ws):
        ws.send(packb({"policy": "fake_libero"}))
        req = unpackb(ws.recv())
        assert req["observation/image"].shape == (224, 224, 3)
        ws.send(packb({"actions": np.zeros((LP.VLA_EXEC_STEPS, LP.ACTION_DIM), dtype=np.float64)}))

    server = ws_serve(handler, "127.0.0.1", 0)
    port = server.socket.getsockname()[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        client = LP.VLAClient(f"ws://127.0.0.1:{port}")
        try:
            assert client.metadata == {"policy": "fake_libero"}
            acts = client.act({"agentview": out_sq, "wrist": out_sq}, np.zeros(8), "pick up bowl")
            assert acts.shape == (LP.VLA_EXEC_STEPS, LP.ACTION_DIM)
        finally:
            client.close()
    finally:
        server.shutdown()
        t.join(timeout=2)


def test_http_vla_clients_surface_server_error_field():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from x_harness.benchmarks.robocasa.primitives import VLAClient as RCClient
    from x_harness.benchmarks.robotwin.primitives import VLAClient as RTClient
    from x_harness.benchmarks.simpler.vla import VLAClient as SimplerClient, VLAError
    from x_harness.benchmarks.vlabench.primitives import VLAClient as VLClient

    class ErrHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.dumps({"error": "checkpoint mismatch"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), ErrHandler)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    try:
        for cls in (RCClient, RTClient, VLClient):
            with pytest.raises(InfrastructureError, match="checkpoint mismatch"):
                cls(url).act({"front": img}, np.zeros(4), "pick")
        with pytest.raises(VLAError, match="checkpoint mismatch"):
            SimplerClient(url).act(img, np.zeros(7), "pick")
        assert issubclass(VLAError, InfrastructureError)
        with pytest.raises(VLAError, match="health failed"):
            SimplerClient("http://127.0.0.1:9").health()
    finally:
        srv.shutdown()
        srv.server_close()

    # RoboMME VLAClient also surfaces {"error": ...} replies as InfrastructureError
    from x_harness.benchmarks.robomme import primitives as RM
    rm_client = object.__new__(RM.VLAClient)
    rm_client.InfrastructureError = InfrastructureError
    rm_client.url = "ws://127.0.0.1:8000"
    rm_client.calls, rm_client.seconds = 0, 0.0
    rm_client.transport = type("T", (), {"infer": staticmethod(lambda _el: {"error": "robomme ckpt mismatch"})})()
    with pytest.raises(InfrastructureError, match="robomme ckpt mismatch"):
        rm_client.act({"prompt": "pick"})


def test_simpler_and_vlabench_reference_vla_servers_roundtrip(tmp_path):
    import json
    from x_harness.benchmarks.simpler import vla as SV
    from x_harness.benchmarks.simpler import vla_server as SS
    from x_harness.benchmarks.vlabench import primitives as VP
    from x_harness.benchmarks.vlabench import vla_server as VS

    # 1. SimplerEnv reference server
    s_ready = tmp_path / "simpler_ready.json"
    s_srv = SS.serve(SS.mock_policy, port=0, model="mock_simpler", ready_file=str(s_ready), background=True)
    try:
        info = json.loads(s_ready.read_text(encoding="utf-8"))
        url = f"http://127.0.0.1:{info['port']}"
        client = SV.VLAClient(url)
        h = client.health()
        assert h["ok"] is True and h["model"] == "mock_simpler"
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        chunk = client.act(img, np.zeros(8, dtype=np.float64), "pick up coke")
        assert chunk.shape == (SV.CHUNK, SV.ACTION_DIM) and np.allclose(chunk[:, -1], 1.0)
        assert client.health()["calls"] == 1
    finally:
        s_srv.shutdown()
        s_srv.server_close()

    # 2. VLABench reference server
    v_ready = tmp_path / "vlabench_ready.json"
    v_srv = VS.serve(VS.mock_policy, port=0, model="mock_vlabench", ready_file=str(v_ready), background=True)
    try:
        info = json.loads(v_ready.read_text(encoding="utf-8"))
        url = f"http://127.0.0.1:{info['port']}"
        client = VP.VLAClient(url)
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        st = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        chunk = client.act({"image": img, "wrist_image": img}, st, "select the book")
        assert chunk.shape == (VS.DEFAULT_CHUNK, VS.ACTION_DIM) and np.allclose(chunk[0], st)
    finally:
        v_srv.shutdown()
        v_srv.server_close()


def test_robomme_strict_handshake_opt_out_and_robocasa_mobile_base_option(monkeypatch):
    import threading
    from websockets.sync.server import serve as ws_serve
    from x_harness.benchmarks.robocasa import primitives as RCP
    from x_harness.benchmarks.robomme import primitives as RMP
    from x_harness.policies.transports import msgpack_numpy

    # 1. RoboMME strict=True rejects custom metadata; strict=False or env var allows it
    packb, unpackb = msgpack_numpy()

    def ws_handler(ws):
        ws.send(packb({"policy_type": "custom_vla", "checkpoint": "custom/ckpt"}))
        try:
            while True:
                req = unpackb(ws.recv())
                if req.get("reset"):
                    ws.send(packb({"ok": True}))
                else:
                    ws.send(packb({"actions": np.zeros((1, 8), dtype=np.float64)}))
        except Exception:  # noqa: BLE001
            pass

    srv = ws_serve(ws_handler, "127.0.0.1", 0)
    url = f"ws://127.0.0.1:{srv.socket.getsockname()[1]}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        for falsy in (None, "", "0", "false", "FALSE", "no"):
            if falsy is None:
                monkeypatch.delenv("XHARNESS_ROBOMME_ALLOW_ANY_SERVER", raising=False)
            else:
                monkeypatch.setenv("XHARNESS_ROBOMME_ALLOW_ANY_SERVER", falsy)
            with pytest.raises(InfrastructureError, match="not the expected MME-VLA sub-goal checkpoint"):
                RMP.VLAClient(url)

        c_opt = RMP.VLAClient(url, strict=False)
        try:
            assert c_opt.metadata["policy_type"] == "custom_vla"
        finally:
            c_opt.close()

        monkeypatch.setenv("XHARNESS_ROBOMME_ALLOW_ANY_SERVER", "1")
        c_env = RMP.VLAClient(url)
        try:
            assert c_env.metadata["policy_type"] == "custom_vla"
        finally:
            c_env.close()
    finally:
        srv.shutdown()
        t.join(timeout=2)

    # 2. RoboCasa allow_mobile_base=False (default) zeroes base/torso/mode; True preserves them
    raw_row = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, -1.0, 0.5, -0.4, 0.25, 0.3, 0.8], dtype=np.float64)

    class FakeVLA:
        def act(self, images, state, instruction):
            return raw_row[None, :].copy()

    class FakeEp:
        def __init__(self, allow_mobile_base):
            self.allow_mobile_base = allow_mobile_base
            self.vla = FakeVLA()

        def finger_values(self):
            return np.array([0.04, -0.04])

        def vla_observation(self):
            state = {
                "robot0_base_to_eef_pos": np.zeros(3),
                "robot0_base_to_eef_quat": np.array([0, 0, 0, 1.0]),
                "robot0_base_pos": np.zeros(3),
                "robot0_base_quat": np.array([0, 0, 0, 1.0]),
                "robot0_gripper_qpos": np.zeros(2),
            }
            return {"robot0_agentview_left": np.zeros((4, 4, 3), dtype=np.uint8)}, state

    fixed = RCP.PrimitiveRun(FakeEp(False), {"control": "policy", "instruction": "open", "steps": 1}, 1.0).next_row()
    mobile = RCP.PrimitiveRun(FakeEp(True), {"control": "policy", "instruction": "open", "steps": 1}, 1.0).next_row()
    assert np.allclose(fixed[RCP.BASE_DIMS], 0.0) and fixed[RCP.TORSO_DIM] == 0.0 and fixed[RCP.MODE_DIM] == -1.0
    assert np.allclose(mobile[RCP.BASE_DIMS], [0.5, -0.4, 0.25]) and mobile[RCP.TORSO_DIM] == 0.3
    assert mobile[RCP.MODE_DIM] == 1.0

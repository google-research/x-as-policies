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

"""e5-T runtime: pick / place / push macros and stop_when (TMacro), the loop watchdog (TWd), the 3D
scene graph and demo-video tools (TPerc). Fake solver, simulator and FM server; no GPU."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from avo_vla.evolution.candidate_worker import FM_TOOLS, PERC3D_TOOLS, VISION_TOOLS
from avo_vla.evolution.code_verifier import CodeVerifier
from avo_vla.harness.contracts import ToolInputError
from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
from avo_vla.modules.base_tracker import ExecutionAction
from avo_vla.tools import env_tools, perc3d
from avo_vla.tools.fm_tools import FMVision
from avo_vla.tools.loop_watchdog import OSCILLATING, STAGNANT, LoopWatchdog, action_key, is_wait
from avo_vla.tools.primitives import PrimitiveRun

CONFIG = Path("avo_vla/config")
GOAL = "complete the full task"


def adapter(name):
    return PolicyAdapter(PolicyCapabilities(**json.loads((CONFIG / f"policy_symbolic_grounded_{name}.json").read_text())))


# ---- ExecutionAction.validate ----

def raises(action, message):
    with pytest.raises(ValueError) as exc:
        action.validate()
    assert str(exc.value) == message


def test_e4_messages_unchanged():
    raises(ExecutionAction(control="policy", target=[0, 0, 0]), "target, gripper and yaw are for control='move' or 'press'")
    raises(ExecutionAction(control="hold", intercept=True), "intercept is for control='move' or 'press'")
    raises(ExecutionAction(control="move"), "control='move' needs a target, a gripper command or both")
    raises(ExecutionAction(control="press", target=[0, 0, 0], gripper=1), "control='press' needs a target and no gripper command")
    raises(ExecutionAction(control="jump"), "Unknown control primitive")


def test_macro_and_stop_when_fields_validate():
    ExecutionAction(control="pick", target=[0.1, 0, 0.02], step_budget=80).validate()
    ExecutionAction(control="place", target=[0.1, 0, 0.02], yaw=0.3, step_budget=80).validate()
    ExecutionAction(control="push", target=[0.1, 0, 0], target_end=[0.2, 0, 0], gripper=-1, step_budget=80).validate()
    ExecutionAction(stop_when={"is_grasping": True, "ee_z_above": 0.1, "xy_within": [0.1, 0.0, 0.02]}).validate()
    raises(ExecutionAction(control="pick", target=[0.1, 0, 0.02], gripper=1), "control='pick' needs a target and no gripper command")
    raises(ExecutionAction(control="place"), "control='place' needs a target and no gripper command")
    raises(ExecutionAction(control="push", target=[0.1, 0, 0]), "control='push' needs a target and a target_end")
    raises(ExecutionAction(control="pick", target=[0.1, 0, 0.02], intercept=True), "intercept is for control='move' or 'press'")
    raises(ExecutionAction(control="move", target=[0, 0, 0], target_end=[0, 0, 0]), "target_end is for control='push'")
    raises(ExecutionAction(control="move", target=[0, 0, 0], stop_when={"ee_z_above": 0.1}), "stop_when is for control='policy'")
    with pytest.raises(ValueError, match="non-empty dict"):
        ExecutionAction(stop_when={"near": 1}).validate()
    with pytest.raises(ValueError, match="non-empty dict"):
        ExecutionAction(stop_when={}).validate()
    with pytest.raises(ValueError, match="must be bool"):
        ExecutionAction(stop_when={"is_grasping": 1}).validate()
    with pytest.raises(ValueError, match="radius > 0"):
        ExecutionAction(stop_when={"xy_within": [0.1, 0.0, 0.0]}).validate()
    with pytest.raises(ValueError, match="finite numbers"):
        ExecutionAction(stop_when={"ee_z_below": True}).validate()


# ---- PrimitiveRun macros ----

class FakeSolver:
    def __init__(self, opening=0.08, fail_at=None, rows=3, raise_at=None):
        self.qpos = np.zeros((1, 9))
        self.qpos[0, 7] = opening / 2
        self.goals, self.fail_at, self.rows, self.raise_at = [], fail_at, rows, raise_at
        tcp = SimpleNamespace(pose=SimpleNamespace(p=np.array([[0.1, 0.0, 0.2]]), q=np.array([[0.0, 1.0, 0.0, 0.0]])))
        robot = SimpleNamespace(get_qpos=lambda: self.qpos)
        self.base_env = SimpleNamespace(agent=SimpleNamespace(robot=robot, tcp=tcp), control_timestep=0.05)
        self.planner = SimpleNamespace(plan_screw=self.plan)

    def plan(self, pose, qpos, time_step, use_point_cloud):
        self.goals.append([round(float(v), 4) for v in pose[:3]])
        if self.fail_at is not None and len(self.goals) == self.fail_at:
            return {"status": "screw plan failed"}
        if self.raise_at is not None and len(self.goals) == self.raise_at:
            raise RuntimeError("Fail to parameterize path")  # mplib 0.1.1 Planner.TOPP
        return {"status": "Success", "position": np.zeros((self.rows, 7))}


def drain(run, n=16):
    chunks = []
    while (chunk := run.next_chunk(n)) is not None:
        chunks.append(chunk)
    return chunks


def test_pick_segments_and_grasp_check():
    solver = FakeSolver(opening=0.02)
    run = PrimitiveRun(solver, ExecutionAction(control="pick", target=[0.1, 0.05, 0.01], step_budget=80), 1.0)
    chunks = drain(run)
    assert solver.goals == [[0.1, 0.05, 0.11], [0.1, 0.05, 0.018], [0.1, 0.05, 0.13]]
    assert [len(c) for c in chunks] == [3, 3, 10, 3]
    assert [float(c[0, 7]) for c in chunks] == [1.0, 1.0, -1.0, -1.0]
    report = run.report()
    assert report["primitive_status"] == "reached" and report["grasp_verified"] is True
    assert report["gripper_opening"] == 0.02
    solver = FakeSolver(opening=0.08)
    run = PrimitiveRun(solver, ExecutionAction(control="pick", target=[0.1, 0.05, 0.03], step_budget=80), 1.0)
    drain(run)
    assert solver.goals[1] == [0.1, 0.05, 0.03]
    assert run.report()["grasp_verified"] is False


def test_place_with_object_and_empty_gripper():
    solver = FakeSolver(opening=0.02)
    run = PrimitiveRun(solver, ExecutionAction(control="place", target=[0.0, -0.1, 0.05], step_budget=80), -1.0)
    chunks = drain(run)
    assert solver.goals == [[0.0, -0.1, 0.17], [0.0, -0.1, 0.09], [0.0, -0.1, 0.17]]
    assert [len(c) for c in chunks] == [3, 3, 6, 3]
    assert [float(c[0, 7]) for c in chunks] == [-1.0, -1.0, 1.0, 1.0]
    assert run.report()["gripper_opening_before"] == 0.02
    solver = FakeSolver(opening=0.08)
    run = PrimitiveRun(solver, ExecutionAction(control="place", target=[0.0, -0.1, 0.05], step_budget=80), -1.0)
    chunks = drain(run)
    assert solver.goals == [] and [len(c) for c in chunks] == [1]
    report = run.report()
    assert report["primitive_status"] == "empty_gripper" and report["gripper_opening_before"] == 0.08
    assert "tcp_error_m" not in report and "grasp_verified" not in report


def test_push_segments_ignore_target_z():
    solver = FakeSolver()
    run = PrimitiveRun(solver, ExecutionAction(control="push", target=[0.1, 0.0, 0.3], target_end=[0.2, 0.1, 0.5],
                                               step_budget=80), 0.5)
    chunks = drain(run)
    assert solver.goals == [[0.1, 0.0, 0.122], [0.1, 0.0, 0.022], [0.2, 0.1, 0.022], [0.2, 0.1, 0.122]]
    assert all(float(v) == 0.5 for c in chunks for v in c[:, 7])
    assert "grasp_verified" not in run.report() and "gripper_opening" in run.report()


def test_macro_unreachable_stops_the_macro():
    solver = FakeSolver(fail_at=2)
    run = PrimitiveRun(solver, ExecutionAction(control="pick", target=[0.1, 0.05, 0.01], step_budget=80), 1.0)
    assert [len(c) for c in drain(run)] == [3]
    assert run.report()["primitive_status"] == "unreachable" and len(solver.goals) == 2


def test_parameterize_error_is_an_unreachable_plan():
    # e5 fix A: the RuntimeError of mplib's time parameterization is a failed plan, not a candidate error.
    solver = FakeSolver(raise_at=1)
    run = PrimitiveRun(solver, ExecutionAction(control="move", target=[0.1, 0.05, 0.1], step_budget=40), 1.0)
    assert [len(c) for c in drain(run)] == [1]
    report = run.report()
    assert report["primitive_status"] == "unreachable" and report["primitive_steps"] == 1
    assert report["primitive_segments"] == [{"kind": "screw", "goal": [0.1, 0.05, 0.1], "steps": 0,
                                             "status": "ParameterizeError: Fail to parameterize path"}]
    solver = FakeSolver(raise_at=2)
    run = PrimitiveRun(solver, ExecutionAction(control="pick", target=[0.1, 0.05, 0.01], step_budget=80), 1.0)
    assert [len(c) for c in drain(run)] == [3]
    assert run.report()["primitive_status"] == "unreachable" and len(solver.goals) == 2


# ---- RoboMMEEnvTool ----

def execution_env(tmp_path, monkeypatch, config, max_steps=1200, task="PickXtimes"):
    monkeypatch.setitem(sys.modules, "utils", SimpleNamespace(pack_buffer=lambda images, states, start:
                                                              {"images": list(images), "states": list(states), "start": start}))
    env = env_tools.RoboMMEEnvTool(video_dir=str(tmp_path), max_steps=max_steps, adapter=adapter(config))
    env.task_goal, env.task_name = GOAL, task
    env.current_img = np.zeros((8, 8, 3), dtype=np.uint8)
    env.current_wrist_img = env.current_img
    env.current_state = np.zeros(8)

    class Buffer:
        def __init__(self): self.clear_buffers()
        def clear_buffers(self): self.image_buffer, self.state_buffer = [], []
        def add_observation(self, image, wrist, state):
            self.image_buffer.append(image)
            self.state_buffer.append(state)
    env.epstate = Buffer()
    events = []

    def infer(data):
        events.append(("infer", data["grounded_subgoal"]))
        return {"actions": np.zeros((16, 8))}

    def history(data):
        events.append(("history", len(data["images"])))
        return {"add_buffer_finished": True}

    def step(action):
        return (env.current_img, env.current_wrist_img, env.current_state), False, "unknown"
    env.policy_client = SimpleNamespace(infer=infer, add_buffer=history)
    env.env_runner = SimpleNamespace(step=step, close_env=lambda: None, env=None, env_id="Fake", episode_id=0)
    env.recorder = SimpleNamespace(record=lambda **kw: None, save_video=lambda *a: None)
    env.get_diagnostic_feedback = lambda: {}
    return env, events


def policy(subgoal=None, **kw):
    return ExecutionAction(subgoal_prompt=subgoal, step_budget=16, **kw)


def test_macros_and_stop_when_need_the_adapter(tmp_path, monkeypatch):
    env, events = execution_env(tmp_path, monkeypatch, "e2a")
    with pytest.raises(ValueError, match="does not enable the pick/place/push macros"):
        env.execute_subgoal(None, 80, ExecutionAction(control="pick", target=[0.1, 0, 0.02], step_budget=80))
    with pytest.raises(ValueError, match="does not enable the pick/place/push macros"):
        env.execute_subgoal(None, 16, policy(stop_when={"ee_z_below": 0.1}))
    env, _ = execution_env(tmp_path, monkeypatch, "e5macro", task="PatternLock")
    with pytest.raises(ValueError, match="stick tasks"):
        env.execute_subgoal(None, 80, ExecutionAction(control="push", target=[0, 0, 0], target_end=[0.1, 0, 0], step_budget=80))
    assert events == []


def test_e2a_execution_has_no_e5_fields(tmp_path, monkeypatch):
    env, events = execution_env(tmp_path, monkeypatch, "e2a")
    result = env.execute_subgoal(None, 16, policy("pick up the cube"))
    assert result["executed_steps"] == 16 and env._watchdog is None
    assert not any(k.startswith(("watchdog", "stopped")) for k in result["execution"])
    assert result["execution"]["chunk_lengths"] == [16] and events == [("infer", "pick up the cube")]


def test_stop_when_truncates_the_chunk(tmp_path, monkeypatch):
    env, events = execution_env(tmp_path, monkeypatch, "e5macro")
    heights = iter([0.2, 0.2, 0.15, 0.12, 0.08] + [0.05] * 50)
    monkeypatch.setattr(env, "_tcp_position", lambda: np.array([0.1, 0.0, next(heights)]))
    result = env.execute_subgoal(None, 16, policy("reach down", stop_when={"ee_z_below": 0.1}))
    assert result["executed_steps"] == 5
    assert result["execution"]["stopped_early"] is True and result["execution"]["stopped_at_step"] == 5
    assert result["execution"]["chunk_lengths"] == [5]
    assert events == [("infer", "reach down")]
    heights = iter([0.2] * 50)
    result = env.execute_subgoal(None, 16, policy("reach down", stop_when={"ee_z_below": 0.1, "is_grasping": False}))
    assert result["executed_steps"] == 16
    assert result["execution"]["stopped_early"] is False and result["execution"]["stopped_at_step"] is None


def test_stop_when_conditions():
    met = env_tools.RoboMMEEnvTool._stop_when_met
    tcp = np.array([0.1, 0.0, 0.05])
    assert met({"is_grasping": True}, tcp, 0.02) and not met({"is_grasping": True}, tcp, 0.08)
    assert met({"ee_z_above": 0.04, "ee_z_below": 0.06}, tcp, 0.0) and not met({"ee_z_above": 0.05}, tcp, 0.0)
    assert met({"xy_within": [0.11, 0.0, 0.02]}, tcp, 0.0) and not met({"xy_within": [0.2, 0.0, 0.05]}, tcp, 0.0)


def test_macro_runs_through_the_env_tool(tmp_path, monkeypatch):
    env, events = execution_env(tmp_path, monkeypatch, "e5macro")
    solver = FakeSolver(opening=0.02)
    monkeypatch.setattr(env_tools, "build_planner", lambda raw: solver)
    result = env.execute_subgoal(None, 80, ExecutionAction(control="pick", target=[0.1, 0.05, 0.01], step_budget=80))
    assert result["executed_steps"] == 19 and result["execution"]["chunk_lengths"] == [3, 3, 10, 3]
    assert result["execution"]["primitive"] == "pick" and result["execution"]["grasp_verified"] is True
    assert not any(e[0] == "infer" for e in events)
    solver.qpos[0, 7] = 0.04
    result = env.execute_subgoal(None, 80, ExecutionAction(control="place", target=[0.0, -0.1, 0.05], step_budget=80))
    assert result["executed_steps"] == 1 and result["execution"]["primitive_status"] == "empty_gripper"


def test_parameterize_error_through_the_env_tool(tmp_path, monkeypatch):
    env, events = execution_env(tmp_path, monkeypatch, "e2a")
    solver = FakeSolver(raise_at=1)
    monkeypatch.setattr(env_tools, "build_planner", lambda raw: solver)
    result = env.execute_subgoal(None, 40, ExecutionAction(control="move", target=[0.1, 0.05, 0.1], step_budget=40))
    assert result["executed_steps"] == 1 and result["execution"]["primitive_status"] == "unreachable"
    assert result["execution"]["primitive_segments"][0]["status"] == "ParameterizeError: Fail to parameterize path"


# ---- loop watchdog ----

def test_action_keys_bin_points_and_targets():
    assert action_key(policy("pick the cube at <100, 50>")) == action_key(policy("pick the cube at <103.5, 55>"))
    assert action_key(policy("pick the cube at <104, 50>")) != action_key(policy("pick the cube at <100, 50>"))
    assert action_key(policy("pick the cube")) != action_key(ExecutionAction(control="hold", subgoal_prompt="pick the cube"))
    move = lambda target, gripper=None: ExecutionAction(control="move", target=target, gripper=gripper, step_budget=40)
    assert action_key(move([0.101, 0, 0.05], 0.501)) == action_key(move([0.119, 0, 0.05], 0.499))
    assert action_key(move([0.121, 0, 0.05])) != action_key(move([0.119, 0, 0.05]))
    push = lambda end: ExecutionAction(control="push", target=[0, 0, 0], target_end=end, step_budget=40)
    assert action_key(push([0.1, 0, 0])) != action_key(push([0.2, 0, 0]))


def still(dog, action, n=1, tcp=(0.1, 0.0, 0.2), grip=0.0):
    out = None
    for _ in range(n):
        out = dog.record(action, tcp, grip, [tcp] * 4, [grip] * 4)
    return out


def test_r5_warns_at_five_and_replaces_the_sixth():
    dog, a, b = LoopWatchdog(), policy("pick <10, 10>"), policy("place <10, 10>")
    assert still(dog, a, 4) is None and dog.check(a) is None
    assert still(dog, a) == ("R5", STAGNANT)
    assert dog.check(a) == "R5" and dog.check(b) is None
    assert dog.summary()["window"] == 5 and dog.summary()["max_displacement_m"] == 0.0
    dog.clear()
    assert dog.check(a) is None and dog.summary() == {"window": 0}


def test_r6_alternation():
    dog, a, b = LoopWatchdog(), policy("pick <10, 10>"), policy("place <90, 90>")
    for action in (a, b, a, b):
        assert still(dog, action) is None
    assert still(dog, a) == ("R6", OSCILLATING)
    assert dog.check(b) == "R6" and dog.check(a) is None
    assert still(dog, a) is None


def test_progress_blocks_the_rules():
    dog, a = LoopWatchdog(), policy("pick <10, 10>")
    for k in range(5):
        tcp = (0.1, 0.004 * k, 0.2)
        result = dog.record(a, (0.1, 0.0, 0.2), 0.0, [tcp], [0.0])
    assert result is None and dog.check(a) is None
    dog = LoopWatchdog()
    for k in range(5):
        result = dog.record(a, (0.1, 0.0, 0.2), 0.0, [(0.1, 0.0, 0.2)], [0.001 * k])
    assert result is None and dog.check(a) is None


def watched_env(tmp_path, monkeypatch, z=0.2):
    env, events = execution_env(tmp_path, monkeypatch, "e5wd")
    env._watchdog = LoopWatchdog()
    monkeypatch.setattr(env, "_tcp_position", lambda: np.array([0.1, 0.0, z]))
    return env, events


def test_watchdog_replaces_a_stagnant_policy_action(tmp_path, monkeypatch):
    env, events = watched_env(tmp_path, monkeypatch)
    results = [env.execute_subgoal(None, 16, policy("pick the cube at <100, 50>")) for _ in range(5)]
    assert [r["execution"].get("watchdog_warning") for r in results] == [None] * 4 + [STAGNANT]
    assert results[-1]["execution"]["watchdog_rule"] == "R5"
    events.clear()
    result = env.execute_subgoal(None, 16, policy("pick the cube at <103, 54>"))
    execution = result["execution"]
    assert execution["watchdog_unstick"] == "chunk" and execution["watchdog_rule"] == "R5"
    assert execution["watchdog_replaced"]["subgoal_prompt"] == "pick the cube at <103, 54>"
    assert execution["watchdog_detail"]["window"] == 5
    assert events == [("infer", None)] and result["executed_steps"] == 16
    assert env._watchdog.records == []
    assert "watchdog_rule" not in env.execute_subgoal(None, 16, policy("pick the cube at <100, 50>"))["execution"]


def test_watchdog_lifts_before_the_chunk_near_the_table(tmp_path, monkeypatch):
    env, events = watched_env(tmp_path, monkeypatch, z=0.02)
    solver = FakeSolver()
    monkeypatch.setattr(env_tools, "build_planner", lambda raw: solver)
    for _ in range(5):
        env.execute_subgoal(None, 16, policy("push <100, 50>"))
    result = env.execute_subgoal(None, 16, policy("push <100, 50>"))
    assert solver.goals == [[0.1, 0.0, 0.1]]
    assert result["execution"]["watchdog_unstick"] == "lift_then_chunk"
    assert result["execution"]["watchdog_lift"]["primitive_status"] == "reached"
    assert result["executed_steps"] == 19 and len(result["chunk_frames"]) == 19


def test_watchdog_replaces_a_stagnant_motion_with_a_chunk(tmp_path, monkeypatch):
    env, events = watched_env(tmp_path, monkeypatch, z=0.02)
    solver = FakeSolver()
    monkeypatch.setattr(env_tools, "build_planner", lambda raw: solver)
    move = ExecutionAction(control="move", target=[0.1, 0.0, 0.02], step_budget=40)
    results = [env.execute_subgoal(None, 40, move) for _ in range(5)]
    assert results[-1]["execution"]["watchdog_warning"] == STAGNANT
    result = env.execute_subgoal(None, 40, move)
    assert result["execution"]["watchdog_unstick"] == "chunk" and "watchdog_lift" not in result["execution"]
    assert len(solver.goals) == 5 and result["executed_steps"] == 16


# ---- e5 fix B: wait exemption ----

GRIP_WAIT = ExecutionAction(control="move", gripper=-1.0, step_budget=6)


def test_is_wait():
    assert is_wait(ExecutionAction(control="hold")) and is_wait(GRIP_WAIT)
    assert is_wait(policy("remain static")) and is_wait(policy(" Remain static. "))
    assert not is_wait(policy(None)) and not is_wait(policy("remain static at <10, 20>"))
    assert not is_wait(policy("press the button at <10, 20> to stop"))
    assert not is_wait(ExecutionAction(control="move", target=[0.1, 0, 0.1], gripper=-1.0, step_budget=40))
    assert not is_wait(ExecutionAction(control="press", target=[0.1, 0, 0.1], step_budget=40))
    assert not is_wait(ExecutionAction(control="pick", target=[0.1, 0, 0.02], step_budget=80))


def test_waits_count_without_the_exemption():
    dog = LoopWatchdog()
    assert dog.wait_exempt is False
    assert still(dog, GRIP_WAIT, 5) == ("R5", STAGNANT) and dog.check(GRIP_WAIT) == "R5"


def test_exempt_waits_are_not_checked_or_recorded():
    dog, rest, a, b = LoopWatchdog(wait_exempt=True), policy("remain static"), policy("pick <10, 10>"), policy("place <90, 90>")
    assert still(dog, GRIP_WAIT, 10) is None and still(dog, rest, 10) is None and dog.records == []
    assert dog.check(GRIP_WAIT) is None and dog.check(rest) is None
    for action in (a, GRIP_WAIT, a, rest, a, GRIP_WAIT, a):
        assert still(dog, action) is None
    assert still(dog, a) == ("R5", STAGNANT) and dog.check(a) == "R5" and dog.check(GRIP_WAIT) is None
    dog.clear()
    for action in (a, b, rest, a, GRIP_WAIT, b):
        assert still(dog, action) is None
    assert still(dog, a) == ("R6", OSCILLATING) and dog.check(b) == "R6"


def test_fixb_adapter_exempts_waits_in_the_env_tool(tmp_path, monkeypatch):
    env, events = execution_env(tmp_path, monkeypatch, "e5wd_fixb")
    assert env.adapter.capabilities.watchdog_wait_exempt is True
    env._watchdog = LoopWatchdog(wait_exempt=True)
    monkeypatch.setattr(env, "_tcp_position", lambda: np.array([0.1, 0.0, 0.2]))
    solver = FakeSolver()
    monkeypatch.setattr(env_tools, "build_planner", lambda raw: solver)
    waits = [env.execute_subgoal(None, 6, GRIP_WAIT) for _ in range(8)]
    waits += [env.execute_subgoal(None, 16, policy("remain static")) for _ in range(8)]
    assert all(r["execution"]["watchdog_exempt"] is True for r in waits)
    assert not any(k.startswith("watchdog_") and k != "watchdog_exempt" for r in waits for k in r["execution"])
    assert [r["executed_steps"] for r in waits] == [6] * 8 + [16] * 8 and env._watchdog.records == []
    assert events == [("infer", "remain static")] * 8
    results = []
    for _ in range(5):
        results.append(env.execute_subgoal(None, 16, policy("pick the cube at <100, 50>")))
        env.execute_subgoal(None, 6, GRIP_WAIT)
    assert "watchdog_exempt" not in results[0]["execution"]
    assert results[-1]["execution"]["watchdog_warning"] == STAGNANT
    result = env.execute_subgoal(None, 16, policy("pick the cube at <100, 50>"))
    assert result["execution"]["watchdog_unstick"] == "chunk" and result["execution"]["watchdog_rule"] == "R5"


def test_e5wd_adapter_still_replaces_repeated_waits(tmp_path, monkeypatch):
    env, events = watched_env(tmp_path, monkeypatch)
    solver = FakeSolver()
    monkeypatch.setattr(env_tools, "build_planner", lambda raw: solver)
    results = [env.execute_subgoal(None, 6, GRIP_WAIT) for _ in range(6)]
    assert results[4]["execution"]["watchdog_warning"] == STAGNANT
    assert results[5]["execution"]["watchdog_unstick"] == "chunk" and results[5]["executed_steps"] == 16
    assert not any("watchdog_exempt" in r["execution"] for r in results)


def test_adapter_flags_and_configs():
    with pytest.raises(ValueError, match="need primitives"):
        PolicyAdapter(PolicyCapabilities(macros=True))
    with pytest.raises(ValueError, match="need primitives"):
        PolicyAdapter(PolicyCapabilities(watchdog=True))
    with pytest.raises(ValueError, match="watchdog_wait_exempt needs watchdog"):
        PolicyAdapter(PolicyCapabilities(primitives=True, watchdog_wait_exempt=True))
    base = json.loads((CONFIG / "policy_symbolic_grounded_e2a.json").read_text())
    assert json.loads((CONFIG / "policy_symbolic_grounded_e5macro.json").read_text()) == {**base, "macros": True}
    assert json.loads((CONFIG / "policy_symbolic_grounded_e5wd.json").read_text()) == {**base, "watchdog": True}
    assert json.loads((CONFIG / "policy_symbolic_grounded_e5wd_fixb.json").read_text()) == {
        **base, "watchdog": True, "watchdog_wait_exempt": True}
    assert adapter("e2a").describe()["macros"] is False and adapter("e2a").describe()["watchdog"] is False
    assert adapter("e5wd").describe()["watchdog_wait_exempt"] is False


# ---- perception: scene graph and demo video ----

K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
T_W2C = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0]])  # 1 m above, looking down


def box_mask(r0, r1, c0, c1, size=64):
    m = np.zeros((size, size), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


def scene():
    image = np.full((64, 64, 3), 128, dtype=np.uint8)
    depth = np.full((64, 64, 1), 1000, dtype=np.int16)
    image[20:26, 20:44] = (200, 30, 30)
    depth[20:26, 20:44] = 950
    depth[50:60, 50:60] = 0
    det = lambda mask, score, label: {"mask": mask, "score": score, "label": label, "box": [0, 0, 1, 1], "centroid": [0, 0]}
    dets = [det(box_mask(20, 26, 20, 44), 0.9, "bar"), det(box_mask(20, 26, 20, 44), 0.5, "bar"),
            det(box_mask(50, 60, 50, 60), 0.4, "hole"), det(box_mask(5, 15, 5, 15), 0.3, "table")]
    return image, depth, dets


def test_scene_graph_back_projects_and_filters():
    image, depth, dets = scene()
    graph = perc3d.scene_graph(dets, image, depth, K, T_W2C)
    assert [o["label"] for o in graph["objects"]] == ["bar"] and graph["objects"][0]["id"] == 0
    bar = graph["objects"][0]
    assert bar["xyz"] == pytest.approx([-0.0048, 0.0902, 0.05], abs=1e-3)
    assert bar["z_top"] == pytest.approx(0.05, abs=1e-3) and abs(bar["yaw"]) < 0.05
    assert bar["extent"][0] > 3 * bar["extent"][1] and bar["color"] == "red"
    assert graph["relations"] == []
    free = graph["free_place_xyz"]
    assert free == pytest.approx([0.0, -0.04, 0.0], abs=1e-6)
    assert np.hypot(free[0] - bar["xyz"][0], free[1] - bar["xyz"][1]) >= 0.12


def test_relations_and_free_place():
    bowl = {"xyz": [0.0, 0.0, 0.025], "extent": [0.2, 0.2, 0.05], "z_top": 0.05}
    on = {"xyz": [0.01, 0.0, 0.07], "extent": [0.04, 0.04, 0.04], "z_top": 0.09}
    rel = perc3d.relations([on, bowl])
    assert {"relation": "on_top_of", "subject": 0, "object": 1} in rel
    assert sum(r["relation"] == "nearest" for r in rel) == 2
    inside = dict(on, xyz=[0.01, 0.0, 0.03])
    assert {"relation": "inside", "subject": 0, "object": 1} in perc3d.relations([inside, bowl])
    assert perc3d.free_place([]) == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    spot = perc3d.free_place([bowl])
    assert 0.12 <= np.hypot(spot[0], spot[1]) <= 0.15


def demo_frames():
    frames = []
    for t in range(10):
        f = np.zeros((32, 32, 3), dtype=np.uint8)
        c0 = 2 + 3 * max(0, min(t, 6) - 2)
        f[10:16, c0:c0 + 6] = 255
        frames.append(f)
    return frames


def fake_track(calls):
    def track(frames, queries):
        calls.append(queries)
        rc = np.zeros((len(frames), len(queries), 2), dtype=np.float32)
        for t in range(len(frames)):
            rc[t, :, 0], rc[t, :, 1] = 12.5, 7.5 + 3 * max(0, min(t, 6) - 2)
        return {"rc": rc, "visible": np.ones((len(frames), len(queries)), dtype=bool)}
    return track


def test_demo_events_segment_track_and_waypoints():
    calls = []
    depth = np.full((32, 32, 1), 1000, dtype=np.int16)
    out = perc3d.demo_events(demo_frames(), fake_track(calls), depth, K, T_W2C)
    assert out["n_frames"] == 10 and len(out["events"]) == 1
    ev = out["events"][0]
    assert (ev["start_frame"], ev["end_frame"]) == (2, 6)
    assert ev["start_rc"] == [12.5, 7.5] and ev["end_rc"] == [12.5, 13.5]
    assert ev["motion_box"] == [10, 2, 15, 19]
    assert [c["pixels"] for c in ev["net_change"]] == [36, 36]
    assert calls == [[[2, 12.5, 7.5]]]
    assert [p[2] for p in ev["trajectory"]] == [7.5, 10.5, 13.5, 16.5, 19.5]
    assert [(w["frame"], w["rc"]) for w in out["waypoints"]] == [(2, [12.5, 7.5]), (6, [12.5, 19.5])]
    assert len(ev["end_xyz"]) == 3 and ev["end_xyz"][2] == pytest.approx(0.0, abs=1e-6)


def test_demo_events_single_pair_change_is_an_event():
    # As in the VideoUnmask demonstration: two objects appear between frames 3 and 4, nothing else moves.
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(8)]
    for f in frames[4:]:
        f[4:10, 4:10] = 255
        f[20:26, 20:26] = 255
    calls = []
    out = perc3d.demo_events(frames, fake_track(calls))
    assert len(out["events"]) == 1 and len(calls) == 1
    ev = out["events"][0]
    assert (ev["start_frame"], ev["end_frame"]) == (3, 4) and ev["start_rc"] == ev["end_rc"]
    assert [c["pixels"] for c in ev["net_change"]] == [36, 36] and len(ev["trajectory"]) == 2


def test_demo_events_without_motion_or_video():
    calls = []
    still_frames = [np.zeros((32, 32, 3), dtype=np.uint8)] * 6
    assert perc3d.demo_events(still_frames, fake_track(calls)) == {"events": [], "waypoints": [], "n_frames": 6}
    assert perc3d.demo_events([], fake_track(calls)) == {"events": [], "waypoints": [], "n_frames": 0}
    assert calls == []
    with pytest.raises(ValueError, match="same-size uint8"):
        perc3d.demo_events([np.zeros((32, 32, 3), dtype=np.uint8), np.zeros((16, 16, 3), dtype=np.uint8)], fake_track(calls))


def fm_vision(tools, replies):
    vision = FMVision.__new__(FMVision)
    vision.url, vision.timeout, vision.tools, vision.config = "http://fake", 1, frozenset(tools), {}
    vision.reset_stats()
    vision.posts = []

    def post(route, payload):
        vision.posts.append(route)
        return replies[route](payload)
    vision._post = post
    return vision


def test_fm_vision_perception_tools():
    assert PERC3D_TOOLS <= VISION_TOOLS and FM_TOOLS == {"detect", "track"}
    with pytest.raises(ValueError, match="non-empty subset"):
        FMVision("http://unused", tools=["bogus"])
    image, depth, dets = scene()
    vision = fm_vision(FM_TOOLS, {})
    with pytest.raises(ToolInputError, match="not available"):
        vision.get_scene_graph(image, depth, K, T_W2C, ["bar"])
    calls = []
    vision = fm_vision(PERC3D_TOOLS, {"detect_masks": lambda p: dets, "track": lambda p: fake_track(calls)(p["frames"], p["points"])})
    graph = vision.get_scene_graph(image, depth, K, T_W2C, ["bar"])
    assert [o["label"] for o in graph["objects"]] == ["bar"] and vision.posts == ["detect_masks"]
    with pytest.raises(ToolInputError, match="aligned"):
        vision.get_scene_graph(image, depth[:10], K, T_W2C, ["bar"])
    out = vision.analyze_demo_video(demo_frames())
    assert len(out["events"]) == 1 and "end_xyz" not in out["events"][0]
    with pytest.raises(ToolInputError, match="same-size uint8"):
        vision.analyze_demo_video([np.zeros((4, 4), dtype=np.float32)])
    assert vision.stats()["calls"]["get_scene_graph"]["n"] == 2
    assert vision.stats()["calls"]["analyze_demo_video"]["n"] == 2 and "track" not in vision.stats()["calls"]


PERC_TRACKER = '''
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

class WorkingMemoryTracker(BaseMemoryTracker):
    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        graph = vision_tool.get_scene_graph(initial_obs["front_image"], None, None, None, ["cube"])
        video = vision_tool.analyze_demo_video(initial_obs.get("demo_frames") or [])
        self.found = len(graph["objects"]) + len(video["events"])

    def get_action(self):
        return ExecutionAction(step_budget=16)

    def update_step(self, step_idx, subgoal, outcome, **kwargs):
        pass

    def get_context_summary(self):
        return f"found {self.found}"
'''


def test_preflight_vision_has_the_perception_tools():
    valid, error = CodeVerifier.verify_contract(PERC_TRACKER, adapter("e2a").describe())
    assert valid, error


def test_fm_tools_flag_accepts_the_perception_tools():
    from avo_vla.main import parse_args
    base = ["--dataset", "val", "--no_vision", "--fm_url", "http://fake", "--module_path", "x.py"]
    assert parse_args(base + ["--fm_tools", "detect,track,get_scene_graph,analyze_demo_video"]).fm_tools.count(",") == 3
    with pytest.raises(SystemExit):
        parse_args(base + ["--fm_tools", "detect,segment"])

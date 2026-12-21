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
"""The episode loop: the Offline tier, who is blamed for what, evaluation over seeds, and the tier helper."""
import pytest

import _programs as P
from x_harness.benchmarks import make_benchmark
from x_harness.core.errors import InfrastructureError, SplitViolation
from x_harness.harness.runner import TIERS, evaluate, recommend_tier, run_episode
from x_harness.program.host import ProgramHost


def one(source, task="pick_cube", seed=1000, **bench):
    benchmark = make_benchmark("mock", **bench)
    episode = benchmark.make_episode(task, seed)
    return run_episode(ProgramHost(source), episode, benchmark.make_vision(task)), episode


def test_offline_program_runs_to_success_with_no_model_call():
    result, episode = one(P.pick())
    assert result["status"] == "success" and result["success"] and result["tier"] == "offline"
    assert result["actions"] == 4 and result["steps"] == 4 and result["vlm_calls"] == 0 and result["rescue"] is None
    assert result["latency"]["get_action"]["n"] == 4 and result["latency"]["get_action"]["median_ms"] < 50
    assert result["vision"]["calls"] == 1 and len(result["program_sha256"]) == 64


def test_the_harness_adds_memory_the_policy_alone_lacks():
    bench = make_benchmark("mock")
    seeds = bench.seeds("train")
    alone = evaluate(bench, P.POLICY_ALONE, "button_unmask_swap", seeds)
    harness = evaluate(bench, P.swap(track=True), "button_unmask_swap", seeds)
    assert (alone["successes"], harness["successes"], harness["n"]) == (0, 10, 10)
    assert alone["episodes"][0]["status"] == "step_limit" and 0 < alone["progress"] < 0.5 and harness["rate"] == 1.0
    assert evaluate(bench, P.POLICY_ALONE, "pick_cube", seeds)["successes"] == 10      # trained skill: delegate


BROKEN = {
    "raises": ("    def get_action(self):\n        return {}['missing']", "get_action: KeyError"),
    "not a dict": ("    def get_action(self):\n        return 'move'", "get_action returned str"),
    "bad control": ("    def get_action(self):\n        return {'control': 'fly'}", "control must be one of"),
    "out of bounds": ("    def get_action(self):\n        return {'control': 'move', 'xyz': [9, 0, 0]}",
                      "x=9.000 is outside"),
    "vision misuse": ("    def get_action(self):\n        return {'control': 'hold', 'steps': 1}\n"
                      "    def set_task(self, instruction, obs, vision):\n        vision.detect('no image', 'x')",
                      "set_task: ValueError: image must be a uint8"),
}


@pytest.mark.parametrize("name", sorted(BROKEN))
def test_a_program_fault_fails_the_episode_and_names_the_fault(name):
    body, message = BROKEN[name]
    head = "class Program:\n    def set_task(self, instruction, obs, vision):\n        pass\n"
    tail = "\n    def update_step(self, outcome, obs, vision):\n        pass\n"
    result, episode = one(head + body + tail)
    assert result["status"] == "program_error" and not result["success"] and message in result["program_error"]


def test_infrastructure_faults_are_not_scored():
    with pytest.raises(InfrastructureError, match="without a base policy"):
        one(P.POLICY_ALONE, policy=None)

    def down(obs, instruction):
        raise InfrastructureError("policy server unreachable")
    with pytest.raises(InfrastructureError, match="policy server unreachable"):
        evaluate(make_benchmark("mock", policy=down), P.POLICY_ALONE, "pick_cube", [1000, 1001])


def test_a_program_that_never_uses_the_budget_is_stopped():
    from x_harness.benchmarks.base import Episode
    from x_harness.harness import rescue as R
    from x_harness.harness.vlm import ScriptedVLM

    class ZeroStepEpisode(Episode):
        """An episode whose "noop" control consumes 0 env steps so a looping program triggers actions >= limit."""
        task, seed, budget, instruction = "zero", 1000, 4, "finish"

        def __init__(self):
            self.steps, self.success, self.done_called = 0, False, False

        @property
        def over(self):
            return self.done_called or self.steps >= self.budget

        def observe(self):
            return {"tcp": {"xyz": [0.0, 0.0, 0.0]}, "controls": ["noop", "done"],
                    "remaining_steps": self.budget - self.steps, "env_step": self.steps}

        def execute(self, action):
            if action["control"] == "done":
                self.done_called = True
                return {"control": "done", "status": "done", "steps": 0}
            return {"control": action["control"], "status": "ok", "steps": 0}

    stuck = ("class Program:\n    def set_task(self, instruction, obs, vision):\n        pass\n"
             "    def get_action(self):\n        return {'control': 'noop'}\n"
             "    def update_step(self, outcome, obs, vision):\n        pass\n")
    vision = make_benchmark("mock").make_vision()
    # Offline: stuck guard stops the program with program_error
    res_off = run_episode(ProgramHost(stuck), ZeroStepEpisode(), vision)
    assert res_off["status"] == "program_error" and "the program is stuck" in res_off["program_error"]

    # Semi-online: stuck guard hands over to Rescue instead of silently ending without rescue
    rescue = R.Rescue(ScriptedVLM(['{"control": "done"}']))
    res_semi = run_episode(ProgramHost(stuck), ZeroStepEpisode(), vision, rescue=rescue)
    assert res_semi["status"] == "rescue_done" and res_semi["rescue"]["triggers"][0]["trigger"] == "program_error"


def test_evaluate_rows_and_splits(tmp_path):
    bench = make_benchmark("mock")
    report = evaluate(bench, P.pick("left"), "pick_cube", [1000, 1001, 1002])
    assert (report["successes"], report["n"], report["split"]) == (2, 3, "train")
    rows = {r["seed"]: r for r in report["episodes"]}
    assert rows[1001]["status"] == "done" and rows[1001]["progress"] < 0.1 and rows[1000]["progress"] == 1.0
    assert rows[1001]["diagnostics"]["actions"][-1]["action"]["control"] == "done"
    with pytest.raises(SplitViolation):
        evaluate(bench, P.pick(), "pick_cube", [0, 1], split="test")
    opened = make_benchmark("mock", allow_test=True, test_log=tmp_path / "log.jsonl")
    held_out = evaluate(opened, P.pick(), "pick_cube", [0, 1, 2], split="test")
    assert held_out["successes"] == 3 and "diagnostics" not in held_out["episodes"][0]
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 3
    for bad in (dict(tier="online"), dict(tier="semi_online"), dict(tier="full_online")):
        with pytest.raises(ValueError):
            evaluate(bench, P.pick(), "pick_cube", [1000], **bad)
    assert TIERS == ("offline", "semi_online", "full_online")


def test_structured_forms_run_through_the_same_loop():
    coro = '''
class Program:
    def __init__(self, instruction, ctx):
        self.instruction = instruction

    def run(self, ctx):
        while True:
            ctx = yield {"control": "policy", "instruction": self.instruction, "steps": 8}
'''
    bench = make_benchmark("mock")
    assert evaluate(bench, coro, "pick_cube", [1000, 1001], form="coro")["successes"] == 2


def test_recommend_tier_follows_the_takeaways():
    trained = recommend_tier()
    assert (trained["tier"], trained["policy_use"], trained["evolve_rounds"]) == ("offline", "delegate", 8)
    shifted = recommend_tier(in_distribution=False, offline_success=0.6)
    assert (shifted["tier"], shifted["policy_use"]) == ("semi_online", "subgoals_and_logic")
    assert recommend_tier(needs_memory_or_logic=True, offline_success=0.95)["tier"] == "offline"
    assert recommend_tier(has_policy=False)["policy_use"] == "primitives"
    assert "depth" in " ".join(recommend_tier(has_policy=False, accurate_depth=False)["why"])
    cold = recommend_tier(train_episodes=0)
    assert (cold["tier"], cold["evolve_rounds"]) == ("semi_online", 0)
    assert recommend_tier(train_episodes=0, vlm_at_test_time=False)["tier"] == "offline"
    assert recommend_tier(train_episodes=5)["evolve_rounds"] == 4


def test_clone_obs_lazily_isolates_sim_cameras_mapping():
    import copy
    import numpy as np
    from x_harness.benchmarks.sim import _Cameras
    from x_harness.harness.runner import _clone_obs

    rendered = []

    def render(name):
        rendered.append(name)
        return {"rgb": np.full((8, 8, 3), 42, dtype=np.uint8), "meta": {"cam": name}}

    cams = _Cameras(["front", "wrist"], render)
    obs = {"cameras": cams, "tcp": {"xyz": [0.1, 0.2, 0.3]}}
    cloned = _clone_obs(obs)
    assert isinstance(obs["cameras"], dict) and isinstance(cloned["cameras"], dict)
    assert rendered == []                                         # cloning must not eagerly render any camera
    assert "None" not in repr(cams) and "None" not in repr(cloned["cameras"])
    assert rendered == []                                         # repr must not eagerly render any camera

    # Lazy values() iteration only renders visited cameras
    for cam in cloned["cameras"].values():
        assert cam["meta"]["cam"] == "front"
        break
    assert rendered == ["front"]                                  # unread wrist camera still untouched

    # .get() returns the rendered/cloned dict (not None) and handles missing keys
    front = cloned["cameras"].get("front")
    assert isinstance(front, dict) and front["meta"]["cam"] == "front"
    assert cloned["cameras"].get("missing", "fallback") == "fallback"
    assert rendered == ["front"]

    front["rgb"][:] = 0
    front["meta"]["cam"] = "mutated"
    assert int(cams["front"]["rgb"].min()) == 42                  # underlying _Cameras cache stays pristine
    assert cams["front"]["meta"]["cam"] == "front"
    assert rendered == ["front"]

    # Both _Cameras and _ClonedMapping refuse mutation as read-only dict subclasses
    for target in (cams, cloned["cameras"]):
        with pytest.raises(TypeError):
            target["front"] = {}
        with pytest.raises(TypeError):
            target.clear()
        with pytest.raises(TypeError):
            target.pop("front")

    # copy.deepcopy succeeds and returns isolated plain dicts with rendered RGB arrays
    deep_obs = copy.deepcopy(obs)
    deep_cloned = copy.deepcopy(cloned)
    assert type(deep_obs["cameras"]) is dict and type(deep_cloned["cameras"]) is dict
    assert int(deep_obs["cameras"]["front"]["rgb"].min()) == 42
    assert int(deep_cloned["cameras"]["wrist"]["rgb"].min()) == 42
    deep_obs["cameras"]["front"]["rgb"][:] = 7
    deep_cloned["cameras"]["wrist"]["rgb"][:] = 9
    assert int(cams["front"]["rgb"].min()) == 42
    assert int(cams["wrist"]["rgb"].min()) == 42

    # dict merge operators (| and reflected |) return plain dicts with rendered values
    merged_left = cams | {"extra": 1}
    merged_right = {"extra": 1} | cloned["cameras"]
    assert type(merged_left) is dict and merged_left["extra"] == 1
    assert merged_left["front"]["meta"]["cam"] == "front" and merged_left["wrist"]["meta"]["cam"] == "wrist"
    assert type(merged_right) is dict and merged_right["extra"] == 1
    assert merged_right["front"]["meta"]["cam"] == "front" and merged_right["wrist"]["meta"]["cam"] == "wrist"


def test_runner_stamps_deterministic_monotonic_snapshot_ids_without_eager_camera_reads():
    from x_harness.benchmarks.sim import _Cameras
    from x_harness.harness.runner import _stamp_obs

    rendered = []
    cams = _Cameras(["front"], lambda n: (rendered.append(n), {"rgb": n})[1])
    raw = {"cameras": cams, "tcp": {"xyz": [0.0, 0.0, 0.0]}}
    s0 = _stamp_obs(raw, 0, 0)
    s1 = _stamp_obs(raw, 3, 1)
    assert s0["snapshot_id"] == "s0_0" and s1["snapshot_id"] == "s3_1"
    assert "snapshot_id" not in raw and "snapshot_ts" not in s0     # caller dict untouched, deterministic only
    assert rendered == []                                           # lazy cameras never rendered by stamping

    # End-to-end episode sees monotonic snapshot_ids in set_task and update_step
    prog = (
        "class Program:\n"
        "    def set_task(self, instruction, obs, vision):\n"
        "        self.ids = [obs['snapshot_id']]\n"
        "        self.n = 0\n"
        "    def get_action(self):\n"
        "        self.n += 1\n"
        "        if self.n <= 2:\n"
        "            return {'control': 'hold', 'steps': 1}\n"
        "        if len(self.ids) != 3 or self.ids[0] != 's0_0' or self.ids[1] != 's1_1' or self.ids[2] != 's2_2':\n"
        "            raise AssertionError(f'bad ids: {self.ids}')\n"
        "        return {'control': 'done'}\n"
        "    def update_step(self, outcome, obs, vision):\n"
        "        self.ids.append(obs['snapshot_id'])\n"
    )
    res, _ = one(prog)
    assert res["status"] == "done" and res["program_error"] is None

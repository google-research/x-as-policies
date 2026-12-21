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
"""Semi-online rescue: the watchdog's triggers, the rules, the bounded take-over with a scripted model, the
records and their check, and the Full-online tier."""
import json

import pytest

import _programs as P
from x_harness.benchmarks import make_benchmark
from x_harness.harness import rescue as R
from x_harness.harness.runner import evaluate, run_episode, run_full_online
from x_harness.harness.vlm import ScriptedVLM, VLMError, request_text
from x_harness.program.host import ProgramHost


def obs(xyz, jaw, step=0):
    return {"tcp": {"xyz": list(xyz), "gripper_opening_m": jaw}, "env_step": step}


def move(status="reached", steps=1, **more):
    return dict({"control": "move", "status": status, "steps": steps}, **more)


# ---------------------------------------------------------------- the watchdog
def test_blocked_moves_needs_two_in_a_row():
    wd = R.Watchdog()
    assert wd.observe(move("unreachable"), obs([0, 0, 0.1], 0.08)) is None
    assert wd.observe(move("reached"), obs([0.1, 0, 0.1], 0.08)) is None            # an arrival resets the run
    assert wd.observe(move("unreachable"), obs([0.1, 0, 0.1], 0.08)) is None
    assert wd.observe(move("reached", contact_stall=True), obs([0.1, 0, 0.1], 0.08)) == "blocked_moves"
    assert wd.observe(move("short"), obs([0.1, 0, 0.1], 0.08)) is None               # the run restarted
    assert [f["trigger"] for f in wd.fired] == ["blocked_moves"]
    silent = R.Watchdog(enabled=False)
    for _ in range(2):
        assert silent.observe(move("unreachable"), obs([0, 0, 0.1], 0.08)) is None
    assert silent.fired                                                              # recorded, not returned


def test_empty_jaw_and_drop():
    wd = R.Watchdog()
    wd.observe(move(), obs([0, 0, 0.02], 0.08))                                      # open above the object
    wd.observe({"control": "gripper", "status": "reached", "steps": 1}, obs([0, 0, 0.02], 0.0))   # closed on nothing
    assert wd.observe(move(), obs([0, 0, 0.10], 0.0)) == "empty_jaw"                 # and lifted
    assert wd.observe(move(), obs([0, 0, 0.20], 0.0)) is None                        # needs a new grasp attempt
    held = R.Watchdog()
    held.observe(move(), obs([0, 0, 0.1], 0.02))                                     # holding (jaw 0.02)
    assert held.observe(move(), obs([0.1, 0, 0.1], 0.0)) == "drop"                   # reads empty, nothing commanded
    released = R.Watchdog()
    released.observe(move(), obs([0, 0, 0.1], 0.02))
    assert released.observe({"control": "gripper", "status": "reached", "steps": 1},
                            obs([0, 0, 0.1], 0.0)) is None                           # a commanded release is no drop
    carried = R.Watchdog()
    carried.observe(move(), obs([0, 0, 0.1], 0.02))
    assert carried.observe(dict(move(), action={"control": "move", "gripper": 1.0}), obs([0, 0, 0.1], 0.0)) is None


def test_stagnation_counts_policy_and_move_steps_only():
    wd = R.Watchdog(R.Thresholds(stagnation_steps=20))
    policy = {"control": "policy", "status": "done", "steps": 8}
    assert wd.observe(policy, obs([0, 0, 0.1], 0.08)) is None
    assert wd.observe({"control": "hold", "status": "done", "steps": 50}, obs([0, 0, 0.1], 0.08)) is None
    assert wd.observe(policy, obs([0.001, 0, 0.1], 0.08)) is None                    # 16 steps so far
    assert wd.observe(policy, obs([0.002, 0, 0.1], 0.08)) == "stagnation"            # 24 steps, nothing moved
    moving = R.Watchdog(R.Thresholds(stagnation_steps=20))
    for i in range(6):
        assert moving.observe(policy, obs([0.02 * i, 0, 0.1], 0.08)) is None


def test_no_progress_window_raises_a_flag_not_a_trigger():
    wd = R.Watchdog(R.Thresholds(stagnation_steps=10 ** 6, noprog_min_steps=16))
    policy = {"control": "policy", "status": "done", "steps": 8}
    flags = []
    for i in range(5):                                           # wandering inside a 3.5 cm ball
        assert wd.observe(policy, obs([0.01 * (i % 2), 0.01, 0.1], 0.08, step=8 * i), step_lim=40) is None
        flags.append(wd.consume_noprog())
    assert flags == [False, False, True, False, True] and wd.noprog_hits[0]["window_steps"] == 16   # 16 steps each
    assert R.noprog_steps(40, 16) == 16 and R.noprog_steps(1000) == 250 and R.noprog_steps(None) is None
    away = R.Watchdog(R.Thresholds(stagnation_steps=10 ** 6, noprog_min_steps=16))
    for i in range(5):
        away.observe(policy, obs([0.05 * i, 0, 0.1], 0.08), step_lim=40)
    assert not away.noprog_hits
    two_arm = {"tcp": {"left": {"xyz": [0, 0, 0], "gripper_opening_m": 0.05}, "right": {"xyz": [1, 0, 0]}}}
    assert set(R.tcp_arms(two_arm)) == {"left", "right"} and R.tcp_arms({"tcp": {"xyz": [0, "x", 0]}}) == {}


# ---------------------------------------------------------------- the rules
def test_rules():
    assert R.predone_due(10, 100, 0) and not R.predone_due(90, 100, 0) and not R.predone_due(10, 100, 2)
    assert R.late_due(82, 100) and not R.late_due(81, 100) and not R.late_due(82, 0)
    assert R.progress_due(90, 100, False, True, 0) == "late_incomplete"
    assert R.progress_due(90, 100, True, True, 1) == "no_progress" and R.progress_due(90, 100, True, True, 2) is None
    assert R.progress_fires("no_progress", False) and not R.progress_fires("no_progress", None)
    assert not R.progress_fires("late_incomplete", True) and R.drop_due(1) and not R.drop_due(2)
    with pytest.raises(ValueError):
        R.progress_fires("stagnation", False)
    assert R.turn_deadline(2400) == 420 and R.turn_deadline(100) == 100 and R.turn_deadline(59) is None
    assert R.rescue_mode(None) == "full_watchdog" and not R.layer1_watch("undone_only")
    with pytest.raises(R.Refused):
        R.rescue_mode("always")
    assert R.trigger_allowed("full_watchdog", "stagnation") and not R.trigger_allowed("undone_only", "stagnation")
    assert R.trigger_allowed("undone_only", "program_error")
    assert R.handback_allowed("full_watchdog", 0) and not R.handback_allowed("full_watchdog", 1)
    assert not R.handback_allowed("undone_only", 0) and R.undone_due(0) and not R.undone_due(1)
    assert (R.MAX_RESCUE_TURNS, R.PREDONE_MAX, R.NOPROG_MAX, R.DROP_MAX, len(R.TRIGGERS)) == (24, 2, 2, 2, 9)
    assert [R.yes_no(t) for t in ("Yes.", "**no**, it stalled", "unclear", "", None, "'yes'")] == [
        True, False, None, None, None, True]
    assert R.first_json_object('Sure: {"control": "hold", "steps": 2} then more') == {"control": "hold", "steps": 2}
    with pytest.raises(ValueError):
        R.first_json_object("no json here {broken")


# ---------------------------------------------------------------- the take-over, end to end on the mock benchmark
def setup(task="button_unmask_swap", seed=1000, source=None, **bench):
    benchmark = make_benchmark("mock", **bench)
    episode = benchmark.make_episode(task, seed)
    return benchmark, episode, ProgramHost(source or P.swap(track=False)), benchmark.make_vision(task)


def target_of(episode):
    x, y, _ = episode.sim.cover_a_xyz
    return [float(x), float(y), 0.025]


def test_a_rejected_done_hands_over_and_the_model_finishes_the_task():
    benchmark, episode, host, vision = setup()

    def script(contents, system):
        text = request_text(contents)
        if "is the task complete" in text:
            return "No. The gripper closed over the wrong cover."
        if "Earlier turns" not in text:
            return json.dumps({"control": "gripper", "value": 1.0})                 # turn 1: open again
        if "turn 2" not in text:
            return "I will move over the other cover: " + json.dumps({"control": "move", "xyz": target_of(episode)})
        return json.dumps({"control": "gripper", "value": -1.0})
    vlm = ScriptedVLM(script)
    rescue = R.Rescue(vlm, thresholds=R.PRESETS["mock"], describe=benchmark.describe())
    result = run_episode(host, episode, vision, rescue=rescue)
    assert result["status"] == "success" and result["success"] and result["tier"] == "semi_online"
    summary = result["rescue"]
    assert summary["turns"] == 3 and summary["vlm_calls"] == 4 and summary["problems"] == []
    assert [t["trigger"] for t in summary["triggers"]] == ["predone_reject"]
    kinds = [(r["kind"], r["trigger"], r["outcome"]) for r in rescue.records]
    assert kinds[:3] == [("layer1_end", None, "done"), ("predone_check", None, "no"), ("trigger", "predone_reject", None)]
    assert [k[0] for k in kinds[3:]] == ["turn", "turn", "turn"] and kinds[3][2] == "gripper: reached"
    turn_request = vlm.requests[1]
    prompt = request_text(turn_request["contents"])
    assert "Why you were called: predone_reject" in prompt and "Turn 1 of 24" in prompt and '"handback"' in prompt
    assert '{"control": "move", "xyz": [x, y, z]' in prompt                      # the benchmark's action format
    assert any(getattr(part, "shape", None) == (96, 96, 3) for part in turn_request["contents"])    # the camera view


def test_a_confirmed_done_and_an_unanswered_question_leave_the_program_alone():
    benchmark, episode, host, vision = setup(source=P.swap(track=True))
    result = run_episode(host, episode, vision, rescue=R.Rescue(ScriptedVLM([]), thresholds=R.PRESETS["mock"]))
    assert result["status"] == "success" and result["vlm_calls"] == 0          # success ends the episode: no question
    benchmark, episode, host, vision = setup()
    yes = R.Rescue(ScriptedVLM(["yes"]), thresholds=R.PRESETS["mock"])
    result = run_episode(host, episode, vision, rescue=yes)
    assert result["status"] == "done" and not result["success"] and yes.turns == 0
    assert [r["kind"] for r in yes.records] == ["layer1_end", "predone_check"]


def test_blocked_moves_trigger_handback_and_program_error():
    walls = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.n, self.notes = 0, []

    def get_action(self):
        self.n += 1
        return {"control": "move", "xyz": [0.9, 0.0, 0.1]} if self.n <= 2 else {}["missing"]

    def update_step(self, outcome, obs, vision):
        self.notes.append(outcome["control"])
'''
    benchmark, episode, host, vision = setup(source=walls)
    replies = [json.dumps({"control": "handback"}),                              # after blocked_moves
               "not json", json.dumps({"control": "move", "xyz": [9, 9, 9]}),    # after program_error: two bad turns
               json.dumps({"control": "abort"})]
    rescue = R.Rescue(ScriptedVLM(replies), thresholds=R.PRESETS["mock"])
    result = run_episode(host, episode, vision, rescue=rescue)
    assert result["status"] == "aborted" and not result["success"] and "KeyError" in result["program_error"]
    assert [t["trigger"] for t in rescue.triggers] == ["blocked_moves", "program_error"]
    assert host.program.notes == ["move", "move", "rescue"]                      # the program was told of the handback
    outcomes = [r["outcome"] for r in rescue.records if r["kind"] == "turn"]
    assert outcomes[0] == "handback" and outcomes[1].startswith("invalid: no JSON")
    assert "x=9.000 is outside" in outcomes[2] and outcomes[3] == "abort"
    assert rescue.summary()["problems"] == [] and episode.steps == 2             # refused turns cost no env step


def test_turn_budget_deadline_and_time_budget_end_the_rescue():
    hold = json.dumps({"control": "hold", "steps": 1})
    benchmark, episode, host, vision = setup()
    few = R.Rescue(ScriptedVLM(["no", hold, hold, hold]), thresholds=R.PRESETS["mock"], max_turns=2)
    assert run_episode(host, episode, vision, rescue=few)["status"] == "rescue_exhausted"
    assert few.records[-1]["outcome"] == "turns: 2 of 2 used" and few.turns == 2

    def timeout(contents, system):
        if "is the task complete" in request_text(contents):
            return "no"
        raise VLMError(408, "timed out")
    benchmark, episode, host, vision = setup()
    late = R.Rescue(ScriptedVLM(timeout), thresholds=R.PRESETS["mock"])
    assert run_episode(host, episode, vision, rescue=late)["status"] == "rescue_exhausted"
    assert [r["outcome"][:9] for r in late.records[-2:]] == ["deadline:", "deadline:"]

    clock = iter(range(0, 10 ** 6, 500))                                         # every model turn takes 500 s
    benchmark, episode, host, vision = setup()
    slow = R.Rescue(ScriptedVLM(lambda c, s: "no" if "complete" in request_text(c) else hold),
                    thresholds=R.PRESETS["mock"], episode_s=1000, clock=lambda: next(clock))
    assert run_episode(host, episode, vision, rescue=slow)["status"] == "rescue_exhausted"
    assert slow.records[-1]["outcome"].startswith("budget:") and slow.turns == 2 and slow.budget_left == 0.0

    def outage(contents, system):
        raise VLMError(500, "server error")
    benchmark, episode, host, vision = setup()
    with pytest.raises(VLMError):                                                # an outage is never scored
        run_episode(host, episode, vision, rescue=R.Rescue(ScriptedVLM(outage), thresholds=R.PRESETS["mock"]))


def test_undone_only_asks_once_at_the_end_and_never_hands_back():
    benchmark, episode, host, vision = setup()
    x, y, _ = target_of(episode)                                   # before the swap; the cover ends up mirrored
    replies = ["no", json.dumps({"control": "handback"}), json.dumps({"control": "gripper", "value": 1.0}),
               json.dumps({"control": "move", "xyz": [-x, -y, 0.025]}),
               json.dumps({"control": "gripper", "value": -1.0})]
    rescue = R.Rescue(ScriptedVLM(replies), mode="undone_only")
    result = run_episode(host, episode, vision, rescue=rescue)
    assert result["success"] and rescue.wd is None and [t["trigger"] for t in rescue.triggers] == ["layer1_undone"]
    assert [r["outcome"] for r in rescue.records if r["kind"] == "turn"][0] == "handback refused"
    assert rescue.summary()["problems"] == [] and '"handback"' not in rescue.turn_prompt("layer1_undone", None, [])
    benchmark, episode, host, vision = setup()
    quiet = R.Rescue(ScriptedVLM(["I cannot tell."]), mode="undone_only")
    assert run_episode(host, episode, vision, rescue=quiet)["status"] == "done" and quiet.turns == 0


def test_records_are_checked_against_the_rules():
    rec = R.rescue_record
    ok = [rec("progress_check", "full_watchdog", trigger="late_incomplete", outcome="no"),
          rec("trigger", "full_watchdog", trigger="late_incomplete"),
          rec("turn", "full_watchdog", trigger="late_incomplete", turn=1, outcome="hold: done")]
    assert R.check_records(ok, "full_watchdog") == []
    assert "without its question answered no" in " ".join(R.check_records(ok[1:]))
    yes = [dict(ok[0], outcome="yes")] + ok[1:]
    assert "without its question answered no" in " ".join(R.check_records(yes))
    many = [rec("progress_check", "full_watchdog", trigger="no_progress", outcome="yes")] * 3
    assert "3 progress questions of no_progress" in " ".join(R.check_records(many))
    assert "turns [2]" in " ".join(R.check_records([dict(ok[2], turn=2)]))
    assert "exhausted without a reason" in " ".join(R.check_records([rec("exhausted", "full_watchdog", outcome="?")]))
    assert "rescue modes" in " ".join(R.check_records(ok, "undone_only"))
    with pytest.raises(ValueError, match="undone_only"):
        rec("progress_check", "undone_only", trigger="drop", outcome="no")
    with pytest.raises(ValueError, match="undone_only"):
        rec("trigger", "undone_only", trigger="stagnation")
    undone = [rec("predone_check", "undone_only", outcome="yes"), rec("trigger", "undone_only", trigger="layer1_undone")]
    problems = " ".join(R.check_records(undone))
    assert "after an end-of-program check not answered no" in problems and "layer1_undone without" in problems


# ---------------------------------------------------------------- the other two tiers through evaluate
def test_semi_online_recovers_what_offline_code_misses():
    bench = make_benchmark("mock")
    seeds = bench.seeds("train")[:4]
    offline = evaluate(bench, P.swap(track=False), "button_unmask_swap", seeds)

    def script(contents, system):                                  # a model that reads the mirrored cover position
        text = request_text(contents)
        if "is the task complete" in text:
            return "no"
        if "Earlier turns" not in text:
            return json.dumps({"control": "gripper", "value": 1.0})
        if "turn 2" in text:
            return json.dumps({"control": "gripper", "value": -1.0})
        image = next(p for p in contents if hasattr(p, "shape"))
        graph = bench.make_vision().get_scene_graph(image, DEPTH[0], CAMERA[0], CAMERA[1], ["yellow cover"])
        far = max(graph["objects"], key=lambda o: abs(o["xyz"][0] - FIRST[0]))
        return json.dumps({"control": "move", "xyz": [far["xyz"][0], far["xyz"][1], 0.025]})
    rows = []
    for seed in seeds:
        episode = bench.make_episode("button_unmask_swap", seed)
        cam = episode.observe()["cameras"]["front"]
        FIRST, CAMERA = [float(episode.sim.cube_xyz[0])], (cam["K"], cam["T_w2c"])
        probe = bench.make_episode("button_unmask_swap", seed)
        probe.execute({"control": "hold", "steps": 1})
        DEPTH = [probe.observe()["cameras"]["front"]["depth"]]
        rescue = R.Rescue(ScriptedVLM(script), thresholds=R.PRESETS["mock"], describe=bench.describe())
        rows.append(run_episode(ProgramHost(P.swap(track=False)), episode, bench.make_vision(), rescue=rescue))
    assert offline["successes"] == 0 and sum(r["success"] for r in rows) == 4
    assert all(r["rescue"]["turns"] == 3 and r["rescue"]["problems"] == [] for r in rows)
    silent = evaluate(bench, P.swap(track=True), "button_unmask_swap", seeds, tier="semi_online",
                      vlm=ScriptedVLM([]), rescue_options={"thresholds": R.PRESETS["mock"]})
    assert silent["successes"] == 4 and all(r["vlm_calls"] == 0 for r in silent["episodes"])   # no call when it works


def test_full_online_lets_the_model_choose_every_action():
    bench = make_benchmark("mock")
    episode = bench.make_episode("pick_cube", 1000)
    cube, goal = episode.sim.cube_xyz, episode.sim.goal_xyz
    plan = [{"control": "move", "xyz": [float(cube[0]), float(cube[1]), 0.02]}, {"control": "gripper", "value": -1},
            {"control": "handback"},                                    # there is no program to hand back to
            {"control": "move", "xyz": [float(goal[0]), float(goal[1]), 0.03]}, {"control": "gripper", "value": 1}]
    vlm = ScriptedVLM([json.dumps(a) for a in plan])
    result = run_full_online(vlm, episode, bench.make_vision(), describe=bench.describe())
    assert result["status"] == "success" and result["tier"] == "full_online" and result["vlm_calls"] == 5
    assert result["rescue"]["problems"] == [] and result["rescue"]["triggers"][0]["trigger"] == "full_online"
    prompt = request_text(vlm.requests[0]["contents"])
    assert prompt.startswith("You control a robot directly") and '"handback"' not in prompt
    stop = evaluate(bench, None, "pick_cube", [1001], tier="full_online",
                    vlm=ScriptedVLM([json.dumps({"control": "done"})]))
    assert stop["episodes"][0]["status"] == "rescue_done" and stop["successes"] == 0


def test_tcp_arms_reads_simpler_closedness_and_robocasa_preset_avoids_false_drop():
    # SimplerEnv gripper_closedness: 0 = open (jaw 1.0), 1 = closed (jaw 0.0)
    assert R.tcp_arms({"tcp": {"xyz": [0.1, 0.2, 0.3], "gripper_closedness": 0.0}}) == {
        "arm": (0.1, 0.2, 0.3, 1.0)}
    assert R.tcp_arms({"tcp": {"xyz": [0.1, 0.2, 0.3], "gripper_closedness": 1.0}}) == {
        "arm": (0.1, 0.2, 0.3, 0.0)}

    # RoboCasa Panda preset uses metre-scale hold_max (0.070): closing from open (0.08) to empty (0.00) is NOT a drop
    assert R.PRESETS["robocasa"].hold_max == pytest.approx(0.070)
    wd = R.Watchdog(R.PRESETS["robocasa"])
    mv = {"control": "policy", "status": "done", "steps": 4}
    assert wd.observe(mv, {"tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": 0.08}}) is None
    assert wd.observe(mv, {"tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": 0.00}}) is None
    # Holding an object (0.04 m) that slips to 0.00 m without a gripper command DOES trigger drop
    assert wd.observe(mv, {"tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": 0.04}}) is None
    assert wd.observe(mv, {"tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": 0.00}}) == "drop"

    # Rescue passes retries=0 and effort to VLMClient so a 503/timeout does not stall rescue turns
    from x_harness.harness.vlm import AnthropicClient
    seen = []

    def fake_post(url, headers, body, timeout):
        seen.append(body)
        return 200, json.dumps({"content": [{"type": "text", "text": "yes"}]})

    client = AnthropicClient("claude-test", api_key="k", retries=3, post=fake_post)
    r = R.Rescue(client, effort="low")
    ans, word = r.ask("is it ok?")
    assert (ans, word) == (True, "yes") and seen[0]["output_config"] == {"effort": "low"}


def test_bimanual_grip_commanded_and_metre_scale_presets():
    # move_both per-arm gripper release suppresses false drop on the commanded arm only
    wd = R.Watchdog(R.PRESETS["robotwin"])
    hold_obs = {"tcp": {"left": {"xyz": [0.0, 0.0, 0.8], "gripper_opening_m": 0.04},
                        "right": {"xyz": [0.2, 0.0, 0.8], "gripper_opening_m": 0.04}}}
    assert wd.observe({"control": "move_both", "status": "reached", "steps": 4}, hold_obs) is None
    rel_left = {"control": "move_both", "status": "reached", "steps": 4,
                "action": {"control": "move_both", "left": {"xyz": [0.0, 0.0, 0.8], "gripper": 1.0},
                           "right": {"xyz": [0.2, 0.0, 0.8]}}}
    assert wd.observe(rel_left, {"tcp": {"left": {"xyz": [0.0, 0.0, 0.8], "gripper_opening_m": 0.00},
                                         "right": {"xyz": [0.2, 0.0, 0.8], "gripper_opening_m": 0.04}}}) is None
    # Single-arm gripper command on left must NOT mask an uncommanded drop on right
    wd2 = R.Watchdog(R.PRESETS["robotwin"])
    assert wd2.observe({"control": "move_both", "status": "reached", "steps": 4}, hold_obs) is None
    grip_left = {"control": "gripper", "status": "reached", "steps": 2,
                 "action": {"control": "gripper", "arm": "left", "value": 1.0}}
    assert wd2.observe(grip_left, {"tcp": {"left": {"xyz": [0.0, 0.0, 0.8], "gripper_opening_m": 0.08},
                                           "right": {"xyz": [0.2, 0.0, 0.8], "gripper_opening_m": 0.00}}}) == "drop"
    # Every metre-scale simulator preset avoids false drop when an open gripper closes on nothing during policy
    for name, open_m in (("libero", 0.077), ("maniskill", 0.080), ("robomme", 0.080),
                         ("robotwin", 0.089), ("vlabench", 0.080)):
        assert name in R.PRESETS, name
        w = R.Watchdog(R.PRESETS[name])
        mv = {"control": "policy", "status": "done", "steps": 4}
        assert w.observe(mv, {"tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": open_m}}) is None
        assert w.observe(mv, {"tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": 0.00}}) is None
        assert w.observe(mv, {"tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": 0.03}}) is None
        assert w.observe(mv, {"tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": 0.00}}) == "drop"


def test_full_watchdog_program_done_late_and_unclear_and_predone_cap():
    # Late program done (last 15% of budget, predone_due == False) accepts done_unverified instead of forcing layer1_undone
    late_rescue = R.Rescue(ScriptedVLM([]), mode="full_watchdog")
    late_rescue.see({}, env_step=90, step_lim=100)
    assert late_rescue.program_done({"control": "done"}) == ("accept", "done_unverified")
    assert late_rescue.vlm_calls == 0 and late_rescue.triggers == []

    # Unclear answer to pre-done question under full_watchdog also accepts done_unverified
    unclear = R.Rescue(ScriptedVLM(["I cannot tell."]), mode="full_watchdog")
    unclear.see({}, env_step=10, step_lim=100)
    assert unclear.program_done({"control": "done"}) == ("accept", "done_unverified")
    assert unclear.vlm_calls == 1 and unclear.triggers == []

    # check_records enforces PREDONE_MAX (2) under full_watchdog
    rec = R.rescue_record
    too_many = [rec("predone_check", "full_watchdog", outcome="no")] * (R.PREDONE_MAX + 1)
    assert f"{R.PREDONE_MAX + 1} pre-done checks" in " ".join(R.check_records(too_many, "full_watchdog"))


def test_rescue_prompt_state_context_and_vision_tool_queries():
    bench = make_benchmark("mock")
    ep = bench.make_episode("pick_cube", 1000)
    goal = ep.sim.goal_xyz
    vision = bench.make_vision("pick_cube")
    seen_prompts = []

    def script(contents, system):
        prompt = request_text(contents)
        seen_prompts.append(prompt)
        n = len(seen_prompts)
        if n == 1:
            return json.dumps({"control": "tool", "name": "get_scene_graph",
                               "args": {"camera": "front", "phrases": ["red cube"]}})
        if n == 2:
            return json.dumps({"control": "tool", "name": "_private", "args": {}})
        if n == 3:
            return json.dumps({"control": "tool", "name": "table_height", "args": {"camera": "front"}})
        # Extract red cube xyz returned by get_scene_graph in Earlier turns
        assert "tool get_scene_graph ->" in prompt and "red cube" in prompt
        assert "tool '_private' failed" in prompt
        assert "tool table_height ->" in prompt
        cube = ep.sim.cube_xyz
        plan = [
            {"control": "move", "xyz": [float(cube[0]), float(cube[1]), 0.02]},
            {"control": "gripper", "value": -1.0},
            {"control": "move", "xyz": [float(goal[0]), float(goal[1]), 0.03]},
            {"control": "gripper", "value": 1.0},
        ]
        return json.dumps(plan[n - 4])

    res = run_full_online(ScriptedVLM(script), ep, vision, describe=bench.describe())
    assert res["status"] == "success" and res["success"]
    # Turn 1 prompt includes compact TCP state, xyz_bounds, controls, cameras, and tool docs
    p0 = seen_prompts[0]
    assert "Current TCP:" in p0 and "Workspace xyz_bounds:" in p0 and "Available controls:" in p0
    assert '"control": "tool"' in p0 and "get_scene_graph" in p0
    # Tool calls consumed 0 sim steps (only the 4 robot actions stepped the sim)
    assert res["steps"] == 4 and res["vlm_calls"] == 7
    assert res["vision"]["calls"] == 1
    assert res["rescue"]["problems"] == []
    outcomes = [r["outcome"] for r in res["rescue"]["records"] if r["kind"] == "turn"] if isinstance(res["rescue"]["records"], list) else []
    assert res["rescue"]["turns"] == 7

    # InfrastructureError from vision backend during rescue tool call still propagates (Invariant 5)
    from x_harness.core.errors import InfrastructureError
    from x_harness.tools.vision import Vision
    ep2 = bench.make_episode("pick_cube", 1001)
    broken_vision = Vision(backend=None)
    with pytest.raises(InfrastructureError):
        run_full_online(ScriptedVLM([json.dumps({"control": "tool", "name": "detect",
                                                 "args": {"camera": "front", "text": "red cube"}})]),
                        ep2, broken_vision)


def test_rescue_turn_prompt_places_static_prefix_before_volatile_suffix():
    bench = make_benchmark("mock")
    ep = bench.make_episode("pick_cube", 1000)
    obs0 = ep.observe()
    r = R.Rescue(ScriptedVLM([]), describe=bench.describe(), instruction=ep.instruction, vision=bench.make_vision())
    r.see(obs0, 0, ep.budget)
    p1 = r.turn_prompt("stagnation", "no movement", [])
    r.turns = 1
    obs1 = dict(obs0, tcp={"xyz": [0.25, -0.1, 0.08], "gripper_opening_m": 0.0})
    r.see(obs1, 12, ep.budget)
    p2 = r.turn_prompt("stagnation", "no movement", ["turn 1: hold -> ok, 1 steps"])

    # Static prefix before "Why you were called:" is byte-for-byte identical across turns (KV-cache friendly)
    marker = "Why you were called:"
    assert p1.index(marker) == p2.index(marker) and p1[:p1.index(marker)] == p2[:p2.index(marker)]
    static_prefix = p1[:p1.index(marker)]
    assert "Task:" in static_prefix and "About the robot and its actions:" in static_prefix
    assert "Workspace xyz_bounds:" in static_prefix and "Available controls:" in static_prefix
    assert '"control": "tool"' in static_prefix
    # Volatile fields sit strictly after the static prefix
    suffix = p2[p2.index(marker):]
    assert "Steps used: 12 of" in suffix and "Turn 2 of" in suffix
    assert "Current TCP:" in suffix and "Earlier turns:" in suffix

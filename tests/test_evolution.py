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
"""Evolution on the mock benchmark with a scripted model: each of the four parts of the selection gate, the
ungated ablation, the split guard, the frozen manifest, and evolving a tool bank instead of the program."""
import json

import pytest

import _programs as P
from x_harness.benchmarks import make_benchmark
from x_harness.core.errors import SplitViolation
from x_harness.harness.context import NOTES_MAX_CHARS, REPORTS_PER_ROUND, extract_code, extract_notes, failure_report
from x_harness.harness.evolution import (MAX_REGRESSIONS, EvolutionLoop, SelectionGate, compare, freeze_file,
                                         load_frozen, sha, verdict_text)
from x_harness.harness.runner import evaluate
from x_harness.harness.vlm import CachedVLM, ScriptedVLM, request_text
from x_harness.program.host import ProgramHost
from x_harness.tools.tool_bank import BANK_TEXT, BankedHost, ToolBank


def evaluation(successes, progress=None):
    """A stand-in evaluation: successes is {seed: bool}."""
    rows = [{"seed": s, "success": ok} for s, ok in successes.items()]
    wins = sum(successes.values())
    return {"episodes": rows, "successes": wins, "n": len(rows), "progress": wins / len(rows) if progress is None
            else progress}


# ---------------------------------------------------------------- the gate alone
def test_gate_part_1_more_successes_and_at_most_two_regressions():
    gate = SelectionGate()
    base = evaluation({s: s < 5 for s in range(10)})                                # solves 0..4
    better = evaluation({s: s < 7 for s in range(10)})
    assert gate.decide(base, better) == {"fixed": [5, 6], "regressed": [], "accept": True, "verdict": "promoted"}
    two_broken = evaluation({s: s >= 2 for s in range(10)})                         # 8 solved, 2 regressions
    assert gate.decide(base, two_broken)["verdict"] == "promoted"
    three_broken = evaluation({s: s >= 3 for s in range(10)})                       # 7 solved, 3 regressions
    refused = gate.decide(base, three_broken)
    assert refused["verdict"] == "rejected_regressions" and refused["regressed"] == [0, 1, 2] and not refused["accept"]
    same = evaluation({s: s % 2 == 0 for s in range(10)})                           # 5 solved, other episodes
    assert gate.decide(base, same)["verdict"] == "rejected_no_gain"
    assert gate.decide(base, evaluation({s: s < 4 for s in range(10)}))["verdict"] == "rejected_no_gain"
    assert MAX_REGRESSIONS == 2 and gate.describe() == {"max_regressions": 2, "ungated": False}
    assert SelectionGate(max_regressions=0).decide(base, two_broken)["verdict"] == "rejected_regressions"
    with pytest.raises(ValueError, match="different seeds"):
        compare(base, evaluation({s: True for s in range(9)}))


def test_gate_part_2_progress_breaks_a_tie_and_ungated_accepts_anything():
    gate = SelectionGate()
    base = evaluation({s: s < 5 for s in range(10)}, progress=0.50)
    assert gate.decide(base, evaluation({s: s < 5 for s in range(10)}, progress=0.70))["verdict"] == (
        "promoted_on_progress")
    assert gate.decide(base, evaluation({s: s < 5 for s in range(10)}, progress=0.50))["verdict"] == "rejected_no_gain"
    assert gate.decide(base, evaluation({s: s < 4 for s in range(10)}, progress=0.90))["verdict"] == "rejected_no_gain"
    worse = evaluation({s: False for s in range(10)})
    assert SelectionGate(ungated=True).decide(base, worse) == {"fixed": [], "regressed": [0, 1, 2, 3, 4],
                                                               "accept": True, "verdict": "ungated"}


# ---------------------------------------------------------------- the loop
def loop(replies, task="pick_cube", **kw):
    bench = make_benchmark("mock")
    vlm = ScriptedVLM(replies)
    return EvolutionLoop(bench, task, vlm, start=kw.pop("start", "draft"), **kw), vlm


def test_evolution_fixes_the_memory_task_in_one_round(tmp_path):
    out = tmp_path / "frozen" / "scripted.py"
    evo, vlm = loop([P.fenced(P.swap(track=False)), P.fenced(P.swap(track=True), "Track the cover.", "covers swap")],
                    task="button_unmask_swap", out=str(out), start="auto")
    result = evo.run()
    assert result["evaluation"]["successes"] == 10 and result["start"] == "draft"
    assert [e["verdict"] for e in result["history"]] == ["start:draft", "promoted"]
    assert result["history"][0]["scores"] == {"draft": {"successes": 0, "n": 10, "progress": 0.2789},
                                              "policy_wrapper": {"successes": 0, "n": 10, "progress": 0.2753}}
    assert result["history"][1]["fixed"] == list(range(1000, 1010)) and vlm.calls == 2
    revise = request_text(vlm.requests[1]["contents"])
    assert "THE CURRENT PROGRAM (solves 0 of 10 training episodes" in revise
    assert revise.count("Seed 10") == REPORTS_PER_ROUND and "gripper" in revise      # three failure reports
    assert "breaks at most 2" in revise and "THE PROGRAM CONTRACT" in revise and "vision.detect" in revise
    source, manifest = load_frozen(out)
    assert source == result["source"] and manifest["sha256"] == sha(source) and manifest["program"] == "scripted.py"
    assert manifest["benchmark"] == "mock" and manifest["task"] == "button_unmask_swap" and manifest["tier"] == "offline"
    assert json.loads((out.parent / "FROZEN.json").read_text())["schema"] == 1
    assert manifest["train_seeds"] == list(range(1000, 1010)) and manifest["vlm"] == {"provider": "scripted",
                                                                                      "model": "scripted"}
    assert manifest["scores"]["final"] == {"successes": 10, "n": 10, "progress": 1.0} and manifest["rounds_run"] == 1
    assert manifest["gate"] == {"max_regressions": 2, "ungated": False}
    assert json.loads((out.parent / "scripted.rounds.json").read_text())[1]["verdict"] == "promoted"
    with pytest.raises(FileExistsError, match="never overwritten"):               # a frozen name is taken for good
        loop([], task="button_unmask_swap", out=str(out))
    second = out.parent / "by_hand.py"
    second.write_text(P.swap(track=True))
    entry = freeze_file(second, make_benchmark("mock"), "button_unmask_swap", author="a person")
    assert entry["scores"]["final"]["successes"] == 10 and entry["author"] == "a person"
    assert set(json.loads((out.parent / "FROZEN.json").read_text())["programs"]) == {"scripted.py", "by_hand.py"}
    with pytest.raises(ValueError, match="is for mock / button_unmask_swap, not mock / pick_cube"):
        freeze_file(second, make_benchmark("mock"), "pick_cube")
    out.write_text(source + "# edited\n")
    with pytest.raises(ValueError, match="not the frozen program"):
        load_frozen(out)
    with pytest.raises(FileExistsError, match="already frozen"):
        freeze_file(out, make_benchmark("mock"), "button_unmask_swap")
    loose = tmp_path / "loose.py"
    loose.write_text(source)
    assert load_frozen(loose) == (source, None)                                   # no manifest: just a program


def test_gate_parts_1_and_3_a_rejected_candidate_is_shown_with_what_it_broke():
    replies = [P.fenced(P.pick("left")),                                             # draft: 5 of 10
               P.fenced(P.pick("right_and_some_left", min_y=0.04)),                  # 6 of 10, breaks 4: rejected
               P.fenced(P.pick("right_and_some_left", min_y=0.03)),                  # 8 of 10, breaks 2: accepted
               P.fenced(P.pick("any"))]
    evo, vlm = loop(replies)
    result = evo.run()
    history = result["history"]
    assert [e["verdict"] for e in history] == ["start:draft", "rejected_regressions", "promoted", "promoted"]
    assert history[1]["regressed"] == [1000, 1002, 1004, 1006] and history[1]["after"]["successes"] == 6
    assert history[2]["regressed"] == [1002, 1004] and history[2]["after"]["successes"] == 8
    assert result["evaluation"]["successes"] == 10 and vlm.calls == 4
    merge = request_text(vlm.requests[2]["contents"])                                # the round after the rejection
    assert "THE CANDIDATE OF ROUND 1 (REJECTED)" in merge and "broke 4 training episodes" in merge
    assert "failed seeds [1000, 1002, 1004, 1006] that the current program solves" in merge
    assert "It solved training seeds [1001, 1003, 1005, 1007, 1009]" in merge and "MIN_Y, HALFWAY = 'right_and" in merge
    assert "You may build on it" in merge and "EARLIER ROUNDS" in merge
    after = request_text(vlm.requests[3]["contents"])                                # after an accepted round
    assert "REJECTED) ==" not in after and "Round 2: ACCEPTED" in after


def test_gate_part_2_in_the_loop_and_identical_or_missing_programs():
    replies = [P.fenced(P.pick("left")), P.fenced(P.pick("left")), "I have no idea.",
               P.fenced(P.pick("left", halfway=True)), P.fenced("import os\n")]
    evo, vlm = loop(replies, rounds=4)
    history = evo.run()["history"]
    assert [e["verdict"] for e in history] == ["start:draft", "identical", "no_program", "promoted_on_progress",
                                               "refused"]
    assert history[3]["after"]["successes"] == 5 and history[3]["after"]["progress"] > history[3]["before"]["progress"]
    assert "import of 'os'" in history[4]["problem"] and "REFUSED before it ran" in verdict_text(history[4])


def test_gate_part_4_starts_from_the_policy_alone_when_the_draft_is_weaker():
    evo, vlm = loop([P.fenced(P.pick("left"))], start="auto", rounds=3)
    result = evo.run()
    assert result["start"] == "policy_wrapper" and result["evaluation"]["successes"] == 10 and vlm.calls == 1
    assert result["history"][0]["scores"]["draft"]["successes"] == 5 and '"control": "policy"' in result["source"]
    assert result["manifest"]["rounds_run"] == 0                                    # nothing left to improve
    primitives_only = EvolutionLoop(make_benchmark("mock", policy=None), "pick_cube",
                                    ScriptedVLM([P.fenced(P.pick("any"))]), start="auto")
    assert primitives_only.wrapper_source() is None and primitives_only.run()["start"] == "draft"
    stronger = loop([P.fenced(P.pick("any"))], start="auto")[0].run()
    assert stronger["start"] == "draft"                                             # a tie keeps the draft


def test_ungated_evolution_can_lose_what_it_had():
    replies = [P.fenced(P.pick("left")), P.fenced(P.pick("right_and_some_left", min_y=0.04)),
               P.fenced(P.pick("right", halfway=False))]
    gated = loop(list(replies), rounds=2)[0].run()
    ungated = loop(list(replies), rounds=2, gate=SelectionGate(ungated=True))[0].run()
    assert [e["verdict"] for e in ungated["history"][1:]] == ["ungated", "ungated"]
    assert gated["evaluation"]["successes"] == 5 and ungated["evaluation"]["successes"] == 5
    assert ungated["source"] != gated["source"] and ungated["manifest"]["gate"]["ungated"]
    broken = loop([P.fenced(P.pick("any")), P.fenced(P.pick("left"))], rounds=1,
                  gate=SelectionGate(ungated=True))[0]
    broken.seeds = broken.seeds[:10]
    assert broken.run()["evaluation"]["successes"] == 10                            # solved: no round is run


def test_evolution_refuses_test_seeds_and_bad_settings():
    bench = make_benchmark("mock", allow_test=True)
    with pytest.raises(SplitViolation, match="evolution may only use training seeds"):
        EvolutionLoop(bench, "pick_cube", ScriptedVLM([]), seeds=[1000, 3])
    with pytest.raises(ValueError, match="offline tier"):
        EvolutionLoop(bench, "pick_cube", ScriptedVLM([]), tier="semi_online")
    with pytest.raises(ValueError, match="start must be"):
        EvolutionLoop(bench, "pick_cube", ScriptedVLM([]), start="best")
    with pytest.raises(RuntimeError, match="no program to start from"):
        loop(["nothing", "still nothing"])[0].run()
    retried, vlm = loop(["no code", P.fenced(P.pick("any"))])
    assert retried.run()["evaluation"]["successes"] == 10
    assert "Your previous file was refused" in request_text(vlm.requests[1]["contents"])
    given = loop([], rounds=0)[0].run(initial_source=P.pick("left"))
    assert given["start"] == "given" and given["evaluation"]["successes"] == 5


def test_notes_carry_over_and_the_reply_cache_makes_a_rerun_free(tmp_path):
    replies = [P.fenced(P.pick("left")), P.fenced(P.pick("left", halfway=True), notes="the right side is unsolved"),
               P.fenced(P.pick("any"))]
    bench = make_benchmark("mock")
    inner = ScriptedVLM(list(replies))
    first = EvolutionLoop(bench, "pick_cube", CachedVLM(inner, tmp_path / "replies.jsonl"), start="draft").run()
    assert "YOUR NOTES FROM EARLIER ROUNDS ==\nthe right side is unsolved" in request_text(inner.requests[2]["contents"])
    again = EvolutionLoop(make_benchmark("mock"), "pick_cube", CachedVLM(ScriptedVLM([]), tmp_path / "replies.jsonl"),
                          start="draft").run()                                      # no reply left: all from the cache
    assert again["sha256"] == first["sha256"] and again["evaluation"]["successes"] == 10
    assert extract_notes("NOTES:\n" + "x" * 5000 + "\n```python\npass\n```") == "x" * NOTES_MAX_CHARS
    assert extract_code("class Program:\n    pass") == "class Program:\n    pass\n" and extract_code("hello") is None


def test_failure_report_names_the_end_state_and_the_last_actions():
    bench = make_benchmark("mock")
    row = evaluate(bench, P.swap(track=False), "button_unmask_swap", [1000])["episodes"][0]
    text = failure_report(row)
    assert text.startswith("Seed 1000: done after 4 of 24 steps, task progress 0.") and "At the end:" in text
    assert '"control": "gripper"' in text and '"status": "reached"' in text
    crashed = dict(row, program_error="get_action: KeyError: 'x' (program.py line 9)", diagnostics=None)
    assert "Program error: get_action: KeyError" in failure_report(crashed)


def test_a_tool_bank_can_be_evolved_around_a_frozen_program():
    """The program stays fixed (it goes to where the cube was first seen); the bank learns to redirect the move."""
    frozen = P.swap(track=False)
    empty = "def init_episode(instruction, obs, vision):\n    return {}\n"
    redirect = '''
def look(obs, vision, phrase):
    cam = obs["cameras"]["front"]
    return vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], [phrase])["objects"]


def init_episode(instruction, obs, vision):
    seen = look(obs, vision, "red cube")
    return {"first": seen[0]["xyz"] if seen else None, "vision": vision}


def expand_action(action, obs, state):
    if action["control"] != "move" or state["first"] is None:
        return action
    covers = look(obs, state["vision"], "yellow cover")
    if not covers:
        return action
    first = state["first"]
    far = max(covers, key=lambda o: (o["xyz"][0] - first[0]) ** 2 + (o["xyz"][1] - first[1]) ** 2)
    return dict(action, xyz=[far["xyz"][0], far["xyz"][1], 0.025])
'''
    bench = make_benchmark("mock")
    vlm = ScriptedVLM([P.fenced(empty), P.fenced(redirect)])
    evo = EvolutionLoop(bench, "button_unmask_swap", vlm, start="draft",
                        make_host=lambda source, form: BankedHost(ProgramHost(frozen), ToolBank(source)),
                        context_text=BANK_TEXT + "\n\n" + bench.describe() + "\n\nThe fixed policy code:\n" + frozen)
    result = evo.run()
    assert [e["verdict"] for e in result["history"]] == ["start:draft", "promoted"]
    assert result["evaluation"]["successes"] == 10 and "def expand_action" in result["source"]
    assert evaluate(bench, frozen, "button_unmask_swap", bench.seeds("train"))["successes"] == 0    # the code alone


def test_rejected_zero_fix_does_not_clobber_near_miss_wrapper_env_and_ungated_loss(monkeypatch):
    # 1. A rejected candidate with fixed=[] does not overwrite an earlier near-miss (fixed != [])
    replies = [
        P.fenced(P.pick("left")),                                  # draft: 5/10 (even seeds)
        P.fenced(P.pick("right_and_some_left", min_y=0.04)),       # round 1: 6/10, fixed!=[] but 4 regressions -> near miss
        P.fenced(P.pick("none")),                                  # round 2: 0/10, fixed=[] -> must NOT clobber round 1
        P.fenced(P.pick("any")),                                   # round 3: still sees round 1 near-miss!
    ]
    evo, vlm = loop(replies)
    res = evo.run()
    assert res["evaluation"]["successes"] == 10
    round3_prompt = request_text(vlm.requests[3]["contents"])
    assert "THE CANDIDATE OF ROUND 1 (REJECTED)" in round3_prompt
    assert "THE CANDIDATE OF ROUND 2 (REJECTED)" not in round3_prompt

    # 2. wrapper_source() respects XHARNESS_POLICY_URL and matches self.form for structured forms
    bench_no_policy = make_benchmark("mock", policy=None)
    monkeypatch.delenv("XHARNESS_POLICY_URL", raising=False)
    assert EvolutionLoop(bench_no_policy, "pick_cube", ScriptedVLM([]), start="auto").wrapper_source() is None
    monkeypatch.setenv("XHARNESS_POLICY_URL", "http://127.0.0.1:9999")
    coro_loop = EvolutionLoop(bench_no_policy, "pick_cube", ScriptedVLM([]), form="coro", start="auto")
    w = coro_loop.wrapper_source()
    assert w is not None and "def run(self, ctx):" in w
    assert ProgramHost(w, form="coro").new() is not None
    monkeypatch.delenv("XHARNESS_POLICY_URL", raising=False)

    # 3. Ungated ablation genuinely loses a high-scoring peak when a worse candidate follows
    ungated_evo, _ = loop([P.fenced(P.pick("left")), P.fenced(P.pick("none"))],
                          rounds=1, gate=SelectionGate(ungated=True))
    ungated_res = ungated_evo.run()
    assert ungated_res["history"][0]["scores"]["draft"]["successes"] == 5
    assert ungated_res["evaluation"]["successes"] == 0 and ungated_res["history"][1]["verdict"] == "ungated"

    # 4. failure_report() does not leak skipped list keys under operator precedence
    rep = failure_report({"seed": 1000, "status": "done", "steps": 1, "budget": 10, "progress": 0.0,
                          "diagnostics": {"task": [1, 2], "actions": [], "tip_xyz": [0.1, 0.2, 0.3]}})
    assert '"tip_xyz"' in rep and '"task"' not in rep

    # 5. ReKep policy-alone wrapper preserves instruction=None on benchmarks with instruction_optional=True (RoboMME)
    robomme = make_benchmark("robomme", policy="ws://127.0.0.1:9")
    rk_wrapper = EvolutionLoop(robomme, "BinFill", ScriptedVLM([]), form="rekep", start="auto").wrapper_source()
    assert rk_wrapper is not None and '"instruction": None' in rk_wrapper
    assert ProgramHost(rk_wrapper, form="rekep").new() is not None


def test_multimodal_evolution_sends_initial_images_scene_graph_demo_video_and_failure_clips(tmp_path):
    import numpy as np
    from x_harness.harness import context as C
    from x_harness.harness.vlm import normalize
    from x_harness.tools.vision import Vision

    # 1. Default multimodal=True sends initial RGB + pre-coding scene graph on draft, and rollout clips on revisions
    evo, vlm = loop([P.fenced(P.swap(track=False)), P.fenced(P.swap(track=True))],
                    task="button_unmask_swap", start="draft", max_video_frames=5)
    res = evo.run()
    assert res["evaluation"]["successes"] == 10 and res["manifest"]["multimodal"] is True

    draft_parts = vlm.requests[0]["contents"]
    draft_text = request_text(draft_parts)
    assert "INITIAL TRAINING OBSERVATION (seed 1000)" in draft_text
    assert "INITIAL SCENE GRAPH" in draft_text and "red" in draft_text.lower()
    assert any(isinstance(p, np.ndarray) and p.shape == (96, 96, 3) for p in draft_parts)
    draft_blocks = [b for m in normalize(draft_parts) for g in m["groups"] for b in g]
    assert sum("image" in b for b in draft_blocks) == 1

    rev_parts = vlm.requests[1]["contents"]
    videos = [p for p in rev_parts if isinstance(p, dict) and "video" in p]
    assert len(videos) == REPORTS_PER_ROUND
    assert all(1 <= len(v["video"]) <= 5 for v in videos)
    rev_blocks = [b for m in normalize(rev_parts) for g in m["groups"] for b in g]
    assert sum("image" in b for b in rev_blocks) >= REPORTS_PER_ROUND

    # 2. multimodal=False (Study 2 text-only ablation) sends zero images/videos
    evo_txt, vlm_txt = loop([P.fenced(P.swap(track=False)), P.fenced(P.swap(track=True))],
                            task="button_unmask_swap", start="draft", multimodal=False)
    res_txt = evo_txt.run()
    assert res_txt["manifest"]["multimodal"] is False
    for req in vlm_txt.requests:
        assert all(isinstance(p, str) for p in req["contents"])

    # 3. demo_frames are packaged as a bounded video clip, and Vision(backend=None) gracefully skips scene graph
    fake_obs = {
        "cameras": {"front": {"rgb": np.zeros((16, 16, 3), dtype=np.uint8), "depth": np.ones((16, 16), dtype=np.int16)}},
        "tcp": {"xyz": [0.0, 0.0, 0.1], "gripper_opening_m": 0.08},
        "demo_frames": [np.full((12, 12, 3), i, dtype=np.uint8) for i in range(25)],
    }
    parts = C.initial_observation_parts(fake_obs, vision=Vision(backend=None), instruction="pick the red cube",
                                        seed=1000, video_fps=2.0, max_video_frames=6)
    assert "INITIAL SCENE GRAPH" not in request_text(parts)
    demo_videos = [p for p in parts if isinstance(p, dict) and "video" in p]
    assert len(demo_videos) == 1
    assert 2 <= len(demo_videos[0]["video"]) <= 6 and demo_videos[0]["fps"] == 1.0
    assert int(demo_videos[0]["video"][0][0, 0, 0]) == 0 and int(demo_videos[0]["video"][-1][0, 0, 0]) == 24
    norm_blocks = [b for m in normalize(parts) for g in m["groups"] for b in g]
    # 1 initial camera image + at most 6 sampled demo video frames
    assert 2 <= sum("image" in b for b in norm_blocks) <= 7

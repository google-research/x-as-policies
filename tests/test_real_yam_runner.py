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
"""The Real YAM runner: exit codes 0 / 1 / 2, the dry-run default, the typed confirmation, the server identity pin,
masked phases, the memory-removed control, the hold in `finally`, and the Semi-online tier, with stand-ins for the
robot, the policy server and the model (no hardware, no network)."""
import json

import numpy as np
import pytest

import _yam_fakes as F
from x_harness.benchmarks.real_yam import run as RUN
from x_harness.benchmarks.real_yam import runtime as RT
from x_harness.harness.vlm import ScriptedVLM, request_text
from x_harness.program.host import AuditError


@pytest.fixture
def box(tmp_path):
    """Files and a runner for one test: box.run(...) -> (exit status, RESULT.json, printed lines)."""
    F.ROBOTS.clear()
    F.SCENE.update(left=None, right=None, lamp=None)

    class Box:
        dir = tmp_path
        runs = 0

        def program(self, source, name="program.py"):
            path = tmp_path / name
            path.write_text(source)
            return str(path)

        def profile(self, task, **metadata):
            self.doc = F.profile(task, tmp_path / f"{task}.json", **metadata)
            return str(tmp_path / f"{task}.json")

        def run(self, argv, typed=(), policy=None, make_vlm=None, on_prompt=None):
            self.runs += 1
            out_dir = tmp_path / f"run{self.runs}"
            typed, lines, self.asked, self.connections = list(typed), [], [], 0

            def input_fn(prompt):
                self.asked.append(prompt)
                if on_prompt is not None:
                    on_prompt(prompt)
                return typed.pop(0) if typed else ""

            def connect(host, port):
                self.connections += 1
                return policy
            code = RUN.main(argv + ["--out", str(out_dir), "--quiet"], input_fn=input_fn, out=lines.append,
                            connect=connect, make_vlm=make_vlm)
            result = json.loads((out_dir / "RESULT.json").read_text()) if (out_dir / "RESULT.json").exists() else None
            return code, result, lines
    return Box()


def two_bin_args(box, **episode):
    path = F.save_npz(F.two_bin_episode(**episode), box.dir / "episode.npz")
    return ["--task", "two_bin", "--program", box.program(F.TWO_BIN_PROGRAM), "--profile", box.profile("two_bin"),
            "--replay", str(path), "--no-policy"]


# ---------------------------------------------------------------- replay: masked phases, memory, refusals
def test_replay_two_bin_remembers_the_bin_and_exits_0(box):
    code, result, lines = box.run(two_bin_args(box, left="red", right="yellow", query="yellow"))
    assert code == 0 and result["status"] == "done" and result["note"] == "opened right"
    assert result["query"] == "yellow" and result["policy_steps"] == 60 and result["vlm_calls"] == 0
    assert result["policy_infer_calls"] == 0 and result["commands_sent"] == 0 and box.connections == 0
    assert json.loads(lines[-1])["exit_code"] == 0                     # the last printed line is the result
    trace = [json.loads(line) for line in (box.dir / "run1" / "trace.jsonl").read_text().splitlines()]
    moves = [t for t in trace if t.get("subgoal")]
    assert {t["subgoal"] for t in moves} == {"open right bin"} and all(t["phase"] == "query" for t in moves)
    assert moves[0]["note"] == "instruction_was_none=True"             # no instruction before the query
    assert not [t for t in trace if t["phase"] != "query" and t["control"] == "policy"]   # masked: sensors only
    code, result, _ = box.run(two_bin_args(box, left="blue", right="green", query="blue"))
    assert code == 0 and result["note"] == "opened left"


def test_uncovered_bins_are_refused_before_the_query(box):
    code, result, _ = box.run(two_bin_args(box, covered=False))
    assert code == 2 and result["status"] == "refused" and result["refused_by"] == "cover_check"
    assert "the query is not revealed" in result["reason"] and result["query"] is None
    assert result["policy_steps"] == 0 and result["policy_infer_calls"] == 0


def test_memory_removed_control_always_refuses_without_inference(box):
    code, result, _ = box.run(two_bin_args(box) + ["--memory-removed"])
    assert code == 2 and result["status"] == "refused" and result["refused_by"] == "program"
    assert result["memory_removed"] and result["policy_infer_calls"] == 0 and result["chunks"] == 0
    assert result["program"]["instances"] == 2                         # a fresh instance at the memory boundary
    path = F.save_npz(F.bean_episode(), box.dir / "bean.npz")
    args = ["--task", "bean_scoop", "--program", box.program(F.bean_program(), "bean.py"), "--profile",
            box.profile("bean_scoop"), "--replay", str(path), "--memory-removed"]
    code, result, _ = box.run(args)
    assert code == 2 and result["refused_by"] in ("gate", "no_motion") and result["policy_steps"] == 0


def test_a_refused_program_or_profile_stops_before_any_connection(box):
    profile = box.profile("two_bin")
    episode = str(F.save_npz(F.two_bin_episode(), box.dir / "e.npz"))
    for source, match in (("import os\n" + F.TWO_BIN_PROGRAM, "import of 'os'"),
                          (F.bean_program(), "reveal_query is missing"),            # masked task, no reveal_query
                          ("TABLE = " + repr(list(range(40))) + "\n" + F.TWO_BIN_PROGRAM, "literal table")):
        code, result, lines = box.run(["--task", "two_bin", "--program", box.program(source), "--profile", profile,
                                       "--replay", episode], policy=object())
        assert code == 1 and result is None and box.connections == 0 and match in json.loads(lines[-1])["reason"]
    wrong = box.profile("bean_scoop")
    code, _, lines = box.run(["--task", "two_bin", "--program", box.program(F.TWO_BIN_PROGRAM), "--profile", wrong,
                              "--replay", episode])
    assert code == 1 and "is for task 'bean_scoop'" in json.loads(lines[-1])["reason"]
    with pytest.raises(AuditError):
        RT.host("class Program:\n    pass\n")
    for argv in (["--task", "two_bin", "--program", "p.py"],                                    # no profile
                 ["--task", "two_bin", "--program", "p.py", "--any-server", "--execute-motion"],
                 ["--task", "two_bin", "--program", "p.py", "--profile", "x", "--replay", "e", "--execute-motion"],
                 ["--task", "two_bin", "--program", "p.py", "--profile", "x", "--query", "red"],
                 ["--task", "two_bin", "--program", "p.py", "--profile", "x", "--tier", "semi_online"]):
        with pytest.raises(SystemExit) as usage:
            RUN.parse_args(argv)
        assert usage.value.code == 2


# ---------------------------------------------------------------- live: dry run, confirmation, pin, hold
def live_args(box, *extra):
    return ["--task", "two_bin", "--program", box.program(F.TWO_BIN_PROGRAM), "--profile", box.profile("two_bin"),
            "--adapter", "_yam_fakes:create_robot", *extra]


def operator(prompt):
    """What the person at the robot does when the runner asks."""
    if prompt.startswith("Open both lids"):
        F.SCENE.update(left="red", right="yellow")
    elif prompt.startswith("Cover both bins"):
        F.SCENE.update(left=None, right=None)


def test_live_run_is_a_dry_run_unless_motion_is_asked_for(box):
    args = live_args(box)
    policy = F.FakePolicy(F.server_metadata(box.doc))
    code, result, _ = box.run(args, typed=["", "", "the red one"], policy=policy, on_prompt=operator)
    robot = F.ROBOTS[-1]
    assert code == 0 and result["status"] == "dry_run" and result["commands_sent"] == 0 and robot.sent == []
    assert policy.infer_calls == 1 and policy.prompts == ["open left bin"] and result["chunks"] == 1
    assert robot.stopped and policy.closed and robot.holds == 0        # a dry run sends nothing, not even a hold
    assert [a[:14] for a in box.asked] == ["Open both lids", "Cover both bin", "Which object s"]
    assert result["settings"]["server"] == {"checkpoint": "ckpt_test", "norm_sha256": "0" * 64}
    assert (box.dir / "run1" / "chunk_0000.npz").exists()


def test_motion_needs_the_typed_word_and_then_moves(box):
    args = live_args(box, "--execute-motion")
    policy = F.FakePolicy(F.server_metadata(box.doc))
    code, result, _ = box.run(args, typed=["", "", "red", "yes"], policy=policy, on_prompt=operator)
    assert code == 2 and result["refused_by"] == "operator" and "did not type OPEN" in result["reason"]
    assert F.ROBOTS[-1].sent == [] and F.ROBOTS[-1].stopped and result["commands_sent"] == 0
    assert "Type OPEN to start motion" in box.asked[-1]
    policy = F.FakePolicy(F.server_metadata(box.doc))
    code, result, _ = box.run(live_args(box, "--execute-motion"), typed=["", "", "red", "OPEN"], policy=policy,
                              on_prompt=operator)
    robot = F.ROBOTS[-1]
    assert code == 0 and result["status"] == "done" and result["commands_sent"] == 60 and len(robot.sent) == 60
    assert robot.stopped and set(policy.prompts) == {"open left bin"} and result["policy_infer_calls"] == 2
    assert float(np.max(np.abs(np.diff(np.stack(robot.sent), axis=0)))) <= 0.011    # no jump between targets


def test_a_server_that_is_not_the_pinned_one_is_refused(box):
    args = live_args(box, "--execute-motion")
    for changes, match in (({"checkpoint": "another_checkpoint"}, "server checkpoint mismatch"),
                           ({"norm_sha256": "f" * 64}, "server norm_sha256 mismatch"),
                           ({"prompts": F.TWO_BIN_PROMPTS + ["open both bins"]}, "server prompts mismatch"),
                           ({"control_hz": 15}, "server control_hz mismatch")):
        policy = F.FakePolicy(F.server_metadata(box.doc, **changes))
        code, result, _ = box.run(args, typed=["", "", "red", "OPEN"], policy=policy)
        assert code == 1 and match in result["reason"] and policy.infer_calls == 0 and policy.closed
        assert F.ROBOTS == []                                           # the robot was never even connected


def test_a_bad_reply_or_a_crash_still_ends_with_a_hold(box):
    def nan_late(actions):
        actions[29, 5] = np.nan
    policy = F.FakePolicy(F.server_metadata(F.profile("two_bin", box.dir / "two_bin.json")), spoil=nan_late)
    code, result, _ = box.run(live_args(box, "--execute-motion"), typed=["", "", "red", "OPEN"], policy=policy,
                              on_prompt=operator)
    assert code == 1 and "chunk rejected" in result["reason"] and F.ROBOTS[-1].sent == [] and F.ROBOTS[-1].stopped

    def unplugged(prompt):
        operator(prompt)
        if prompt.startswith("Which object"):
            raise KeyboardInterrupt
    policy = F.FakePolicy(F.server_metadata(box.doc))
    code, result, _ = box.run(live_args(box, "--execute-motion"), policy=policy, on_prompt=unplugged)
    assert code == 1 and result["status"] == "interrupted" and F.ROBOTS[-1].stopped and policy.closed


# ---------------------------------------------------------------- the Semi-online tier
def bean_args(box, source, *extra):
    path = F.save_npz(F.bean_episode(), box.dir / "bean.npz")
    return ["--task", "bean_scoop", "--program", box.program(source), "--profile", box.profile("bean_scoop"),
            "--replay", str(path), "--no-policy", *extra]


def test_offline_tier_makes_no_model_call_and_semi_online_rescues_an_early_done(box):
    code, result, _ = box.run(bean_args(box, F.bean_program(scoop=60)))
    assert code == 0 and result["status"] == "done" and result["vlm_calls"] == 0 and result["rescue"]["records"] == 0
    assert result["passive_steps"] == 20 and result["policy_steps"] == 60

    def script(contents, system):
        text = request_text(contents)
        if "is the task complete" in text:
            return "no"
        if "Earlier turns" not in text:
            return json.dumps({"action": "policy", "subgoal": "scoop the beans", "steps": 60})
        return json.dumps({"action": "done"})
    model = ScriptedVLM(script)
    args = bean_args(box, F.bean_program(quit=True), "--tier", "semi_online", "--rescue-mode", "full_watchdog",
                     "--vlm-model", "scripted")
    code, result, _ = box.run(args, make_vlm=lambda provider, name: model)
    assert code == 0 and result["status"] == "rescue_done" and result["policy_steps"] == 60
    assert result["rescue"]["turns"] == 2 and result["rescue"]["problems"] == [] and result["vlm_calls"] == 3
    assert result["rescue"]["triggers"][0]["trigger"] == "predone_reject"
    prompt = request_text(model.requests[1]["contents"])
    assert "- scoop the beans" in prompt and "Why you were called: predone_reject" in prompt
    assert len([p for p in model.requests[1]["contents"] if hasattr(p, "shape")]) == 3      # three camera views
    records = (box.dir / f"run{box.runs}" / "rescue").glob("*.jsonl")
    assert sum(1 for path in records for _ in path.read_text().splitlines()) == result["rescue"]["records"]


def test_joint_watchdog_sees_a_stalled_arm():
    def obs(angle, grip=0.5):
        joints = [angle] + [0.0] * 5
        return {"left": {"joints": joints, "gripper": grip}, "right": {"joints": [0.0] * 6, "gripper": grip},
                "env_step": 0}
    moving = {"control": "policy", "status": "done", "executed_steps": 30}
    wd = RT.JointWatchdog()
    fired = [wd.observe(moving, obs(0.001 * i)) for i in range(5)]          # 150 steps, under 0.01 rad of motion
    assert fired == [None] * 4 + ["stagnation"]
    alive = RT.JointWatchdog()
    assert all(alive.observe(moving, obs(0.05 * i)) is None for i in range(8))
    waiting = RT.JointWatchdog()
    assert all(waiting.observe(dict(moving, control="hold"), obs(0.0)) is None for _ in range(10))   # holds do not count
    assert RT.yam_arms({"left": {"joints": [0.0] * 5, "gripper": 0.5}}) == {}
    assert RT.parse_turn('{"action": "hold", "steps": 150}', F.BEAN_PROMPTS) == {"action": "hold", "steps": 150}
    for bad in ('{"action": "policy", "subgoal": "dance", "steps": 5}', '{"action": "hold", "steps": 151}', "none"):
        with pytest.raises(ValueError):
            RT.parse_turn(bad, F.BEAN_PROMPTS)


def test_execute_motion_with_unpinned_profile_records_and_echoes_warning(box):
    # Profile without recommended checkpoint / norm_sha256 pins
    doc = {"task": "two_bin", "metadata": {"prompts": F.TWO_BIN_PROMPTS}}
    unpinned_profile = box.dir / "unpinned.json"
    unpinned_profile.write_text(json.dumps(doc))
    prog = box.program(F.TWO_BIN_PROGRAM)
    policy = F.FakePolicy(F.server_metadata(doc))
    out_dir = box.dir / "unpinned_run"
    lines = []
    typed = iter(["", "", "red", "OPEN"])

    def inp(prompt):
        operator(prompt)
        return next(typed, "")

    code = RUN.main(
        ["--task", "two_bin", "--program", prog, "--profile", str(unpinned_profile),
         "--adapter", "_yam_fakes:create_robot", "--execute-motion", "--out", str(out_dir)],
        input_fn=inp,
        out=lines.append,
        connect=lambda h, p: policy,
    )
    assert code == 0
    assert any("WARNING: profile does not pin checkpoint, norm_sha256" in line for line in lines)
    events = [json.loads(line) for line in (out_dir / "run.jsonl").read_text().splitlines()]
    assert any(e.get("event") == "unpinned_warning" and e.get("motion") is True for e in events)


def test_semi_online_forwards_vlm_effort_flag(box):
    seen = {}
    model = ScriptedVLM(lambda contents, system: "yes")

    def fake_make_vlm(provider, name, *, effort=None):
        seen.update(provider=provider, model=name, effort=effort)
        return model

    args = bean_args(box, F.bean_program(quit=True), "--tier", "semi_online", "--rescue-mode", "full_watchdog",
                     "--vlm-model", "scripted", "--vlm-effort", "high")
    code, result, _ = box.run(args, make_vlm=fake_make_vlm)
    assert code == 0 and seen == {"provider": "auto", "model": "scripted", "effort": "high"}

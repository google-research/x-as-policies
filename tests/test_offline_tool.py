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

"""score_offline: sandboxed open-loop replay of train demonstrations from the search loop."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from avo_vla.agent.supervisor import AVOSupervisor
from avo_vla.evolution import vary_loop
from avo_vla.evolution.vary_loop import AVOVariationLoop
from test_harness_reliability import FakeEnv, SEED
from test_search_turns import Scripted, result_of, run

h5py = pytest.importorskip("h5py")
TASK = "ButtonUnmaskSwap"  # The loop's default target task.
CRASH = SEED.replace('self.steps += outcome.get("executed_steps", 0)',
                     'self.steps += outcome.get("executed_steps", 0)\n'
                     '        if outcome.get("executed_steps") == 7:\n'
                     '            raise RuntimeError("tracker crashed")')
SPIN = SEED.replace('self.steps += outcome.get("executed_steps", 0)',
                    'self.steps += outcome.get("executed_steps", 0)\n'
                    '        while outcome.get("executed_steps") == 7:\n'
                    '            self.steps += 1')


def demonstrations(tmp_path, labels, steps=41):
    """One 41-step episode per label; the first timestep is the video demo, so chunks start at 1, 17, 33."""
    directory = tmp_path / "train_h5"
    directory.mkdir()
    with h5py.File(directory / f"record_dataset_{TASK}.h5", "w") as h5:
        for index, label in enumerate(labels):
            group = h5.create_group(f"episode_{index}")
            group["setup/task_goal"] = "press the button"
            for t in range(steps):
                step = group.create_group(f"timestep_{t}")
                step["obs/front_rgb"] = np.full((8, 8, 3), t, np.uint8)
                step["obs/wrist_rgb"] = np.zeros((8, 8, 3), np.uint8)
                step["obs/joint_state"] = np.zeros(7, np.float32)
                step["obs/gripper_state"] = np.zeros(2, np.float32)
                step["info/grounded_subgoal_online"] = label
                step["info/grounded_subgoal"] = label
                step["info/is_video_demo"] = t == 0
    return directory


def test_score_offline_replays_train_demonstrations_in_the_candidate_sandbox(tmp_path):
    # The native tracker issues no subgoal text: it matches the unlabeled episode and misses the labeled one.
    h5_dir = demonstrations(tmp_path, ["", "press the button at <10, 20>"])
    agent = Scripted([("score_offline", {"episodes": "0-1"})],
                     [("write_notebook", {"content": "offline phrase 50.0%"})])
    result = run(tmp_path, agent, offline_h5_dir=h5_dir)
    scored = result_of(agent.sent[1][1])
    summary = scored["summary"]
    assert scored["candidate_id"] == result["best_candidate"] and summary["isolated"] and result["offline_scores"] == 1
    assert (summary["episodes"], summary["decisions"], summary["phrase_accuracy"], summary["errors"]) == (2, 6, 0.5, 0)
    assert [(m["episode"], m["t"], m["timing"]) for m in scored["first_mismatches"]] == [(1, 1, "wrong")]
    reports = list((tmp_path / "run/candidates" / scored["candidate_id"]).glob("offline_*.json"))
    assert len(reports) == 1 and len(json.loads(reports[0].read_text())["episodes"]) == 2
    ledger = agent.sent[1][0].split("Evaluation ledger", 1)[1]
    assert f"[offline] {scored['candidate_id']} {TASK} train episodes 0,1" in ledger and "phrase 50.0%" in ledger
    assert result_of(agent.sent[2][1]) == {"saved": True}  # The notebook figure is in the ledger.


def test_a_crashing_tracker_is_a_scored_error_not_a_loop_failure(tmp_path):
    h5_dir = demonstrations(tmp_path, ["press the button at <10, 20>"])
    agent = Scripted([("submit_candidate", {"code": CRASH, "hypothesis": "h", "change": "c"}),
                      ("score_offline", {"candidate_id": "working", "episodes": [0], "phases": [0, 4]})])
    run(tmp_path, agent, offline_h5_dir=h5_dir)
    submitted, scored = [r["result"] for r in result_of(agent.sent[1][1])["tool_results"]]
    assert submitted["valid"] and scored["candidate_id"] == submitted["candidate_id"]
    # Phase 0 chunks are 16, 16, 7 and crash on the last; phase 4 chunks are 4, 16, 16, 3 and complete.
    assert scored["summary"]["errors"] == 1 and scored["summary"]["episodes"] == 2
    crash = scored["first_mismatches"][0]
    assert crash["phase"] == 0 and "tracker crashed" in crash["error"]


def running(marker):
    """Live processes whose command line contains marker (zombies have an empty cmdline)."""
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if marker.encode() in (proc / "cmdline").read_bytes():
                found.append(proc.name)
        except OSError:
            pass
    return found


def test_a_slow_offline_score_is_stopped_with_its_candidate_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(vary_loop, "OFFLINE_SECONDS", 8)
    agent = Scripted([("submit_candidate", {"code": SPIN, "hypothesis": "h", "change": "c"}),
                      ("score_offline", {"candidate_id": "working", "episodes": "0"})])
    run(tmp_path, agent, offline_h5_dir=demonstrations(tmp_path, [""]))
    submitted, scored = [r["result"] for r in result_of(agent.sent[1][1])["tool_results"]]
    assert submitted["valid"] and "exceeded 8s" in scored["error"]
    time.sleep(1)
    # The worker's argv names the candidate entry; the scorer's names it too.
    assert running(str(tmp_path / "run/candidates" / submitted["candidate_id"])) == []


def test_offline_scoring_counts_as_an_experiment_for_the_supervisor():
    progress = {}
    for _ in range(14):
        AVOSupervisor.observe_search(progress, "read_file", {})
    # A 15th non-experiment turn would also zero the counter, but through the stall hint.
    assert AVOSupervisor.observe_search(progress, "score_offline", {"summary": {}}) is None
    assert progress["turns_without_experiment"] == 0
    AVOSupervisor.observe_search(progress, "read_file", {})
    assert progress["turns_without_experiment"] == 1


def test_score_offline_needs_a_train_directory_bounded_requests_and_a_verified_candidate(tmp_path):
    agent = Scripted([("score_offline", {})])
    run(tmp_path / "none", agent)
    assert "unavailable" in result_of(agent.sent[1][1])["error"]

    h5_dir = demonstrations(tmp_path, [""])
    agent = Scripted([("score_offline", {"episodes": "0-50"})], [("score_offline", {"episodes": "0", "phases": "0,1,2,3,4"})],
                     [("score_offline", {"episodes": "0-19", "phases": "0,4,8"})],
                     [("submit_candidate", {"code": "def broken(:\n", "hypothesis": "h", "change": "c"})],
                     [("score_offline", {"candidate_id": "working"})])
    run(tmp_path / "bounds", agent, offline_h5_dir=h5_dir)
    # The third consecutive error also carries a supervisor hint.
    errors = [(lambda r: r.get("last_result", r).get("error", ""))(result_of(agent.sent[i][1])) for i in (1, 2, 3, 5)]
    assert all("1..4 non-negative phases and at most 50 replays" in e for e in errors[:3])
    assert "preflight" in errors[3]

    with pytest.raises(ValueError, match="train demonstrations only"):
        AVOVariationLoop(Scripted(), env_tool=FakeEnv(), run_dir=tmp_path / "t", offline_h5_dir=tmp_path / "test")

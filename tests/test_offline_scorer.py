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

"""Offline grounded-subgoal scorer: label parsing, timing classes and expert replay."""
import numpy as np

from avo_vla.evolution.offline_scorer import first_mismatches, kind_of, replay, score_episode, split_subgoal, summarize
from avo_vla.modules.base_tracker import ExecutionAction

PICK1, PICK2 = "pick up the first red cube at <10, 20>", "pick up the second red cube at <30, 40>"
PUT, PRESS = "put it into the bin at <50, 60>", "press the button at <70, 80>"


def test_split_subgoal_and_kind():
    assert split_subgoal("Pick up the first red cube at <10, 20.5>") == ("pick up the first red cube", (10.0, 20.5))
    assert split_subgoal("press the button") == ("press the button", None)
    assert split_subgoal(None) == (None, None)
    assert kind_of("pick up the second green cube") == "pick up the cube"


def records(rows):
    return [{"t": t, "prediction": p, "label": l, "planner": pl} for t, (p, l, pl) in enumerate(rows)]


def test_timing_classes_follow_the_trackers_progress_through_recurring_phrases():
    rs = records([
        (PICK1, PICK1, PICK1),     # ok
        (PICK1, PUT, PICK1),       # window: planner label still on the pick
        (PUT, PUT, PUT),           # ok
        (PICK2, PICK2, PICK2),     # ok, kind segment 2
        (PUT, PICK2, PICK2),       # early; "put" occurs at kind segments 1 and 3, the tracker is past 1
        (PICK2, PUT, PUT),         # late: beyond the planner window
        (PRESS, PRESS, PUT),       # ok
    ])
    counts = score_episode(rs)
    assert [r["timing"] for r in rs] == ["ok", "window", "ok", "ok", "early", "late", "ok"]
    assert [r["kind_timing"] for r in rs] == ["ok", "window", "ok", "ok", "early", "late", "ok"]
    assert counts["decisions"] == 7 and not counts["all_acceptable"]
    assert rs[0]["point_error"] == 0 and rs[1]["point_error"] == 0 and "point_error" not in rs[4]


def test_wrong_phrase_and_point_scoring():
    rs = records([("pick up the first red cube at <13, 24>", PICK1, PICK1), ("open the drawer", PICK1, PICK1),
                  ("pick up the first red cube", PICK1, PICK1)])
    score_episode(rs)
    assert rs[0]["point_error"] == 5.0 and rs[1]["timing"] == "wrong" and rs[2]["point_missing"]
    summary = summarize([{"records": rs, "counts": score_episode(rs)}])
    assert summary["timing"]["wrong"] == 1 and summary["points_by_kind"]["pick up the cube"]["points_scored"] == 1


def test_first_mismatches_prefer_kind_and_point_errors_over_color_order():
    blue = "pick up the first blue cube at <10, 20>"  # Right kind of step, wrong color.
    far = "pick up the first red cube at <19, 20>"    # Right step, point 9 px off.
    replays = [records([(blue, PICK1, PICK1), (far, PICK1, PICK1)]),
               records([(blue, PICK1, PICK1), (PICK1, PICK1, PICK1)]),
               records([(PICK1, PICK1, PICK1)])]
    episodes = [{"episode": i, "phase": 0, "records": r, "counts": score_episode(r)} for i, r in enumerate(replays)]
    episodes.append({"episode": 3, "phase": 4, "records": [], "error": "ValueError: boom"})
    found = [(m["episode"], m.get("t"), m.get("point_error"), m.get("error")) for m in first_mismatches(episodes)]
    assert found == [(0, 1, 9.0, None), (1, 0, None, None), (3, None, None, "ValueError: boom")]
    assert len(first_mismatches(episodes, limit=1)) == 1


class Stub:
    def __init__(self):
        self.outcomes = []

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        self.reset = initial_obs

    def get_action(self):
        return ExecutionAction(subgoal_prompt=PICK1, step_budget=16, language_mode="symbolic")

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        self.outcomes.append(outcome)


def episode(steps=41, demo=1):
    frames = np.arange(steps, dtype=np.uint8)[:, None, None, None] * np.ones((1, 4, 4, 3), dtype=np.uint8)
    return {"episode": 0, "task_goal": "put one red cube into the bin, then press the button to stop",
            "front": frames, "wrist": frames,
            "state": np.arange(steps, dtype=np.float32)[:, None] * np.ones((1, 8), dtype=np.float32),
            "label": [PICK1] * steps, "planner": [PICK1] * steps, "demo": [True] * demo + [False] * (steps - demo)}


def test_replay_presents_public_chunks_and_shifts_boundaries_by_phase():
    stub = Stub()
    rs = replay(stub, episode(), "BinFill")
    assert [r["t"] for r in rs] == [1, 17, 33]
    assert [int(f[0, 0, 0]) for f in stub.reset["demo_frames"]] == [0] and int(stub.reset["front_image"][0, 0, 0]) == 1
    assert [int(f[0, 0, 0]) for f in stub.outcomes[0]["chunk_frames"]] == list(range(2, 18))
    assert [int(s[0]) for s in stub.outcomes[0]["chunk_states"]] == list(range(2, 18))
    assert [o["executed_steps"] for o in stub.outcomes] == [16, 16, 7]
    assert all("grounded_subgoal_online" not in o and "label" not in o for o in stub.outcomes)
    assert [r["t"] for r in replay(Stub(), episode(), "BinFill", phase=4)] == [1, 5, 21, 37]

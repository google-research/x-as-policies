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

"""E13 VLABench task table (standard library only; the login node imports it).

Units: 5 VLABench evaluation tracks x 10 tasks = 50 units, named <track key>_<VLABench task> (t1_select_book, ...). A
unit's episodes are the entries of the track's episode file (VLABench/configs/evaluation/tracks/<file>.json), each a
deterministic scene ("episode_config") that env.Episode builds with VLABench's own loader steps.

Each process runs ONE unit: the environment variable VB_UNIT (set by run.py / x2vb.py / vb_vla.py for every stage
process) restricts TASKS and SEED_MAP to it, so code that iterates TASKS (E8's p0.py, synthesize.py defaults,
e9bevo.seeds.dev_ready) sees exactly that unit. Without VB_UNIT (tests, the submit script) all 50 are listed.

horizon: VLABench's max_episode_length of the task's series (configs/task_config.json "evaluation"), default 200, as
the official evaluator (evaluation/evaluator/base.py) uses it; our step budget. Checked by test_vb.py.

instruction: generic (our wording) for every episode; env.Episode.instruction returns the episode's own VLABench
instruction (env.task.get_instruction() after reset, frozen per episode), so instruction_varies is True everywhere.

Seeds: TEST_SEEDS = 0..19, DEV_SEEDS = 1000..1009 (e9bevo.seeds.DEV_SEEDS; synthesize's frame seeds 1001, 1002 among
them). SEED_MAP[unit][seed] is an episode CODE = variant * 100 + episode index in the track file: variant 0 is the
file's episode as given; test seed s -> code s, dev seed 1000 + i -> code 20 + i (disjoint from test). Track 2's
insert_flower has only 10 episodes: test 0-9 -> codes 0-9, test 10-19 -> codes 100-109 (variant 1, the episode
mirrored left-right, x -> -x), dev 1000+i -> codes 200-209 (variant 2, the three flowers' xy positions cyclically
permuted). env.episode_config(unit, code) builds a code's scene.
"""
import os

DEV_SEEDS = tuple(range(1000, 1010))
TEST_SEEDS = tuple(range(20))

TRACKS = {
    "t1": "track_1_in_distribution",
    "t2": "track_2_cross_category",
    "t3": "track_3_common_sense",
    "t4": "track_4_semantic_instruction",
    "t6": "track_6_unseen_texture",
}
BASE_TASKS = ("select_painting", "select_book", "select_drink", "select_chemistry_tube", "select_poker",
              "select_mahjong", "select_toy", "select_fruit", "add_condiment", "insert_flower")
T3_SWAP = {"select_poker": "select_nth_largest_poker", "select_mahjong": "select_unique_type_mahjong"}
HORIZON = {"select_painting": 100, "select_poker": 100, "select_nth_largest_poker": 100, "add_condiment": 300}
DEFAULT_HORIZON = 200
GENERIC = {
    "select_painting": "Pick up the painting that the instruction asks for.",
    "select_book": "Take out the book that the instruction asks for.",
    "select_drink": "Take out the drink that the instruction asks for from the fridge.",
    "select_chemistry_tube": "Pick up the solution tube that the instruction asks for.",
    "select_poker": "Pick up the playing card that the instruction asks for.",
    "select_nth_largest_poker": "Pick up the playing card that the instruction asks for.",
    "select_mahjong": "Pick up the mahjong tile that the instruction asks for.",
    "select_unique_type_mahjong": "Put the mahjong tile of the unique type on the placemat.",
    "select_toy": "Put the toy that the instruction asks for into the box.",
    "select_fruit": "Put the fruit that the instruction asks for into the plate.",
    "add_condiment": "Add the condiment that the instruction asks for to the dish.",
    "insert_flower": "Insert the flower that the instruction asks for into the vase.",
}
SHORT_UNIT = ("t2", "insert_flower")    # 10 episodes in its track file


def _all_tasks():
    out = {}
    for key, track in TRACKS.items():
        for base in BASE_TASKS:
            task = T3_SWAP.get(base, base) if key == "t3" else base
            out[f"{key}_{task}"] = dict(robot="franka", type="atomic", instruction_varies=True,
                                        horizon=HORIZON.get(task, DEFAULT_HORIZON), instruction=GENERIC[task],
                                        track=track, track_key=key, vlab_task=task)
    return out


def _seed_map(unit):
    spec = ALL_TASKS[unit]
    if (spec["track_key"], spec["vlab_task"]) == SHORT_UNIT:
        test = {s: (s if s < 10 else 100 + s - 10) for s in TEST_SEEDS}
        dev = {1000 + i: 200 + i for i in range(10)}
    else:
        test = {s: s for s in TEST_SEEDS}
        dev = {1000 + i: 20 + i for i in range(10)}
    return {**test, **dev}


ALL_TASKS = _all_tasks()
ALL_SEED_MAP = {u: _seed_map(u) for u in ALL_TASKS}

UNIT = os.environ.get("VB_UNIT", "")
if UNIT:
    if UNIT not in ALL_TASKS:
        raise SystemExit(f"VB_UNIT must be one of the 50 vb units, got {UNIT!r}")
    TASKS = {UNIT: ALL_TASKS[UNIT]}
    SEED_MAP = {UNIT: dict(ALL_SEED_MAP[UNIT])}
else:
    TASKS = dict(ALL_TASKS)
    SEED_MAP = {u: dict(m) for u, m in ALL_SEED_MAP.items()}

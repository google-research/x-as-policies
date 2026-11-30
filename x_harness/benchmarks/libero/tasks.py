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

"""LIBERO and LIBERO-PRO task table (standard library only).

Eight tasks: libero_10 tasks 1, 2, 4, 7, libero_spatial 3, 8, libero_goal 3, 8, each under one LIBERO-PRO condition:
  std   the original suite (libero_10, libero_spatial, libero_goal);
  swap  the suite's "_swap" variant: the same instruction and goal, objects at other positions;
  task  the suite's "_task" variant: the same scene, a changed instruction and goal.
The condition is an argument (tasks_for(condition), env.make_env(task, condition=...)); TASKS is the table under "std".
horizon: the budget in env steps, upstream openpi examples/libero/main.py's max_steps of the suite (520 / 220 / 300),
counted after the 10 settling steps. instruction: the policy prompt (lower case, no period): the benchmark task's
language under std and swap, the condition's BDDL language under task; env.LBEnv checks it against LIBERO at its first
build. It is the same on every episode of a task.

Seeds. Episodes are indexed by TEST_SEEDS = 0..19 and TRAIN_SEEDS = 1000..1004; env.Episode(env, task, s) starts
LIBERO init state SEED_MAP[task][s]: test index s is init state 10 + s, train index 1000 + i init state 30 + i (the
paper trains on states 30-39 and tests on 10-29; this table carries the first five training states). Each task's
suite has 50 init states.
"""
CONDITIONS = ("std", "swap", "task")
SUITE_SUFFIX = {"std": "", "swap": "_swap", "task": "_task"}

TRAIN_SEEDS = DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
TEST_SEEDS = tuple(range(20))
HORIZON = {"libero_10": 520, "libero_spatial": 220, "libero_goal": 300}

# (suite, task id, std/swap instruction = task.language, task instruction = the _task BDDL's language)
_TABLE = (
    ("libero_10", 1, "put both the cream cheese box and the butter in the basket",
     "put both the alphabet soup and the butter in the basket"),
    ("libero_10", 2, "turn on the stove and put the moka pot on it",
     "turn on the stove and put the pan on it"),
    ("libero_10", 4, "put the white mug on the left plate and put the yellow and white mug on the right plate",
     "put the yellow and white mug on the left plate and put the white mug on the right plate"),
    ("libero_10", 7, "put both the alphabet soup and the cream cheese box in the basket",
     "put both the ketchup and the cream cheese box in the basket"),
    ("libero_spatial", 3, "pick up the black bowl on the cookie box and place it on the plate",
     "pick the akita black bowl on the top of the cabinet and place it on the plate"),
    ("libero_spatial", 8, "pick up the black bowl next to the plate and place it on the plate",
     "pick the akita black bowl next to the ramekin and place it on the plate"),
    ("libero_goal", 3, "open the top drawer and put the bowl inside",
     "open the top layer of the drawer and put the cream cheese inside"),
    ("libero_goal", 8, "put the bowl on the plate",
     "put the wine bottle on the plate"),
)



def tasks_for(condition="std"):
    """The task table under one LIBERO-PRO condition ("std", "swap" or "task")."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    return {f"{suite}_t{tid}": dict(robot="panda", suite=suite, task_id=tid, horizon=HORIZON[suite],
                                    instruction=task_lang if condition == "task" else std_lang)
            for suite, tid, std_lang, task_lang in _TABLE}


TASKS = tasks_for("std")

SEED_MAP = {task: {**{s: 10 + s for s in TEST_SEEDS}, **{1000 + i: 30 + i for i in range(len(DEV_SEEDS))}}
            for task in TASKS}

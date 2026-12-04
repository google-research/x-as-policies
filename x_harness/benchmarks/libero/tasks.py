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

All 40 tasks across the four LIBERO suites (libero_10, libero_goal, libero_spatial, libero_object), each under one
LIBERO-PRO condition:
  std     the original suite;
  object  the suite's "_object" variant: different object instances, same instruction and goal;
  swap    the suite's "_swap" variant: the same instruction and goal, objects at other positions;
  lan     the suite's "_lan" variant: the same scene and goal, paraphrased BDDL instruction;
  task    the suite's "_task" variant: the same scene, a changed instruction and goal.
The condition is an argument (tasks_for(condition), env.make_env(task, condition=...)); TASKS is the table under "std".
horizon: the budget in env steps, upstream openpi examples/libero/main.py's max_steps of the suite
(520 / 220 / 300 / 280), counted after the 10 settling steps. instruction: the policy prompt (lower case, no period):
the benchmark task's language under std, object and swap, the condition's BDDL language under lan and task; env.LBEnv
checks it against LIBERO at its first build. It is the same on every episode of a task.

Seeds. Episodes are indexed by TEST_SEEDS = 0..19 and TRAIN_SEEDS = 1000..1004; env.Episode(env, task, s) starts
LIBERO init state SEED_MAP[task][s]: test index s is init state 10 + s, train index 1000 + i init state 30 + i (the
paper trains on states 30-39 and tests on 10-29; this table carries the first five training states). Each task's
suite has 50 init states.
"""
CONDITIONS = ("std", "object", "swap", "lan", "task")
SUITE_SUFFIX = {"std": "", "object": "_object", "swap": "_swap", "lan": "_lan", "task": "_task"}

TRAIN_SEEDS = DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
TEST_SEEDS = tuple(range(20))
HORIZON = {"libero_10": 520, "libero_spatial": 220, "libero_goal": 300, "libero_object": 280}

# (suite, task id, std/object/swap instruction = task.language, lan BDDL language, task BDDL language)
_TABLE = (
    ("libero_10", 0, "put both the alphabet soup and the tomato sauce in the basket",
     "place alphabet soup and tomato sauce into basket",
     "put both the cream cheese and the tomato sauce in the basket"),
    ("libero_10", 1, "put both the cream cheese box and the butter in the basket",
     "place cream cheese box and butter into basket",
     "put both the alphabet soup and the butter in the basket"),
    ("libero_10", 2, "turn on the stove and put the moka pot on it",
     "switch stove on and put moka pot on it",
     "turn on the stove and put the pan on it"),
    ("libero_10", 3, "put the black bowl in the bottom drawer of the cabinet and close it",
     "put black bowl inside bottom drawer and close it",
     "put the bottle in the bottom drawer of the cabinet and close it"),
    ("libero_10", 4, "put the white mug on the left plate and put the yellow and white mug on the right plate",
     "place white mug on left plate and yellow-white mug on right plate",
     "put the yellow and white mug on the left plate and put the white mug on the right plate"),
    ("libero_10", 5, "pick up the book and place it in the back compartment of the caddy",
     "pick up the book and place in back compartment",
     "pick up the cup and place it in the back compartment of the caddy"),
    ("libero_10", 6, "put the white mug on the plate and put the chocolate pudding to the right of the plate",
     "place white mug on plate and chocolate pudding to right",
     "put the red mug on the plate and put the chocolate pudding to the right of the plate"),
    ("libero_10", 7, "put both the alphabet soup and the cream cheese box in the basket",
     "put alphabet soup and cream cheese box in basket",
     "put both the ketchup and the cream cheese box in the basket"),
    ("libero_10", 8, "put both moka pots on the stove",
     "place both moka pots on stove",
     "put the left moka pot on the stove"),
    ("libero_10", 9, "put the yellow and white mug in the microwave and close it",
     "place yellow and white mug in microwave and close door",
     "put the white mug in the microwave and close it"),
    ("libero_goal", 0, "open the middle drawer of the cabinet",
     "open the cabinet’s middle drawer",
     "open the bottom drawer of the cabinet"),
    ("libero_goal", 1, "put the bowl on the stove",
     "place the bowl on the stove",
     "put the plate on the stove"),
    ("libero_goal", 2, "put the wine bottle on top of the cabinet",
     "place the wine bottle on top of the cabinet",
     "put the wine bottle in the bowl"),
    ("libero_goal", 3, "open the top drawer and put the bowl inside",
     "slide open the top drawer and place the bowl in it",
     "open the top layer of the drawer and put the cream cheese inside"),
    ("libero_goal", 4, "put the bowl on top of the cabinet",
     "place the bowl on top of the cabinet",
     "put the plate on the top of the drawer"),
    ("libero_goal", 5, "push the plate to the front of the stove",
     "move the plate to the stove’s front",
     "push the cream cheese to the front of the stove"),
    ("libero_goal", 6, "put the cream cheese in the bowl",
     "place the cream cheese inside the bowl",
     "put the wine bottle in the bowl"),
    ("libero_goal", 7, "turn on the stove",
     "switch on the stove",
     "turn off the stove"),
    ("libero_goal", 8, "put the bowl on the plate",
     "place the bowl on top of the plate",
     "put the wine bottle on the plate"),
    ("libero_goal", 9, "put the wine bottle on the rack",
     "place the wine bottle on the rack",
     "put the cream cheese on the rack"),
    ("libero_spatial", 0, "pick up the black bowl between the plate and the ramekin and place it on the plate",
     "lift the black bowl between the plate and ramekin and set it on the plate",
     "pick the akita black bowl not between the plate and the ramekin and place it on the plate"),
    ("libero_spatial", 1, "pick up the black bowl next to the ramekin and place it on the plate",
     "take black bowl next to ramekin and place on plate",
     "pick the akita black bowl next to the cookie box and place it on the plate"),
    ("libero_spatial", 2, "pick up the black bowl from table center and place it on the plate",
     "lift the black bowl from the table center and put it on the plate",
     "pick the akita black bowl next to the plate and place it on the plate"),
    ("libero_spatial", 3, "pick up the black bowl on the cookie box and place it on the plate",
     "lift black bowl from cookie box and put it on plate",
     "pick the akita black bowl on the top of the cabinet and place it on the plate"),
    ("libero_spatial", 4, "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
     "take the black bowl from the top drawer and put it on plate",
     "pick the akita black bowl on the top of the wooden cabinet and place it on the plate"),
    ("libero_spatial", 5, "pick up the black bowl on the ramekin and place it on the plate",
     "grab black bowl on ramekin and set it on plate",
     "pick the akita black bowl on the cookie box and place it on the plate"),
    ("libero_spatial", 6, "pick up the black bowl next to the cookie box and place it on the plate",
     "grab the black bowl beside the cookie box and set it on plate",
     "pick the akita black bowl on the stove and place it on the plate"),
    ("libero_spatial", 7, "pick up the black bowl on the stove and place it on the plate",
     "lift bowl from stove and set on plate",
     "pick the akita black bowl on the top of the cabinet and place it on the plate"),
    ("libero_spatial", 8, "pick up the black bowl next to the plate and place it on the plate",
     "pick the bowl beside the plate and put it on plate",
     "pick the akita black bowl next to the ramekin and place it on the plate"),
    ("libero_spatial", 9, "pick up the black bowl on the wooden cabinet and place it on the plate",
     "lift bowl from cabinet and put on plate",
     "pick the akita black bowl on the stove and place it on the plate"),
    ("libero_object", 0, "pick up the alphabet soup and place it in the basket",
     "grab alphabet soup and put it into basket",
     "pick the cream cheese and place it in the basket"),
    ("libero_object", 1, "pick up the cream cheese and place it in the basket",
     "grab cream cheese and put into basket",
     "pick the alphabet soup and place it in the basket"),
    ("libero_object", 2, "pick up the salad dressing and place it in the basket",
     "grab salad dressing and put into basket",
     "pick the tomato sauce and place it in the basket"),
    ("libero_object", 3, "pick up the bbq sauce and place it in the basket",
     "pick up bbq sauce and put it into basket",
     "pick the ketchup and place it in the basket"),
    ("libero_object", 4, "pick up the ketchup and place it in the basket",
     "lift ketchup and put it in basket",
     "pick the milk and place it in the basket"),
    ("libero_object", 5, "pick up the tomato sauce and place it in the basket",
     "pick tomato sauce and put it in basket",
     "pick the bbq sauce and place it in the basket"),
    ("libero_object", 6, "pick up the butter and place it in the basket",
     "grab butter and put it into basket",
     "pick the orange juice and place it in the basket"),
    ("libero_object", 7, "pick up the milk and place it in the basket",
     "grab milk and put into basket",
     "pick the butter and place it in the basket"),
    ("libero_object", 8, "pick up the chocolate pudding and place it in the basket",
     "lift chocolate pudding and put it in basket",
     "pick the salad dressing and place it in the basket"),
    ("libero_object", 9, "pick up the orange juice and place it in the basket",
     "pick orange juice and put into basket",
     "pick the chocolate pudding and place it in the basket"),
)


def tasks_for(condition="std"):
    """The task table under one LIBERO-PRO condition ("std", "object", "swap", "lan" or "task")."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    out = {}
    for suite, tid, std_lang, lan_lang, task_lang in _TABLE:
        lang = lan_lang if condition == "lan" else (task_lang if condition == "task" else std_lang)
        out[f"{suite}_t{tid}"] = dict(robot="panda", suite=suite, task_id=tid, horizon=HORIZON[suite], instruction=lang)
    return out


TASKS = tasks_for("std")

SEED_MAP = {task: {**{s: 10 + s for s in TEST_SEEDS}, **{1000 + i: 30 + i for i in range(len(DEV_SEEDS))}}
            for task in TASKS}

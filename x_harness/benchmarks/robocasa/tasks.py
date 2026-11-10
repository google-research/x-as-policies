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

"""E8 RoboCasa365 task table (design section 5; standard library only).

Order: the 4 atomic then the 4 composite tasks of the design, split "target". horizon: the env steps of the task's
registry entry (robocasa/utils/dataset_registry.py), our budget. type: "atomic" or "composite".

instruction: the task's RoboCasa language instruction (ep_meta["lang"]) when it is the same on every episode (checked
on the task's SEEDS env seeds, reach screen 2026-10-08), verbatim. instruction_varies: True when the lang
names the episode's object (PickPlaceCounterToCabinet: "Pick the {object} from the counter and place it in the
cabinet."), side (OpenDrawer: "Open the {left|right} drawer.") or burner (TurnOffStove: "Turn off the {location} burner
of the stove."); env.Episode.instruction returns the per-episode lang, and instruction is then a generic description
that holds for every episode (our wording). PrepareCoffee's lang has an {obj_name} slot, but it is "mug" on every
screened seed, so the task counts as constant.

Seeds. The harness indexes episodes by TEST_SEEDS = 0..19 and DEV_SEEDS = 1000..1004; env.Episode(env, task, s) builds
the RoboCasa scene with the env seed SEED_MAP[task][s]: test index s is the s-th reachable env seed counting from 0
(of 0-39), dev index 1000+i the i-th counting from 1000 (of 1000-1009). An env seed is reachable when its initial
layout has every task object and task fixture within reach.REACH_M = 0.855 m (xy) of robot0_link0 (the measure of
sim/reach.py; D4 fixes the base). Screened by tracks/rc/test_track.py reach on 2026-10-08 (all 40 test + 10 dev env
seeds of each task, merged into runs/e8_rc_test/reach_full.json); SEED_MAP is tracks/rc/seed_table.py's output on that
file, frozen here as literals, and test_track.py asserts the two agree. The languages above were checked on exactly
the 25 env seeds of each task.
"""

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
TEST_SEEDS = tuple(range(20))

TASKS = {
    "PickPlaceCounterToCabinet": dict(
        robot="panda_omron", type="atomic", instruction_varies=True, horizon=750,
        instruction="Pick the object from the counter and place it in the cabinet."),
    "OpenDrawer": dict(
        robot="panda_omron", type="atomic", instruction_varies=True, horizon=750,
        instruction="Open the drawer next to the robot."),
    "TurnOnSinkFaucet": dict(
        robot="panda_omron", type="atomic", horizon=600,
        instruction="Turn on the sink faucet."),
    "TurnOffStove": dict(
        robot="panda_omron", type="atomic", instruction_varies=True, horizon=750,
        instruction="Turn off the stove burner that is on."),
    "PreSoakPan": dict(
        robot="panda_omron", type="composite", horizon=2400,
        instruction="Pick the pan and sponge and place them into the sink. Then turn on the water."),
    "KettleBoiling": dict(
        robot="panda_omron", type="composite", horizon=1500,
        instruction="Pick the kettle from the counter and place it on a stove burner. Then turn the burner on."),
    "PrepareCoffee": dict(
        robot="panda_omron", type="composite", horizon=1800,
        instruction="Pick the mug from the cabinet, place it under the coffee machine dispenser, and press the start "
                    "button."),
    "ArrangeTea": dict(
        robot="panda_omron", type="composite", horizon=2250,
        instruction="Pick the kettle from the counter and place it on the tray. Then pick the mug from the cabinet and "
                    "place it on the tray. Then close the cabinet doors."),
}

SEED_MAP = {
    "PickPlaceCounterToCabinet": {0: 0, 1: 1, 2: 2, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 12, 12: 14,
        13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21, 1000: 1001, 1001: 1002, 1002: 1003, 1003: 1004,
        1004: 1005},
    "OpenDrawer": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14,
        15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1004, 1004: 1005},
    "TurnOnSinkFaucet": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13,
        14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004},
    "TurnOffStove": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14,
        15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004},
    "PreSoakPan": {0: 1, 1: 2, 2: 3, 3: 4, 4: 6, 5: 7, 6: 9, 7: 10, 8: 12, 9: 14, 10: 15, 11: 18, 12: 19, 13: 22,
        14: 24, 15: 25, 16: 26, 17: 28, 18: 30, 19: 31, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004},
    "KettleBoiling": {0: 0, 1: 1, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 10, 9: 11, 10: 12, 11: 13, 12: 15, 13: 16,
        14: 17, 15: 18, 16: 19, 17: 20, 18: 21, 19: 22, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1005},
    "PrepareCoffee": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13,
        14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004},
    "ArrangeTea": {0: 0, 1: 1, 2: 2, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 11, 9: 12, 10: 14, 11: 16, 12: 20, 13: 21, 14: 23,
        15: 25, 16: 26, 17: 27, 18: 28, 19: 29, 1000: 1000, 1001: 1001, 1002: 1002, 1003: 1003, 1004: 1004},
}

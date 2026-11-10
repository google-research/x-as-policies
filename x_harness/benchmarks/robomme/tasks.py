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

"""RoboMME task table (standard library only).

The 14 RoboMME tasks with the Panda gripper (robomme_policy_learning examples/robomme/utils.py TASK_NAME_LIST without
the two stick tasks PatternLock and RouteStick, which have no gripper and whose controls differ). Every task uses
panda_wristcam with its base at x = -0.615 on a table whose top is z = 0, and the same front camera (robomme_env/*.py).
horizon: our budget in env steps, 1300 = E1's max_steps (avo_vla/tools/env_tools.py, RoboMME's BenchmarkEnvBuilder
max_steps of E1), counted after RoboMME's reset (its demonstration and one initial step). instruction: None here, with
instruction_varies: the task goal varies by episode ("put two red cubes into the bin, then press the button to stop"),
so env.Episode.instruction is the episode's own goal from RoboMME's reset info (as E1's prompt, EnvRunner.get_init_obs
task_goal), and the request gives the frame seeds' goals and the training set's goals as examples.
video_demo: RoboMME shows a demonstration video before the first executable frame (utils.py TASK_WITH_VIDEO_DEMO).

Seeds. The harness indexes episodes by TEST_SEEDS = 0..19 and DEV_SEEDS = 1000..1004; env.Episode(env, task, s) starts
RoboMME episode EPISODE_MAP[task][s] of split SPLIT_MAP[task][s]: test index s is test episode s (the first 20 of E1's
50 test episodes, so E1's arms ran the same starts), dev index 1000 + i val episode i (our choice; the val split is
never scored). Each split has 50 episodes per task (env_metadata/{test,val}).
"""

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
TEST_SEEDS = tuple(range(20))
HORIZON = 1300
VIDEO_DEMO = ("VideoUnmask", "VideoUnmaskSwap", "VideoPlaceButton", "VideoPlaceOrder", "VideoRepick", "MoveCube",
              "InsertPeg")

TASK_NAMES = ("BinFill", "StopCube", "PickXtimes", "SwingXtimes", "ButtonUnmask", "VideoUnmask", "VideoUnmaskSwap",
              "ButtonUnmaskSwap", "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube",
              "InsertPeg")

TASKS = {task: dict(robot="panda_wristcam", horizon=HORIZON, video_demo=task in VIDEO_DEMO, instruction=None,
                    instruction_varies=True)
         for task in TASK_NAMES}

SPLIT_MAP = {task: {**{s: "test" for s in TEST_SEEDS}, **{1000 + i: "val" for i in range(len(DEV_SEEDS))}}
             for task in TASKS}
EPISODE_MAP = {task: {**{s: s for s in TEST_SEEDS}, **{1000 + i: i for i in range(len(DEV_SEEDS))}} for task in TASKS}

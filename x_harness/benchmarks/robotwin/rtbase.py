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

"""RoboTwin 2.0 plumbing shared by env.py and screen_seeds.py: the checkout, the task args, the eval instruction.

RoboTwin opens its assets and configs by paths relative to its checkout, so building a task (import, setup_demo) and
generating instructions run inside in_robotwin(), which changes the working directory to the checkout and back; the
caller's working directory (the tree root, where the harness writes runs/) is unchanged between calls.
"""
import contextlib
import importlib
import os
import random
import sys

import yaml

ROOT = os.environ.get("ROBOTWIN_ROOT") or os.path.abspath("third_party/RoboTwin")
TASK_CONFIG = "demo_clean"


def enter_robotwin():
    if not os.path.isdir(ROOT):
        raise FileNotFoundError(f"RoboTwin checkout not found at {ROOT!r}; set ROBOTWIN_ROOT=/path/to/RoboTwin")
    for p in (ROOT, os.path.join(ROOT, "description", "utils")):
        if p not in sys.path:
            sys.path.insert(0, p)


@contextlib.contextmanager
def in_robotwin():
    enter_robotwin()
    before = os.getcwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(before)


def load_args(task, depth=False):
    """setup_demo's kwargs as RoboTwin's eval builds them for TASK_CONFIG on aloha-agilex (no saving, no viewer)."""
    with in_robotwin():
        from envs._GLOBAL_CONFIGS import CONFIGS_PATH
        with open(os.path.join(CONFIGS_PATH, f"{TASK_CONFIG}.yml")) as f:
            args = yaml.safe_load(f)
        with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml")) as f:
            emb = yaml.safe_load(f)
        with open(os.path.join(CONFIGS_PATH, "_camera_config.yml")) as f:
            cams = yaml.safe_load(f)
        name = args["embodiment"][0]
        robot_file = emb[name]["file_path"]
        with open(os.path.join(robot_file, "config.yml")) as f:
            ecfg = yaml.safe_load(f)
    args.update(task_name=task, task_config=TASK_CONFIG, left_robot_file=robot_file, right_robot_file=robot_file,
                dual_arm_embodied=True, embodiment_name=name, left_embodiment_config=ecfg,
                right_embodiment_config=ecfg, save_data=False, render_freq=0, eval_mode=True,
                eval_video_log=False, need_plan=True,
                head_camera_h=cams[args["camera"]["head_camera_type"]]["h"],
                head_camera_w=cams[args["camera"]["head_camera_type"]]["w"])
    # Segmentation stays off: RoboTwin's palette colouring indexes 139 colours with uint8 ids (IndexError on
    # open_laptop); env.py reads raw ids from the cameras instead.
    args["data_type"].update(rgb=True, depth=bool(depth), qpos=True, endpose=True, pointcloud=False,
                             third_view=False, observer=False, mesh_segmentation=False, actor_segmentation=False)
    return args


def make_task(task):
    with in_robotwin():
        return getattr(importlib.import_module(f"envs.{task}"), task)()


def eval_instruction(task, play_info, seed, instruction_type, test_num):
    """scripts/eval_policy_xpolicylab.py build_instruction, verbatim in effect: the play_once info of the seed,
    generate_episode_descriptions(task, [info], test_num, seed=seed)[0][instruction_type], one chosen with
    random.Random(f"{seed}:select"); the task name when that fails."""
    try:
        with in_robotwin():
            from generate_episode_instructions import generate_episode_descriptions
            results = generate_episode_descriptions(task, [play_info.get("info", {})], test_num, seed=seed)
        candidates = results[0].get(instruction_type)
        if candidates:
            return random.Random(f"{seed}:select").choice(candidates)
    except Exception:  # noqa: BLE001  (as the eval: fall back to the task name)
        pass
    return task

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

"""Arms I6 / I6-ol: write one tracker program per task offline from train demonstrations, then freeze it.

The writing model gets the runner loop, the tracker interface, the observations, a trusted forward-
kinematics helper, the upstream grounded planner prompt, the task's distinct train goals, and the
digest (scripts/demo_digest.py) plus first frames of fixed train episodes. It gets no rollout feedback
and no accuracy: only the errors of the checks main.py and the runner would hit anyway (the CodeVerifier
preflight, a crash replay of the digest episodes in the restricted candidate process, and points outside
the 256x256 image), for up to --repairs corrected versions. A task with no passing version gets a
fallback tracker that sends no subgoal, recorded as synthesis_failed.

--variant closed (I6): the program sees every update_step observation.
--variant open (I6-ol): the program is program.py behind a fixed tracker.py that passes update_step only
executed_steps and total_steps, so it plans from the initial observation and elapsed steps alone.
--variant fm (I6-fm): closed, plus vision_tool.detect / track on the FM server at --fm_url
(scripts/serve_fm_tools.py), the front depth and camera fields, and a bundled camera.py; the replay
check calls the same server. Evaluate with main.py --fm_url <same server> --no_vision.
--variant track (I6-track): fm without vision_tool.detect; its description is removed from the request
and the replay's vision_tool allows only track. Evaluate with main.py ... --fm_tools track.
--variant fm-probe (I6-probe): fm plus one probe turn before the program: the writing model names up to
16 noun phrases, and gets detect's candidates for them on the digest's first frames (JSON and the frames
with the boxes drawn). Otherwise identical to fm, including evaluation.
--variant fm-probe-null / fm-probe-text / fm-probe-image (I6-probe ablation): the same probe turn with
detect's output withheld (null: the phrases are asked for, detect is not run), shown as the candidate JSON
only (text), or as the boxed frames only (image).
--primitives (E2a, with --variant fm-probe and --adapter_config avo_vla/config/policy_symbolic_grounded_e2a.json):
the program may also return the non-learned move / press motions of avo_vla/tools/primitives.py; the
request describes them and embeds the current base_tracker.py. Not for the stick tasks. Evaluate from the
same tree with main.py ... --adapter_config <same config>.
--guard (E2b, with --primitives): the request also says when a motion may be used (interception and sweeps
for move, buttons for press, the policy for every grasp, lift, insertion and bin placement) and shows a
6-line example of motions guarded by a phase check and a 3D distance check (PRIM_GUARD). Evaluated as E2a.
e4 (the kinematic guard specification; with --primitives, not with --guard): --runtime_guard (D; adapter
avo_vla/config/policy_symbolic_grounded_e2d.json) describes the runtime guard with the task's envelope
numbers and embeds the current base_tracker.py (with `intercept`); --recipes (A) adds numpy tracker
recipes; --fsm_norm (F2a-norm) a state-machine norm; --idioms (C) guard idioms and an executor card. The
blocks follow the motion text in the order D, A, F2a-norm, C (E4_ORDER).
e5-X (the benchmark evaluation protocol e5 entry; --structure coro|tr|bt|pddl|rekep, with --primitives, not with the e4 flags
or --guard): after the motion text, the structure's "Program structure" block with its fixed interpreter
(avo_vla/representations/<structure>_tracker.py, bundled as tracker.py; bt also bundles bt.py); the model
writes program.py, and avo_vla/evolution/structure_check.py runs before the preflight.
e5-T (the benchmark evaluation protocol e5 entry; --t_cell macro|perc|reh|wd, with --primitives and --fsm_norm only): the
F2a-norm request plus the cell's tool block after the N block. macro (adapter with "macros") describes
pick / place / push and stop_when and embeds the current base_tracker.py without the e4 `intercept` lines;
perc describes vision_tool.get_scene_graph / analyze_demo_video (evaluate with --fm_tools
detect,track,get_scene_graph,analyze_demo_video); wd (adapter with "watchdog") describes the loop
watchdog. reh adds no text: after the first program passes the checks it is saved to --pre_out_dir
(TRehPre), run for one closed-loop rehearsal episode (train ep 0) on the policy server at --policy_port
and the FM server, and the rehearsal report goes back for one self-debug turn with the usual checks;
if that fails, the first program is kept (rehearsal_reverted).
Every other variant embeds the E1 copy of base_tracker.py (avo_vla/representations/base_tracker_e1.py), so
its request is byte-identical to the one the E1 arms got; --primitives without --runtime_guard embeds
the E2a copy (avo_vla/representations/base_tracker_e2a.py), so its request is byte-identical to E2a's;
--runtime_guard embeds the e4 copy (avo_vla/representations/base_tracker_e4.py), byte-identical to the file
e4 D embedded.

  python scripts/synthesize_trackers.py --digest runs/w1/demo_digest.json --out_dir runs/w1/i6/I6_gemini-3-flash-preview
Each task becomes <out_dir>/<Task>/ (a package for main.py --runtime_mode tracker --module_path
<out_dir>/<Task>/tracker.py) with transcript.json and synthesis.json (tokens, checks, hashes);
<out_dir>/meta.json records the settings.
"""
import argparse
import hashlib
import io
import json
import random
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from avo_vla.harness.vlm_subgoal import TASK_WITH_VIDEO_DEMO, load_prompts, prompts_hash  # noqa: E402
from avo_vla.tools.boxes import clamp_box  # noqa: E402
from demo_digest import H5_DIR, _text, first_frame, render  # noqa: E402

STICK_TASKS = ("PatternLock", "RouteStick")
# The benchmark reports the stick tip this far below the tool center point (checked against the H5
# eef_state; the self-test in check_kinematics repeats the check on every run).
STICK_Z_OFFSET = 0.0466
MAX_GOALS = 50
POINT = re.compile(r"<\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*>")

KINEMATICS = '''"""Trusted helper bundled with the tracker: Franka Panda forward kinematics in the benchmark world frame."""
import math

import numpy as np

# Modified-DH rows (a_{{i-1}}, d_i, alpha_{{i-1}}) of the seven joints, then the flange plus tool center point.
PANDA_DH = ((0, 0.333, 0), (0, 0, -math.pi / 2), (0, 0.316, math.pi / 2), (0.0825, 0, math.pi / 2),
            (-0.0825, 0.384, -math.pi / 2), (0, 0, math.pi / 2), (0.088, 0, math.pi / 2), (0, 0.2104, 0))
BASE = (-0.615, 0.0, 0.0)  # robot base position in the world frame
TOOL_Z_OFFSET = {offset}  # how far below the tool center point the reported end effector lies


def eef_pose(robot_state):
    """4x4 pose of the tool center point in the world frame, from the 7 joint angles in robot_state."""
    T = np.eye(4)
    for i, (a, d, alpha) in enumerate(PANDA_DH):
        theta = float(robot_state[i]) if i < 7 else 0.0
        ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d],
                          [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])
    T[:3, 3] += BASE
    return T


def eef_position(robot_state):
    """End-effector position [x, y, z] in meters in the world frame, as in the demonstration digests."""
    p = eef_pose(robot_state)[:3, 3].copy()
    p[2] -= TOOL_Z_OFFSET
    return p


def gripper_opening(robot_state):
    """Gripper opening in meters (0.08 fully open): twice the one finger in robot_state, within a few
    millimeters of the sum of both fingers given in the digests."""
    return 2.0 * float(robot_state[7])
'''

OPEN_LOOP_WRAPPER = '''"""Fixed I6-ol wrapper: the synthesized program sees the initial observation, then only elapsed steps."""
from avo_vla.modules.base_tracker import BaseMemoryTracker

from .program import WorkingMemoryTracker as Program


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        self.program = Program()

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        self.program.set_task(task_goal, initial_obs, None)

    def get_action(self):
        return self.program.get_action()

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        kept = {"executed_steps": outcome.get("executed_steps"), "total_steps": outcome.get("total_steps")}
        self.program.update_step(step_idx, subgoal, kept, "", kept, None)

    def get_context_summary(self):
        return self.program.get_context_summary()
'''

FALLBACK = '''"""Fallback after failed synthesis: no subgoal, so the policy acts on the task goal alone."""
from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction


class WorkingMemoryTracker(BaseMemoryTracker):
    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        self.goal = task_goal

    def get_action(self):
        return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="symbolic")

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        pass

    def get_context_summary(self):
        return "fallback: no subgoal"
'''

SYSTEM = """You write the Python program that guides a robot policy through one RoboMME manipulation task. The program runs inside the evaluation loop and chooses, before every action chunk, the subgoal that a frozen vision-language-action policy executes. It cannot call any model: it sees camera images and robot joint states as numpy arrays and must work out the task's progress itself. Base the program only on the facts, the training demonstrations and the images you are given."""

REQUEST = """The policy is a pi0.5 model fine-tuned on this benchmark's training demonstrations. It is conditioned on the task goal and on one subgoal worded exactly like the demonstrations' subgoals, with points as integer <row, col> pixels on the 256x256 front image (for example "{example}"). Given the subgoal None it acts on the task goal alone. It executes 16 control steps per action chunk.

The loop, per episode: the runner constructs WorkingMemoryTracker() without arguments and calls set_task(task_goal, initial_obs). Then, until the benchmark reports success or failure or 1300 control steps have run, it calls get_action(), lets the policy execute the returned subgoal for step_budget steps, and calls update_step(step_idx, subgoal, outcome, current_obs=outcome). Return ExecutionAction(subgoal_prompt=..., step_budget=16, language_mode="symbolic") and leave the other fields at their defaults; stop_override=True or an abort_reason ends the episode as a failure. The program is never told the benchmark result.

The interface, avo_vla/modules/base_tracker.py:
<<<
{base_tracker}
>>>

What the program receives. Images are uint8 RGB numpy arrays of shape (256, 256, 3), row 0 at the top. robot_state is a float32 array of 8 values: the 7 Panda joint angles (rad) and one finger's opening (m){stick}.
- initial_obs in set_task: task_name, task_goal, episode_id, front_image, wrist_image and robot_state at the first execution step, first_frame, and demo_frames ({demo}).
{outcome}
- vision_tool is None: no vision model is available.

A trusted helper module kinematics.py is bundled with your file; import it with `from .kinematics import eef_position, gripper_opening` (eef_pose is also available):
<<<
{kinematics}
>>>
It reproduces the end-effector positions of the digests below (world frame: +x forward from the robot, +y to its left, +z up, table top z = 0, robot base at (-0.615, 0, 0)).

The upstream subgoal planner's instructions for this task, written for a vision-language model that answers in JSON with points as <y, x> normalized to 0-1000 (your program writes <row, col> pixels on the 256x256 front image instead):
<<<
{prompt}
>>>

Task goals in the training set ({goal_note}):
{goals}

Below are digests of {n} training demonstrations picked by a fixed rule (the first two of each difficulty level). Each segment is one subgoal of the expert's online subgoal sequence with its execution steps, the end-effector position (meters, world frame above) and the gripper opening (sum of both fingers, 0.08 m fully open). Points in the subgoals are <row, col> pixels on the 256x256 front image. The first execution frame of each demonstration follows, in the same order.

{digest}

Rules: import only typing, dataclasses, collections, math, re, enum, numpy, json, statistics, itertools, functools, operator, copy, avo_vla.modules.base_tracker and .kinematics. No file or network I/O, no eval or exec, no dunder attributes other than __init__, no randomness. Define class WorkingMemoryTracker(BaseMemoryTracker). set_task must reset all state, so that get_context_summary() right after set_task is the same for the same task_goal. Each call must return well within a second, and memory must stay small (do not keep every frame). The program must handle every goal and difficulty of this task. A preflight calls it with blank 32x32 images, an all-zero robot_state and the goal "complete the instructed manipulation", and a replay of training demonstrations calls it; it must not raise on either.

Return the complete {filename} in one ```python block."""

OUTCOME = {
    "closed": "- outcome in update_step (current_obs is the same dict): front_image, wrist_image and robot_state after the chunk; chunk_frames and chunk_states, one front image and one robot_state per executed step; executed_steps; total_steps (execution steps since the start); success_flag and status (\"unknown\" while running); stop_flag; episode_status (\"running\"); visual_verification ({\"judgment\": \"UNKNOWN\", ...}); action_status; sampled_keyframes; execution (policy call counts).",
    "open": "- outcome in update_step (current_obs is the same dict): only executed_steps and total_steps (execution steps since the start). The program gets no observation after set_task, so it plans from the initial observation and the elapsed steps alone.",
}
REPAIR = "The file failed a check:\n{error}\nReturn the complete corrected {filename} in one ```python block."
# Tasks whose subgoals carry no points (PatternLock, RouteStick) get this wording instead. Added after
# the other tasks were written; their requests are unchanged (request_sha256 in synthesis.json), so the
# constant is not part of writer_sha256.
NO_POINT = ('with points as integer <row, col> pixels on the 256x256 front image (for example "{example}")',
            'which carry no points on this task (for example "{example}")')

# Arm I6-fm (--variant fm): the closed variant plus the perception FM server on vision_tool, the front
# depth and camera fields, and the camera helper (avo_vla/modules/camera.py). Written after the closed
# and open runs, so these edits are applied to SYSTEM/REQUEST as (old, new) pairs and hashed into
# fm_sha256 only; writer_sha256 of the other variants is unchanged.
FM_SYSTEM = ("It cannot call any model: it sees camera images and robot joint states as numpy arrays and must work out the task's progress itself.",
             "It sees camera images, front-camera depth and robot joint states as numpy arrays, can call two perception models through vision_tool, and must work out the task's progress itself.")
FM_OUTCOME = ("; execution (policy call counts).", "; execution (policy call counts); and the camera fields below.")
FM_TOOLS = """- Camera fields, in initial_obs and in every outcome, for the current front image: front_depth, an int16 array of shape (256, 256, 1) aligned with front_image, the depth along the camera's viewing axis in millimeters (0 where missing); front_camera_intrinsic, a 3x3 float array; front_camera_extrinsic, a 3x4 float world-to-camera matrix [R|t] (OpenCV axes: x right, y down, z forward). Demo frames and chunk frames have no depth.
- vision_tool, passed to set_task and update_step, runs two perception models on a GPU server:
  - vision_tool.detect(image, text, threshold=None): open-vocabulary detection ({detector}, score threshold {threshold} unless given) with one SAM 2 mask per box. image is a uint8 (H, W, 3) array; text is a short noun phrase such as "red cube" or "button", or a list of up to 16 of them. Returns up to {max_detections} candidates, highest score first: [{{"box": [r0, c0, r1, c1], "score": float, "label": the matched phrase, "centroid": [row, col] of the mask, "area": mask pixels, "mask_box": [r0, c0, r1, c1], "mask_iou": SAM 2's own quality estimate}}, ...]. The list can be empty or include other objects, and the scores are not calibrated, so check candidates against color, position or depth yourself.
  - vision_tool.track(frames, points, stride=None): CoTracker3 point tracking. frames is a list of uint8 (H, W, 3) images in time order, at most 1500; points is a list of up to 64 queries [frame_index, row, col]. Returns {{"rc": float32 array (T, N, 2) of rows and cols, "visible": bool array (T, N)}} for every input frame; positions before a query's frame_index carry no information. stride k runs the model on every k-th frame and holds each estimate until the next (faster, coarser; default {stride}).
  A detect call takes a fraction of a second; a track call over a few hundred frames takes a few seconds. Both raise ValueError on invalid input. These are vision_tool's only methods; the .inspect and .verify named in the interface docstrings are not available.
A second trusted helper, camera.py, is bundled too; import it with `from .camera import pixel_to_world, world_to_pixel`:
<<<
{camera}
>>>"""
FM_REQUEST = (
    ("- vision_tool is None: no vision model is available.", "{fm_tools}"),
    ("avo_vla.modules.base_tracker and .kinematics.", "avo_vla.modules.base_tracker, .kinematics and .camera."),
    ("Each call must return well within a second, ", "Each call must return well within a second, not counting the time spent inside vision_tool calls, "),
    ('A preflight calls it with blank 32x32 images, an all-zero robot_state and the goal "complete the instructed manipulation", and a replay of training demonstrations calls it;',
     'A preflight calls it with blank 32x32 images, an all-zero robot_state, no camera fields, a vision_tool whose detect returns [] and whose track returns all-zero tracks, and the goal "complete the instructed manipulation", and a replay of training demonstrations calls it with the real observations and perception models;'),
)
CAMERA = ROOT / "avo_vla/modules/camera.py"
FM_VARIANTS = ("fm", "track", "fm-probe", "fm-probe-null", "fm-probe-text", "fm-probe-image")

# Arm I6-track (--variant track): the fm request minus vision_tool.detect. Applied to the rendered fm
# system text and request as (old, new) pairs, each matching exactly once; DETECT_LINE removes the
# detect bullet. Hashed into variant_sha256 only.
TRACK_EDITS = (
    ("can call two perception models through vision_tool", "can call a point-tracking model through vision_tool"),
    ("runs two perception models on a GPU server:", "runs a perception model on a GPU server:"),
    ("A detect call takes a fraction of a second; a track call over a few hundred frames takes a few seconds. Both raise ValueError on invalid input. These are vision_tool's only methods;",
     "A track call over a few hundred frames takes a few seconds and raises ValueError on invalid input. It is vision_tool's only method;"),
    ("a vision_tool whose detect returns [] and whose track returns all-zero tracks", "a vision_tool whose track returns all-zero tracks"),
)
DETECT_LINE = re.compile(r"^  - vision_tool\.detect\(.*\n", re.M)

# Arm I6-probe (--variant fm-probe): the fm request with PROBE_ASK replacing its last line, then one
# probe turn. Hashed into variant_sha256 only.
LAST_LINE = "Return the complete tracker.py in one ```python block."
PROBE_ASK = ("Before you write the program, you can see what vision_tool.detect returns on the first execution frames shown above. "
             "Reply now with only a JSON list of up to 16 short noun phrases in one ```json block. For each of those frames you will get "
             "the candidates detect returns for that list with the default threshold, as the program would receive them (numbers rounded), "
             "and the frame with each candidate's box drawn and numbered. Then you will write the program.")
PROBE_RETRY = "Reply with only a JSON list of up to 16 short noun phrases in one ```json block."
PROBE_RESULT = """vision_tool.detect(image, {phrases}) with the default threshold on the {n} first execution frames, in the order shown above. Candidates per frame, highest score first ("i" is the index drawn on the frame; rows and cols in pixels of the 256x256 image):
{candidates}
The {n} frames follow in the same order, enlarged 2x, with each candidate's box drawn and labeled with its index.

""" + LAST_LINE
PROBE_NONE = "No phrase list could be read, so detect was not run.\n\n" + LAST_LINE
MAX_PROBE_PHRASES, MAX_PROBE_CHARS = 16, 200
BOX_COLORS = ("#ff00ff", "#00ffff", "#ffff00", "#ff8000", "#ffffff", "#8000ff")


# Arm I6-probe ablation. Each variant replaces PROBE_ASK and PROBE_RESULT; the boxed frames are drawn
# exactly as for fm-probe. Hashed into variant_sha256 only.
PROBE_ASK_NULL = ("Before you write the program, reply now with only a JSON list of up to 16 short noun phrases in one ```json block, "
                  "naming what you would look for with vision_tool.detect on the first execution frames shown above. Then you will write the program.")
PROBE_RESULT_NULL = LAST_LINE
PROBE_ASK_TEXT = ("Before you write the program, you can see what vision_tool.detect returns on the first execution frames shown above. "
                  "Reply now with only a JSON list of up to 16 short noun phrases in one ```json block. For each of those frames you will get "
                  "the candidates detect returns for that list with the default threshold, as the program would receive them (numbers rounded). "
                  "Then you will write the program.")
PROBE_RESULT_TEXT = """vision_tool.detect(image, {phrases}) with the default threshold on the {n} first execution frames, in the order shown above. Candidates per frame, highest score first ("i" is the candidate's index; rows and cols in pixels of the 256x256 image):
{candidates}

""" + LAST_LINE
PROBE_ASK_IMAGE = ("Before you write the program, you can see what vision_tool.detect returns on the first execution frames shown above. "
                   "Reply now with only a JSON list of up to 16 short noun phrases in one ```json block. For each of those frames you will get "
                   "the frame with the box of each candidate detect returns for that list with the default threshold drawn and numbered. "
                   "Then you will write the program.")
PROBE_RESULT_IMAGE = """vision_tool.detect(image, {phrases}) with the default threshold on the {n} first execution frames, in the order shown above: the {n} frames follow in the same order, enlarged 2x, with each candidate's box drawn and labeled with its index (0 is the highest score).

""" + LAST_LINE
# variant: (ask, result, candidate JSON shown, boxed frames shown)
PROBES = {"fm-probe": (PROBE_ASK, PROBE_RESULT, True, True),
          "fm-probe-null": (PROBE_ASK_NULL, PROBE_RESULT_NULL, False, False),
          "fm-probe-text": (PROBE_ASK_TEXT, PROBE_RESULT_TEXT, True, False),
          "fm-probe-image": (PROBE_ASK_IMAGE, PROBE_RESULT_IMAGE, False, True)}

# The request text of avo_vla/modules/base_tracker.py before the E2a fields were added (byte copy of the
# frozen E1 tree's file); every variant except --primitives embeds it.
BASE_TRACKER_E1 = ROOT / "avo_vla/representations/base_tracker_e1.py"
# base_tracker.py as E2a / E2b embedded it, before e4 added `intercept` (byte copy); --primitives
# embeds it unless --runtime_guard or --t_cell macro.
BASE_TRACKER_E2A = ROOT / "avo_vla/representations/base_tracker_e2a.py"
# base_tracker.py as e4 D embedded it, with `intercept` and before the e5 fields (byte copy); --runtime_guard
# embeds it.
BASE_TRACKER_E4 = ROOT / "avo_vla/representations/base_tracker_e4.py"
BASE_TRACKER = ROOT / "avo_vla/modules/base_tracker.py"
PRIMITIVES = ROOT / "avo_vla/tools/primitives.py"
# --t_cell macro embeds the current base_tracker.py minus these lines (each present once): `intercept` needs
# the runtime guard, which the macro adapter does not enable.
MACRO_TRACKER_EDITS = (
    "    # e4 runtime guard (the adapter must declare primitive_guard=True): marks a move / press as a timed\n"
    "    # interception, which the guard exempts from its distance rule (avo_vla/tools/primitive_guard.py).\n"
    "    intercept: bool = False\n",
    '        if type(self.intercept) is not bool:\n            raise ValueError("intercept must be bool")\n',
    "        # The e5 fields are checked only when set, so actions without them meet the e4 checks in the e4 order.\n",
    "            if self.intercept:\n                raise ValueError(\"intercept is for control='move' or 'press'\")\n",
    "        if self.intercept and self.control not in (\"move\", \"press\"):\n"
    "            raise ValueError(\"intercept is for control='move' or 'press'\")\n",
)

# Arm E2a (--primitives, on --variant fm-probe): the move / press motions. Applied to the rendered fm
# system text and request as (old, new) pairs, each matching exactly once, before the probe edit.
# Hashed, with primitives.py and base_tracker.py, into primitives_sha256 only.
PRIM_SYSTEM = ("chooses, before every action chunk, the subgoal that a frozen vision-language-action policy executes.",
               "chooses, before every action chunk, either the subgoal that a frozen vision-language-action policy executes or a scripted arm motion that bypasses the policy.")
PRIM_REQUEST = (
    ("it calls get_action(), lets the policy execute the returned subgoal for step_budget steps, and calls update_step",
     "it calls get_action(), executes the returned action for up to step_budget steps (the policy on the returned subgoal, or one of the scripted motions described below), and calls update_step"),
    ('Return ExecutionAction(subgoal_prompt=..., step_budget=16, language_mode="symbolic") and leave the other fields at their defaults;',
     'For the policy, return ExecutionAction(subgoal_prompt=..., step_budget=16, language_mode="symbolic") and leave the other fields at their defaults; for a scripted motion, see "Scripted motions" below;'),
    ("; execution (policy call counts); and the camera fields below.",
     "; execution (policy call counts, plus the fields of a scripted motion described below); and the camera fields below."),
    ("table top z = 0, robot base at (-0.615, 0, 0)).", "table top z = 0, robot base at (-0.615, 0, 0)).\n\n{prim_tools}"),
)
PRIM_TOOLS = """Scripted motions. Instead of a policy action, get_action can return one of two non-learned arm motions. A motion planner plans them from the robot model alone: it avoids self-collision but knows nothing about the objects or the table, so the arm can push or knock over whatever is in its way. The policy is not called during a motion; the motion's frames are still passed to the policy's history, and its steps count toward the 1300-step limit. A target is a world-frame position [x, y, z] in meters of the point eef_position reports (the tool center point, between the fingers), in the frame of the kinematics and camera helpers.
- ExecutionAction(control="move", target=[x, y, z], gripper=g, yaw=a, step_budget=n): moves the tool center point along a straight line to target while commanding the gripper to g, from -1 (closed) to +1 (open); gripper=None keeps the last command. yaw=None keeps the hand's current orientation; a number turns the hand to point straight down, rotated by yaw radians about world z (at 0 the fingers close along world y). With target=None and a gripper command it only sends the gripper command, for {gripper_steps} steps.
- ExecutionAction(control="press", target=[x, y, z], yaw=a, step_budget=n): with the hand pointing straight down (yaw as for move, None meaning 0) it moves above target to height max({ready_height}, z + {ready_clearance}), closes the gripper for {gripper_steps} steps, moves straight down to height max(z - {press_depth}, {table_margin}), and moves back up. Give the top surface of what is to be pressed as target; press takes no gripper value.
- The step_budget of a motion is an upper limit from 1 to {max_budget}: the motion stops when it is done, after step_budget steps, or when the episode ends, whichever comes first. Leave the other fields of a motion at their defaults. Targets below z = {table_margin} are raised to {table_margin}. A motion is planned in segments, each from the joint positions at its start, and executed as joint-position actions in the policy's action space.
- After a motion, outcome["execution"] also holds: primitive ("move" or "press"); primitive_status: "reached" when every segment was planned and executed, "unreachable" when the planner found no path for a segment (the motion stops there; if no step had run yet, the arm holds still for 1 step), "truncated" when step_budget or the episode ended first; primitive_segments, a list with each segment's kind, goal, planner status and steps; primitive_steps; tcp_position, the tool center point's position at the end; tcp_error_m, its distance in meters from the motion's last goal; gripper_command, the last gripper command; target_clamped, whether target z was raised. These come from the robot's own state and the planner, not from the objects.
- The replay check below does not run the planner: for any action it advances the recorded demonstration by step_budget steps, and its outcomes carry no execution field."""
MAX_PRIMITIVE_BUDGET = 300
# Arm E2b (--guard, on --primitives): appended after the rendered PRIM_TOOLS. Hashed into guard_sha256 only.
PRIM_GUARD = """When to use a scripted motion. The policy subgoal is the default action. Return control="move" only for (1) a timed ballistic interception: bringing the hand to a point on a moving object's predicted path in time to meet it there; or (2) a lateral or oscillating sweep that neither grasps nor releases anything (gripper=None). Return control="press" only to press a button straight down from above. Grasping, lifting, inserting a peg and placing an object in a bin always go through the policy subgoal, including retries after a failed attempt. Guard every motion with an explicit check of the task phase it is meant for and a 3D distance check between eef_position and the motion's target, as in this example, where self.state (the latest robot_state), self.phase, self.steps_to_hit, self.hit and self.button are attributes the program keeps itself:
```python
p = eef_position(self.state)
if self.phase == "intercept" and self.steps_to_hit <= 16 and np.linalg.norm(p - self.hit) < 0.30:
    return ExecutionAction(control="move", target=[float(v) for v in self.hit], step_budget=32)
if self.phase == "press" and np.linalg.norm(p - self.button) < 0.15:
    return ExecutionAction(control="press", target=[float(v) for v in self.button], step_budget=150)
return ExecutionAction(subgoal_prompt=self.subgoal, step_budget=16, language_mode="symbolic")
```"""


def primitives_sha256(runtime_guard=False, macros=False):
    return hashlib.sha256(json.dumps([PRIM_SYSTEM, PRIM_REQUEST, PRIM_TOOLS, MAX_PRIMITIVE_BUDGET, PRIMITIVES.read_text(),
                                      base_tracker_text(True, runtime_guard, macros)]).encode()).hexdigest()


def guard_sha256():
    return hashlib.sha256(json.dumps([PRIM_GUARD]).encode()).hexdigest()


# e4 (the kinematic guard specification), on --primitives without --guard: blocks appended after the rendered
# PRIM_TOOLS, joined by blank lines, in the fixed order E4_ORDER: D, A, B, N (F2a-norm), C. Hashed into
# e4_sha256 only.
# D (--runtime_guard): the runtime guard of avo_vla/tools/primitive_guard.py with this task's envelope numbers.
E4_RUNTIME_GUARD = """Runtime guard. A guard checks every move and press before it executes any step, and rejects it when any of these rules holds:
- R1 planning: a segment of the motion cannot be planned, each segment planned from the joint positions where the previous one ends.
- R2 workspace: target lies outside the box of tool center point positions in this task's training demonstrations, widened by {margin} m on each side: x in [{x0}, {x1}], y in [{y0}, {y1}], z in [{z0}, {z1}]. It is checked on target as given, before any raise to z = {table_margin}.
- R3 distance: target is more than {d_task} m from the current eef_position and the action does not set intercept=True. {d_task} m is the farthest the tool center point gets from where a subgoal segment starts, over every segment of this task's training demonstrations.
- R4 no-op: a move whose target is less than {noop_distance} m from the current eef_position, with yaw=None and gripper either None or within {noop_gripper} of the last gripper command. R4 does not apply to press. A move with target=None (a gripper command alone) is never rejected.
R2, R3 and R4 are checked first; R1 is planned only when none of them holds. A rejected motion runs no step of its own: the policy executes one 16-step chunk instead, on the motion's subgoal_prompt if it has one, else on the subgoal of this episode's latest policy action, else on the subgoal None. The outcome is that chunk's outcome, and outcome["execution"] also holds primitive (the rejected control), primitive_status "rejected", guard_rule (the first rule that held, in the order R2, R3, R4, R1), guard_violations (every rule that held), guard_detail (target, tcp, target_distance_m, intercept, and the numbers of the rules that held), fallback_subgoal and fallback_source ("action", "last_policy" or "none").
- intercept=True on a move or press marks a timed interception: R3 does not apply to it; R1, R2 and R4 still do. intercept=True on a policy action is an error.
- A move or press may carry a subgoal_prompt: the motion ignores it, and only the fallback chunk uses it.
- You may use move for a timed interception of a moving object, including a downward one, and move or press to push a button down. The guard, not a usage rule, decides which motions run.
- The replay check below does not apply the guard."""
# A (--recipes): task-agnostic numpy templates; text, not an importable module.
E4_RECIPES = '''Code recipes. The functions below are a template, not a module: nothing here can be imported. Copy any of them into your file, adapt them, or ignore them. Colors, thresholds and sizes have no defaults on purpose; choose them from the images and digests you are given.
```python
from collections import deque

import numpy as np

from .camera import pixel_to_world


# 1. Color mask and 4-connected components.
def color_mask(image, rgb, tol):
    """(H, W) bool: pixels whose every channel is within tol of the reference color rgb."""
    diff = np.abs(image.astype(np.int16) - np.asarray(rgb, dtype=np.int16).reshape(1, 1, 3))
    return diff.max(axis=2) <= tol


def components(mask, min_pixels):
    """4-connected components of a bool mask with at least min_pixels pixels, largest first:
    [{"pixels": n, "centroid": (row, col), "box": (r0, c0, r1, c1)}, ...]."""
    seen = np.zeros(mask.shape, dtype=bool)
    out = []
    for r, c in zip(*(a.tolist() for a in np.nonzero(mask))):
        if seen[r, c]:
            continue
        seen[r, c] = True
        queue, members = deque([(r, c)]), []
        while queue:
            y, x = queue.popleft()
            members.append((y, x))
            for v, u in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and mask[v, u] and not seen[v, u]:
                    seen[v, u] = True
                    queue.append((v, u))
        if len(members) >= min_pixels:
            pts = np.array(members)
            out.append({"pixels": len(members), "centroid": (float(pts[:, 0].mean()), float(pts[:, 1].mean())),
                        "box": (int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max()))})
    return sorted(out, key=lambda comp: -comp["pixels"])


# 2. Frame differencing over the demonstration video (demo_frames) or any frame sequence.
def changed_mask(frame_a, frame_b, threshold):
    """(H, W) bool: pixels where some channel differs by more than threshold between two frames."""
    return np.abs(frame_b.astype(np.int16) - frame_a.astype(np.int16)).max(axis=2) > threshold


def motion_count(frames, threshold):
    """(H, W) int: in how many consecutive frame pairs each pixel changed; high where something moved."""
    count = np.zeros(frames[0].shape[:2], dtype=np.int32)
    for a, b in zip(frames[:-1], frames[1:]):
        count += changed_mask(a, b, threshold)
    return count


# 3. Identity across frames by nearest-neighbor matching (e.g. which container went where in a swap).
def match(previous, current, max_distance):
    """Greedy one-to-one matching of two point lists, closest pairs first:
    {index in previous: index in current} for pairs closer than max_distance."""
    if len(previous) == 0 or len(current) == 0:
        return {}
    p, q = np.asarray(previous, dtype=float), np.asarray(current, dtype=float)
    d = np.linalg.norm(p[:, None, :] - q[None, :, :], axis=2)
    pairs, used = {}, set()
    for k in np.argsort(d, axis=None).tolist():
        i, j = divmod(k, d.shape[1])
        if d[i, j] > max_distance:
            break
        if i not in pairs and j not in used:
            pairs[i] = j
            used.add(j)
    return pairs


def carry_identity(points_per_frame, max_distance):
    """Follows the points of the first frame through the later frames by repeated match(); per frame,
    {index in the first frame: index in that frame} for the points still matched."""
    ids = {i: i for i in range(len(points_per_frame[0]))}
    out = [dict(ids)]
    for prev, cur in zip(points_per_frame[:-1], points_per_frame[1:]):
        step = match(prev, cur, max_distance)
        ids = {first: step[i] for first, i in ids.items() if i in step}
        out.append(dict(ids))
    return out


# 4. Constant-velocity fit p(t) = p0 + v * t and time to arrival.
def fit_velocity(times, positions):
    """Least-squares (p0, v) of p(t) = p0 + v * t over samples; times (N,), positions (N, D)."""
    t = np.asarray(times, dtype=float)
    a = np.stack([np.ones_like(t), t], axis=1)
    coef = np.linalg.lstsq(a, np.asarray(positions, dtype=float).reshape(len(t), -1), rcond=None)[0]
    return coef[0], coef[1]


def time_to_plane(p0, v, t_now, axis, value):
    """Time after t_now at which the fitted path reaches coordinate value on axis; None if never."""
    if abs(v[axis]) < 1e-12:
        return None
    t_hit = (value - p0[axis]) / v[axis]
    return t_hit - t_now if t_hit >= t_now else None


def closest_approach(p0, v, t_now, point):
    """(time after t_now, distance) of the fitted path's closest approach to point from t_now on."""
    point, speed2 = np.asarray(point, dtype=float), float(v @ v)
    t_best = t_now if speed2 < 1e-12 else max(t_now, float((point - p0) @ v) / speed2)
    return t_best - t_now, float(np.linalg.norm(p0 + v * t_best - point))


# 5. World position of a mask on the current front image (only it has depth).
def mask_world_position(mask, depth, intrinsic, extrinsic, min_z, max_points):
    """Median world [x, y, z] of up to max_points evenly spaced mask pixels back-projected with the
    front depth, dropping pixels without depth and points below min_z (the table top is z = 0);
    None when nothing is left."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    step = max(1, len(rows) // max_points)
    pixels = list(zip(rows[::step].tolist(), cols[::step].tolist()))
    pts = [p for p in pixel_to_world(pixels, depth, intrinsic, extrinsic) if p is not None and p[2] >= min_z]
    return np.median(np.asarray(pts), axis=0) if pts else None
```'''
# N (--fsm_norm, arm F2a-norm): the control-flow norm of B, for a free-form tracker.
E4_FSM_NORM = """Program structure. Write the tracker as an explicit state machine with the current state in self.phase. Give every state (1) a success transition, taken when evidence shows the state's goal is reached; (2) at least one failure transition, to retry, to go back to an earlier state, or to recover after a slip; and (3) exactly one timeout transition, taken after a bounded number of actions in the state. Success and failure transitions depend only on kinematic or visual evidence (robot_state, chunk_states, images, depth, vision_tool results, execution fields), never on step or action counts; counts drive only the timeout transitions. Every state must be able to reach the end of the task."""
# C (--idioms): C1 guard idioms (no new numbers) and C2 executor card (observations, with sources).
E4_IDIOMS = """Guard idioms. Ways to read progress from the robot's own state; the thresholds named "from the digests" are for you to read off the digests below.
- Read every executed step in chunk_states, not only the state at the end of a chunk: a grasp, a slip or a press can start and end inside one chunk.
- Holding: gripper_opening has settled (it changes by less than 0.5 mm per step for 3 consecutive steps; these two numbers come from a hand-written reference tracker for this benchmark), lies within the openings the digests show while the expert holds an object on this task, and is clearly above the opening of a gripper closed on nothing.
- Lifted: the tool center point is higher than where the digests' next subgoal after the grasp begins.
- Pressed: the tool center point has come down near the lowest height the digests show in a press segment.
- Advance a phase only on physical evidence like this, not on a fixed number of steps alone.
- Bound how many actions a phase may take; past the bound, retry the phase or recover instead of waiting.
- Slip: if holding is lost before the object was meant to be released, go back to the grasp phase.
Executor card. Observations about the frozen policy from earlier closed-loop runs of this study on test episodes; they describe what happened there and are not guarantees:
- On StopCube, after the policy first received a press subgoal, it took 27 to 31 steps before it pressed down.
- On ButtonUnmaskSwap, when a subgoal said "the second button" but its point lay on the other button, in 33 of 42 episodes that ran out of time the tool center point stayed next to the button the training data calls the second one: the policy followed the word as used in training rather than the point. This is a correlation; it was not tested by intervention."""
# B (--graph, arm X4): program.py with a declarative GRAPH and class Program, run by the fixed interpreter
# avo_vla/representations/graph_tracker.py (bundled as tracker.py, its text in the request; with D its
# MOTION_EXTRA line admits intercept and subgoal_prompt). GRAPH_EDITS change the rules and the file to return.
GRAPH_TRACKER = ROOT / "avo_vla/representations/graph_tracker.py"
GRAPH_EXTRA = ("MOTION_EXTRA = ()\n", 'MOTION_EXTRA = ("intercept", "subgoal_prompt")\n')
E4_GRAPH = """Program structure. You do not write tracker.py. You write program.py, which defines a graph GRAPH and a class Program; the fixed tracker.py below is bundled with your file and runs them.
- GRAPH = {{"start": <node name>, "nodes": {{<name>: <node>, ...}}}} is a literal dict: no names, calls or expressions in it. A node is either {{"tool": "end"}} or {{"tool": "policy", "move" or "press", "act": <Program method>, "on_success": [<edge>, ...], "on_failure": [<edge>, ...], "on_timeout": {{"chunks": n, "to": <node>}}}}, where an edge is {{"if": <Program method>, "to": <node>}}.
- act(ctx) returns the tool's arguments: for policy, the subgoal (a string or None), sent with step_budget=16; for move, a dict with step_budget and any of {move_keys}; for press, a dict with step_budget and any of {press_keys}. tracker.py turns them into the ExecutionActions described above. An end node sends the subgoal None (the policy acts on the task goal alone) until the episode ends.
- After every action tracker.py calls Program.observe(ctx), then takes the first edge whose predicate returns True: the on_success edges in order, then the on_failure edges in order; if none holds, the on_timeout edge once the node has run n actions since it was entered. Entering a node, including the one just left, restarts its count. There is at most one transition per action.
- ctx is a dict: task_goal; robot_state, the latest; eef, an (n, 3) array of eef_position at each step the last action executed, and gripper, an (n,) array of gripper_opening at those steps; frames, the front image at each of those steps; front_image, wrist_image and the camera fields of the latest step; execution, the last action's execution fields without the counts (infer_count, chunk_lengths, history_updates, primitive_steps), empty in the replay check; and vision_tool. Program.start(task_goal, ctx) gets the initial observation in the same form (eef and gripper of the initial state alone, execution empty) plus first_frame and demo_frames. ctx holds no step or action count: timing goes through on_timeout only.
- Program must define start and observe. A predicate is a Program method that takes ctx and returns a bool. Predicates, and the Program methods they call, must not assign to self attributes and must not read a counter (a self attribute that some Program method changes by a constant, as in self.n += 1). Base the success and failure edges on kinematic or visual evidence.
- Every action node needs at least one on_success edge, taken when evidence shows the node's goal is reached; at least one on_failure edge, to retry, to go back to an earlier node, or to recover after a slip; and exactly one on_timeout. Every node must be reachable from start and able to reach an end node.
- A static check of these rules runs before the preflight; its errors come back like the other checks' errors.
The interpreter, tracker.py:
<<<
{interpreter}
>>>"""
GRAPH_EDITS = (
    ("Define class WorkingMemoryTracker(BaseMemoryTracker). set_task must reset all state, so that get_context_summary() right after set_task is the same for the same task_goal.",
     "Define GRAPH and class Program as described under \"Program structure\" above; the fixed tracker.py defines WorkingMemoryTracker and makes a new Program() in every set_task."),
)
GRAPH_LAST_LINE = "Return the complete program.py in one ```python block."
E4_ORDER = "DABNC"

# e5-X (--structure, the benchmark evaluation protocol e5 entry): program.py for one of five fixed interpreters,
# avo_vla/representations/<structure>_tracker.py, bundled as tracker.py with its text in the request (X-BT also
# bundles bt.py). The block follows the motion text; X_EDITS change the rules and the file to return, as GRAPH_EDITS.
STRUCTURES = ("coro", "tr", "bt", "pddl", "rekep")
X_TRACKERS = {s: ROOT / f"avo_vla/representations/{s}_tracker.py" for s in STRUCTURES}
BT_NODES = ROOT / "avo_vla/representations/bt.py"
X_CTX = """- ctx is a dict: task_goal; robot_state, the latest; eef, an (n, 3) array of eef_position at each step the last action executed, and gripper, an (n,) array of gripper_opening at those steps; frames, the front image at each of those steps; front_image, wrist_image and the camera fields of the latest step; execution, the last action's execution fields without the counts (infer_count, chunk_lengths, history_updates, primitive_steps), empty in the replay check; and vision_tool. {init} gets the initial observation in the same form (eef and gripper of the initial state alone, execution empty) plus first_frame and demo_frames. ctx holds no step or action count: {timing}."""
X_PREDICATES = "Predicates, and the Program methods they call, must not assign to self attributes and must not read a counter (a self attribute that some Program method changes by a constant, as in self.n += 1)."
X_ACTION = "returns the ExecutionAction to send (a policy subgoal with step_budget=16 or a scripted motion, as described above)"
X_STATIC = "- A static check of these rules runs before the preflight; its errors come back like the other checks' errors."
X_BLOCKS = {
    "coro": """Program structure. You do not write tracker.py. You write program.py, which defines a class Program whose method run is a generator; the fixed tracker.py below is bundled with your file and runs it.
- In every set_task, tracker.py makes program = Program(task_goal, init_ctx) and gen = program.run(init_ctx). The first get_action takes next(gen); every later get_action takes gen.send(ctx) with the ctx of the latest outcome, so `ctx = yield action` resumes with the observation made after that action. Every value run yields {action}. After run returns, every get_action sends the subgoal None (the policy acts on the task goal alone) until the episode ends.
{ctx}
- Write the task as ordinary sequential Python inside run: loops, conditions and local variables. Program must define __init__(self, task_goal, ctx) and run(self, ctx), and run's own body must contain yield.
{static}
The interpreter, tracker.py:
<<<
{interpreter}
>>>""",
    "tr": """Program structure. You do not write tracker.py. You write program.py, which defines a rule table RULES and a class Program; the fixed tracker.py below is bundled with your file and runs them as a teleo-reactive program.
- RULES = [(name, predicate, act, max_consecutive), ...] is a literal list of tuples: no names, calls or expressions in it. name is a distinct string; predicate is the name of a Program method or "always_true"; act is the name of a Program method; max_consecutive is an int >= 1. Order the rules from the task's final goal (first) down to the first thing to do (last). The last rule's predicate must be "always_true".
- After set_task and after every action, tracker.py calls Program.update_beliefs(ctx). get_action then scans RULES from the top and runs the act of the first rule whose predicate returns True: act(ctx) {action}.
- A rule runs at most max_consecutive actions in a row. When the first applicable rule has reached its limit, tracker.py calls Program.on_rule_timeout(name, ctx) if Program defines it and, for this action, skips the rule and goes on to the next applicable rule; the next action scans from the top again. When a different rule runs, the count starts again from 1. The last rule also calls on_rule_timeout at its limit, but still runs, and its count starts again.
{ctx}
- Program must define start(task_goal, ctx) and update_beliefs(ctx); start, update_beliefs and on_rule_timeout cannot be named in RULES. update_beliefs and on_rule_timeout may update self attributes. A predicate is a Program method that takes ctx and returns a bool. {predicates}
- RULES is bound once, at module level, and nothing else in program.py refers to it (tracker.py imports it).
{static}
The interpreter, tracker.py:
<<<
{interpreter}
>>>""",
    "bt": """Program structure. You do not write tracker.py. You write program.py, which builds a behavior tree TREE from the node classes of the bundled bt.py and defines a class Program; the fixed tracker.py below is bundled with your file and ticks the tree.
- Import the nodes you use with `from .bt import Action, Condition, Fallback, MemorySequence, Retry, Sequence, Timeout`. TREE = <node> is built only from calls of these constructors and literals: no other names, calls or expressions in it. Children are positional arguments, as in Sequence(a, b, c). Predicates and acts are named by strings, the names of Program methods.
- A tick of a node returns SUCCESS, FAILURE or RUNNING:
  - Sequence(*children) ticks its children in order, from the first one on every tick, and returns the first status that is not SUCCESS, or SUCCESS when all succeed. Earlier children are checked again on every tick, so a condition that stops holding preempts the children after it.
  - MemorySequence(*children) is like Sequence, but while a child is RUNNING the next tick resumes at that child.
  - Fallback(*children) ticks its children in order and returns the first status that is not FAILURE, or FAILURE when all fail.
  - Retry(child, max_attempts) ticks child again in the same tick after a FAILURE, up to max_attempts attempts in all (an int >= 1).
  - Timeout(child, chunks) returns FAILURE once child has been RUNNING for chunks consecutive ticks (an int >= 1), otherwise child's status.
  - Condition(predicate) returns SUCCESS when the predicate is true, else FAILURE.
  - Action(act, done_if=<predicate>, fail_if=<predicate or None>, chunks=<int >= 1>) returns SUCCESS without an action when done_if is true; FAILURE when fail_if is true, or after chunks consecutive actions without done_if; otherwise act(ctx) {action}, and the node is RUNNING. done_if and chunks are required.
  A node's count (Retry's attempts, Timeout's ticks, Action's actions, MemorySequence's position) starts again from zero when the node was not ticked on the previous tick.
- After set_task and after every action, tracker.py calls Program.observe(ctx); get_action then ticks TREE once from the root, which emits at most one action. If the root returns SUCCESS or FAILURE without emitting one, tracker.py sends the subgoal None (the policy acts on the task goal alone) and ticks the tree again before the next action.
{ctx}
- Program must define start(task_goal, ctx) and observe(ctx), which may update self attributes and cannot be named in TREE. A predicate is a Program method that takes ctx and returns a bool. {predicates}
- TREE is bound once, at module level, and nothing else in program.py refers to it (tracker.py imports it); program.py does not define or rebind the names of the bt.py classes.
{static}
The node classes, bt.py:
<<<
{bt}
>>>
The interpreter, tracker.py:
<<<
{interpreter}
>>>""",
    "pddl": """Program structure. You do not write tracker.py. You write program.py, which defines a goal GOAL, operators OPERATORS and a class Program; the fixed tracker.py below is bundled with your file and plans over them before every action.
- GOAL = [<predicate>, ...] and OPERATORS = [{"name": <distinct str>, "pre": [<predicate>, ...], "add": [...], "del": [...], "cost": <number > 0>, "act": <Program method>, "max_chunks": <int >= 1>}, ...] are literals: no names, calls or expressions in them. A predicate here is a string such as "holding_cube" or "button_pressed". An operator applies in a symbolic state S when pre is a subset of S, and leads to (S - del) | add.
- After set_task and after every action, tracker.py calls Program.observe(ctx). get_action then computes S = Program.get_predicates(ctx), a list or set of predicate strings. If S contains GOAL, it sends the subgoal None (the policy acts on the task goal alone). Otherwise it searches for a cheapest operator sequence from S to a state that contains GOAL (uniform-cost search over at most 20000 states) and runs the act of its first operator: act(ctx) {action}. Without a plan it sends the subgoal None.
- Stall: when the same first operator has run max_chunks actions in a row and S has not changed, tracker.py calls Program.on_operator_stalled(name, ctx) if Program defines it, computes S again and, if S is still the same, adds 100 to that operator's cost; then it plans again. Any change of S removes all added costs and starts the count again.
{ctx}
- Program must define start(task_goal, ctx), observe(ctx) and get_predicates(ctx); these and on_operator_stalled cannot be acts. observe and on_operator_stalled may update self attributes. get_predicates is a predicate. {predicates}
- GOAL and OPERATORS are each bound once, at module level, and nothing else in program.py refers to them (tracker.py imports them).
{static}
The interpreter, tracker.py:
<<<
{interpreter}
>>>""",
    "rekep": """Program structure. You do not write tracker.py. You write program.py, which defines a list of stages STAGES and a class Program; the fixed tracker.py below is bundled with your file and runs the stages, each toward a 3D point it computes from keypoints.
- Program.update_keypoints(ctx) returns a dict {<name>: [x, y, z], ...} of world-frame points in meters, such as an object's center or a button's top surface, worked out from ctx and the program's own memory. tracker.py calls it once at the start of every get_action; it may update self attributes.
- STAGES = [<stage>, ...] is a literal list of dicts: no names, calls or expressions in it. In the methods below, ee is the tool center point's latest position (an array [x, y, z]), gripper its latest opening, and kp the keypoint dict with arrays as values. A stage has:
  - "name", a distinct string, and "mode": "primitive_move", "primitive_press" or "vla_grounded";
  - exactly one of "target", naming a method target(ee, kp) that returns the stage's point [x, y, z], and "cost", naming a method cost(p, kp) that returns a float for a candidate point p. For a cost stage tracker.py takes the candidate with the lowest cost, first on grids of 7 x 7 x 7 points 0.03 m apart (x and y from -0.09 to +0.09 m, z from 0 to +0.18 m) around ee and around each keypoint, then on a grid 0.01 m apart (-0.03 to +0.03 m on each axis) around the best of those; z is never below 0, and NaN counts as infinite;
  - "done", naming a predicate done(ee, gripper, kp); "chunks", an int >= 1; "on_timeout", a stage name; optionally "fail", naming a predicate fail(ee, gripper, kp), together with "on_fail", a stage name;
  - for primitive_move, "step_budget" (an int from 1 to 300) and optionally "gripper" (-1 closed to +1 open) and "yaw": tracker.py sends ExecutionAction(control="move", target=<point>, ...) with them;
  - for primitive_press, "step_budget" and optionally "yaw": tracker.py sends control="press" with target=<point>;
  - for vla_grounded, "subgoal", a subgoal containing {point}, which tracker.py replaces with the point's <row, col> on the front image (camera.world_to_pixel, clipped to the image) and sends to the policy with step_budget=16.
- Each get_action: after update_keypoints, tracker.py moves past every stage whose done holds, in order (after the last stage it sends the subgoal None until the episode ends). Then, in the current stage, if fail holds it moves to on_fail, or else, if the stage has sent chunks actions since it was entered, to on_timeout, and again moves past the stages whose done holds; there is at most one fail or timeout move per action. Entering a stage, the same one included, starts its count again. Then it sends the current stage's action. Without the camera fields (only in the preflight) a vla_grounded stage sends the subgoal None.
{ctx}
- Program must define start(task_goal, ctx) and update_keypoints(ctx), which cannot be named in STAGES. The target, cost, done and fail methods are predicates. {predicates}
- STAGES is bound once, at module level, and nothing else in program.py refers to it (tracker.py imports it).
{static}
The interpreter, tracker.py:
<<<
{interpreter}
>>>"""}
X_INIT = {"coro": ("Program(task_goal, init_ctx), made in every set_task,", "count actions in run's local variables if you need to"),
          "tr": ("Program.start(task_goal, ctx), called on a new Program() in every set_task,", "timing goes through max_consecutive only"),
          "bt": ("Program.start(task_goal, ctx), called on a new Program() in every set_task,",
                 "timing goes through the chunks of Action and Timeout and the max_attempts of Retry only"),
          "pddl": ("Program.start(task_goal, ctx), called on a new Program() in every set_task,", "timing goes through max_chunks only"),
          "rekep": ("Program.start(task_goal, ctx), called on a new Program() in every set_task,", "timing goes through chunks only")}
X_DEFINE = {"coro": "class Program", "tr": "RULES and class Program", "bt": "TREE and class Program",
            "pddl": "GOAL, OPERATORS and class Program", "rekep": "STAGES and class Program"}
X_BT_IMPORT = ("avo_vla.modules.base_tracker, .kinematics and .camera.", "avo_vla.modules.base_tracker, .kinematics, .camera and .bt.")
X_FIELD = re.compile(r"\{(action|ctx|static|predicates|bt|interpreter)\}")
STRUCTURE_CHECK = ROOT / "avo_vla/evolution/structure_check.py"


def x_block(structure):
    """The e5-X "Program structure" text. One pass of X_FIELD, so the sources put in are not scanned again
    and the literal braces of the blocks ({point}, dicts) stay as they are."""
    init, timing = X_INIT[structure]
    assert X_CTX.count("{init}") == 1 and X_CTX.count("{timing}") == 1
    parts = {"action": X_ACTION, "ctx": X_CTX.replace("{init}", init).replace("{timing}", timing), "static": X_STATIC,
             "predicates": X_PREDICATES, "bt": BT_NODES.read_text().strip(), "interpreter": X_TRACKERS[structure].read_text().strip()}
    want = ["ctx", "static", "interpreter"] + ["action"] * (structure != "rekep") + ["predicates"] * (structure != "coro") \
        + ["bt"] * (structure == "bt")
    text = X_BLOCKS[structure]
    assert sorted(X_FIELD.findall(text)) == sorted(want), structure
    return X_FIELD.sub(lambda m: parts[m.group(1)], text)


def x_edits(structure):
    program = "Program(task_goal, init_ctx)" if structure == "coro" else "Program()"
    edits = [(GRAPH_EDITS[0][0], f"Define {X_DEFINE[structure]} as described under \"Program structure\" above; the fixed "
                                 f"tracker.py defines WorkingMemoryTracker and makes a new {program} in every set_task.")]
    return edits + [X_BT_IMPORT] * (structure == "bt")


def x_sha256(structure):
    return hashlib.sha256(json.dumps([x_block(structure), x_edits(structure), GRAPH_LAST_LINE]).encode()).hexdigest()


# e5-T (--t_cell, the benchmark evaluation protocol e5 entry), on --primitives --fsm_norm: the cell's block follows the N block.
# Numbers come from the runtime modules (avo_vla/tools/primitives.py, perc3d.py, loop_watchdog.py, fm_tools.py)
# when the block is rendered; the few that live in modules too heavy to import here are copied below and
# checked against them by the tests (env_tools UNSTICK_*, serve_fm_tools MAX_PHRASES / MAX_FRAMES).
T_CELLS = ("macro", "perc", "reh", "wd")
UNSTICK_NEAR_TABLE, UNSTICK_LIFT, UNSTICK_LIFT_BUDGET = 0.05, 0.08, 100
PERC_MAX_QUERIES, PERC_MAX_FRAMES = 16, 1500
PERC_COLORS = ("black", "white", "gray", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
CHUNK_STEPS = 16
T_MACRO = """Pick, place, push and early stopping. Besides move and press, get_action can return three scripted macros. A macro is planned and executed like move and press, in straight segments with the hand pointing straight down, rotated by yaw radians about world z (yaw=None means 0); its step_budget is an upper limit from 1 to {max_budget}, and its other fields stay at their defaults. Like move and press, the macros know nothing about the objects or the table; planned heights below z = {table_margin} are raised to {table_margin} (target_clamped).
- ExecutionAction(control="pick", target=[x, y, z], yaw=a, step_budget=n): with the gripper commanded open, moves above target to height z + {hover}, moves down to height max(z, {pick_min_z}), closes the gripper for {close_steps} steps, and lifts to height z + {lift} with the gripper closed. Give the point to grasp as target; pick takes no gripper value.
- ExecutionAction(control="place", target=[x, y, z], yaw=a, step_budget=n): if the gripper opening at the start lies outside [{grasp_min}, {grasp_max}] m, the arm holds still for 1 step and primitive_status is "empty_gripper". Otherwise, with the gripper commanded closed, it moves above target to height z + {place_hover}, moves down to height z + {place_release}, opens the gripper for {gripper_steps} steps, and moves back up to height z + {place_hover}. Give the point to set the held object down on as target; place takes no gripper value.
- ExecutionAction(control="push", target=[x0, y0, z0], target_end=[x1, y1, z1], gripper=g, yaw=a, step_budget=n): moves above (x0, y0) to height {push_top}, moves down to height {push_height}, moves straight to (x1, y1) at that height, and moves back up to height {push_top}; z0 and z1 are not used. gripper is as for move. target_end is for push only.
- After a macro, outcome["execution"] holds the fields described for move and press, with primitive "pick", "place" or "push"; tcp_error_m is the distance from the macro's last planned point and is absent after "empty_gripper". It also holds gripper_opening, the opening in meters at the end; after pick, grasp_verified, whether that opening lies in [{grasp_min}, {grasp_max}] m; after place, gripper_opening_before, the opening at the start. grasp_verified is read from the opening alone and does not say which object is held.
- A policy action may carry stop_when, a dict of conditions on the tool center point (the point eef_position reports) and the gripper: "is_grasping": True or False, whether the gripper opening lies in [{grasp_min}, {grasp_max}] m; "ee_z_above": h and "ee_z_below": h, z strictly above or below h; "xy_within": [x, y, r], the horizontal distance from (x, y) at most r (r > 0). Positions are in meters, world frame. The chunk stops after the first executed step at which every listed condition holds; the conditions are not checked at a step where the benchmark ends the episode. outcome["execution"] then also holds stopped_early and stopped_at_step, the number of steps executed when it stopped (None if it did not). stop_when on another control, an empty dict or another key is an error.
- The replay check below runs neither the macros nor stop_when: it advances the recorded demonstration by step_budget steps."""
T_PERC = """3D perception tools. vision_tool has two more methods, built on the models behind detect and track:
- vision_tool.get_scene_graph(image, depth, K, T_w2c, queries, threshold={threshold}): pass front_image, front_depth, front_camera_intrinsic and front_camera_extrinsic of one observation, and queries as detect's text (a noun phrase or a list of up to {max_queries}). It runs detect's model with score threshold {threshold} unless given (up to {max_detections} candidates, highest score first) with one SAM 2 mask each, shrinks each mask by up to {erode} steps of 3x3 erosion (stopping before a step that would leave nothing), and back-projects the shrunk mask's pixels that have depth to world points. Returns {{"objects": [...], "relations": [...], "free_place_xyz": ...}}:
  - objects, in candidate order: {{"id": index in this list; "label", "score", "box", "centroid": detect's fields; "xyz": the median of the points [x, y, z] in meters; "extent": the 5th-to-95th-percentile spread of the points along x, y and z; "z_top": the 95th percentile of their z; "yaw": the direction of the points' largest horizontal spread, in radians in (-pi/2, pi/2] about world z (0 with fewer than 3 points); "color": {colors}, from the median RGB of the shrunk mask; "pixels": the number of points}}. A candidate is dropped when no pixel of its shrunk mask has depth, when its xyz lies outside |x| <= {table_x}, |y| <= {table_y}, z >= {min_z}, or when its mask overlaps the mask of an object already kept with IoU above {iou}.
  - relations: {{"relation": "on_top_of" or "inside", "subject": id, "object": id}} when the subject's xyz lies within the object's x and y extent around its xyz (widened by {xy_tol} m) and the subject's x-y extent covers a smaller area; on_top_of when the subject's z is above the object's z_top minus {top_tol} m, inside otherwise. Then, for every object, {{"relation": "nearest", "subject": id, "object": id of the other object with the closest xyz, "distance_m": that distance}}.
  - free_place_xyz: [x, y, 0.0], the point nearest (0, 0) of a grid with spacing {step} m over |x| <= {grid_x}, |y| <= {grid_y} whose horizontal distance to every object's xyz is at least {clearance} m; None if there is none.
- vision_tool.analyze_demo_video(demo_rgb, init_rgb=None, init_depth=None, K=None, T_w2c=None): pass demo_frames as demo_rgb (up to {max_frames} frames); init_rgb is not used. Two consecutive frames form a moving pair when at least {min_pixels} pixels change by more than {diff} in some channel; runs of moving pairs separated by at most {max_gap} other pairs are merged (a single moving pair is a run too), and the {max_events} longest runs are kept, in time order. Returns {{"events": [...], "waypoints": [...], "n_frames": the number of frames}}:
  - each event: {{"start_frame", "end_frame": the first and last frame of the run; "motion_box": [r0, c0, r1, c1] around every pixel changed in the run; "start_rc" and "end_rc": the [row, col] centroids of the pixels changed in the first two and in the last two pairs; "net_change": up to {max_components} 4-connected regions of at least {min_pixels} pixels that differ between start_frame and end_frame, largest first, each {{"centroid", "box", "pixels"}}; "trajectory": [[frame, row, col, visible], ...] from start_frame to end_frame, start_rc followed by track at its default stride}}; with init_depth, K and T_w2c (the front_depth and camera fields of initial_obs) also "end_xyz", the world point at end_rc in that depth image (None where it has no depth).
  - waypoints: [{{"event": index, "frame", "rc": [row, col]}}, ...], the trajectory points kept by Ramer-Douglas-Peucker simplification with a tolerance of {rdp} pixels.
  - With fewer than 2 frames, events and waypoints are empty.
- Both are computed from detect's and track's outputs and can be wrong in the same ways; an event says where pixels changed, not what moved. Both raise ValueError on invalid input."""
T_PERC_EDITS = (
    ("These are vision_tool's only methods;", 'These and the two methods under "3D perception tools" below are vision_tool\'s only methods;'),
    ("a vision_tool whose detect returns [] and whose track returns all-zero tracks,",
     "a vision_tool whose detect returns [], whose track returns all-zero tracks, whose get_scene_graph returns no objects or relations (free_place_xyz None) and whose analyze_demo_video returns no events or waypoints,"),
)
T_WD = """Loop watchdog. Before every action, a watchdog compares it with the last {recorded} executed actions of this episode, and replaces an action that would continue a loop in which the arm makes no progress.
- Each action has a key: for a policy action, control plus the subgoal text with every <row, col> divided by {pixel_bin} and rounded down; for a motion, control, target (and push's target_end) divided by {metre_bin} m and rounded down, and gripper and yaw rounded to 0.01.
- No progress: at every executed step of the {recorded} recorded actions, the tool center point is less than {max_disp} m from where it was when the first of them started, and the gripper opening (at that start and at those steps) spans less than {max_grip} m.
- R5: the {recorded} recorded actions have one key and no progress. R6: their keys are A, B, A, B, A with A different from B, and no progress. When the action just executed completes such a pattern, its outcome["execution"] also holds watchdog_rule ("R5" or "R6"), watchdog_warning ("{stagnant}" or "{oscillating}") and watchdog_detail (window, keys, max_displacement_m, gripper_range_m).
- If the next action has the key that continues the pattern (that key under R5, B under R6), it is not executed. Instead the policy runs one {chunk}-step chunk on the subgoal None; when the replaced action is a policy action and the tool center point is below z = {near_table}, the chunk is preceded by a straight lift of {lift} m with the gripper command kept (at most {lift_budget} steps; if the episode ends during the lift, the chunk is skipped). The outcome covers every executed step, and outcome["execution"] also holds watchdog_rule, watchdog_unstick ("chunk", "lift_then_chunk" or "lift_only"), watchdog_detail, watchdog_replaced (control, subgoal_prompt, target, target_end, gripper and yaw of the replaced action) and, after a lift, watchdog_lift. The watchdog then forgets the recorded actions.
- The warning comes one action before any replacement, so the program can change phase, try another action or look again instead of repeating itself.
- The replay check below does not run the watchdog."""


def t_block(cell, fm_server=None):
    """The e5-T tool block of cell, appended after the N block; "" for reh, whose request is F2a-norm's."""
    import math
    assert cell in T_CELLS
    g = lambda v: f"{v:g}"  # noqa: E731
    if cell == "reh":
        return ""
    if cell == "macro":
        from avo_vla.tools import primitives as P
        assert P.PUSH_HEIGHT + P.MACRO_HOVER == P.PUSH_HEIGHT + P.PUSH_LIFT
        return T_MACRO.format(max_budget=MAX_PRIMITIVE_BUDGET, table_margin=g(P.TABLE_MARGIN), hover=g(P.MACRO_HOVER),
                              pick_min_z=g(P.PICK_MIN_Z), close_steps=P.PICK_CLOSE_STEPS, lift=g(P.PICK_LIFT),
                              grasp_min=g(P.GRASP_MIN), grasp_max=g(P.GRASP_MAX), place_hover=g(P.PLACE_HOVER),
                              place_release=g(P.PLACE_RELEASE), gripper_steps=P.GRIPPER_STEPS,
                              push_top=g(P.PUSH_HEIGHT + P.MACRO_HOVER), push_height=g(P.PUSH_HEIGHT))
    if cell == "perc":
        import inspect
        from avo_vla.tools import perc3d as R
        from avo_vla.tools.fm_tools import FMVision
        threshold = inspect.signature(FMVision.get_scene_graph).parameters["threshold"].default
        # perc3d.free_place: the grid holds the multiples of the step within each bound.
        bound = lambda b: g(math.floor(b / R.FREE_GRID_STEP + 1e-9) * R.FREE_GRID_STEP)  # noqa: E731
        colors = ", ".join(f'"{c}"' for c in PERC_COLORS[:-1]) + f' or "{PERC_COLORS[-1]}"'
        assert R.MIN_PAIRS == 1  # T_PERC: "a single moving pair is a run too"
        return T_PERC.format(threshold=g(threshold), max_queries=PERC_MAX_QUERIES, max_detections=fm_server["max_detections"],
                             erode=R.ERODE_ITERATIONS, colors=colors, table_x=g(R.TABLE_X), table_y=g(R.TABLE_Y),
                             min_z=g(R.MIN_Z), iou=g(R.DUPLICATE_IOU), xy_tol=g(R.XY_TOLERANCE), top_tol=g(R.TOP_TOLERANCE),
                             step=g(R.FREE_GRID_STEP), grid_x=bound(R.FREE_GRID_X), grid_y=bound(R.FREE_GRID_Y),
                             clearance=g(R.FREE_CLEARANCE), max_frames=PERC_MAX_FRAMES, min_pixels=R.MIN_CHANGED_PIXELS,
                             diff=R.DIFF_THRESHOLD, max_gap=R.MAX_GAP, max_events=R.MAX_EVENTS,
                             max_components=R.MAX_COMPONENTS, rdp=g(R.RDP_TOLERANCE))
    from avo_vla.tools import loop_watchdog as W
    return T_WD.format(recorded=W.WINDOW - 1, pixel_bin=W.PIXEL_BIN, metre_bin=g(W.METRE_BIN), max_disp=g(W.MAX_DISPLACEMENT),
                       max_grip=g(W.MAX_GRIPPER_RANGE), stagnant=W.STAGNANT, oscillating=W.OSCILLATING, chunk=CHUNK_STEPS,
                       near_table=g(UNSTICK_NEAR_TABLE), lift=g(UNSTICK_LIFT), lift_budget=UNSTICK_LIFT_BUDGET)


def t_sha256(cell):
    import inspect
    parts = {"macro": [T_MACRO, MACRO_TRACKER_EDITS],
             "perc": [T_PERC, T_PERC_EDITS, PERC_MAX_QUERIES, PERC_MAX_FRAMES, PERC_COLORS],
             "wd": [T_WD, CHUNK_STEPS, UNSTICK_NEAR_TABLE, UNSTICK_LIFT, UNSTICK_LIFT_BUDGET],
             "reh": [REHEARSAL, REHEARSAL_WRAPPER, REHEARSAL_STEP_METHODS, REHEARSAL_REASONS, REHEARSAL_EPISODE,
                     REHEARSAL_RETRIES, LONG_STAY, MAX_RUNS, inspect.getsource(rehearsal_report),
                     inspect.getsource(tracker_accepts)]}[cell]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


# e5 TReh: after the first program passes the checks, one closed-loop rehearsal episode (train episode
# REHEARSAL_EPISODE, policy seed 7, through main.py with the val settings) runs the program as rehearsed.py
# behind REHEARSAL_WRAPPER, which adds self.phase and the last outcome's z and gripper ranges to
# get_context_summary (the runner records it before and after every action) and changes nothing else:
# keyword arguments reach the program exactly as the runner's signature filter would pass them (ACCEPTS,
# read from the AST by tracker_accepts, since the candidate rules forbid inspect), and the program's own
# calls of get_context_summary inside get_action (and set_task / update_step when ACCEPTS is read) get its
# summary unchanged. The report built from the
# episode record goes back as REHEARSAL; infrastructure failures are retried up to REHEARSAL_RETRIES times.
REHEARSAL_EPISODE, REHEARSAL_RETRIES, LONG_STAY, MAX_RUNS = 0, 3, 20, 40
REHEARSAL_WRAPPER = '''"""Rehearsal wrapper (e5 TReh): runs rehearsed.py unchanged and adds to get_context_summary what the
rehearsal report reads: self.phase and the ranges of the tool center point's z and of the gripper opening
over the executed steps of the last outcome."""
import json

from .kinematics import eef_position, gripper_opening
from .rehearsed import WorkingMemoryTracker as Rehearsed

PHASE = <<PHASE>>
ACCEPTS = <<ACCEPTS>>


def kept(method, kwargs):
    names = ACCEPTS[method]
    return dict(kwargs) if names is None else {k: v for k, v in kwargs.items() if k in names}


def inside(tracker, method, *args, **kwargs):
    """Runs one of the program's own methods; its own calls of get_context_summary get its summary unchanged."""
    tracker._rehearsal_depth = getattr(tracker, "_rehearsal_depth", 0) + 1
    try:
        return method(*args, **kwargs)
    finally:
        tracker._rehearsal_depth = getattr(tracker, "_rehearsal_depth", 1) - 1


def chunk_range(states):
    try:
        z = [float(eef_position(s)[2]) for s in states]
        g = [float(gripper_opening(s)) for s in states]
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not z:
        return None
    return [round(min(z), 4), round(max(z), 4), round(min(g), 4), round(max(g), 4)]


class WorkingMemoryTracker(Rehearsed):
<<STEP_METHODS>>    def get_action(self):
        return inside(self, super().get_action)

    def get_context_summary(self):
        inner = super().get_context_summary()
        if getattr(self, "_rehearsal_depth", 0) or not isinstance(inner, str):
            return inner
        out = {"summary": inner}
        if PHASE:
            out["has_phase"] = hasattr(self, "phase")
            out["phase"] = repr(getattr(self, "phase", None))[:80]
        if ACCEPTS is not None:
            out["chunk"] = getattr(self, "_rehearsal_chunk", None)
        return json.dumps(out)
'''
REHEARSAL_STEP_METHODS = '''    def set_task(self, *args, **kwargs):
        self._rehearsal_chunk = None
        return inside(self, super().set_task, *args, **kept("set_task", kwargs))

    def update_step(self, *args, **kwargs):
        outcome = args[2] if len(args) > 2 else kwargs.get("outcome")
        states = outcome.get("chunk_states") if isinstance(outcome, dict) else None
        self._rehearsal_chunk = None if states is None else chunk_range(states)
        return inside(self, super().update_step, *args, **kept("update_step", kwargs))

'''
REHEARSAL_REASONS = {"benchmark_success": "the benchmark reported success",
                     "environment_terminal": "the benchmark ended the episode as a failure",
                     "environment_step_budget_exhausted": "the 1300-step limit was reached",
                     "tracker_stopped_before_success": "the program returned stop_override=True before the benchmark reported success",
                     "subgoal_budget_exhausted": "the runner's limit on the number of actions was reached"}
REHEARSAL = """Rehearsal. Your tracker.py passed the checks and was then run for one closed-loop episode in the simulator: training episode {episode} of this task, with the policy, the scripted motions and the perception models of the evaluation. This is the only rehearsal; the evaluation runs other episodes. What happened:
{report}

Return the complete tracker.py in one ```python block: corrected where this shows a problem, or unchanged if nothing needs to change. The checks run again on the returned file."""


def tracker_accepts(code):
    """{"set_task": names, "update_step": names}: the keyword arguments the runner's signature filter passes
    to WorkingMemoryTracker's methods (inspect.signature of the bound method: every parameter but self; None
    for a method with **kwargs), read from the AST. None when it cannot be read with certainty: a syntax
    error, a class bound other than once by one class statement, decorators, class keywords, a base other
    than a plain name, a method name bound in a class body other than by one def, an attribute assignment
    to a method name, or a method found nowhere in the module's own classes."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    methods = ("set_task", "update_step")
    bindings, classes = {}, {}
    for node in ast.walk(tree):
        names = []
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names = [node.name]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names = [node.id]
        elif isinstance(node, ast.alias):
            names = [node.asname or node.name.split(".")[0]]
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.attr in methods:
            return None
        for name in names:
            bindings[name] = bindings.get(name, 0) + 1
        if isinstance(node, ast.ClassDef) and node in tree.body:
            classes[node.name] = node

    def find(name, method, seen):
        """("found", params) / ("missing", None) / ("unknown", None)."""
        if name in seen or bindings.get(name) != 1 or name not in classes:
            return "unknown", None
        cls = classes[name]
        if cls.decorator_list or cls.keywords:
            return "unknown", None
        body = [n for n in ast.walk(cls) if n is not cls]
        defs = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == method]
        stores = [n for n in body if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == method]
        if stores or len(defs) > 1:
            return "unknown", None
        if defs:
            f = defs[0]
            a = f.args
            positional = a.posonlyargs + a.args
            if f.decorator_list or isinstance(f, ast.AsyncFunctionDef) or not positional:
                return "unknown", None
            if a.kwarg is not None:
                return "found", None
            return "found", [p.arg for p in positional[1:]] + ([a.vararg.arg] if a.vararg else []) + [p.arg for p in a.kwonlyargs]
        for base in cls.bases:
            if not isinstance(base, ast.Name):
                return "unknown", None
            if base.id == "BaseMemoryTracker":
                continue
            result = find(base.id, method, seen | {name})
            if result[0] != "missing":
                return result
        return "missing", None

    out = {}
    for method in methods:
        state, params = find("WorkingMemoryTracker", method, frozenset())
        if state != "found":
            return None
        out[method] = params
    return out


def rehearsal_files(task, code, phase, accepts):
    """The rehearsal package: the program as rehearsed.py behind the wrapper (accepts None: no step methods)."""
    files = package_files(task, code, "fm-probe")
    files["rehearsed.py"] = files.pop("tracker.py")
    text = REHEARSAL_WRAPPER.replace("<<PHASE>>", repr(bool(phase))).replace("<<ACCEPTS>>", repr(accepts))
    files["tracker.py"] = text.replace("<<STEP_METHODS>>", REHEARSAL_STEP_METHODS if accepts is not None else "")
    return files


def rehearsal_package(root, task, code, caps):
    """Writes the first rehearsal package that passes main.py's preflight, trying the wrapper with phase and
    chunk ranges, with chunk ranges alone, with phase alone, then the program itself. Returns (entry,
    {"phase": bool, "chunk": bool})."""
    from avo_vla.evolution.code_verifier import CodeVerifier
    from avo_vla.evolution.packages import write_package
    accepts = tracker_accepts(code)
    variants = [(True, accepts), (False, accepts), (True, None)]
    variants = [v for i, v in enumerate(variants) if v not in variants[:i] and (v[0] or v[1] is not None)]
    for k, (phase, acc) in enumerate(variants):
        entry = write_package(root / f"pkg{k}", rehearsal_files(task, code, phase, acc))
        valid, _ = CodeVerifier.verify_package(entry, caps)
        if valid:
            return entry, {"phase": phase, "chunk": acc is not None}
    return write_package(root / "pkg_unwrapped", package_files(task, code, "fm-probe")), {"phase": False, "chunk": False}


def run_rehearsal(args, task, entry, root):
    """The rehearsal episode through main.py, with the arguments of the val jobs (scripts/e2a/submit_val.sh)
    except the episode, --invalid_passes 1 and --wall_seconds. Returns (record, attempts, infrastructure
    errors); a run without a success, failure or candidate_error record is retried up to REHEARSAL_RETRIES
    times, then RuntimeError."""
    import os
    import signal
    import subprocess
    errors = []
    for attempt in range(1, REHEARSAL_RETRIES + 2):
        run = root / f"run{attempt}"
        cmd = [sys.executable, "avo_vla/main.py", "--policy_type", "mme_vla_suite", "--checkpoint", args.checkpoint,
               "--port", str(args.policy_port), "--policy_seeds", "7", "--mode", "eval", "--dataset", "train",
               "--start_episode", str(REHEARSAL_EPISODE), "--episodes", "1", "--no_frames", "--no_vision",
               "--runtime_mode", "tracker", "--module_path", str(entry), "--task", task, "--invalid_passes", "1",
               "--wall_seconds", str(args.rehearsal_timeout), "--adapter_config", str(Path(args.adapter_config).resolve()),
               "--video_dir", str(root / "videos"), "--output_dir", str(root), "--fm_url", args.fm_url, "--run_dir", str(run)]
        with open(root / f"run{attempt}.log", "w") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(timeout=args.rehearsal_timeout + 600)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        try:
            summary = json.loads((run / "summary.json").read_text())
        except (OSError, ValueError):
            summary = {}
        record = (summary.get("episode_results") or [None])[0]
        if record and record.get("status") in ("success", "failure", "candidate_error"):
            return record, attempt, errors
        errors.append({"attempt": attempt, "returncode": proc.returncode, "summary_status": summary.get("status"),
                       "record_status": record.get("status") if record else None,
                       "reason": (record or {}).get("termination_reason") or summary.get("error")})
        print(task, "rehearsal attempt", attempt, "invalid:", errors[-1], flush=True)
    raise RuntimeError(f"{task}: no valid rehearsal episode in {len(errors)} attempts: {errors}")


def rehearsal_report(record, variant):
    """The rehearsal report sent to the writing model, from the main.py episode record."""
    from collections import Counter
    history = record.get("history") or []
    reason = record.get("termination_reason") or ""
    if record["status"] == "candidate_error":
        result = f"the program raised {reason[:500]}"
    elif record["status"] == "success":
        result = "success: " + REHEARSAL_REASONS["benchmark_success"]
    else:
        result = "failure: " + REHEARSAL_REASONS.get(reason, f"the program returned abort_reason {reason[:200]!r}")
    lines = [f"- Task goal of this episode: {record.get('task_goal')}", f"- Result: {result}.",
             f"- Steps executed: {record.get('total_steps')} of 1300, in {len(history)} actions."]
    controls = Counter(h["action"].get("control", "policy") for h in history)
    lines.append("- Actions by control: " + (", ".join(f"{c} {n}" for c, n in controls.most_common()) or "none") + ".")
    motions = Counter((h["execution"]["primitive"], h["execution"].get("primitive_status"))
                      for h in history if h.get("execution", {}).get("primitive"))
    if motions:
        lines.append("- Scripted motion outcomes: " + ", ".join(f"{c} {s} {n}" for (c, s), n in motions.most_common()) + ".")
    lines.append("- No runtime guard runs in this evaluation, so no motion was rejected.")

    def parsed(summary):
        try:
            value = json.loads(summary)
        except (TypeError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    before = [parsed(h.get("state_before")) for h in history]
    if not variant["phase"] or not history or any(b is None or "phase" not in b for b in before):
        lines.append("- Phases: self.phase could not be read in this rehearsal.")
    elif not any(b["has_phase"] for b in before):
        lines.append("- Phases: the program has no self.phase.")
    else:
        phases = [b["phase"] if b["has_phase"] else "(no self.phase)" for b in before]
        counts = Counter(phases)
        order = list(dict.fromkeys(phases))
        lines.append("- Actions per phase (self.phase when get_action was called), in order of first appearance: "
                     + ", ".join(f"{p} {counts[p]}" for p in order) + ".")
        runs = []
        for i, p in enumerate(phases):
            if runs and runs[-1][0] == p:
                runs[-1][2] += 1
            else:
                runs.append([p, i + 1, 1])
        shown = " -> ".join(f"{p} x{n}" for p, _, n in runs[:MAX_RUNS])
        more = f" -> ... ({len(runs) - MAX_RUNS} more runs)" if len(runs) > MAX_RUNS else ""
        lines.append(f"- Phase sequence (runs of consecutive actions): {shown}{more}.")
        long = [f"{p} for {n} actions from action {start}" for p, start, n in runs if n > LONG_STAY]
        lines.append(f"- Stays of more than {LONG_STAY} consecutive actions in one phase: "
                     + ("; ".join(long) if long else "none") + ".")
    after = [parsed(h.get("state_after")) for h in history if "state_after" in h]
    ranges = [a["chunk"] for a in after if a and isinstance(a.get("chunk"), list)]
    if variant["chunk"] and ranges:
        missing = " (the last action's steps not included)" if history and "state_after" not in history[-1] else ""
        lines.append(f"- Over the executed steps{missing}: tool center point z from {min(r[0] for r in ranges):.3f} to "
                     f"{max(r[1] for r in ranges):.3f} m; gripper opening from {min(r[2] for r in ranges):.3f} to "
                     f"{max(r[3] for r in ranges):.3f} m.")
    else:
        lines.append("- The ranges of the tool center point's z and of the gripper opening could not be read in this rehearsal.")
    return "\n".join(lines)


def graph_tracker(runtime_guard=False):
    text = GRAPH_TRACKER.read_text()
    assert text.count(GRAPH_EXTRA[0]) == 1
    return text.replace(*GRAPH_EXTRA) if runtime_guard else text


def e4_sha256(factors):
    blocks = {"D": [E4_RUNTIME_GUARD], "A": [E4_RECIPES], "B": [E4_GRAPH, GRAPH_EDITS, GRAPH_LAST_LINE, GRAPH_EXTRA,
                                                                  GRAPH_TRACKER.read_text()],
              "N": [E4_FSM_NORM], "C": [E4_IDIOMS]}
    return hashlib.sha256(json.dumps([blocks[f] for f in E4_ORDER if f in factors]).encode()).hexdigest()


def e4_blocks(factors, envelope=None):
    """The e4 text appended after the motion text, for factors (a subset of E4_ORDER) and, with D, the
    task's envelope entry (avo_vla/tools/primitive_guard.load_envelope(...)["tasks"][task] plus margin_m)."""
    from avo_vla.tools import primitive_guard as G
    from avo_vla.tools import primitives as P
    assert set(factors) <= set(E4_ORDER) and ("D" in factors) == (envelope is not None)
    assert not ("B" in factors and "N" in factors)
    out = []
    for f in E4_ORDER:
        if f not in factors:
            continue
        if f == "D":
            lo, hi = envelope["box_min_guard"], envelope["box_max_guard"]
            out.append(E4_RUNTIME_GUARD.format(
                margin=f"{envelope['margin_m']:g}", x0=f"{lo[0]:.3f}", x1=f"{hi[0]:.3f}", y0=f"{lo[1]:.3f}", y1=f"{hi[1]:.3f}",
                z0=f"{lo[2]:.3f}", z1=f"{hi[2]:.3f}", table_margin=P.TABLE_MARGIN, d_task=f"{envelope['d_task']:.3f}",
                noop_distance=f"{G.NOOP_DISTANCE:g}", noop_gripper=f"{G.NOOP_GRIPPER:g}"))
        elif f == "B":
            extra = ", intercept, subgoal_prompt" if "D" in factors else ""
            out.append(E4_GRAPH.format(move_keys="target, gripper, yaw" + extra, press_keys="target, yaw" + extra,
                                       interpreter=graph_tracker("D" in factors).strip()))
        else:
            out.append({"A": E4_RECIPES, "N": E4_FSM_NORM, "C": E4_IDIOMS}[f])
    return "\n\n".join(out)


def prim_tools():
    from avo_vla.tools import primitives as P
    return PRIM_TOOLS.format(gripper_steps=P.GRIPPER_STEPS, ready_height=P.READY_HEIGHT, ready_clearance=P.READY_CLEARANCE,
                             press_depth=P.PRESS_DEPTH, table_margin=P.TABLE_MARGIN, max_budget=MAX_PRIMITIVE_BUDGET)


def base_tracker_path(primitives=False, runtime_guard=False):
    assert primitives or not runtime_guard
    return BASE_TRACKER_E4 if runtime_guard else BASE_TRACKER_E2A if primitives else BASE_TRACKER_E1


def macro_base_tracker():
    text = BASE_TRACKER.read_text()
    for old in MACRO_TRACKER_EDITS:
        assert text.count(old) == 1, old
        text = text.replace(old, "")
    return text


def base_tracker_text(primitives=False, runtime_guard=False, macros=False):
    """The base_tracker.py text a request embeds."""
    assert not (macros and (runtime_guard or not primitives))
    return macro_base_tracker() if macros else base_tracker_path(primitives, runtime_guard).read_text()


def fm_sha256():
    return hashlib.sha256(json.dumps([FM_SYSTEM, FM_OUTCOME, FM_TOOLS, FM_REQUEST, CAMERA.read_text()]).encode()).hexdigest()


def variant_sha256(variant):
    return hashlib.sha256(json.dumps({"track": [TRACK_EDITS, DETECT_LINE.pattern],
                                      "fm-probe": [LAST_LINE, PROBE_ASK, PROBE_RETRY, PROBE_RESULT, PROBE_NONE,
                                                   MAX_PROBE_PHRASES, MAX_PROBE_CHARS, BOX_COLORS],
                                      "fm-probe-null": [LAST_LINE, PROBE_ASK_NULL, PROBE_RETRY, PROBE_RESULT_NULL,
                                                        MAX_PROBE_PHRASES, MAX_PROBE_CHARS],
                                      "fm-probe-text": [LAST_LINE, PROBE_ASK_TEXT, PROBE_RETRY, PROBE_RESULT_TEXT, PROBE_NONE,
                                                        MAX_PROBE_PHRASES, MAX_PROBE_CHARS],
                                      "fm-probe-image": [LAST_LINE, PROBE_ASK_IMAGE, PROBE_RETRY, PROBE_RESULT_IMAGE, PROBE_NONE,
                                                         MAX_PROBE_PHRASES, MAX_PROBE_CHARS, BOX_COLORS]}[variant]).encode()).hexdigest()


def track_edit(system, request):
    """Applies TRACK_EDITS to the rendered fm system text and request; each edit matches exactly once."""
    assert len(DETECT_LINE.findall(request)) == 1 and not DETECT_LINE.search(system)
    request = DETECT_LINE.sub("", request)
    for old, new in TRACK_EDITS:
        assert system.count(old) + request.count(old) == 1, old
        system, request = system.replace(old, new), request.replace(old, new)
    assert "detect" not in system and "vision_tool.detect" not in request
    return system, request


def system_text(variant, primitives=False):
    if variant not in FM_VARIANTS:
        return SYSTEM
    assert FM_SYSTEM[0] in SYSTEM
    system = SYSTEM.replace(*FM_SYSTEM)
    if variant == "track":
        old, new = TRACK_EDITS[0]
        assert system.count(old) == 1
        system = system.replace(old, new)
    if primitives:
        assert system.count(PRIM_SYSTEM[0]) == 1
        system = system.replace(*PRIM_SYSTEM)
    return system


def kinematics_source(task):
    return KINEMATICS.format(offset=STICK_Z_OFFSET if task in STICK_TASKS else 0.0)


def check_kinematics(task, episodes, h5_dir=H5_DIR, tol=2e-3, gripper_tol=8e-3):
    """Max |helper - H5| over every execution step of the digest episodes: (position m, gripper m).
    The fingers are simulated separately and part unevenly around a held peg (5.3 mm on InsertPeg)."""
    import h5py
    import numpy as np
    namespace = {}
    exec(compile(kinematics_source(task), "kinematics.py", "exec"), namespace)
    worst_p = worst_g = 0.0
    with h5py.File(Path(h5_dir) / f"record_dataset_{task}.h5", "r") as h5:
        for name in episodes:
            ep = h5[name]
            for key in (k for k in ep if k.startswith("timestep_")):
                obs = ep[key]["obs"]
                if bool(ep[key]["info"]["is_video_demo"][()]):
                    continue
                gripper = np.asarray(obs["gripper_state"][()]).reshape(-1)
                state = np.concatenate([np.asarray(obs["joint_state"][()]).reshape(-1), gripper[:1]])
                eef = np.asarray(obs["eef_state"][()]).reshape(-1)[:3]
                worst_p = max(worst_p, float(np.abs(namespace["eef_position"](state) - eef).max()))
                if task not in STICK_TASKS:
                    worst_g = max(worst_g, abs(namespace["gripper_opening"](state) - float(gripper.sum())))
    if worst_p > tol or worst_g > gripper_tol:
        raise SystemExit(f"{task}: kinematics helper disagrees with the H5 (position {worst_p:.4f} m, gripper {worst_g:.4f} m)")
    return round(worst_p, 6), round(worst_g, 6)


def train_goals(task, h5_dir=H5_DIR):
    import h5py
    with h5py.File(Path(h5_dir) / f"record_dataset_{task}.h5", "r") as h5:
        return sorted({_text(h5[n]["setup"]["task_goal"]) for n in h5 if n.startswith("episode_")})


def goal_block(goals):
    if len(goals) <= MAX_GOALS:
        return f"all {len(goals)} distinct", "\n".join(goals)
    stride = -(-len(goals) // MAX_GOALS)
    shown = goals[::stride]
    return f"{len(shown)} of {len(goals)} distinct, every {stride}th in sorted order", "\n".join(shown)


def build_request(task, digests, goals, variant, fm_server=None, primitives=False, guard=False, e4="", envelope=None,
                  structure=None, t_cell=None):
    assert not t_cell or (e4 == "N" and not (guard or structure))
    grounded = [s["grounded"] for d in digests for s in d["segments"]]
    example = next((g for g in grounded if POINT.search(g)), None)
    template = REQUEST if example else REQUEST.replace(*NO_POINT)
    example = example or grounded[0]
    goal_note, goal_text = goal_block(goals)
    outcome, extra = OUTCOME["closed" if variant in FM_VARIANTS else variant], {}
    if variant in FM_VARIANTS:
        for old, new in FM_REQUEST:
            assert template.count(old) == 1, old
            template = template.replace(old, new)
        assert outcome.count(FM_OUTCOME[0]) == 1
        outcome = outcome.replace(*FM_OUTCOME)
        extra["fm_tools"] = FM_TOOLS.format(
            detector=fm_server["detector"], threshold=fm_server["default_threshold"],
            max_detections=fm_server["max_detections"], stride=fm_server["default_stride"],
            camera=CAMERA.read_text().strip())
    text = template.format(
        example=example, base_tracker=base_tracker_text(primitives, "D" in e4, t_cell == "macro").strip(),
        stick="; the robot holds a stick and has no gripper on this task, so the finger value carries no meaning" if task in STICK_TASKS else "",
        demo="the front frames of the video shown before execution starts" if task in TASK_WITH_VIDEO_DEMO else "empty on this task",
        outcome=outcome, kinematics=kinematics_source(task).strip(),
        prompt=load_prompts().prompt_dict_grounded[task].strip(), goal_note=goal_note, goals=goal_text,
        n=len(digests), digest=render(digests), filename=filename(variant), **extra)
    if primitives:
        assert variant == "fm-probe" and task not in STICK_TASKS
        for old, new in PRIM_REQUEST:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        assert text.count("{prim_tools}") == 1
        assert not (guard and e4) and not (structure and (guard or e4))
        cell = t_block(t_cell, fm_server) if t_cell else ""
        text = text.replace("{prim_tools}", prim_tools() + ("\n\n" + PRIM_GUARD if guard else "")
                            + ("\n\n" + e4_blocks(e4, envelope) if e4 else "") + ("\n\n" + x_block(structure) if structure else "")
                            + ("\n\n" + cell if cell else ""))
        edits = GRAPH_EDITS if "B" in e4 else x_edits(structure) if structure else T_PERC_EDITS if t_cell == "perc" else ()
        for old, new in edits:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
    assert primitives or not (guard or e4 or structure or t_cell)
    if variant == "track":
        text = track_edit(SYSTEM.replace(*FM_SYSTEM), text)[1]
    elif variant in PROBES:
        assert text.endswith(LAST_LINE) and text.count(LAST_LINE) == 1
        text = text[:-len(LAST_LINE)] + PROBES[variant][0]
    return text


def filename(variant, graph=False):
    return "program.py" if variant == "open" or graph else "tracker.py"


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text or "", re.S)
    return max(blocks, key=len).strip() + "\n" if blocks else None


def package_files(task, code, variant, e4="", structure=None):
    files = {"kinematics.py": kinematics_source(task)}
    if variant in ("closed", *FM_VARIANTS):
        if structure:
            files.update({"program.py": code, "tracker.py": X_TRACKERS[structure].read_text()})
            if structure == "bt":
                files["bt.py"] = BT_NODES.read_text()
        else:
            files.update({"program.py": code, "tracker.py": graph_tracker("D" in e4)} if "B" in e4 else {"tracker.py": code})
        if variant in FM_VARIANTS:
            files["camera.py"] = CAMERA.read_text()
    else:
        files.update({"program.py": code, "tracker.py": OPEN_LOOP_WRAPPER})
    return files


def capabilities(config):
    from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
    fields = {"policy_type": "mme_vla_suite", **json.loads(Path(config).read_text())}
    return PolicyAdapter(PolicyCapabilities(**fields)).describe()


def point_errors(episodes):
    bad = []
    for ep in episodes:
        for r in ep.get("records", []):
            for row, col in POINT.findall(r.get("prediction") or ""):
                if not (row.isdigit() and col.isdigit() and int(row) < 256 and int(col) < 256):
                    bad.append(f"episode {ep['episode']} step {r['t']}: {r['prediction']!r}")
    return bad


def run_checks(entry, task, caps, goals, replay_ids, h5_dir=H5_DIR, vision=None, graph=False, structure=None):
    """None when the package passes, else the first failing check's message (the only feedback).
    vision (--variant fm) makes the replay call the FM server and pass the camera fields. graph (e4 B):
    the static graph check of program.py (avo_vla/evolution/graph_check.py) runs first; structure (e5-X): the static
    structure check (avo_vla/evolution/structure_check.py) runs first."""
    from avo_vla.evolution.code_verifier import CodeVerifier
    from avo_vla.evolution.offline_scorer import score, summarize
    if graph:
        sys.path.insert(0, str(ROOT / "avo_vla/evolution"))
        from graph_check import graph_findings
        findings = graph_findings((Path(entry).parent / "program.py").read_text())
        if findings:
            return "Graph check of program.py:\n" + "\n".join(findings[:10]), None
    if structure:
        sys.path.insert(0, str(ROOT / "avo_vla/evolution"))
        from structure_check import structure_findings
        findings = structure_findings((Path(entry).parent / "program.py").read_text(), structure)
        if findings:
            return "Structure check of program.py:\n" + "\n".join(findings[:10]), None
    valid, error = CodeVerifier.verify_package(entry, caps)  # exactly main.py's preflight
    if not valid:
        return f"Preflight (goal 'complete the instructed manipulation'): {error}", None
    valid, error = CodeVerifier.verify_package(entry, caps, timeout=180, task_goals=goals)
    if not valid:
        return f"Preflight with the training goals: {error}", None
    episodes = score(str(entry), task, Path(h5_dir) / f"record_dataset_{task}.h5", replay_ids, [0], isolate=True,
                     vision=vision, camera=vision is not None)
    crashed = [e for e in episodes if "error" in e]
    if crashed:
        return "Replay of training demonstrations raised:\n" + "\n".join(
            f"episode {e['episode']} (goal {e['task_goal']!r}): {e['error']}" for e in crashed[:3]), None
    bad = point_errors(episodes)
    if bad:
        return "Subgoal points must be integer <row, col> pixels within the 256x256 image:\n" + "\n".join(bad[:5]), None
    return None, summarize(episodes)


def png(frame):
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(frame).save(out, format="PNG")
    return out.getvalue()


def probe_phrases(text):
    """The JSON list of noun phrases in a probe reply, or None."""
    blocks = re.findall(r"```(?:json)?[ \t]*\n(.*?)```", text or "", re.S) or re.findall(r"\[[^\[\]]*\]", text or "")
    for block in blocks:
        try:
            value = json.loads(block)
        except ValueError:
            continue
        if isinstance(value, list) and value and all(isinstance(v, str) and v.strip() for v in value):
            return [v.strip()[:MAX_PROBE_CHARS] for v in value][:MAX_PROBE_PHRASES]
    return None


def rounded(candidate, index):
    out = {"i": index}
    for key, value in candidate.items():
        if isinstance(value, float):
            value = round(value, 2)
        elif isinstance(value, (list, tuple)):
            value = [round(v) if isinstance(v, float) else v for v in value]
        out[key] = value
    return out


def overlay(frame, candidates, scale=2):
    """PNG of the frame enlarged `scale`x, each candidate's box drawn and labeled with its index; drawn
    lowest score first, so where boxes coincide the highest-scoring index stays visible."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(frame).resize((frame.shape[1] * scale, frame.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(image)
    for c in reversed(candidates):
        r0, c0, r1, c1 = (v * scale for v in clamp_box(c["box"], *frame.shape[:2]))
        color = BOX_COLORS[c["i"] % len(BOX_COLORS)]
        draw.rectangle([c0, r0, c1, r1], outline=color, width=2)
        label = str(c["i"])
        left, top, right, bottom = draw.textbbox((c0 + 2, r0 + 1), label)
        draw.rectangle([left - 1, top - 1, right + 1, bottom + 1], fill="#000000")
        draw.text((c0 + 2, r0 + 1), label, fill=color)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def last_line(text, args):
    """A probe reply ends with LAST_LINE; under --graph and --structure it asks for program.py instead."""
    if "B" not in getattr(args, "e4", "") and not getattr(args, "structure", None):
        return text
    assert text.endswith(LAST_LINE) and text.count(LAST_LINE) == 1
    return text[:-len(LAST_LINE)] + GRAPH_LAST_LINE


def probe(client, args, contents, config, frames, vision):
    """The probe turn of --variant fm-probe and its ablations: returns (contents to continue with, record)."""
    from google.genai import types
    _, result, show_text, show_image = PROBES[args.variant]
    record = {"status": "no_phrases", "phrases": None, "rounds": []}
    for index, ask in enumerate((None, PROBE_RETRY)):
        if ask:
            contents = contents + [types.Content(role="user", parts=[types.Part.from_text(text=ask)])]
        response, attempts = generate(client, args.model, contents, config)
        usage = response.usage_metadata
        phrases = probe_phrases(response.text)
        record["rounds"].append({"round": index, "attempts": attempts, "reply": response.text, "phrases": phrases,
                                 "tokens": {k: getattr(usage, k, None) for k in
                                            ("prompt_token_count", "candidates_token_count", "thoughts_token_count")}})
        contents = contents + [response.candidates[0].content]
        if phrases:
            break
    if not (show_text or show_image):
        # fm-probe-null: detect is not run; the same reply follows whether or not phrases were read.
        record.update(status="null_ok" if phrases else "null_no_phrases", phrases=phrases)
        return contents + [types.Content(role="user", parts=[types.Part.from_text(text=last_line(result, args))])], record
    if not phrases:
        return contents + [types.Content(role="user", parts=[types.Part.from_text(text=last_line(PROBE_NONE, args))])], record
    per_frame = [[rounded(c, i) for i, c in enumerate(vision.detect(frame, phrases))] for frame in frames]
    candidates = "\n".join(f"frame {k + 1}: {json.dumps(c, separators=(',', ':'))}" for k, c in enumerate(per_frame))
    text = last_line(result.format(phrases=json.dumps(phrases), n=len(frames), candidates=candidates), args)
    parts = [types.Part.from_text(text=text)]
    if show_image:
        parts += [types.Part.from_bytes(data=overlay(f, c), mime_type="image/png") for f, c in zip(frames, per_frame)]
    record.update(status="ok", phrases=phrases, candidates=per_frame, n_candidates=[len(c) for c in per_frame])
    return contents + [types.Content(role="user", parts=parts)], record


def generate(client, model, contents, config, attempts=8):
    from avo_vla.agent.experiment_client import ExperimentClient
    for attempt in range(1, attempts + 1):
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            if response.candidates and response.candidates[0].content and (response.text or "").strip():
                return response, attempt
        except Exception as exc:
            if not ExperimentClient._retryable(exc) or attempt == attempts:
                raise
        time.sleep(min(2 ** attempt, 60) * random.uniform(0.5, 1.5))
    raise RuntimeError(f"No reply after {attempts} attempts")


def draft_rounds(client, args, contents, config, task, caps, goals, replay_ids, vision, out, name, start=0):
    """Up to --repairs + 1 versions from contents, each written to out and checked, the failing check's error
    going back as REPAIR. Returns (code of the passing version or None, its offline replay summary, contents
    ending with the passing reply, round records, transcript entries); rounds are numbered from start."""
    from google.genai import types
    from avo_vla.evolution.packages import write_package
    rounds, transcript = [], []
    for index in range(start, start + args.repairs + 1):
        response, attempts = generate(client, args.model, contents, config)
        usage = response.usage_metadata
        reply = response.text
        code = extract_code(reply)
        if code is None:
            error, replay = f"No ```python block in the reply; return the complete {name}.", None
        else:
            entry = write_package(out, package_files(task, code, args.variant, args.e4, args.structure))
            if vision:
                vision.reset_stats()
            error, replay = run_checks(entry, task, caps, goals, replay_ids, args.h5_dir, vision, "B" in args.e4, args.structure)
        rounds.append({"round": index, "attempts": attempts, "lines": len(code.splitlines()) if code else 0,
                       "error": error, "tokens": {k: getattr(usage, k, None) for k in
                                                  ("prompt_token_count", "candidates_token_count", "thoughts_token_count")}})
        if vision and code is not None:
            rounds[-1]["fm_calls"] = vision.stats()["calls"]
        transcript.append({"round": index, "reply": reply, "error": error})
        print(task, "round", index, "ok" if error is None else error.splitlines()[0][:200], flush=True)
        contents = contents + [response.candidates[0].content]
        if error is None:
            return code, replay, contents, rounds, transcript
        contents = contents + [types.Content(role="user", parts=[types.Part.from_text(text=REPAIR.format(error=error, filename=name))])]
    return None, None, contents, rounds, transcript


def write_result(out, task, code, args):
    """Writes to out the package of code, or the fallback when code is None, over any earlier .py files;
    returns its files."""
    from avo_vla.evolution.packages import write_package
    files = {"tracker.py": FALLBACK} if code is None else package_files(task, code, args.variant, args.e4, args.structure)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.py"):
        stale.unlink()
    write_package(out, files)
    return files


def synthesize(client, args, task, digests, caps, thinking, vision=None):
    from google.genai import types
    from avo_vla.evolution.packages import package_hash
    t_cell = getattr(args, "t_cell", None)
    goals = train_goals(task, args.h5_dir)
    replay_ids = [int(d["episode"].split("_")[1]) for d in digests]
    kin = check_kinematics(task, [d["episode"] for d in digests], args.h5_dir)
    text = build_request(task, digests, goals, args.variant, vision.config if vision else None, args.primitives, args.guard,
                         args.e4, task_envelope(args, task), args.structure, t_cell)
    frames = [first_frame(task, d["episode"], args.h5_dir) for d in digests]
    parts = [types.Part.from_text(text=text)]
    parts += [types.Part.from_bytes(data=png(f), mime_type="image/png") for f in frames]
    contents = [types.Content(role="user", parts=parts)]
    config = types.GenerateContentConfig(system_instruction=system_text(args.variant, args.primitives),
                                         **({"thinking_config": types.ThinkingConfig(**thinking)} if thinking else {}))
    out, name = Path(args.out_dir) / task, filename(args.variant, "B" in args.e4 or bool(args.structure))
    probed = None
    if args.variant in PROBES:
        contents, probed = probe(client, args, contents, config, frames, vision)
        print(task, "probe", probed["status"], probed["phrases"], probed.get("n_candidates"), flush=True)
    code, replay, contents, rounds, transcript = draft_rounds(client, args, contents, config, task, caps, goals, replay_ids,
                                                              vision, out, name)
    status = "ok" if code is not None else "synthesis_failed"
    extra = {}
    if probed:
        extra["probe"] = {"status": probed["status"], "phrases": probed["phrases"],
                          "n_candidates": probed.get("n_candidates"),
                          "rounds": [{k: r[k] for k in ("round", "attempts", "tokens")} for r in probed["rounds"]]}

    def finish(directory, files, rounds, transcript, replay, more=None):
        """Writes transcript.json to directory and returns the synthesis record."""
        (directory / "transcript.json").write_text(json.dumps({"request": text, "rounds": transcript,
                                                               **({"probe": probed} if probed else {}), **(more or {})}, indent=1))
        return {**extra, "status": status, "rounds": rounds, "package_hash": package_hash(files), "kinematics_max_error": kin,
                "request_sha256": hashlib.sha256(text.encode()).hexdigest(), "train_goals": len(goals),
                "replay_episodes": replay_ids,
                # For our records only; never shown to the writing model.
                "offline_replay_summary": replay}

    files = write_result(out, task, code, args)
    if t_cell != "reh":
        return finish(out, files, rounds, transcript, replay)
    # TReh: the first result is TRehPre, written to --pre_out_dir as a synthesis of its own.
    pre = Path(args.pre_out_dir) / task
    pre_files = write_result(pre, task, code, args)
    (pre / "synthesis.json").write_text(json.dumps(finish(pre, pre_files, rounds, transcript, replay), indent=1))
    if code is None:
        return {**finish(out, files, rounds, transcript, replay), "rehearsal": {"status": "not_run"}}
    root = out / "rehearsal" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    root.mkdir(parents=True)
    entry, variant = rehearsal_package(root, task, code, caps)
    record, attempts, errors = run_rehearsal(args, task, entry, root)
    report = rehearsal_report(record, variant)
    message = REHEARSAL.format(episode=REHEARSAL_EPISODE, report=report)
    print(task, "rehearsal", record["status"], record.get("termination_reason"), "variant", variant, flush=True)
    ask = types.Content(role="user", parts=[types.Part.from_text(text=message)])
    revised, revised_replay, _, more_rounds, more_transcript = draft_rounds(
        client, args, contents + [ask], config, task, caps, goals, replay_ids, vision, out, name, start=len(rounds))
    if revised is None:
        outcome, final, replay = "rehearsal_reverted", code, replay
    else:
        outcome, final, replay = "unchanged" if revised == code else "revised", revised, revised_replay
    files = write_result(out, task, final, args)
    print(task, "rehearsal", outcome, flush=True)
    rehearsal = {"status": outcome, "variant": variant, "attempts": attempts, "infra_errors": errors,
                 "episode": REHEARSAL_EPISODE, "episode_in_digest": REHEARSAL_EPISODE in replay_ids,
                 "termination": {k: record.get(k) for k in ("status", "termination_reason", "total_steps", "success")},
                 "actions": len(record.get("history") or []), "report": report, "rounds": len(more_rounds),
                 "dir": str(root.relative_to(out)), "pre_package_hash": package_hash(pre_files)}
    return {**finish(out, files, rounds + more_rounds, transcript + more_transcript, replay,
                     {"rehearsal_message": message}), "rehearsal": rehearsal}


def task_envelope(args, task):
    """--runtime_guard: the task's entry of the adapter config's guard envelope, with margin_m; else None."""
    if "D" not in args.e4:
        return None
    from avo_vla.tools.primitive_guard import load_envelope
    caps = json.loads(Path(args.adapter_config).read_text())
    envelope = load_envelope(caps["guard_envelope"], caps["guard_envelope_sha256"])
    return {**envelope["tasks"][task], "margin_m": envelope["margin_m"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--digest", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--variant", choices=("closed", "open", *FM_VARIANTS), default="closed")
    p.add_argument("--fm_url", help="--variant fm/track/fm-probe*: perception FM server (scripts/serve_fm_tools.py) for the replay check")
    p.add_argument("--primitives", action="store_true", help="E2a: with --variant fm-probe, add the move / press motions (not on the stick tasks)")
    p.add_argument("--guard", action="store_true", help="E2b: with --primitives, add when a motion may be used and a guarded example")
    p.add_argument("--runtime_guard", action="store_true", help="e4 D: with --primitives and an adapter with primitive_guard, describe the guard")
    p.add_argument("--recipes", action="store_true", help="e4 A: with --primitives, add the numpy tracker recipes")
    p.add_argument("--graph", action="store_true", help="e4 B: with --primitives, write program.py (GRAPH + Program) for the fixed interpreter")
    p.add_argument("--fsm_norm", action="store_true", help="e4 F2a-norm: with --primitives, add the state-machine norm")
    p.add_argument("--idioms", action="store_true", help="e4 C: with --primitives, add the guard idioms and executor card")
    p.add_argument("--structure", choices=STRUCTURES,
                   help="e5-X: with --primitives, write program.py for this fixed interpreter (not with the e4 flags or --guard)")
    p.add_argument("--t_cell", choices=T_CELLS, help="e5-T: with --primitives --fsm_norm only, add this cell's tool block (reh: the rehearsal)")
    p.add_argument("--pre_out_dir", help="--t_cell reh: where the first, pre-rehearsal programs go (TRehPre)")
    p.add_argument("--policy_port", type=int, help="--t_cell reh: port of the policy server for the rehearsal episode")
    p.add_argument("--checkpoint", help="--t_cell reh: the policy checkpoint the server at --policy_port serves")
    p.add_argument("--rehearsal_timeout", type=int, default=5400, help="--t_cell reh: --wall_seconds of the rehearsal episode")
    p.add_argument("--model", default="gemini-3-flash-preview")
    p.add_argument("--thinking", help="thinking_level (e.g. high) or an integer thinking_budget; default keeps the model default")
    p.add_argument("--repairs", type=int, default=3, help="corrected versions allowed after a failed check")
    p.add_argument("--tasks", help="Comma-separated subset; default every task in the digest")
    p.add_argument("--adapter_config", default=str(ROOT / "avo_vla/config/policy_symbolic_grounded.json"))
    p.add_argument("--h5_dir", default=str(H5_DIR))
    args = p.parse_args()
    if (args.variant in FM_VARIANTS) != bool(args.fm_url):
        p.error("--variant fm/track/fm-probe* needs --fm_url, and only they")
    if args.primitives and args.variant != "fm-probe":
        p.error("--primitives goes with --variant fm-probe")
    if args.guard and not args.primitives:
        p.error("--guard goes with --primitives")
    args.e4 = "".join(f for f, on in zip(E4_ORDER, (args.runtime_guard, args.recipes, args.graph, args.fsm_norm, args.idioms)) if on)
    if args.e4 and not args.primitives:
        p.error("--runtime_guard, --recipes, --graph, --fsm_norm and --idioms go with --primitives")
    if args.graph and args.fsm_norm:
        p.error("--graph and --fsm_norm do not go together")
    if args.e4 and args.guard:
        p.error("the e4 flags do not go with --guard")
    if args.structure and not args.primitives:
        p.error("--structure goes with --primitives")
    if args.structure and (args.e4 or args.guard):
        p.error("--structure does not go with the e4 flags or --guard")
    if args.t_cell and not (args.primitives and args.e4 == "N" and not (args.guard or args.structure)):
        p.error("--t_cell goes with --primitives --fsm_norm and no other e4 flag, --guard or --structure")
    reh = args.t_cell == "reh"
    if reh != bool(args.pre_out_dir) or reh != (args.policy_port is not None) or reh != bool(args.checkpoint):
        p.error("--t_cell reh needs --pre_out_dir, --policy_port and --checkpoint, and only it")
    if reh and Path(args.pre_out_dir).resolve() == Path(args.out_dir).resolve():
        p.error("--pre_out_dir must differ from --out_dir")
    digest_bytes = Path(args.digest).read_bytes()
    digests = json.loads(digest_bytes)
    tasks = args.tasks.split(",") if args.tasks else [t for t in digests if not (args.primitives and t in STICK_TASKS)]
    if args.primitives and set(tasks) & set(STICK_TASKS):
        p.error("the move / press motions are not available on the stick tasks")
    thinking = None if not args.thinking else (
        {"thinking_budget": int(args.thinking)} if args.thinking.isdigit() else {"thinking_level": args.thinking})
    caps = capabilities(args.adapter_config)
    if bool(caps.get("primitives")) != args.primitives:
        p.error("--primitives needs an adapter config with \"primitives\": true, and only it")
    if bool(caps.get("primitive_guard")) != args.runtime_guard:
        p.error("--runtime_guard needs an adapter config with \"primitive_guard\": true, and only it")
    if bool(caps.get("macros")) != (args.t_cell == "macro"):
        p.error("--t_cell macro needs an adapter config with \"macros\": true, and only it")
    if bool(caps.get("watchdog")) != (args.t_cell == "wd"):
        p.error("--t_cell wd needs an adapter config with \"watchdog\": true, and only it")
    # e4: the model client is made after every refusal above (E2a made it before reading the digest).
    from avo_vla.harness.llm_clients import make_model_client
    client, endpoint, _ = make_model_client(args.model, "vertex", 600)
    settings = {"variant": args.variant, "model": args.model, "thinking": thinking, "repairs": args.repairs,
                "digest_sha256": hashlib.sha256(digest_bytes).hexdigest(), "prompts_hash": prompts_hash(),
                "writer_sha256": hashlib.sha256("".join((SYSTEM, REQUEST, REPAIR, *OUTCOME.values(), KINEMATICS,
                                                         OPEN_LOOP_WRAPPER, FALLBACK)).encode()).hexdigest(),
                "base_tracker_sha256": hashlib.sha256(
                    base_tracker_text(True, False, True).encode() if args.t_cell == "macro"
                    else base_tracker_path(args.primitives, args.runtime_guard).read_bytes()).hexdigest(),
                "capabilities": caps}
    if args.primitives:
        settings.update(primitives=True, primitives_sha256=primitives_sha256(args.runtime_guard, args.t_cell == "macro"))
    if args.e4:
        settings.update(e4=args.e4, e4_sha256=e4_sha256(args.e4))
    if args.guard:
        settings.update(guard=True, guard_sha256=guard_sha256())
    if args.structure:
        settings.update(structure=args.structure, structure_sha256=x_sha256(args.structure),
                        structure_check_sha256=hashlib.sha256(STRUCTURE_CHECK.read_bytes()).hexdigest())
    if args.t_cell:
        settings.update(t_cell=args.t_cell, t_sha256=t_sha256(args.t_cell))
    if reh:
        settings.update(checkpoint=args.checkpoint, rehearsal_timeout=args.rehearsal_timeout,
                        rehearsal_episode=REHEARSAL_EPISODE, pre_out_dir=str(Path(args.pre_out_dir).resolve()))
    vision = None
    if args.variant in FM_VARIANTS:
        from avo_vla.tools.fm_tools import FMVision
        tools = ("track",) if args.variant == "track" else ("detect", "track")
        if args.t_cell == "perc":
            tools += ("get_scene_graph", "analyze_demo_video")
        vision = FMVision(args.fm_url, timeout=600, tools=tools)
        settings.update(fm_sha256=fm_sha256(), fm_server=vision.config)
        if args.variant != "fm":
            settings.update(variant_sha256=variant_sha256(args.variant))
    # Settings in <out_dir>/meta.json, one <Task>/synthesis.json per task, so that processes given
    # disjoint --tasks can share an out_dir.
    meta_path = Path(args.out_dir) / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {**settings, "endpoint": endpoint}
    if {k: meta.get(k) for k in settings} != settings:
        raise SystemExit(f"{meta_path} was written with other settings; use a new --out_dir")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=1))
    if reh:
        pre_meta = Path(args.pre_out_dir) / "meta.json"
        pre_settings = {**meta, "pre_rehearsal_of": str(Path(args.out_dir).resolve())}
        if pre_meta.exists() and json.loads(pre_meta.read_text()) != pre_settings:
            raise SystemExit(f"{pre_meta} was written with other settings; use a new --pre_out_dir")
        pre_meta.parent.mkdir(parents=True, exist_ok=True)
        pre_meta.write_text(json.dumps(pre_settings, indent=1))
    for task in tasks:
        record = Path(args.out_dir) / task / "synthesis.json"
        if record.exists():
            continue
        info = synthesize(client, args, task, digests[task], caps, thinking, vision)
        record.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

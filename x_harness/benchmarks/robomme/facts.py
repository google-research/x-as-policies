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

"""RoboMME facts: every robot-, scene- and simulator-specific sentence of the request, system and online texts
(design section 2), written from tracks/mm/sim/{contract,env,primitives,perception}.py. The generic texts are E7-A's
as E10 ported them (scripts/e11/e8agent/texts.py, with E11's RoboMME edits there). RoboMME is ManiSkill3 with the
E7-A primitives and perception imported unchanged (scripts/e7/ms3), so the motion, bounds, outcome and online sentences
are the E7-A facts (scripts/e8/tracks/ms/sim/facts.py, verbatim where the code is the same); the policy sentences
follow E10's lb facts (scripts/e10/tracks/lb/sim/facts.py) and the upstream request of E2-E5
(scripts/synthesize_trackers.py REQUEST) for the VLA E1 ran; the episode-end, demonstration-video and check-run
sentences state RoboMME's own termination and reset (env.py).

Numbers quoted from the code are in CODE_NUMBERS, which check_track.py compares with the modules. The front camera is
RoboMME's (robomme_env/*.py _default_sensor_configs: look_at from FRONT_EYE to FRONT_TARGET, 256 x 256, 90 degree FOV,
the same in all 14 tasks), the robot base and table RoboMME's _load_agent / TableSceneBuilder; check_frames checks the
cameras and the base on every request's frames. Standard library only at import (the online texts and the analyses
import it on the login node).
"""
import math

MACRO = {"MACRO_HOVER": 0.10, "PICK_MIN_Z": 0.018, "PICK_CLOSE_STEPS": 10, "PICK_LIFT": 0.12, "PLACE_HOVER": 0.12,
         "PLACE_RELEASE": 0.04, "GRIPPER_STEPS": 6, "PUSH_LIFT": 0.10, "TABLE_MARGIN": 0.005, "GRASP_MIN": 0.005,
         "GRASP_MAX": 0.05}
VLA = "a pi0.5 model fine-tuned on this benchmark's training demonstrations"
VLA_EXEC_STEPS = 16
TABLE_X, TABLE_Y, MIN_Z, MAX_MAJOR_M = 0.45, 0.50, -0.005, 0.40
# module -> {name: the value these texts state}; check_track.py check_contract imports sim.<module> and compares
CODE_NUMBERS = {"primitives": {"MACRO": MACRO, "VLA_EXEC_STEPS": VLA_EXEC_STEPS},
                "perception": {"TABLE_X": TABLE_X, "TABLE_Y": TABLE_Y, "MIN_Z": MIN_Z, "MAX_MAJOR_M": MAX_MAJOR_M}}
BASE_XYZ = [-0.615, 0.0, 0.0]
FRONT_EYE, FRONT_TARGET = (0.3, 0.0, 0.4), (0.0, 0.0, -0.2)
FOV_DEG = {"front": 90.0, "hand": 90.0}


def front_axis():
    d = [t - e for e, t in zip(FRONT_EYE, FRONT_TARGET)]
    n = math.sqrt(sum(v * v for v in d))
    return [v / n for v in d]


SYSTEM = {"subject": "a robot arm", "sim": "RoboMME (ManiSkill3)", "state": "the robot's tool center point state"}
ACTIONS_NOUN = "arm"
IMAGE_HW = (256, 256)
DEPTH_UNKNOWN = ", which includes every pixel showing the robot itself"
SG_DROP = (f"when the median of its points is outside |x| <= {TABLE_X:.2f}, |y| <= {TABLE_Y:.2f}, z >= {MIN_Z:g}, or "
           f"when it is longer than {MAX_MAJOR_M:.2f} m in x-y (as the table)")
REFUSED_MOTIONS = "move, pick, place or push"
HOLDER = "arm"
MOTION_SYSTEM = "motion planner"
REFUSAL = "the planner finds no path for it"

ROBOT = ("The robot is a Franka Panda arm with a two-finger parallel gripper (about 0.08 m between the fingers when fully "
         "open) and a camera on its hand.")
SCENE = ("{robot} The world frame is in metres, with the robot's base at x = -0.615, y = 0, z = 0: x points away from "
         "the base, y to the robot's left and z up; the table top is at z = 0. On the table stand the task's objects; "
         "where they stand differs between episodes. {cameras} {tcp} Motions are planned with mplib on the robot's own "
         "model with self-collision only: the planner knows nothing about the objects or the table, so a path can push "
         "objects aside, knock them over or press into the table. Each motion tries a straight-line (screw) path twice "
         "and then any joint path (RRT-Connect); the arm follows the planned path under joint position control, one "
         "joint target per env step.")
CAMERAS = ('Two cameras, 256 x 256 pixels each with a 90 degree field of view: "front" is fixed across the table from '
           'the robot at x = {ex:g}, y = {ey:g}, z = {ez:g} and looks back at the robot and down over the table, {tilt:.0f} '
           'degrees below horizontal, so the robot\'s left (+y) is on the right of its images; "hand" rides on the '
           'robot\'s wrist and moves with it.')
ANGLE_DEF = ("R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll), where R_td points the gripper straight down with the "
             "fingers closing along world y at yaw 0, so that pitch turns about the TCP's finger-closing axis and "
             "roll about its other horizontal axis")
TCP = ("The tool center point (TCP) is a point between the two fingers, near their tips. Orientations are yaw_deg, "
       f"pitch_deg and roll_deg relative to a top-down TCP: {ANGLE_DEF}. Joint limits apply, so some positions and "
       "orientations cannot be reached.")
TCP_KEYS = ('{{"xyz": [x, y, z], "yaw_deg", "pitch_deg", "roll_deg"}}, the TCP now in the frame and angles of the '
            'actions, plus "gripper_opening_m" (the distance between the fingers), "holding" (true when that distance '
            'is {grasp_min:g} to {grasp_max:g} m, the test of pick\'s "grasp_verified") and "gripper_command" (the last '
            'gripper command sent, from -1 to 1).')
ANGLE_KEYS = '"yaw_deg"?, "pitch_deg"?, "roll_deg"?'
CONTROL_LINES = {
    "move": '- {{"control": "move", "xyz": [x, y, z], {angles}, "gripper"?}}: moves the TCP to xyz in one planned '
            'motion. "gripper" (from -1 closed to +1 open) is the gripper command held during the motion; left out, '
            'the current command stays.',
    "pick": '- {{"control": "pick", "xyz": [x, y, z], {angles}}}: a grasp macro. It moves to {hover:g} m above xyz '
            'while opening the gripper, descends to xyz (z at least {pick_min_z:g}), closes the gripper over '
            '{close_steps} env steps and lifts to {lift:g} m above xyz. outcome "grasp_verified" is true when the '
            'fingers then end {grasp_min:g} to {grasp_max:g} m apart (something is between them).',
    "place": '- {{"control": "place", "xyz": [x, y, z], {angles}}}: a release macro. It moves to {place_hover:g} m '
             'above xyz, descends to {release:g} m above xyz, opens the gripper over {grip_steps} env steps and '
             'rises back to {place_hover:g} m above xyz. When the fingers are not {grasp_min:g} to {grasp_max:g} m '
             'apart at the start (nothing held), nothing moves: the status is "empty_gripper" and the arm holds '
             'still for 1 env step.',
    "push": '- {{"control": "push", "xyz": [x0, y0, z0], "xyz_end": [x1, y1, z1], {angles}, "gripper"?}}: moves to '
            '{hover:g} m above xyz, descends to xyz, moves to (x1, y1, z0) at the same height (z1 is not used) and '
            'rises {push_lift:g} m. "gripper" as for move.',
    "gripper": '- {{"control": "gripper", "value": g}}: sends gripper command g (from -1 closed to +1 open) for '
               '{grip_steps} env steps with the arm held still.',
    "hold": '- {{"control": "hold", "steps": n}} with an int n from 1 to {max_hold}: holds the arm and gripper '
            'still for n env steps.',
    "policy": '- {{"control": "policy", "instruction": subgoal, "steps": n}} with subgoal None or a string of 1 to '
              '{max_chars} characters and an int n from 1 to {max_policy}: runs a vision-language-action policy, '
              '{vla}, in closed loop for n env steps (or until the episode ends). It is conditioned on the episode\'s '
              'instruction (its task goal) and on one subgoal; it was fine-tuned with subgoals worded like the '
              'training demonstrations\' subgoals shown below, with points as integer <row, col> pixels on the 256 x '
              '256 "front" image, and with task goals and subgoals in lower case (it gets them as written). Given the '
              'subgoal None it acts on the task goal alone, a form of input it was not fine-tuned with. It sees the '
              '"front" and "hand" '
              'images and the arm\'s 7 joint positions and one finger\'s position; every {vla_exec} env steps it '
              'predicts a chunk of actions and runs the first {vla_exec}. It moves the arm and the gripper.',
    "done": '- {{"control": "done"}}: ends the episode at once; it then counts as a failure (an episode that '
            'succeeds has already ended by itself).',
}
BOUNDS = ("Positions are [x, y, z] lists of 3 numbers in metres, within x in [{x0:g}, {x1:g}], y in [{y0:g}, "
          "{y1:g}] and z in [{z0:g}, {z1:g}]; a commanded TCP height below {table_margin:g} m is raised to "
          "{table_margin:g} m (outcome \"target_clamped\"). Angles are within yaw_deg [-360, 360], pitch_deg "
          "[-180, 180] and roll_deg [-180, 180]; an angle left out counts as 0 when another one is given, and "
          "with all three left out the motion keeps the current TCP orientation. When the planner finds no path "
          "for a part of an action, the action stops there with status \"unreachable\": the rest of it is not "
          "run, and if the arm had not moved yet it holds still for 1 env step so the episode advances.")
OUTCOME_TEXT = ('- "action": the action as it was run, after the checks (numbers as floats); "note"; "control".\n'
                '- "status": "reached" when the action ran to its end; "unreachable" or "empty_gripper" as described '
                'above.\n'
                '- "steps": the env steps the action ran; "env_step": the env step after it.\n'
                '- "tcp_xyz": the TCP position after it; "tcp_error_m": the distance from there to the action\'s final '
                'commanded position (for pick the lift point, for place and push the final rise; absent after '
                'gripper, hold, policy and an empty-gripper place); "target_clamped": true when a commanded height was '
                'raised to {table_margin:g} m.\n'
                '- "segments": the planned parts of the action in order, as far as they ran: {{"kind": "screw", '
                '"goal": [x, y, z], "quat": [w, x, y, z] (the commanded TCP orientation in the world frame), "status" '
                '("Success" when a path was found, else the planner\'s message), "tried": the attempts in order, '
                '"steps"}}, {{"kind": "grip", "gripper", "status", "steps"}}, {{"kind": "hold", "status", "steps"}} or '
                '{{"kind": "policy", "instruction", "status", "steps", "vla_calls"}}.\n'
                '- "gripper_command" (the gripper command now) and "gripper_opening_m" (the distance between the '
                'fingers after the action); after pick also "grasp_verified", after place "gripper_opening_before_m", '
                'after policy "vla_calls" (the times the policy predicted a chunk).')

# RoboMME's own episode end and reset (env.py), stated in E11's edits of the generic texts (e8agent/texts.py)
EPISODE_FAIL = ("at the first env step at which the benchmark's own failure check fires (it checks the task's steps "
                "in order and fails the episode on a wrong move, such as picking up a wrong object or container or "
                "pressing a button that is wrong or out of turn; such an episode counts as a failure)")
CHECKS_OFF = "The success and failure checks are off in these runs"
# The training demonstrations (sim/demos.py request_parts), in the words of E2-E5's request (scripts/synthesize_trackers.py
# REQUEST) with this request's frame, units and images
DEMOS = """Training demonstrations. The upstream subgoal planner's instructions for this task, written for a vision-language model that answers in JSON with points as <y, x> normalized to 0-1000 (the policy's subgoals take <row, col> pixels on the 256 x 256 "front" image instead):
<<<
{prompt}
>>>

Task goals in the training set ({goal_note}):
{goals}

Below are digests of {n} training demonstrations picked by a fixed rule (the first two of each difficulty level). Each segment is one subgoal of the expert's online subgoal sequence with its execution steps (env steps, counted from 0 as here), the end-effector position (the TCP, in metres in the world frame above) and the gripper opening (the distance between the fingers, 0.08 m fully open). Points in the subgoals are <row, col> pixels on the 256 x 256 "front" image. The first execution frame of each demonstration is among the images after this text.

{digest}"""
DEMO_OBS = {
    True: ('the "front" frames of the demonstration video that RoboMME plays before the episode starts, in order, each '
           'a uint8 RGB array of shape (256, 256, 3); the video ends before env step 0, and the scene can have changed '
           'during it (for example objects hidden or moved)'),
    False: "an empty list on this task (RoboMME plays no demonstration video before it)",
}


def kind_of(robot):
    return "gripper"


def scene(meta):
    ex, ey, ez = FRONT_EYE
    tilt = math.degrees(math.asin(-front_axis()[2]))
    return SCENE.format(robot=ROBOT, cameras=CAMERAS.format(ex=ex, ey=ey, ez=ez, tilt=tilt), tcp=TCP)


def _numbers():
    from . import contract as C
    return dict(angles=ANGLE_KEYS, hover=MACRO["MACRO_HOVER"], pick_min_z=MACRO["PICK_MIN_Z"],
                close_steps=MACRO["PICK_CLOSE_STEPS"], lift=MACRO["PICK_LIFT"], place_hover=MACRO["PLACE_HOVER"],
                release=MACRO["PLACE_RELEASE"], grip_steps=MACRO["GRIPPER_STEPS"], push_lift=MACRO["PUSH_LIFT"],
                grasp_min=MACRO["GRASP_MIN"], grasp_max=MACRO["GRASP_MAX"], max_hold=C.MAX_HOLD_STEPS,
                max_chars=C.POLICY_INSTRUCTION_MAX_CHARS, max_policy=C.MAX_POLICY_STEPS, vla=VLA,
                vla_exec=VLA_EXEC_STEPS)


def control_lines(meta):
    from . import contract as C
    return [CONTROL_LINES[c].format(**_numbers()) for c in C.CONTROLS[meta["robot"]]]


def bounds(meta):
    from . import contract as C
    (x0, x1), (y0, y1), (z0, z1) = C.XYZ_BOUNDS
    return BOUNDS.format(x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1, table_margin=MACRO["TABLE_MARGIN"])


def camera_keys(meta):
    return '{"front": ..., "hand": ...}'


def tcp_keys(meta):
    return TCP_KEYS.format(grasp_min=MACRO["GRASP_MIN"], grasp_max=MACRO["GRASP_MAX"])


def outcome(meta):
    return OUTCOME_TEXT.format(table_margin=MACRO["TABLE_MARGIN"])


def demo_obs(meta):
    return DEMO_OBS[bool(meta["video_demo"])]


def demos(parts):
    return DEMOS.format(prompt=parts["prompt"], goal_note=parts["goal_note"], goals=parts["goals"], n=parts["n_demo"],
                        digest=parts["digest"])


def frame_views(meta):
    """The request's images: run 1 "front", run 2 "front", run 1 "hand"."""
    return [(1, "front"), (2, "front"), (1, "hand")]


def check_frames(meta, cams):
    """What the request states about the cameras and the robot base, on the frames of frame_views."""
    assert list(meta["cameras"]) == ["front", "hand"], meta["cameras"]
    for cam in cams:
        assert cam["rgb"].shape == (256, 256, 3) and str(cam["rgb"].dtype) == "uint8", cam["rgb"].shape
        assert cam["depth"].shape == (256, 256) and str(cam["depth"].dtype) == "int16", cam["depth"].shape
        assert cam["K"].shape == (3, 3) and cam["T_w2c"].shape == (3, 4), (cam["K"].shape, cam["T_w2c"].shape)
    for cam, name in zip(cams, ("front", "front", "hand")):
        f = 128.0 / math.tan(math.radians(FOV_DEG[name]) / 2)
        assert abs(cam["K"][0][0] - f) < 0.5 and abs(cam["K"][1][1] - f) < 0.5, (name, cam["K"])
    for cam in cams[:2]:  # camera centre = -R^T t; R's rows are the camera's x (image right), y, z (viewing) axes
        R, t = [row[:3] for row in cam["T_w2c"]], [row[3] for row in cam["T_w2c"]]
        centre = [-sum(R[i][j] * t[i] for i in range(3)) for j in range(3)]
        assert math.dist(centre, FRONT_EYE) < 0.01, (meta["task"], centre)
        assert math.dist(R[2], front_axis()) < 0.01, (meta["task"], R[2])
        assert R[0][1] > 0.99, ("the robot's left (+y) must be on the image's right", R[0])
    assert math.dist(meta["base_xyz"], BASE_XYZ) < 0.005, meta["base_xyz"]


# ---- online (E7-A's, with E10's policy exclusion) -----------------------------------------------------------------
MOTIONS = ("move", "pick", "place", "push")  # the controls that plan a path (contract.MOTIONS; a test checks it)
ONLINE = {"subject": "a robot arm", "sim": "RoboMME (ManiSkill3)", "state": "its tool center point state"}
REFUSED_STATUSES = ("unreachable", "empty_gripper")
HYBRID_WHEN = {
    "gripper": ('after an action that ended with status "unreachable" or "empty_gripper"; after two counted actions in a '
                'row (move, pick, place and push count; gripper, hold and policy do not), each of which ended with the '
                'TCP within {max_disp} m of where it was when the action started and the distance between the fingers '
                'within {max_grip} m of what it was then; and '),
}


def stalled(at, outcome, kind, max_disp, max_grip):
    """Hybrid's stall test of one counted action (E7-A's): the TCP within max_disp m of where it was at the action's
    start (at: obs["tcp"] then) and the finger distance within max_grip m of its start value."""
    if math.dist(at["xyz"], outcome["tcp_xyz"]) > max_disp:
        return False
    return kind != "gripper" or abs(outcome["gripper_opening_m"] - at["gripper_opening_m"]) <= max_grip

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

"""LIBERO facts: every robot-, scene- and simulator-specific sentence of the request, system and online texts
(design section 2), written from tracks/lb/sim/{contract,env,primitives,perception}.py. The generic texts are E7-A's
(scripts/e10/e8agent/texts.py); these sentences follow the rc facts (scripts/e8/tracks/rc/sim/facts.py) where the code
does the same thing (the primitives, the outcome, the online tests are rc's) and state the lb code where it differs (a
fixed arm at a table, the cameras, the VLA and its inputs, the bounds).

Numbers quoted from the code are in CODE_NUMBERS, which check_track.py compares with the modules. The camera, shoulder
and table positions are per task (two kinds of LIBERO scene: the living-room table of libero_10 tasks 1, 4 and 7, the
table of the other five), measured 2026-10-09 (scene probe evaluation run, inits 10-34 of all three conditions: the same on
every init and condition); check_frames checks the cameras and the shoulder on every request's frames, and
tracks/lb/test_track.py scene checks the table heights. Standard library only at import (the online texts and the
analyses import it on the login node).
"""
import math

MACRO = {"MACRO_HOVER": 0.10, "PICK_CLOSE_STEPS": 20, "PICK_LIFT": 0.12, "PLACE_HOVER": 0.12, "PLACE_RELEASE": 0.04,
         "GRIPPER_STEPS": 15, "PUSH_LIFT": 0.10, "GRASP_MIN": 0.004, "GRASP_MAX": 0.070, "POS_TOL": 0.010,
         "ORI_TOL_DEG": 5.0, "CONTACT_TOL": 0.030, "SEG_BASE_STEPS": 40, "SEG_STEPS_PER_M": 150, "SEG_STEPS_PER_RAD": 60,
         "STALL_STEPS": 15, "STALL_MIN_PROGRESS": 0.002, "STALL_MIN_PROGRESS_DEG": 1.0, "MAX_STEP_M": 0.05,
         "MAX_STEP_RAD": 0.5}
VLA = "pi0.5 fine-tuned for LIBERO (openpi pi05_libero)"
VLA_EXEC_STEPS = 5
MIN_Z, MAX_MAJOR_M = -0.05, 0.50
# module -> {name: the value these texts state}; check_track.py check_contract imports sim.<module> and compares
CODE_NUMBERS = {"primitives": {"MACRO": MACRO, "VLA_EXEC_STEPS": VLA_EXEC_STEPS},
                "perception": {"MIN_Z": MIN_Z, "MAX_MAJOR_M": MAX_MAJOR_M}}
SHOULDER_XYZ = (0.0, 0.0, 0.0)          # robot0_link0 in the action frame (env.meta()["shoulder_xyz"])
SHOULDER_JOINT_XYZ = (0.0, 0.0, 0.333)  # robot0_link2, the Panda's shoulder joint (env.meta()["shoulder_joint_xyz"])
LIVING_ROOM = ("libero_10_t1", "libero_10_t4", "libero_10_t7")
# per scene kind: front (agentview) camera centre, its viewing axis, the table top z (first hit of downward rays)
SCENES = {"living_room": {"camera_xyz": (1.117, 0.0, 0.54), "camera_axis": (-0.849, 0.0, -0.529), "table_z": 0.017},
          "table": {"camera_xyz": (1.319, 0.0, 0.698), "camera_axis": (-0.778, 0.0, -0.628), "table_z": -0.012}}
FOVY_DEG = {"front": 45.0, "hand": 75.0}


def scene_of(task):
    return SCENES["living_room" if task in LIVING_ROOM else "table"]


SYSTEM = {"subject": "a robot arm at a table", "sim": "LIBERO", "state": "the robot's tool center point state"}
ACTIONS_NOUN = "arm"
IMAGE_HW = (256, 256)
DEPTH_UNKNOWN = ", which includes every pixel showing the robot itself"
SG_DROP = (f"when the median of its points is outside the position bounds of the actions or below z = {MIN_Z:g}, or "
           f"when it is longer than {MAX_MAJOR_M:.2f} m in x-y (as the table top)")
REFUSED_MOTIONS = "move, pick, place or push"
HOLDER = "arm"
MOTION_SYSTEM = "motion controller"
REFUSAL = "it fails at once, before the arm moves"

ROBOT = ("The robot is a Franka Panda arm with a two-finger parallel gripper (about 0.08 m between the fingers when fully "
         "open), mounted at the edge of a table.")
SCENE = ("{robot} The world frame is in metres and fixed: its origin is at the arm's base, where its first joint turns, x "
         "points forward from the robot over the table, y to its left and z up. The arm's shoulder joint is {shz:.2f} m "
         "above the origin, and the arm reaches about 0.85 m from there. The table top is at about z = {table_z:.2f}; on "
         "it stand the task's objects and, in some tasks, larger items such as a basket, a stove, a cabinet with drawers "
         "or a wine rack. Where the objects stand differs between episodes. {cameras} {tcp} {motion}")
CAMERAS = ('Two cameras, 256 x 256 pixels each: "front" is fixed across the table from the robot at x = {cx:g}, y = {cy:g}, '
           'z = {cz:g} and looks back at the robot and down over the table, {tilt:.0f} degrees below horizontal, so the '
           'robot\'s left (+y) is on the right of its images (45 degree vertical field of view); "hand" rides on the '
           'robot\'s wrist and moves with it (75 degree field of view).')
ANGLE_DEF = ("R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll), where R_td points the gripper straight down with the "
             "fingers closing along world y at yaw 0, so that pitch turns about the TCP's finger-closing axis and "
             "roll about its other horizontal axis")
TCP = ("The tool center point (TCP) is a point between the two fingers, near their tips. Orientations are yaw_deg, "
       f"pitch_deg and roll_deg relative to a top-down TCP: {ANGLE_DEF}; pitch_deg 90 points the gripper horizontally, "
       "toward (cos yaw, sin yaw, 0), as for a handle or a knob on a vertical face.")
MOTION = ("The arm is driven by an operational-space controller with no motion planner and no collision model: each "
          "motion is a series of segments toward target TCP poses, run in closed loop, and at every env step the "
          "controller is sent the remaining position error (at most {max_m:g} m) and the remaining rotation (at most "
          "{max_rad:g} rad), so the TCP heads straight for the target and can push objects aside, knock them over or "
          "press into surfaces. A segment ends when the TCP is within {pos_tol:g} m and {ori_tol:g} degrees of its "
          "target. It fails when it has not ended after {base} + {per_m} * d + {per_rad} * a env steps (d and a: the "
          "distance in m and the rotation in rad from the TCP's pose when the segment starts to the target), or earlier "
          "when, over the last {stall_n} env steps, the distance to the target has shrunk by less than {stall_m:g} m "
          "and the rotation to it by less than {stall_deg:g} degrees; a contact segment (the descent of pick and of place, and push's descent and stroke) instead ends, as reached, "
          "when it stops like that within {contact:g} m of its target. Joint limits, the arm's reach and collisions "
          "keep it from some targets.")
TCP_KEYS = ('{{"xyz": [x, y, z], "yaw_deg", "pitch_deg", "roll_deg"}}, the TCP now in the frame and angles of the '
            'actions, plus "gripper_opening_m" (the distance between the fingers), "holding" (true when that distance '
            'is {grasp_min:g} to {grasp_max:g} m, the test of pick\'s "grasp_verified") and "gripper_command" (the last '
            'gripper command sent, from -1 to 1).')
ANGLE_KEYS = '"yaw_deg"?, "pitch_deg"?, "roll_deg"?'
CONTROL_LINES = {
    "move": '- {{"control": "move", "xyz": [x, y, z], {angles}, "gripper"?}}: moves the TCP to xyz in one segment. '
            '"gripper" (from -1 closed to +1 open) is the gripper command held during the motion; left out, the current '
            'command stays.',
    "pick": '- {{"control": "pick", "xyz": [x, y, z], {angles}}}: a grasp macro. It moves to {hover:g} m above xyz while '
            'opening the gripper, descends to xyz (a contact segment), closes the gripper over {close_steps} env steps '
            'and lifts to {lift:g} m above xyz. outcome "grasp_verified" is true when the fingers then end {grasp_min:g} '
            'to {grasp_max:g} m apart (something is between them).',
    "place": '- {{"control": "place", "xyz": [x, y, z], {angles}}}: a release macro. It moves to {place_hover:g} m above '
             'xyz, descends to {release:g} m above xyz (a contact segment), opens the gripper over {grip_steps} env '
             'steps and rises back to {place_hover:g} m above xyz. When the fingers are not {grasp_min:g} to '
             '{grasp_max:g} m apart at the start (nothing held), nothing moves: the status is "empty_gripper" and the '
             'arm holds still for 1 env step.',
    "push": '- {{"control": "push", "xyz": [x0, y0, z0], "xyz_end": [x1, y1, z1], {angles}, "gripper"?}}: moves to '
            '{hover:g} m above xyz, descends to xyz, moves to (x1, y1, z0) at the same height (z1 is not used; the '
            'descent and this stroke are contact segments) and rises {push_lift:g} m. "gripper" as for move.',
    "gripper": '- {{"control": "gripper", "value": g}}: sends gripper command g (from -1 closed to +1 open) for '
               '{grip_steps} env steps with the arm held still.',
    "hold": '- {{"control": "hold", "steps": n}} with an int n from 1 to {max_hold}: holds the arm and gripper still for '
            'n env steps.',
    "policy": '- {{"control": "policy", "instruction": text, "steps": n}} with a string text of 1 to {max_chars} '
              'characters and an int n from 1 to {max_policy}: runs a vision-language-action policy, {vla}, in closed '
              'loop with text as its language instruction for n env steps (or until the episode ends). It sees the '
              '"front" and "hand" cameras and the gripper\'s position, orientation and finger positions; every '
              '{vla_exec} env steps it predicts a chunk of actions and runs the first {vla_exec}. It moves the arm and '
              'the gripper.',
    "done": '- {{"control": "done"}}: ends the episode at once; it then counts as a failure (an episode that succeeds '
            'has already ended by itself).',
}
BOUNDS = ("Positions are [x, y, z] lists of 3 numbers in metres, within x in [{x0:g}, {x1:g}], y in [{y0:g}, {y1:g}] "
          "and z in [{z0:g}, {z1:g}]. Angles are within yaw_deg [-360, 360], pitch_deg [-180, 180] and roll_deg [-180, "
          "180]; an angle left out counts as 0 when another one is given, and with all three left out the motion keeps "
          "the current TCP orientation. When a segment of an action fails, the action stops there with status "
          "\"unreachable\": the rest of it is not run, and if the arm had not moved yet it holds still for 1 env step so "
          "the episode advances.")
OUTCOME_TEXT = ('- "action": the action as it was run, after the checks (numbers as floats); "note"; "control".\n'
                '- "status": "reached" when the action ran to its end; "unreachable" or "empty_gripper" as described '
                'above.\n'
                '- "steps": the env steps the action ran; "env_step": the env step after it.\n'
                '- "tcp_xyz": the TCP position after it; "tcp_error_m": the distance from there to the action\'s final '
                'commanded position (for move its target, for pick the lift point, for place and push the final rise; '
                'absent after gripper, hold, policy, an empty-gripper place and a refused motion).\n'
                '- "segments": the parts of the action in order, as far as they ran: {"kind": "osc", "goal": [x, y, z], '
                '"quat": [w, x, y, z] (the commanded TCP orientation in the world frame), "contact" (true for a contact '
                'segment), "cap" (its step limit), "status" ("reached", "contact" when a contact segment ended on '
                'contact, "stalled" or "step cap" when it failed), "steps", "error_m" and "error_deg" (the distance and '
                'rotation to its target when it ended)}, {"kind": "grip", "gripper", "status", "steps"}, {"kind": '
                '"hold", "status", "steps"} or {"kind": "policy", "instruction", "status", "steps", "vla_calls"}; a '
                'refused motion has the one segment {"kind": "osc", "status": "refused", "steps": 0}.\n'
                '- "gripper_command" (the gripper command now) and "gripper_opening_m" (the distance between the fingers '
                'after the action); after pick also "grasp_verified", after place "gripper_opening_before_m", after '
                'policy "vla_calls" (the times the policy predicted a chunk).')


def kind_of(robot):
    return "gripper"


def scene(meta):
    s = scene_of(meta["task"])
    cx, cy, cz = s["camera_xyz"]
    tilt = math.degrees(math.asin(-s["camera_axis"][2]))
    m = MACRO
    motion = MOTION.format(max_m=m["MAX_STEP_M"], max_rad=m["MAX_STEP_RAD"], pos_tol=m["POS_TOL"],
                           ori_tol=m["ORI_TOL_DEG"], base=m["SEG_BASE_STEPS"], per_m=m["SEG_STEPS_PER_M"],
                           per_rad=m["SEG_STEPS_PER_RAD"], stall_m=m["STALL_MIN_PROGRESS"], stall_n=m["STALL_STEPS"],
                           stall_deg=m["STALL_MIN_PROGRESS_DEG"], contact=m["CONTACT_TOL"])
    return SCENE.format(robot=ROBOT, shz=SHOULDER_JOINT_XYZ[2], table_z=s["table_z"],
                        cameras=CAMERAS.format(cx=cx, cy=cy, cz=cz, tilt=tilt), tcp=TCP, motion=motion)


def _numbers():
    from . import contract as C
    return dict(angles=ANGLE_KEYS, hover=MACRO["MACRO_HOVER"], close_steps=MACRO["PICK_CLOSE_STEPS"],
                lift=MACRO["PICK_LIFT"], place_hover=MACRO["PLACE_HOVER"], release=MACRO["PLACE_RELEASE"],
                grip_steps=MACRO["GRIPPER_STEPS"], push_lift=MACRO["PUSH_LIFT"], grasp_min=MACRO["GRASP_MIN"],
                grasp_max=MACRO["GRASP_MAX"], max_hold=C.MAX_HOLD_STEPS, max_chars=C.POLICY_INSTRUCTION_MAX_CHARS,
                max_policy=C.MAX_POLICY_STEPS, vla=VLA, vla_exec=VLA_EXEC_STEPS)


def control_lines(meta):
    from . import contract as C
    return [CONTROL_LINES[c].format(**_numbers()) for c in C.CONTROLS[meta["robot"]]]


def bounds(meta):
    from . import contract as C
    (x0, x1), (y0, y1), (z0, z1) = C.XYZ_BOUNDS
    return BOUNDS.format(x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)


def camera_keys(meta):
    return '{"front": ..., "hand": ...}'


def tcp_keys(meta):
    return TCP_KEYS.format(grasp_min=MACRO["GRASP_MIN"], grasp_max=MACRO["GRASP_MAX"])


def outcome(meta):
    return OUTCOME_TEXT


def frame_views(meta):
    """The request's images: run 1 "front", run 2 "front", run 1 "hand"."""
    return [(1, "front"), (2, "front"), (1, "hand")]


def check_frames(meta, cams):
    """What the request states about the cameras and the shoulder, on the frames of frame_views."""
    assert list(meta["cameras"]) == ["front", "hand"], meta["cameras"]
    s = scene_of(meta["task"])
    for cam in cams:
        assert cam["rgb"].shape == (256, 256, 3) and str(cam["rgb"].dtype) == "uint8", cam["rgb"].shape
        assert cam["depth"].shape == (256, 256) and str(cam["depth"].dtype) == "int16", cam["depth"].shape
        assert cam["K"].shape == (3, 3) and cam["T_w2c"].shape == (3, 4), (cam["K"].shape, cam["T_w2c"].shape)
    for cam, name in zip(cams, ("front", "front", "hand")):
        f = 128.0 / math.tan(math.radians(FOVY_DEG[name]) / 2)
        assert abs(cam["K"][0][0] - f) < 0.5 and abs(cam["K"][1][1] - f) < 0.5, (name, cam["K"])
    for cam in cams[:2]:  # camera centre = -R^T t; R's rows are the camera's x (image right), y, z (viewing) axes
        R, t = [row[:3] for row in cam["T_w2c"]], [row[3] for row in cam["T_w2c"]]
        centre = [-sum(R[i][j] * t[i] for i in range(3)) for j in range(3)]
        assert math.dist(centre, s["camera_xyz"]) < 0.01, (meta["task"], centre)
        assert math.dist(R[2], s["camera_axis"]) < 0.01, (meta["task"], R[2])
        assert R[0][1] > 0.99, ("the robot's left (+y) must be on the image's right", R[0])
    assert math.dist(meta["shoulder_xyz"], SHOULDER_XYZ) < 0.005, meta["shoulder_xyz"]
    assert math.dist(meta["shoulder_joint_xyz"], SHOULDER_JOINT_XYZ) < 0.005, meta["shoulder_joint_xyz"]


# ---- online -------------------------------------------------------------------------------------------------------
MOTIONS = ("move", "pick", "place", "push")  # the controls that move along segments (contract.MOTIONS; checked)
ONLINE = {"subject": "a robot arm at a table", "sim": "LIBERO", "state": "its tool center point state"}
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

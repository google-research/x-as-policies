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

"""Test track: the E7-A facts (scripts/e7/ms3agent/texts.py and scripts/e7/ms3online/texts.py, arms.py; the tables
copied verbatim), stated through the E8 facts interface so that scripts/e8/e8agent/texts.py and scripts/e8/e8online
rebuild the frozen E7-A texts byte for byte.

Standard library only at import (the online texts and the analyses import it on the login node): the contract is
imported inside the functions that need its numbers.
"""
import math

MACRO = {"MACRO_HOVER": 0.10, "PICK_MIN_Z": 0.018, "PICK_CLOSE_STEPS": 10, "PICK_LIFT": 0.12, "PLACE_HOVER": 0.12,
         "PLACE_RELEASE": 0.04, "GRIPPER_STEPS": 6, "PUSH_LIFT": 0.10, "TABLE_MARGIN": 0.005, "GRASP_MIN": 0.005,
         "GRASP_MAX": 0.05}

SYSTEM = {"subject": "a robot arm", "sim": "ManiSkill3", "state": "the robot's tool center point state"}
ACTIONS_NOUN = "arm"
IMAGE_HW = (256, 256)
DEPTH_UNKNOWN = ", which includes every pixel showing the robot itself"
SG_DROP = ("when the median of its points is outside |x| <= 0.45, |y| <= 0.50, z >= -0.005, or when it is longer than "
           "0.40 m in x-y (as the table)")
REFUSED_MOTIONS = "move, pick, place or push"
HOLDER = "arm"
MOTION_SYSTEM = "motion planner"  # the check runs' and the rehearsal's "the real {MOTION_SYSTEM}"
REFUSAL = "the planner finds no path for it"  # what a refused motion does in check run 3
SCENE = "{robot} The world frame is in metres, with the robot's base at x = -0.615, y = 0, z = 0: x points away from the base, y to the robot's left and z up; the table top is at z = 0. {cameras} {tcp} Motions are planned with mplib on the robot's own model with self-collision only: the planner knows nothing about the objects or the table, so a path can push objects aside, knock them over or press into the table. Each motion tries a straight-line (screw) path twice and then any joint path (RRT-Connect); the arm follows the planned path under joint position control, one joint target per env step."
OUTCOME_TEXT = '- "action": the action as it was run, after the checks (numbers as floats); "note"; "control".\n- "status": "reached" when the action ran to its end; {other_status} as described above.\n- "steps": the env steps the action ran; "env_step": the env step after it.\n- "tcp_xyz": the TCP position after it; "tcp_error_m": the distance from there to the action\'s final commanded position ({final_position}; absent after {no_error}); "target_clamped": true when a commanded height was raised to {table_margin:g} m.\n- "segments": the planned parts of the action in order, as far as they ran: {{"kind": "screw", "goal": [x, y, z], "quat": [w, x, y, z] (the commanded TCP orientation in the world frame), "status" ("Success" when a path was found, else the planner\'s message), "tried": the attempts in order, "steps"}}, {segment_kinds}.{gripper_outcome}'

ROBOT = {
    "panda": "The robot is a Franka Panda arm with a two-finger parallel gripper (about 0.08 m between the fingers "
             "when fully open).",
    "panda_wristcam": "The robot is a Franka Panda arm with a two-finger parallel gripper (about 0.08 m between the "
                      "fingers when fully open) and a camera on its hand.",
    "panda_stick": "The robot is a Franka Panda arm holding a rigid stick (8 mm radius, 10 cm long) in place of a "
                   "gripper.",
}
CAMERAS = {
    False: 'One camera, "base", is fixed and looks at the table: 256 x 256 pixels, 90 degree field of view.',
    True: 'Two cameras: "base" is fixed and looks at the table (256 x 256 pixels, 90 degree field of view), and '
          '"hand" rides on the robot\'s wrist and moves with it (256 x 256 pixels).',
}
ANGLE_DEF = ("R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll), where R_td points the gripper straight down with the "
             "fingers closing along world y at yaw 0, so that pitch turns about the TCP's finger-closing axis and "
             "roll about its other horizontal axis")
TCP = {
    "gripper": "The tool center point (TCP) is a point between the two fingers, near their tips. Orientations are "
               f"yaw_deg, pitch_deg and roll_deg relative to a top-down TCP: {ANGLE_DEF}. Joint limits apply, so "
               "some positions and orientations cannot be reached.",
    "stick": "The tool center point (TCP) is the tip of the stick. The stick's orientation cannot be commanded: "
             "every motion keeps it as it is. Joint limits apply, so some positions cannot be reached.",
}
TCP_KEYS = {
    "gripper": '{{"xyz": [x, y, z], "yaw_deg", "pitch_deg", "roll_deg"}}, the TCP now in the frame and angles of the '
               'actions, plus "gripper_opening_m" (the distance between the fingers), "holding" (true when that '
               'distance is {grasp_min:g} to {grasp_max:g} m, the test of pick\'s "grasp_verified") and '
               '"gripper_command" (the last gripper command sent, from -1 to 1).',
    "stick": '{"xyz": [x, y, z], "yaw_deg", "pitch_deg", "roll_deg"}: the position of the stick\'s tip now, in the '
             'frame of the actions, and the TCP orientation as R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll) with R_td '
             'the rotation by 180 degrees about world x.',
}
ANGLE_KEYS = '"yaw_deg"?, "pitch_deg"?, "roll_deg"?'
CONTROL_LINES = {
    "gripper": {
        "move": '- {{"control": "move", "xyz": [x, y, z], {angles}, "gripper"?}}: moves the TCP to xyz in one planned '
                'motion. "gripper" (from -1 closed to +1 open) is the gripper command held during the motion; left '
                'out, the current command stays.',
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
        "done": '- {{"control": "done"}}: ends the episode at once; it then counts as a failure (an episode that '
                'succeeds has already ended by itself).',
    },
    "stick": {
        "move": '- {{"control": "move", "xyz": [x, y, z]}}: moves the stick\'s tip to xyz in one planned motion; '
                '"yaw_deg", "pitch_deg", "roll_deg" and "gripper" are accepted and ignored.',
        "push": '- {{"control": "push", "xyz": [x0, y0, z0], "xyz_end": [x1, y1, z1]}}: moves the tip to {hover:g} m '
                'above xyz, descends to xyz, moves to (x1, y1, z0) at the same height (z1 is not used) and rises '
                '{push_lift:g} m; "yaw_deg", "pitch_deg", "roll_deg" and "gripper" are accepted and ignored.',
        "hold": '- {{"control": "hold", "steps": n}} with an int n from 1 to {max_hold}: holds the arm still for n '
                'env steps.',
        "done": '- {{"control": "done"}}: ends the episode at once; it then counts as a failure (an episode that '
                'succeeds has already ended by itself).',
    },
}
BOUNDS = {
    "gripper": "Positions are [x, y, z] lists of 3 numbers in metres, within x in [{x0:g}, {x1:g}], y in [{y0:g}, "
               "{y1:g}] and z in [{z0:g}, {z1:g}]; a commanded TCP height below {table_margin:g} m is raised to "
               "{table_margin:g} m (outcome \"target_clamped\"). Angles are within yaw_deg [-360, 360], pitch_deg "
               "[-180, 180] and roll_deg [-180, 180]; an angle left out counts as 0 when another one is given, and "
               "with all three left out the motion keeps the current TCP orientation. When the planner finds no path "
               "for a part of an action, the action stops there with status \"unreachable\": the rest of it is not "
               "run, and if the arm had not moved yet it holds still for 1 env step so the episode advances.",
    "stick": "Positions are [x, y, z] lists of 3 numbers in metres, within x in [{x0:g}, {x1:g}], y in [{y0:g}, "
             "{y1:g}] and z in [{z0:g}, {z1:g}]; a commanded tip height below {table_margin:g} m is raised to "
             "{table_margin:g} m (outcome \"target_clamped\"). The ignored keys must still be valid: angles within "
             "yaw_deg [-360, 360], pitch_deg [-180, 180] and roll_deg [-180, 180], gripper within [-1, 1]. When the "
             "planner finds no path for a part of an action, the action stops there with status \"unreachable\": the "
             "rest of it is not run, and if the arm had not moved yet it holds still for 1 env step so the episode "
             "advances.",
}
OUTCOME = {
    "gripper": {"other_status": '"unreachable" or "empty_gripper"',
                "final_position": "for pick the lift point, for place and push the final rise",
                "no_error": "gripper, hold and an empty-gripper place",
                "segment_kinds": '{"kind": "grip", "gripper", "status", "steps"} or {"kind": "hold", "status", "steps"}',
                "gripper_outcome": '\n- "gripper_command" (the gripper command now) and "gripper_opening_m" (the '
                                   'distance between the fingers after the action); after pick also '
                                   '"grasp_verified", after place "gripper_opening_before_m".'},
    "stick": {"other_status": '"unreachable"',
              "final_position": "for push the final rise",
              "no_error": "hold",
              "segment_kinds": 'or {"kind": "hold", "status", "steps"}',
              "gripper_outcome": ""},
}


def kind_of(robot):
    return "stick" if robot == "panda_stick" else "gripper"


def scene(meta):
    kind = kind_of(meta["robot"])
    return SCENE.format(robot=ROBOT[meta["robot"]], cameras=CAMERAS["hand" in meta["cameras"]], tcp=TCP[kind])


def _numbers():
    from . import contract as C
    return dict(angles=ANGLE_KEYS, hover=MACRO["MACRO_HOVER"], pick_min_z=MACRO["PICK_MIN_Z"],
                close_steps=MACRO["PICK_CLOSE_STEPS"], lift=MACRO["PICK_LIFT"], place_hover=MACRO["PLACE_HOVER"],
                release=MACRO["PLACE_RELEASE"], grip_steps=MACRO["GRIPPER_STEPS"], push_lift=MACRO["PUSH_LIFT"],
                grasp_min=MACRO["GRASP_MIN"], grasp_max=MACRO["GRASP_MAX"], max_hold=C.MAX_HOLD_STEPS)


def control_lines(meta):
    from . import contract as C
    kind = kind_of(meta["robot"])
    return [CONTROL_LINES[kind][c].format(**_numbers()) for c in C.CONTROLS[meta["robot"]]]


def bounds(meta):
    from . import contract as C
    (x0, x1), (y0, y1), (z0, z1) = C.XYZ_BOUNDS
    return BOUNDS[kind_of(meta["robot"])].format(x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1,
                                                 table_margin=MACRO["TABLE_MARGIN"])


def camera_keys(meta):
    return '{"base": ..., "hand": ...}' if "hand" in meta["cameras"] else '{"base": ...}'


def tcp_keys(meta):
    kind = kind_of(meta["robot"])
    if kind == "gripper":
        return TCP_KEYS[kind].format(grasp_min=MACRO["GRASP_MIN"], grasp_max=MACRO["GRASP_MAX"])
    return TCP_KEYS[kind]


def outcome(meta):
    # In E7-A these lines were part of REQUEST, filled by its one format pass: the doubled braces resolve the same way.
    return OUTCOME_TEXT.format(table_margin=MACRO["TABLE_MARGIN"], **OUTCOME[kind_of(meta["robot"])])


def frame_views(meta):
    """The request's images: run 1 "base", run 2 "base", and run 1 "hand" when the robot has a hand camera."""
    return [(1, "base"), (2, "base")] + ([(1, "hand")] if "hand" in meta["cameras"] else [])


def check_frames(meta, cams):
    """What the request states about every camera (E7-A synthesize.frame_views)."""
    for cam in cams:
        assert cam["rgb"].shape == (256, 256, 3) and str(cam["rgb"].dtype) == "uint8", cam["rgb"].shape
        assert cam["depth"].shape == (256, 256) and str(cam["depth"].dtype) == "int16", cam["depth"].shape
        assert cam["K"].shape == (3, 3) and cam["T_w2c"].shape == (3, 4), (cam["K"].shape, cam["T_w2c"].shape)
    base = cams[0]["K"]  # the base camera's 90 degree field of view: fx = fy = 128 at 256 pixels
    assert abs(base[0][0] - 128) < 0.5 and abs(base[1][1] - 128) < 0.5, base
    assert meta["base_xyz"] == [-0.615, 0.0, 0.0], meta["base_xyz"]  # as the request states


# ---- online (E7-A scripts/e7/ms3online/texts.py and arms.py) ------------------------------------------------------
MOTIONS = ("move", "pick", "place", "push")  # the controls that plan a path (contract.MOTIONS; a test checks it)
ONLINE = {"subject": "a robot arm", "sim": "ManiSkill3", "state": "its tool center point state"}
REFUSED_STATUSES = ("unreachable", "empty_gripper")
# Hybrid's triggers before the generic empty-vision one; {max_disp} and {max_grip} are filled by the arm.
HYBRID_WHEN = {
    "gripper": ('after an action that ended with status "unreachable" or "empty_gripper"; after two counted actions in a '
                'row (move, pick, place and push count; gripper and hold do not), each of which ended with the TCP '
                'within {max_disp} m of where it was when the action started and the distance between the fingers '
                'within {max_grip} m of what it was then; and '),
    "stick": ('after an action that ended with status "unreachable"; after two counted actions in a row (move and push '
              'count; hold does not), each of which ended with the TCP within {max_disp} m of where it was when the '
              'action started; and '),
}


def stalled(at, outcome, kind, max_disp, max_grip):
    """Hybrid's stall test of one counted action: it ended with the TCP within max_disp m of where it was at the
    action's start (at: obs["tcp"] then) and, for a gripper robot, the finger distance within max_grip m of its start
    value."""
    if math.dist(at["xyz"], outcome["tcp_xyz"]) > max_disp:
        return False
    return kind != "gripper" or abs(outcome["gripper_opening_m"] - at["gripper_opening_m"]) <= max_grip

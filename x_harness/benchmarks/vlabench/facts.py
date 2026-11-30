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

"""VLABench facts: every robot-, scene- and simulator-specific sentence that a model is told before it writes policy
code, written from this package's contract, env, primitives and perception modules.

Numbers quoted from the code are in CODE_NUMBERS, so a test can compare them with the modules. The shoulder is
fixed (VLABench's Franka base); the "front" camera's pose and field of view depend on the task, so the texts quote
them from the episode's meta (env.Episode.meta()["camera_poses"]) and check_frames checks them on a set of frames.
VLA names the policy behind the "policy" control (pi0.5). Standard library only at import.
"""
import math

MACRO = {"MACRO_HOVER": 0.10, "PICK_CLOSE_STEPS": 5, "PICK_LIFT": 0.12, "PLACE_HOVER": 0.12, "PLACE_RELEASE": 0.04,
         "GRIPPER_STEPS": 4, "PUSH_LIFT": 0.10, "GRASP_MIN": 0.005, "GRASP_MAX": 0.075, "POS_TOL": 0.010,
         "ORI_TOL_DEG": 5.0, "CONTACT_TOL": 0.03, "SEG_BASE_STEPS": 8, "SEG_STEPS_PER_M": 30, "SEG_STEPS_PER_RAD": 10,
         "STALL_STEPS": 4, "STALL_MIN_PROGRESS": 0.002, "STALL_MIN_PROGRESS_DEG": 1.0, "MAX_STEP_M": 0.05,
         "MAX_STEP_RAD": 0.3}
VLA = "pi0.5 fine-tuned on VLABench's primitive tasks (VLABench/pi05-primitive-10task)"
VLA_EXEC_STEPS = 5
MIN_Z, MAX_MAJOR_M = 0.70, 0.50
# module -> {name: the value these texts state}
CODE_NUMBERS = {"primitives": {"MACRO": MACRO, "VLA_EXEC_STEPS": VLA_EXEC_STEPS},
                "perception": {"MIN_Z": MIN_Z, "MAX_MAJOR_M": MAX_MAJOR_M}}
SHOULDER_XYZ = (0.0, -0.40, 0.78)      # the Franka's link0 (env.meta()["shoulder_xyz"])
HAND_FOVY_DEG = 45.0

SYSTEM = {"subject": "a robot arm at a table", "sim": "VLABench", "state": "the robot's tool center point state"}
ACTIONS_NOUN = "arm"
IMAGE_HW = (256, 256)
DEPTH_UNKNOWN = ", which includes every pixel showing the robot itself"
SG_DROP = (f"when the median of its points is outside the position bounds of the actions or below z = {MIN_Z:g}, or "
           f"when it is longer than {MAX_MAJOR_M:.2f} m in x-y (as the table top or a wall)")
REFUSED_MOTIONS = "move, pick, place or push"
HOLDER = "arm"
MOTION_SYSTEM = "motion controller"
REFUSAL = "it fails at once, before the arm moves"

ROBOT = ("The robot is a Franka Panda arm with a two-finger parallel gripper (about 0.08 m between the fingers when fully "
         "open), mounted on a fixed base at the edge of a table.")
SCENE = ("{robot} The world frame is in metres and fixed: its origin is on the floor below the centre of the table, z "
         "points up, and the robot's base (its first joint) is at x = {sx:g}, y = {sy:g}, z = {sz:.2f}, facing +y "
         "(toward the table); the arm reaches about 0.85 m from there. The table top is at about z = 0.78. The task's "
         "objects (and, for some tasks, a shelf, a fridge, a box, a plate or a vase) stand on the table in front of the "
         "robot; which objects there are and where they stand differ between episodes, and other objects stand among "
         "them. {cameras} {tcp} {motion}")
CAMERAS = ('Two cameras, 256 x 256 pixels each: "front" is fixed in the scene at x = {cx:g}, y = {cy:g}, z = {cz:g} and '
           'looks at the table ({fovy:g} degree vertical field of view); "hand" rides on the robot\'s wrist and moves '
           'with it ({hfovy:g} degree field of view).')
CAMERAS_GENERIC = ('Two cameras, 256 x 256 pixels each: "front" is fixed in the scene and looks at the table (exact '
                   'pose and field of view are in obs["cameras"]["front"]["K"] and "T_w2c"); "hand" rides on the '
                   'robot\'s wrist and moves with it ({hfovy:g} degree field of view).')
ANGLE_DEF = ("R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll), where R_td points the gripper straight down with the "
             "fingers closing along world y at yaw 0, so that pitch turns about the TCP's finger-closing axis and "
             "roll about its other horizontal axis")
TCP = ("The tool center point (TCP) is a point between the two fingers, near their tips. Orientations are yaw_deg, "
       f"pitch_deg and roll_deg relative to a top-down TCP: {ANGLE_DEF}; pitch_deg 90 points the gripper horizontally, "
       "toward (cos yaw, sin yaw, 0), as for a handle or a knob on a vertical face.")
MOTION = ("An env step is 0.1 s. The arm is driven by joint position control through inverse kinematics, with no "
          "motion planner and no collision model: each motion is a series of segments toward target TCP poses, run in "
          "closed loop, and at every env step the arm is sent the joint positions of the TCP's current pose moved by the "
          "remaining position error (at most {max_m:g} m) and turned by the remaining rotation (at most {max_rad:g} "
          "rad), so the TCP heads straight for the target and can push objects aside, knock them over or press into "
          "surfaces. A segment ends when the TCP is within {pos_tol:g} m and {ori_tol:g} degrees of its "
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
              'loop with text as its language instruction for n env steps (or until the episode ends). It was trained '
              'on VLABench\'s demonstrations with instructions like the task\'s own. It sees the "front" and "hand" '
              'cameras and a third camera fixed on the right of the table, and the gripper\'s pose relative to the '
              'robot\'s base and whether the gripper is closed; every {vla_exec} env steps it predicts a chunk of '
              'actions and runs the first {vla_exec}. It moves the arm and the gripper.',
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


def _front(meta):
    cam = meta["camera_poses"]["front"]
    return cam["xyz"], float(cam["fovy_deg"])


def scene(meta):
    sx, sy, sz = SHOULDER_XYZ
    m = MACRO
    motion = MOTION.format(max_m=m["MAX_STEP_M"], max_rad=m["MAX_STEP_RAD"], pos_tol=m["POS_TOL"],
                           ori_tol=m["ORI_TOL_DEG"], base=m["SEG_BASE_STEPS"], per_m=m["SEG_STEPS_PER_M"],
                           per_rad=m["SEG_STEPS_PER_RAD"], stall_m=m["STALL_MIN_PROGRESS"], stall_n=m["STALL_STEPS"],
                           stall_deg=m["STALL_MIN_PROGRESS_DEG"], contact=m["CONTACT_TOL"])
    if "camera_poses" in meta and "front" in meta["camera_poses"]:
        (cx, cy, cz), fovy = _front(meta)
        cameras = CAMERAS.format(cx=round(cx, 2), cy=round(cy, 2), cz=round(cz, 2), fovy=round(fovy, 1),
                                 hfovy=HAND_FOVY_DEG)
    else:
        cameras = CAMERAS_GENERIC.format(hfovy=HAND_FOVY_DEG)
    return SCENE.format(robot=ROBOT, sx=sx, sy=sy, sz=sz, cameras=cameras, tcp=TCP, motion=motion)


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
    for cam in cams:
        assert cam["rgb"].shape == (256, 256, 3) and str(cam["rgb"].dtype) == "uint8", cam["rgb"].shape
        assert cam["depth"].shape == (256, 256) and str(cam["depth"].dtype) == "int16", cam["depth"].shape
        assert cam["K"].shape == (3, 3) and cam["T_w2c"].shape == (3, 4), (cam["K"].shape, cam["T_w2c"].shape)
    xyz, fovy = _front(meta)
    for cam, f_deg in zip(cams, (fovy, fovy, HAND_FOVY_DEG)):
        f = 128.0 / math.tan(math.radians(f_deg) / 2)
        assert abs(cam["K"][0][0] - f) < 0.5 and abs(cam["K"][1][1] - f) < 0.5, (f_deg, cam["K"])
    for cam in cams[:2]:  # camera centre = -R^T t
        R, t = [row[:3] for row in cam["T_w2c"]], [row[3] for row in cam["T_w2c"]]
        centre = [-sum(R[i][j] * t[i] for i in range(3)) for j in range(3)]
        assert math.dist(centre, xyz) < 0.01, (centre, xyz)
    assert math.dist(meta["shoulder_xyz"], SHOULDER_XYZ) < 0.005, meta["shoulder_xyz"]


# ---- online -------------------------------------------------------------------------------------------------------
MOTIONS = ("move", "pick", "place", "push")  # the controls that move along segments (contract.MOTIONS; checked)
ONLINE = {"subject": "a robot arm at a table", "sim": "VLABench", "state": "its tool center point state"}
REFUSED_STATUSES = ("unreachable", "empty_gripper")
HYBRID_WHEN = {
    "gripper": ('after an action that ended with status "unreachable" or "empty_gripper"; after two counted actions in a '
                'row (move, pick, place and push count; gripper, hold and policy do not), each of which ended with the '
                'TCP within {max_disp} m of where it was when the action started and the distance between the fingers '
                'within {max_grip} m of what it was then; and '),
}


def stalled(at, outcome, kind, max_disp, max_grip):
    """The stall test of one counted action: the TCP within max_disp m of where it was at the action's
    start (at: obs["tcp"] then) and the finger distance within max_grip m of its start value."""
    if math.dist(at["xyz"], outcome["tcp_xyz"]) > max_disp:
        return False
    return kind != "gripper" or abs(outcome["gripper_opening_m"] - at["gripper_opening_m"]) <= max_grip

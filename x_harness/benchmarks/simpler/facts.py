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

"""SimplerEnv facts: every robot-, scene- and simulator-specific sentence that a model is told before it writes policy
code, written from this package's contract, env, primitives and perception modules: SimplerEnv's robots (WidowX 250
on the Bridge units, the Google robot on the Fractal units), its one overlay camera, its end-effector delta
controllers and its success rule (read at the last step).

The family-dependent numbers (image size, policy, chunk steps, table-top filter) are tables by robot family
("bridge", "google"); every function takes the family from the episode's meta. The module-level VLA, MIN_Z, IMAGE_HW,
ROBOT and SG_DROP are the "bridge" values. Numbers quoted from the code are in CODE_NUMBERS, so a test can compare
them with the modules. The camera's pose and focal length are quoted from the episode's meta
(env.Episode.meta()["camera_poses"]) and check_frames checks them on a set of frames. Standard library only at
import.
"""
import math

FAMILY = "bridge"      # the family of the module-level constants below; functions take meta["family"]
MACRO = {"MACRO_HOVER": 0.08, "PICK_CLOSE_STEPS": 3, "PICK_LIFT": 0.08, "PLACE_HOVER": 0.08, "PLACE_RELEASE": 0.03,
         "GRIPPER_STEPS": 3, "PUSH_LIFT": 0.06, "POS_TOL": 0.010, "ORI_TOL_DEG": 10.0, "CONTACT_TOL": 0.03,
         "STALL_STEPS": 3,
         "STALL_MIN_PROGRESS": 0.003, "STALL_MIN_PROGRESS_DEG": 1.5, "MAX_STEP_M": 0.05, "MAX_STEP_RAD": 0.25}
SEG_STEPS = {"bridge": {"base": 6, "per_m": 40, "per_rad": 8, "settle_m": 0.0},
             "google": {"base": 6, "per_m": 80, "per_rad": 16, "settle_m": 0.03}}
SETTLE = (" On this robot a segment that is not a contact segment and stops like that within {settle:g} m and "
          "{ori_tol:g} degrees of its target also ends, as reached, with status \"settled\" (carrying an object, the "
          "arm can stop a little short of its target).")
GRASP = {"bridge": (0.10, 0.90), "google": (0.10, 0.80)}
VLAS = {"bridge": "pi0 fine-tuned on BridgeData V2 (INT-ACT's juexzz/INTACT-pi0-finetune-bridge)",
        "google": "a pi0-style model trained on the RT-1 (Fractal) data (open-pi-zero's Fractal-Beta checkpoint)"}
VLA = VLAS[FAMILY]
VLA_EXEC_STEPS = {"bridge": 4, "google": 2}
FAMILY_MIN_Z = {"bridge": -0.15, "google": 0.45}
MIN_Z = FAMILY_MIN_Z[FAMILY]
MAX_MAJOR_M = 0.40
# module -> {name: the value these texts state}
CODE_NUMBERS = {"primitives": {"MACRO": MACRO, "VLA_EXEC_STEPS": VLA_EXEC_STEPS, "GRASP": GRASP, "SEG_STEPS": SEG_STEPS},
                "perception": {"FAMILY_MIN_Z": FAMILY_MIN_Z, "MAX_MAJOR_M": MAX_MAJOR_M}}
FAMILY_IMAGE_HW = {"bridge": (480, 640), "google": (512, 640)}
IMAGE_HW = FAMILY_IMAGE_HW[FAMILY]
CONTROL_HZ = {"bridge": 5, "google": 3}

SYSTEM = {"subject": "a robot arm at a table", "sim": "SimplerEnv", "state": "the robot's tool center point state"}
ACTIONS_NOUN = "arm"
DEPTH_UNKNOWN = ", which includes every pixel showing the robot itself"
SG_DROP = (f"when the median of its points is outside the position bounds of the actions or below z = {MIN_Z:g}, or "
           f"when it is longer than {MAX_MAJOR_M:.2f} m in x-y (as the table top or the sink)")


def sg_drop(meta):
    """Family-aware scene-graph background drop sentence."""
    min_z = FAMILY_MIN_Z[meta.get("family", FAMILY)]
    return (f"when the median of its points is outside the position bounds of the actions or below z = {min_z:g}, or "
            f"when it is longer than {MAX_MAJOR_M:.2f} m in x-y (as the table top or the sink)")
REFUSED_MOTIONS = "move, pick, place or push"
HOLDER = "arm"
MOTION_SYSTEM = "motion controller"
REFUSAL = "it fails at once, before the arm moves"

ROBOTS = {
    "bridge": ("The robot is a WidowX 250 arm (6 joints) with a two-finger parallel gripper, mounted at the edge of a "
               "table top (for some tasks a toy sink) in a real-world scene recreated in simulation."),
    "google": ("The robot is the Google robot (the RT-1 robot): a 7-joint arm with a two-finger gripper on a base that "
               "stays in place, in front of a counter in a real-world office kitchen recreated in simulation."),
}
ROBOT = ROBOTS[FAMILY]
SCENE = ("{robot} Positions are in the robot's base frame, in metres: its origin is at the robot's base, x points "
         "forward (toward the table), y to the robot's left and z up; the frame is fixed during the episode. The "
         "task's objects stand on the surface in front of the robot, within the position bounds of the actions; "
         "where they stand differs between episodes. {cameras} {tcp} {motion}")
CAMERAS = ('One camera, "front", {w} x {h} pixels, fixed in the scene at x = {cx:g}, y = {cy:g}, z = {cz:g} and looking '
           'at the table (focal length {fx:g} pixels). Its image is the one the policy sees: a photograph of the real '
           'scene with the simulated robot and task objects drawn over it, so the background is the real one; the '
           'depth is that of the simulated scene.')
CAMERAS_GENERIC = ('One camera, "front", {w} x {h} pixels, fixed in the scene and looking at the table (exact pose '
                   'and focal length are in obs["cameras"]["front"]["K"] and "T_w2c"). Its image is the one the '
                   'policy sees: a photograph of the real scene with the simulated robot and task objects drawn over '
                   'it, so the background is the real one; the depth is that of the simulated scene.')
ANGLE_DEF = ("R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll), where R_td points the gripper straight down with the "
             "fingers closing along y at yaw 0, so that pitch turns about the TCP's finger-closing axis and roll about "
             "its other horizontal axis")
TCP = ("The tool center point (TCP) is a point between the two fingers, near their tips. Orientations are yaw_deg, "
       f"pitch_deg and roll_deg relative to a top-down TCP: {ANGLE_DEF}; pitch_deg 90 points the gripper horizontally, "
       "toward (cos yaw, sin yaw, 0). The two fingers are alike, so yaw_deg and yaw_deg + 180 give the same grasp; a "
       "motion turns the TCP to whichever of the two is nearer its current orientation.")
MOTION = ("An env step is {dt} s ({hz} Hz), and the episode has a fixed number of env steps (its budget). The arm is "
          "driven by SimplerEnv's end-effector pose controller (inverse kinematics), with no motion planner and no "
          "collision model: each motion is a series of segments toward target TCP poses, run in closed loop, and at "
          "every env step the controller is sent the TCP's current pose moved by the remaining position error (at most "
          "{max_m:g} m) and turned by the remaining rotation (at most {max_rad:g} rad), so the TCP heads straight for "
          "the target and can push objects aside, knock them over or press into surfaces. A segment ends when the TCP "
          "is within {pos_tol:g} m and {ori_tol:g} degrees of its target. It fails when it has not ended after {base} + "
          "{per_m} * d + {per_rad} * a env steps (d and a: the distance in m and the rotation in rad from the TCP's pose "
          "when the segment starts to the target), or earlier when, over the last {stall_n} env steps, the distance to "
          "the target has shrunk by less than {stall_m:g} m and the rotation to it by less than {stall_deg:g} degrees; "
          "a contact segment (the descent of pick and of place, and push's descent and stroke) instead ends, as "
          "reached, when it stops like that within {contact:g} m of its target. Joint limits, the arm's reach and "
          "collisions keep it from some targets.{settle}")
TCP_KEYS = ('{{"xyz": [x, y, z], "yaw_deg", "pitch_deg", "roll_deg"}}, the TCP now in the frame and angles of the '
            'actions, plus "gripper_closedness" (0 fully open to 1 fully closed, from the fingers\' joint positions), '
            '"holding" (true when the closedness is {grasp_min:g} to {grasp_max:g}: the fingers stopped by something '
            'between them, the test of pick\'s "grasp_verified") and "gripper_command" (the last gripper command sent, '
            'from -1 to 1).')
ANGLE_KEYS = '"yaw_deg"?, "pitch_deg"?, "roll_deg"?'
POLICY_SEES = {
    "bridge": "the \"front\" camera's image, the gripper's pose relative to the robot's base and its opening",
    "google": "the \"front\" camera's image, the gripper's pose relative to the robot's base and its opening",
}
POLICY_DATA = {"bridge": "BridgeData V2's real WidowX demonstrations",
               "google": "the RT-1 robot's real demonstrations (the Fractal data)"}
CONTROL_LINES = {
    "move": '- {{"control": "move", "xyz": [x, y, z], {angles}, "gripper"?}}: moves the TCP to xyz in one segment. '
            '"gripper" (from -1 closed to +1 open) is the gripper command held during the motion; left out, the current '
            'command stays.',
    "pick": '- {{"control": "pick", "xyz": [x, y, z], {angles}}}: a grasp macro. It moves to {hover:g} m above xyz while '
            'opening the gripper, descends to xyz (a contact segment), closes the gripper over {close_steps} env steps '
            'and lifts to {lift:g} m above xyz. outcome "grasp_verified" is true when the gripper closedness then is '
            '{grasp_min:g} to {grasp_max:g} (something is between the fingers).',
    "place": '- {{"control": "place", "xyz": [x, y, z], {angles}}}: a release macro. It moves to {place_hover:g} m above '
             'xyz, descends to {release:g} m above xyz (a contact segment), opens the gripper over {grip_steps} env '
             'steps and rises back to {place_hover:g} m above xyz. When the gripper closedness is not {grasp_min:g} to '
             '{grasp_max:g} at the start (nothing held), nothing moves: the status is "empty_gripper" and the arm holds '
             'still for 1 env step.',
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
              'on {data} with instructions like the task\'s own. It sees {sees}; every {vla_exec} env steps it predicts '
              'a chunk of actions and runs the first {vla_exec}. It moves the arm and the gripper.',
    "done": '- {{"control": "done"}}: holds the arm and gripper still until the episode\'s budget is used up. SimplerEnv '
            'judges success once, at the episode\'s last env step, from the scene as it is then (an object held in the '
            'air or knocked away after the goal was met counts as a failure); an episode always runs to its budget.',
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
                '"quat": [w, x, y, z] (the commanded TCP orientation in the frame of the actions), "contact" (true for a '
                'contact segment), "cap" (its step limit), "status" ("reached", "contact" when a contact segment ended '
                'on contact, "settled" when it stopped near its target where the motion facts allow that, '
                '"stalled" or "step cap" when it failed), "steps", "error_m" and "error_deg" (the distance and '
                'rotation to its target when it ended)}, {"kind": "grip", "gripper", "status", "steps"}, {"kind": '
                '"hold", "status", "steps"} or {"kind": "policy", "instruction", "status", "steps", "vla_calls"}; a '
                'refused motion has the one segment {"kind": "osc", "status": "refused", "steps": 0}.\n'
                '- "gripper_command" (the gripper command now) and "gripper_closedness" (0 open to 1 closed, after the '
                'action); after pick also "grasp_verified", after place "gripper_closedness_before", after policy '
                '"vla_calls" (the times the policy predicted a chunk).')


def kind_of(robot):
    return "gripper"


def _front(meta):
    cam = meta["camera_poses"]["front"]
    return cam["xyz"], float(cam["fx"])


def scene(meta):
    family = meta.get("family", FAMILY)
    m, seg = MACRO, SEG_STEPS[family]
    hz = CONTROL_HZ[family]
    motion = MOTION.format(dt=round(1.0 / hz, 3), hz=hz, max_m=m["MAX_STEP_M"], max_rad=m["MAX_STEP_RAD"],
                           pos_tol=m["POS_TOL"], ori_tol=m["ORI_TOL_DEG"], base=seg["base"],
                           per_m=seg["per_m"], per_rad=seg["per_rad"], stall_m=m["STALL_MIN_PROGRESS"],
                           stall_n=m["STALL_STEPS"], stall_deg=m["STALL_MIN_PROGRESS_DEG"], contact=m["CONTACT_TOL"],
                           settle=SETTLE.format(settle=seg["settle_m"], ori_tol=m["ORI_TOL_DEG"]) if seg["settle_m"] else "")
    h, w = FAMILY_IMAGE_HW[family]
    if "camera_poses" in meta and "front" in meta["camera_poses"]:
        (cx, cy, cz), fx = _front(meta)
        cameras = CAMERAS.format(w=w, h=h, cx=round(cx, 2), cy=round(cy, 2), cz=round(cz, 2), fx=round(fx, 1))
    else:
        cameras = CAMERAS_GENERIC.format(w=w, h=h)
    return SCENE.format(robot=ROBOTS[family], cameras=cameras, tcp=TCP, motion=motion)


def _numbers(family):
    from . import contract as C
    lo, hi = GRASP[family]
    return dict(angles=ANGLE_KEYS, hover=MACRO["MACRO_HOVER"], close_steps=MACRO["PICK_CLOSE_STEPS"],
                lift=MACRO["PICK_LIFT"], place_hover=MACRO["PLACE_HOVER"], release=MACRO["PLACE_RELEASE"],
                grip_steps=MACRO["GRIPPER_STEPS"], push_lift=MACRO["PUSH_LIFT"], grasp_min=lo, grasp_max=hi,
                max_hold=C.MAX_HOLD_STEPS, max_chars=C.POLICY_INSTRUCTION_MAX_CHARS, max_policy=C.MAX_POLICY_STEPS,
                vla=VLAS[family], data=POLICY_DATA[family], sees=POLICY_SEES[family],
                vla_exec=VLA_EXEC_STEPS[family])


def control_lines(meta):
    from . import contract as C
    family = meta.get("family", FAMILY)
    return [CONTROL_LINES[c].format(**_numbers(family)) for c in C.CONTROLS[meta["robot"]]]


def bounds(meta):
    from . import contract as C
    (x0, x1), (y0, y1), (z0, z1) = C.FAMILY_BOUNDS[meta.get("family", FAMILY)]
    return BOUNDS.format(x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)


def camera_keys(meta):
    return '{"front": ...}'


def tcp_keys(meta):
    lo, hi = GRASP[meta.get("family", FAMILY)]
    return TCP_KEYS.format(grasp_min=lo, grasp_max=hi)


def outcome(meta):
    return OUTCOME_TEXT


def frame_views(meta):
    """The request's images: run 1 "front", run 2 "front"."""
    return [(1, "front"), (2, "front")]


def check_frames(meta, cams):
    """What the request states about the camera, on the frames of frame_views."""
    assert list(meta["cameras"]) == ["front"], meta["cameras"]
    h, w = FAMILY_IMAGE_HW[meta["family"]]
    assert meta["camera_poses"]["front"]["hw"] == [h, w], meta["camera_poses"]
    for cam in cams:
        assert cam["rgb"].shape == (h, w, 3) and str(cam["rgb"].dtype) == "uint8", cam["rgb"].shape
        assert cam["depth"].shape == (h, w) and str(cam["depth"].dtype) == "int16", cam["depth"].shape
        assert cam["K"].shape == (3, 3) and cam["T_w2c"].shape == (3, 4), (cam["K"].shape, cam["T_w2c"].shape)
    xyz, fx = _front(meta)
    for cam in cams:
        assert abs(cam["K"][0][0] - fx) < 0.5, (fx, cam["K"])
        R, t = [row[:3] for row in cam["T_w2c"]], [row[3] for row in cam["T_w2c"]]
        centre = [-sum(R[i][j] * t[i] for i in range(3)) for j in range(3)]   # camera centre = -R^T t
        assert math.dist(centre, xyz) < 0.01, (centre, xyz)


# ---- online -------------------------------------------------------------------------------------------------------
MOTIONS = ("move", "pick", "place", "push")  # the controls that move along segments (contract.MOTIONS; checked)
ONLINE = {"subject": "a robot arm at a table", "sim": "SimplerEnv", "state": "its tool center point state"}
REFUSED_STATUSES = ("unreachable", "empty_gripper")
HYBRID_WHEN = {
    "gripper": ('after an action that ended with status "unreachable" or "empty_gripper"; after two counted actions in a '
                'row (move, pick, place and push count; gripper, hold and policy do not), each of which ended with the '
                'TCP within {max_disp} m of where it was when the action started and the gripper closedness within '
                '{max_grip} of what it was then; and '),
}


def stalled(at, outcome, kind, max_disp, max_grip):
    """The stall test of one counted action: the TCP within max_disp m of where it was at the action's
    start (at: obs["tcp"] then) and the gripper closedness within max_grip of its start value."""
    if math.dist(at["xyz"], outcome["tcp_xyz"]) > max_disp:
        return False
    return kind != "gripper" or abs(outcome["gripper_closedness"] - at["gripper_closedness"]) <= max_grip

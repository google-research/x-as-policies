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

"""RoboTwin 2.0 facts: every robot-, scene- and simulator-specific sentence of the request, system and online texts
(design section 2), written from tracks/rt/sim/{contract,env,primitives,perception}.py. The generic texts are E7-A's
(scripts/e8/e8agent/texts.py, scripts/e8/e8online/texts.py); these sentences follow the rc facts' wording where the
code does the same thing and state the rt code where it differs (two arms named in every arm action, move_both,
CuRobo paths, one env step = one RoboTwin take_action call).

Numbers quoted from the code are in CODE_NUMBERS, which check_track.py compares with the modules; camera and arm base
positions (measured 2026-10-08 on dev seed 900000 of stack_blocks_three, evaluation run) are checked by check_frames on
every request's frames. Standard library only at import (the online texts and the analyses import it on the login node).
"""
import math

MACRO = {"MACRO_HOVER": 0.10, "PICK_CLOSE_STEPS": 8, "PICK_LIFT": 0.10, "PLACE_HOVER": 0.10, "PLACE_RELEASE": 0.03,
         "GRIPPER_STEPS": 8, "PUSH_LIFT": 0.08, "GRASP_MIN": 0.004, "GRASP_MAX": 0.080, "POS_TOL": 0.015}
VLA = "pi0.5 fine-tuned for RoboTwin (SidneyXie/pi05_robotwin)"
VLA_EXEC_STEPS = 50
FRAME_DT = 15 / 250.0
HOLD_STEP_S = 0.2  # RoboTwin take_action: an arm whose joint targets do not change runs 50 physics steps of 1/250 s
TABLE_X, TABLE_Y, MIN_Z, MAX_MAJOR_M = 0.60, (-0.45, 0.40), 0.62, 0.45
# module -> {name: the value these texts state}; check_track.py check_contract imports sim.<module> and compares
CODE_NUMBERS = {"primitives": {"MACRO": MACRO, "VLA_EXEC_STEPS": VLA_EXEC_STEPS, "FRAME_DT": FRAME_DT},
                "perception": {"TABLE_X": TABLE_X, "TABLE_Y": TABLE_Y, "MIN_Z": MIN_Z, "MAX_MAJOR_M": MAX_MAJOR_M,
                               "MIN_VALID_FRAC": 0.5}}
ARM_BASE_XYZ = {"left": (-0.297, -0.4195, 0.84), "right": (0.3063, -0.4185, 0.839)}  # env.meta()["arm_base_xyz"]
HEAD_CAMERA_XYZ = (-0.032, -0.45, 1.35)  # head_camera: centre -R^T t of its T_w2c
HEAD_CAMERA_AXIS = (0.0, 0.6, -0.8)      # its viewing axis (row 3 of R): forward and 53 degrees down
CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
FOVY_DEG = 37.0                          # all three: K = [[358.64, 0, 160], [0, 358.64, 120], [0, 0, 1]]
WALL_Y = 0.40

SYSTEM = {"subject": "a two-arm robot at a table", "sim": "RoboTwin 2.0",
          "state": "the tool center point state of both arms"}
ACTIONS_NOUN = "robot"
IMAGE_HW = (240, 320)
DEPTH_UNKNOWN = ", which includes every pixel showing the robot itself"
SG_DROP = (f"when the median of its points is outside the table area (|x| <= {TABLE_X:g} and {TABLE_Y[0]:g} <= y <= "
           f"{TABLE_Y[1]:g}) or below z = {MIN_Z:g}, or when it is longer than {MAX_MAJOR_M:.2f} m in x-y (as the "
           f"table)")
REFUSED_MOTIONS = "move, pick, place, push or move_both"
HOLDER = "robot"
MOTION_SYSTEM = "motion planner"
REFUSAL = "it fails at once, before any arm moves"

ROBOT = ("The robot is an AgileX two-arm robot (aloha-agilex): two 6-joint arms, \"left\" and \"right\", each with a "
         "two-finger parallel gripper (about 0.09 m between the fingers when fully open), on a fixed base at the near "
         "side of a table.")
SCENE = ("{robot} The world frame is in metres and fixed: its origin is on the floor below the centre of the table, x "
         "points to the robot's right (from the left arm toward the right arm), y forward (away from the robot, across "
         "the table) and z up. The table top is at z = {table_z:.2f}, and a wall stands behind the table at y = "
         "{wall_y:.2f}. The arms' bases (their first joints) are at x = {lx:.2f}, y = {ly:.2f}, z = {lz:.2f} (left) and "
         "x = {rx:.2f}, y = {ry:.2f}, z = {rz:.2f} (right). The objects on the table, and where they are, differ between "
         "episodes. {cameras} {tcp} {motion}")
CAMERAS = ('Three cameras, each 240 x 320 pixels (rows x columns) with a {fovy:g} degree vertical field of view: "head" '
           'is fixed above the robot, midway between the arms, at x = {cx:.2f}, y = {cy:.2f}, z = {cz:.2f}, and looks '
           'forward over the table, tilted {tilt:.0f} degrees down; "left_wrist" and "right_wrist" ride on the wrists '
           'of the left and right arm and move with them.')
ANGLE_DEF = ("R = Rz(yaw) * R_ref * Ry(pitch) * Rx(roll), where R_ref points the gripper straight down with the "
             "fingers closing along world x at yaw 0, so that pitch turns about the TCP's finger-closing axis and "
             "roll about its other horizontal axis")
TCP = ("Each arm's tool center point (TCP) is a point between its two fingers, near their tips. Orientations are "
       f"yaw_deg, pitch_deg and roll_deg relative to a top-down TCP, the same for both arms: {ANGLE_DEF}; pitch_deg 90 "
       "points the gripper horizontally, toward (-sin yaw, cos yaw, 0), so at yaw 0 forward, away from the robot.")
MOTION = ("Each arm's motions are planned with RoboTwin's CuRobo motion planner, whose world model is one box that "
          "RoboTwin places near the table top in place of the table: the planner knows nothing about the objects, the "
          "real table or the other arm, so a path need not be a straight line and can push objects aside, knock them "
          "over, press into the table or run into the other arm. A planned joint path is sent as joint targets {dt:g} "
          "s apart along it, one per env step, while an arm without a path holds its joint targets; the {hz:g} env "
          "steps per second are this spacing, RoboTwin's demonstration frame rate. An env step is one RoboTwin "
          "take_action call, which moves each arm to its new joint targets on a time-optimal trajectory and each "
          "gripper linearly to its command; an arm whose joint targets do not change still runs {hold_s:g} s, so a "
          "step in which an arm holds still lasts at least {hold_s:g} s of simulated time. A planned segment counts as "
          "reached when, after its last joint target, the TCP is within {pos_tol:g} m of its target position (the "
          "orientation is not checked); a contact segment (the descent of pick and of place, and push's descent and "
          "stroke) that ends farther off counts as \"contact\" (the fingers met something), and any other segment "
          "that ends farther off fails, as does a segment for which the planner finds no path. Joint limits, the "
          "arms' reach and collisions keep them from some targets.")
TCP_KEYS = ('{{"left": ..., "right": ...}}, one dict per arm: {{"xyz": [x, y, z], "yaw_deg", "pitch_deg", '
            '"roll_deg"}}, that arm\'s TCP now in the frame and angles of the actions, plus "gripper_opening_m" (the '
            'distance between its fingers), "holding" (true when that distance is {grasp_min:g} to {grasp_max:g} m, the '
            'test of pick\'s "grasp_verified") and "gripper_command" (the last gripper command sent to that arm, from -1 '
            'to 1).')
ANGLE_KEYS = '"yaw_deg"?, "pitch_deg"?, "roll_deg"?'
CONTROL_LINES = {
    "move": '- {{"control": "move", "arm": a, "xyz": [x, y, z], {angles}, "gripper"?}} where a is "left" or "right": '
            'moves arm a\'s TCP to xyz in one planned segment while the other arm holds still. "gripper" (from -1 '
            'closed to +1 open) is arm a\'s gripper command during the motion; left out, the current command stays.',
    "pick": '- {{"control": "pick", "arm": a, "xyz": [x, y, z], {angles}}}: a grasp macro with arm a. It moves to '
            '{hover:g} m above xyz while opening the gripper, descends to xyz (a contact segment), closes the gripper '
            'over {close_steps} env steps and lifts to {lift:g} m above xyz. outcome "grasp_verified" is true when the '
            'fingers then end {grasp_min:g} to {grasp_max:g} m apart (something is between them).',
    "place": '- {{"control": "place", "arm": a, "xyz": [x, y, z], {angles}}}: a release macro with arm a. It moves to '
             '{place_hover:g} m above xyz, descends to {release:g} m above xyz (a contact segment), opens the gripper '
             'over {grip_steps} env steps and rises back to {place_hover:g} m above xyz. When arm a\'s fingers are not '
             '{grasp_min:g} to {grasp_max:g} m apart at the start (nothing held), nothing moves: the status is '
             '"empty_gripper" and the robot holds still for 1 env step.',
    "push": '- {{"control": "push", "arm": a, "xyz": [x0, y0, z0], "xyz_end": [x1, y1, z1], {angles}, "gripper"?}}: '
            'moves arm a\'s TCP to {hover:g} m above xyz, descends to xyz, moves to (x1, y1, z0) at the same height (z1 '
            'is not used; the descent and this stroke are contact segments) and rises {push_lift:g} m. "gripper" as '
            'for move.',
    "gripper": '- {{"control": "gripper", "arm": a, "value": g}}: sends arm a\'s gripper command g (from -1 closed to +1 '
               'open) for {grip_steps} env steps with both arms held still.',
    "move_both": '- {{"control": "move_both", "left": {{"xyz": [x, y, z], {angles}, "gripper"?}}, "right": {{the same '
                 'keys}}}}: moves both TCPs at once, each to its xyz in one planned segment: both paths are planned '
                 'first, then both arms follow them together, and the arm with the shorter path holds still at its '
                 'end until the other one arrives. The angles and "gripper" are as for move, for each arm.',
    "hold": '- {{"control": "hold", "steps": n}} with an int n from 1 to {max_hold}: holds both arms and grippers still '
            'for n env steps.',
    "policy": '- {{"control": "policy", "instruction": text, "steps": n}} with a string text of 1 to {max_chars} '
              'characters and an int n from 1 to {max_policy}: runs a vision-language-action policy, {vla}, in closed '
              'loop with text as its language instruction for n env steps (or until the episode ends). It sees the '
              '"head", "left_wrist" and "right_wrist" cameras and both arms\' current joint targets and gripper '
              'commands; it predicts a chunk of {vla_exec} actions (joint targets for both arms and both grippers, one '
              'per env step) and runs all of them before it predicts the next chunk, and each policy action starts '
              'with a new chunk. It moves both arms and both grippers.',
    "done": '- {{"control": "done"}}: ends the episode at once; it then counts as a failure (an episode that succeeds '
            'has already ended by itself).',
}
BOUNDS = ("Positions are [x, y, z] lists of 3 numbers in metres, within x in [{x0:g}, {x1:g}], y in [{y0:g}, {y1:g}] "
          "and z in [{z0:g}, {z1:g}]. Angles are within yaw_deg [-360, 360], pitch_deg [-180, 180] and roll_deg [-180, "
          "180]; an angle left out counts as 0 when another one is given, and with all three left out the motion keeps "
          "the arm's current TCP orientation (for move_both, each arm's own). When a segment of an action fails, the "
          "action stops there with status \"unreachable\": the rest of it is not run, and if no arm had moved yet the "
          "robot holds still for 1 env step so the episode advances. A move_both moves neither arm and changes neither "
          "gripper command when the planner finds no path for one of them.")
OUTCOME_TEXT = ('- "action": the action as it was run, after the checks (numbers as floats); "note"; "control"; for an '
                'action of one arm, "arm".\n'
                '- "status": "reached" when the action ran to its end; "unreachable" or "empty_gripper" as described '
                'above.\n'
                '- "steps": the env steps the action ran; "env_step": the env step after it.\n'
                '- After the action, "tcp": {"left": {"xyz", "gripper_opening_m"}, "right": {...}}, each arm\'s TCP '
                'position and finger distance; for an action of one arm also "tcp_xyz" and "gripper_opening_m", that '
                'arm\'s. "tcp_error_m": {"left": d, "right": d}, with d the distance from that arm\'s TCP to its final '
                'commanded position, for each arm the action commanded (for move and move_both the target, for pick the '
                'lift point, for place and push the final rise; absent after gripper, hold, policy, an empty-gripper '
                'place and a motion refused before it is planned).\n'
                '- "segments": the parts of the action in order, as far as they ran: {"kind": "plan", "contact" (true '
                'for a contact segment), "arms" (for each arm the segment planned, "left" or "right": {"goal": [x, y, '
                'z], "quat": [w, x, y, z] (the commanded TCP orientation in the world frame), "plan" ("Success" or '
                '"Fail"), "error_m" (the distance from the TCP to the goal when the segment ended)}), "status" '
                '("reached"; "contact" when a contact segment ended farther off; "off target" when another segment '
                'did; "plan failed"), "steps"}, {"kind": "grip", "arm", '
                '"gripper", "status", "steps"}, {"kind": "hold", "status", "steps"} or {"kind": "policy", '
                '"instruction", "status", "steps", "vla_calls"}; a motion refused before it is planned has the one '
                'segment {"kind": "plan", "status": "refused", "steps": 0}.\n'
                '- "gripper_command": {"left": g, "right": g}, the gripper commands now; after pick also '
                '"grasp_verified", after place "gripper_opening_before_m" (the finger distance at its start), after '
                'policy "vla_calls" (the times the policy predicted a chunk).')


def kind_of(robot):
    return "two_arm"


def scene(meta):
    (lx, ly, lz), (rx, ry, rz) = ARM_BASE_XYZ["left"], ARM_BASE_XYZ["right"]
    cx, cy, cz = HEAD_CAMERA_XYZ
    tilt = math.degrees(math.atan2(-HEAD_CAMERA_AXIS[2], math.hypot(HEAD_CAMERA_AXIS[0], HEAD_CAMERA_AXIS[1])))
    motion = MOTION.format(dt=FRAME_DT, hz=1.0 / FRAME_DT, hold_s=HOLD_STEP_S, pos_tol=MACRO["POS_TOL"])
    return SCENE.format(robot=ROBOT, table_z=float(meta["table_top_z"]), wall_y=WALL_Y, lx=lx, ly=ly, lz=lz, rx=rx,
                        ry=ry, rz=rz, cameras=CAMERAS.format(fovy=FOVY_DEG, cx=cx, cy=cy, cz=cz, tilt=tilt), tcp=TCP,
                        motion=motion)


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
    return '{"head": ..., "left_wrist": ..., "right_wrist": ...}'


def tcp_keys(meta):
    return TCP_KEYS.format(grasp_min=MACRO["GRASP_MIN"], grasp_max=MACRO["GRASP_MAX"])


def outcome(meta):
    return OUTCOME_TEXT


def frame_views(meta):
    """The request's images: run 1 "head", run 2 "head", run 1 "left_wrist", run 1 "right_wrist"."""
    return [(1, "head"), (2, "head"), (1, "left_wrist"), (1, "right_wrist")]


def check_frames(meta, cams):
    """What the request states about the cameras and the arm bases, on the frames of frame_views."""
    assert tuple(meta["cameras"]) == CAMERA_NAMES, meta["cameras"]
    f = IMAGE_HW[0] / 2 / math.tan(math.radians(FOVY_DEG) / 2)
    for cam in cams:
        assert cam["rgb"].shape == IMAGE_HW + (3,) and str(cam["rgb"].dtype) == "uint8", cam["rgb"].shape
        assert cam["depth"].shape == IMAGE_HW and str(cam["depth"].dtype) == "int16", cam["depth"].shape
        assert cam["K"].shape == (3, 3) and cam["T_w2c"].shape == (3, 4), (cam["K"].shape, cam["T_w2c"].shape)
        K = cam["K"]
        assert abs(K[0][0] - f) < 0.5 and abs(K[1][1] - f) < 0.5, K
        assert abs(K[0][2] - IMAGE_HW[1] / 2) < 0.5 and abs(K[1][2] - IMAGE_HW[0] / 2) < 0.5, K
    for cam in cams[:2]:  # the head camera: centre = -R^T t, viewing axis = row 3 of R
        R, t = [row[:3] for row in cam["T_w2c"]], [row[3] for row in cam["T_w2c"]]
        centre = [-sum(R[i][j] * t[i] for i in range(3)) for j in range(3)]
        assert math.dist(centre, HEAD_CAMERA_XYZ) < 0.01, centre
        assert math.dist(R[2], HEAD_CAMERA_AXIS) < 0.01, R[2]
    for arm, xyz in ARM_BASE_XYZ.items():
        assert math.dist(meta["arm_base_xyz"][arm], xyz) < 0.005, (arm, meta["arm_base_xyz"])
    assert list(meta["image_hw"]) == list(IMAGE_HW), meta["image_hw"]


# ---- online -------------------------------------------------------------------------------------------------------
MOTIONS = ("move", "pick", "place", "push", "move_both")  # the controls that plan a path (contract.MOTIONS; checked)
ONLINE = {"subject": "a two-arm robot at a table", "sim": "RoboTwin 2.0", "state": "the tool center point state of both arms"}
REFUSED_STATUSES = ("unreachable", "empty_gripper")
HYBRID_WHEN = {
    "two_arm": ('after an action that ended with status "unreachable" or "empty_gripper"; after two counted actions in a '
                'row (move, pick, place, push and move_both count; gripper, hold and policy do not), each of which ended '
                'with both TCPs within {max_disp} m of where they were when the action started and both distances '
                'between the fingers within {max_grip} m of what they were then; and '),
}


def stalled(at, outcome, kind, max_disp, max_grip):
    """Hybrid's stall test of one counted action, for both arms: each TCP within max_disp m of where it was at the
    action's start (at: obs["tcp"] then) and each finger distance within max_grip m of its start value."""
    for arm in ("left", "right"):
        now = outcome["tcp"][arm]
        if math.dist(at[arm]["xyz"], now["xyz"]) > max_disp:
            return False
        if abs(now["gripper_opening_m"] - at[arm]["gripper_opening_m"]) > max_grip:
            return False
    return True


# ---- the ReKep block (texts.R_BLOCKS["rekep"] for the two arms; rekep.py is its interpreter) ----------------------
R_BLOCK_REKEP = """Program structure ({cell}). You write program.py, which defines a list of stages STAGES and a class Program; the fixed interpreter.py below runs the stages, each motion stage toward 3D points it computes from keypoints.
- Program.update_keypoints(ctx) returns a dict {{<name>: [x, y, z], ...}} of points in metres, in the frame of the actions, such as an object's grasp point or a spot above a container, worked out from ctx and the program's own memory. interpreter.py calls it once at the start of every get_action; it may update self attributes.
- STAGES = [<stage>, ...] is a literal list of dicts: no names, calls or expressions in it. In the methods below, tcp is obs["tcp"] with each arm's "xyz" as an array, and kp is the keypoint dict with arrays as values; each call gets its own copies. A stage has:
  - "name", a distinct string, and "mode", one of this robot's controls {modes};
  - "done", naming a predicate done(tcp, kp); "actions", an int >= 1; "on_timeout", a stage name; optionally "fail", naming a predicate fail(tcp, kp), together with "on_fail", a stage name;
  - for move, pick, place, push and gripper: "arm", "left" or "right";
  - for move, pick and place: exactly one of "target", naming a method target(tcp, kp) that returns the stage's point [x, y, z], and "cost", naming a method cost(p, kp) that returns a float for a candidate point p. For a cost stage interpreter.py takes the candidate with the lowest cost, first on grids of 7 x 7 x 7 points 0.03 m apart (x and y from -0.09 to +0.09 m, z from 0 to +0.18 m) around the TCP of the stage's arm and around each keypoint, then on a grid 0.01 m apart (-0.03 to +0.03 m on each axis) around the best of those; NaN counts as infinite. These stages may also have "yaw_deg", "pitch_deg" and "roll_deg", and a move stage "gripper";
  - for push: "target" and "target_end", naming methods target(tcp, kp) and target_end(tcp, kp) that return the start and end points, and optionally the angles and "gripper";
  - for move_both: "left" and "right", each a dict with "target", naming a method target(tcp, kp) that returns that arm's point, and optionally the angles and "gripper";
  - for gripper: "value", from -1 closed to +1 open; for hold: "steps", an int from 1 to 100{policy_stage}.
  Every point, a target's or a candidate, is clipped into the position bounds of the actions. interpreter.py returns the action of the stage's mode, as described under Actions above, with the stage's "arm", the point rounded to 4 decimals as "xyz" (and the end point as "xyz_end"), plus the stage's angles, "gripper", "value" or "steps"{policy_keys}; for move_both, a "left" and a "right" dict, each with that arm's point as "xyz" and its angles and "gripper".
- Each get_action: after update_keypoints, interpreter.py moves past every stage whose done holds, in order (after the last stage it returns {idle} until the episode ends). Then, in the current stage, if fail holds it moves to on_fail, or else, if the stage has returned actions actions since it was entered, to on_timeout, and again moves past the stages whose done holds; there is at most one fail or timeout move per action. Entering a stage, the same one included, starts its count again. Then it returns the current stage's action, with the note "{cell} stage <name>".
{ctx}
- Program must define start(instruction, ctx) and update_keypoints(ctx), which cannot be named in STAGES. The target, target_end, cost, done and fail methods are predicates. {predicates}
- STAGES is bound once, at module level, and nothing else in program.py refers to it (interpreter.py reads it).
{static}
{interpreter}"""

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

"""VLABench motion primitives and the policy control (the action half of the tool layer).

Built on VLABench's joint-position Franka. Each action is a list of segments run one env step (0.1 s, 10 Hz) at a time, each step computed from the state
the robot has then (closed loop):
  - "osc": a TCP pose in the action frame (VLABench's world frame, env.py). Every step takes the remaining position
    error (capped at MACRO["MAX_STEP_M"]) and the remaining rotation as an axis-angle (capped at MACRO["MAX_STEP_RAD"]),
    adds them to the TCP's current pose, and sends the arm the joint positions that inverse kinematics
    (VLABench's robot.get_qpos_from_ee_pos, dm_control qpos_from_site_pose on the end_effector site) gives for that
    pose (env.Episode.arm_row). No planner and no collision model: the arm moves straight at the goal and can push
    objects aside or press into surfaces. Reached / unreachable / contact as in the other adapters, with the step cap
    SEG_BASE_STEPS + SEG_STEPS_PER_M * distance + SEG_STEPS_PER_RAD * angle and the stall test over STALL_STEPS steps.
  - "grip": hold the arm (its last joint target) and send one gripper command for n steps (+1 open, -1 closed; each
    finger's position target is 0.04 m * (g + 1) / 2).
  - "hold": the last joint target for n steps, the gripper command kept.
  - "policy": the base policy (VLAClient, an HTTP server) in closed loop for n env steps; each of its
    actions (end-effector position and euler angles relative to the robot base, gripper) becomes a row as VLABench's
    own evaluator makes it (env.Episode.vla_row).
Rows are the 9-D VLABench Franka actions: 7 arm joint positions and 2 finger positions.

Orientation: yaw_deg / pitch_deg / roll_deg relative to the top-down TCP, R = Rz(yaw) * R_td *
Ry(pitch) * Rx(roll), R_td = 180 deg about the world x. The TCP is 0.010 m beyond VLABench's end_effector site along
its approach axis (between the finger tips); the site's z axis is the approach direction and its y axis the
finger-closing axis, so SITE_TO_TCP is the identity. All three angles None keeps the current orientation.

Macro numbers (MACRO) are our choices for VLABench's table-top objects at 10 Hz.
"""
import json
import math
import os
import time
import urllib.error
import urllib.request

import numpy as np

MACRO = {
    "MACRO_HOVER": 0.10,        # pick / push: approach height above the target
    "PICK_CLOSE_STEPS": 5,      # env steps of the closing gripper command in pick
    "PICK_LIFT": 0.12,          # pick: lift above the target after closing
    "PLACE_HOVER": 0.12,        # place: approach and retreat height above the target
    "PLACE_RELEASE": 0.04,      # place: release height above the target
    "GRIPPER_STEPS": 4,         # env steps of a gripper control and of place's opening
    "PUSH_LIFT": 0.10,          # push: rise at the end of the stroke
    "GRASP_MIN": 0.005,         # holding: finger distance (m) at least this ...
    "GRASP_MAX": 0.075,         # ... and at most this (fully open is 0.08, closed on nothing about 0.003)
    "POS_TOL": 0.010,           # osc segment reached: position error (m) ...
    "ORI_TOL_DEG": 5.0,         # ... and orientation error (deg)
    "CONTACT_TOL": 0.03,        # contact segment: stalled within this (m) of its goal counts as reached
    "SEG_BASE_STEPS": 8,        # osc segment step cap = SEG_BASE_STEPS
    "SEG_STEPS_PER_M": 30,      #   + SEG_STEPS_PER_M * distance (m)
    "SEG_STEPS_PER_RAD": 10,    #   + SEG_STEPS_PER_RAD * angle (rad)
    "STALL_STEPS": 4,           # stalled: over the last STALL_STEPS steps the position error has not shrunk by
    "STALL_MIN_PROGRESS": 0.002,  # this many m and the orientation error not by
    "STALL_MIN_PROGRESS_DEG": 1.0,  # this many degrees
    "MAX_STEP_M": 0.05,         # per-step position command cap
    "MAX_STEP_RAD": 0.3,        # per-step rotation command cap
}
GRASP_MIN, GRASP_MAX = MACRO["GRASP_MIN"], MACRO["GRASP_MAX"]
ARM_DIMS, FINGER_DIMS = slice(0, 7), slice(7, 9)
ACTION_DIM = 9
FINGER_OPEN_M = 0.04       # each finger joint's range is [0, 0.04]
TCP_OFFSET_M = 0.010       # TCP = end_effector site + TCP_OFFSET_M along the site's z (approach) axis
CONTACT_CONTROLS = ("pick", "place", "push")

# TCP frame = site frame (site z: approach, site y: finger-closing), measured on VLABench's Franka
SITE_TO_TCP = np.eye(3)
TOP_DOWN_WXYZ = (0.0, 1.0, 0.0, 0.0)

# VLA (VLABench/pi05-primitive-10task, pi0-primitive-10task, openpi): state = end-effector position relative to the
# robot base, its euler angles, the open flag (7); action = the same 7 (absolute), as VLABench's evaluator feeds them.
VLA_ACTION_DIM = 7
VLA_EXEC_STEPS = 5         # actions of each chunk run before the VLA is queried again (our choice)
VLA_TIMEOUT_S = 60.0


def axis_angle_mat(v):
    """Rotation matrix of an axis-angle vector."""
    v = np.asarray(v, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    axis = v / angle
    half = angle / 2
    return quat_to_mat((math.cos(half), *(axis * math.sin(half))))


def finger_target(grip):
    """Each finger's position target for gripper command grip (+1 open, -1 closed)."""
    return FINGER_OPEN_M * (float(np.clip(grip, -1.0, 1.0)) + 1.0) / 2.0


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def quat_to_mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(m):
    m = np.asarray(m, dtype=np.float64)
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    q = np.asarray(q) / np.linalg.norm(q)
    return tuple(float(v) for v in (q if q[0] >= 0 else -q))


def _axis_quat(axis, deg):
    half = math.radians(float(deg)) / 2
    v = [0.0, 0.0, 0.0]
    v["xyz".index(axis)] = math.sin(half)
    return (math.cos(half), *v)


def tcp_quat(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """wxyz of R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll)."""
    q = quat_mul(_axis_quat("z", yaw_deg), TOP_DOWN_WXYZ)
    q = quat_mul(q, _axis_quat("y", pitch_deg))
    return quat_mul(q, _axis_quat("x", roll_deg))


def tcp_angles(q):
    """(yaw_deg, pitch_deg, roll_deg) with tcp_quat(*angles) == q (up to sign)."""
    a = quat_to_mat(q) @ quat_to_mat(TOP_DOWN_WXYZ).T
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, a[2, 0]))))
    if math.hypot(a[0, 0], a[1, 0]) < 1e-6:  # pitch +-90 (horizontal approach): yaw and roll coincide; roll = 0
        return math.degrees(math.atan2(-a[0, 1], a[1, 1])), pitch, 0.0
    yaw = math.degrees(math.atan2(a[1, 0], a[0, 0]))
    roll = math.degrees(math.atan2(a[2, 1], a[2, 2]))
    return yaw, pitch, roll


def rotvec(R):
    """Axis-angle vector of a rotation matrix."""
    R = np.asarray(R, dtype=np.float64)
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    angle = math.acos(c)
    if angle < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)
    if s < 1e-9:  # angle near pi: axis from the symmetric part
        w, vecs = np.linalg.eigh((R + R.T) / 2.0)
        axis = vecs[:, int(np.argmax(w))]
        return axis * angle
    return v / s * angle


def gripper_opening(finger_qpos):
    """Distance between the fingers in metres: the two finger joints (each 0 to 0.04)."""
    q = [float(v) for v in finger_qpos]
    return float(abs(q[0]) + abs(q[1])) if len(q) >= 2 else 0.0


def is_grasping(opening):
    return GRASP_MIN <= float(opening) <= GRASP_MAX


class VLAClient:
    """Client of the policy server at XHARNESS_POLICY_URL: POST /act {"images", "state", "task"} -> {"actions"}.
    See ``x_harness.benchmarks.vlabench.vla_server`` for a minimal reference HTTP server wrapper."""

    def __init__(self, url=None):
        from x_harness.core.errors import InfrastructureError
        self.InfrastructureError = InfrastructureError
        self.url = (url or os.environ.get("XHARNESS_POLICY_URL") or "").rstrip("/")
        if not self.url:
            raise InfrastructureError("XHARNESS_POLICY_URL is not set: no policy server address (docs/policies_and_tools.md)")
        self.calls, self.seconds = 0, 0.0

    def act(self, images, state, task):
        payload = {"task": task, "state": [float(v) for v in state],
                   "images": {k: {"shape": list(v.shape), "data": _b64(v)} for k, v in images.items()}}
        req = urllib.request.Request(self.url + "/act", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=VLA_TIMEOUT_S) as resp:
                out = json.loads(resp.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise self.InfrastructureError(f"VLA server {self.url} failed: {exc}") from exc
        finally:
            self.calls += 1
            self.seconds += time.monotonic() - started
        if isinstance(out, dict) and out.get("error"):
            raise self.InfrastructureError(f"VLA server {self.url} error: {out['error']}")
        actions = np.asarray(out.get("actions") if isinstance(out, dict) else None, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != VLA_ACTION_DIM or not len(actions) or not np.isfinite(actions).all():
            raise self.InfrastructureError(f"VLA server returned actions of shape {actions.shape}")
        return actions


def _b64(arr):
    import base64
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode()


class PrimitiveRun:
    """One validated action (contract.validate_action); next_row() returns the next 9-D row, None when done."""

    def __init__(self, ep, action, gripper_hold, refused=False):
        from .contract import MOTIONS
        self.ep, self.control, self.gripper_cmd = ep, action["control"], float(gripper_hold)
        self.segments, self.log = [], []
        self.status, self.emitted, self.current = "running", 0, None
        self.opening_before = gripper_opening(ep.finger_values())
        self.goal = None
        self.vla_calls = 0
        c = self.control
        contact = c in CONTACT_CONTROLS
        if refused and c in MOTIONS:
            self.status = "unreachable"
            self.log.append({"kind": "osc", "status": "refused", "steps": 0})
            return
        if c == "hold":
            self.segments.append(("hold", int(action["steps"])))
        elif c == "gripper":
            self.segments.append(("grip", float(action["value"]), MACRO["GRIPPER_STEPS"]))
        elif c == "policy":
            self.segments.append(("policy", action["instruction"], int(action["steps"])))
        elif c == "move":
            grip = self.gripper_cmd if action.get("gripper") is None else float(action["gripper"])
            self.segments.append(("osc", self._at(*action["xyz"]), self._rot(action), grip, False))
        elif c == "pick":
            x, y, z = action["xyz"]
            R = self._rot(action)
            self.segments += [("osc", self._at(x, y, z + MACRO["MACRO_HOVER"]), R, 1.0, False),
                              ("osc", self._at(x, y, z), R, 1.0, contact),
                              ("grip", -1.0, MACRO["PICK_CLOSE_STEPS"]),
                              ("osc", self._at(x, y, z + MACRO["PICK_LIFT"]), R, -1.0, False)]
        elif c == "place":
            if not is_grasping(self.opening_before):
                self.status = "empty_gripper"  # nothing to place: a one-step hold (next_row)
            else:
                x, y, z = action["xyz"]
                R = self._rot(action)
                self.segments += [("osc", self._at(x, y, z + MACRO["PLACE_HOVER"]), R, -1.0, False),
                                  ("osc", self._at(x, y, z + MACRO["PLACE_RELEASE"]), R, -1.0, contact),
                                  ("grip", 1.0, MACRO["GRIPPER_STEPS"]),
                                  ("osc", self._at(x, y, z + MACRO["PLACE_HOVER"]), R, 1.0, False)]
        elif c == "push":
            (x0, y0, z0), (x1, y1, _) = action["xyz"], action["xyz_end"]
            R = self._rot(action)
            grip = self.gripper_cmd if action.get("gripper") is None else float(action["gripper"])
            self.segments += [("osc", self._at(x0, y0, z0 + MACRO["MACRO_HOVER"]), R, grip, False),
                              ("osc", self._at(x0, y0, z0), R, grip, contact),
                              ("osc", self._at(x1, y1, z0), R, grip, contact),
                              ("osc", self._at(x1, y1, z0 + MACRO["PUSH_LIFT"]), R, grip, False)]
        else:
            raise ValueError(f"Not a primitive: {c}")
        self.goal = next((s[1] for s in reversed(self.segments) if s[0] == "osc"), None)

    @staticmethod
    def _at(x, y, z):
        return np.array([float(x), float(y), float(z)])

    def _rot(self, action):
        angles = [action.get(k) for k in ("yaw_deg", "pitch_deg", "roll_deg")]
        if all(a is None for a in angles):
            return self.ep.tcp_pose()[1]
        return quat_to_mat(tcp_quat(*(0.0 if a is None else float(a) for a in angles)))

    # rows ------------------------------------------------------------------------------------------------------
    def _row(self, grip, arm=None):
        """A 9-D row: arm joint targets (default: the episode's last joint target, i.e. hold) and both fingers."""
        row = np.zeros(ACTION_DIM)
        row[ARM_DIMS] = self.ep.q_target if arm is None else arm
        row[FINGER_DIMS] = finger_target(grip)
        return row

    def _start(self, seg):
        kind = seg[0]
        if kind == "hold":
            entry = {"kind": "hold", "status": "Success", "steps": 0}
            state = {"left": seg[1]}
        elif kind == "grip":
            self.gripper_cmd = seg[1]
            entry = {"kind": "grip", "gripper": seg[1], "status": "Success", "steps": 0}
            state = {"left": seg[2]}
        elif kind == "policy":
            if self.ep.vla is None:
                self.ep.vla = VLAClient(getattr(self.ep, "policy_url", None))
            entry = {"kind": "policy", "instruction": seg[1], "status": "Success", "steps": 0, "vla_calls": 0}
            state = {"left": seg[2], "queue": []}
        else:
            _, xyz, R, grip, contact = seg
            p, Rc = self.ep.tcp_pose()
            dist = float(np.linalg.norm(xyz - p))
            ang = float(np.linalg.norm(rotvec(R @ Rc.T)))
            cap = int(MACRO["SEG_BASE_STEPS"] + MACRO["SEG_STEPS_PER_M"] * dist + MACRO["SEG_STEPS_PER_RAD"] * ang)
            entry = {"kind": "osc", "goal": [round(float(v), 4) for v in xyz],
                     "quat": [round(v, 4) for v in mat_to_quat(R)], "contact": bool(contact), "cap": cap,
                     "status": "running", "steps": 0}
            self.gripper_cmd = grip
            state = {"cap": cap, "errors": [], "angles": []}
        self.log.append(entry)
        self.current = (seg, entry, state)

    def _osc_row(self, seg, entry, state):
        """The next row of an osc segment, or None when it has ended (entry["status"] set)."""
        _, xyz, R, grip, contact = seg
        p, Rc = self.ep.tcp_pose()
        e_p = xyz - p
        e_r = rotvec(R @ Rc.T)
        err, ang = float(np.linalg.norm(e_p)), math.degrees(float(np.linalg.norm(e_r)))
        entry.update(error_m=round(err, 4), error_deg=round(ang, 2))
        errors, angles = state["errors"], state["angles"]
        errors.append(err)
        angles.append(ang)
        if err < MACRO["POS_TOL"] and ang < MACRO["ORI_TOL_DEG"]:
            entry["status"] = "reached"
            return None
        n = MACRO["STALL_STEPS"]
        stalled = (len(errors) > n and errors[-n - 1] - err < MACRO["STALL_MIN_PROGRESS"]
                   and angles[-n - 1] - ang < MACRO["STALL_MIN_PROGRESS_DEG"])
        if stalled and contact and err < MACRO["CONTACT_TOL"]:
            entry["status"] = "contact"
            return None
        if stalled or entry["steps"] >= state["cap"]:
            entry["status"] = "stalled" if stalled else "step cap"
            self.status = "unreachable"
            return None
        dp = e_p * min(1.0, MACRO["MAX_STEP_M"] / max(np.linalg.norm(e_p), 1e-12))
        dr = e_r * min(1.0, MACRO["MAX_STEP_RAD"] / max(np.linalg.norm(e_r), 1e-12))
        return self.ep.arm_row(p + dp, axis_angle_mat(dr) @ Rc, finger_target(grip))

    def _policy_row(self, seg, entry, state):
        if not state["queue"]:
            images, robot_state = self.ep.vla_observation()
            chunk = self.ep.vla.act(images, robot_state, seg[1])
            state["queue"] = list(chunk[:VLA_EXEC_STEPS])
            entry["vla_calls"] += 1
            self.vla_calls += 1
        a = np.asarray(state["queue"].pop(0), dtype=np.float64)
        row = self.ep.vla_row(a)
        self.gripper_cmd = 1.0 if row[FINGER_DIMS][0] > 0 else -1.0
        return row

    def next_row(self):
        while True:
            if self.current is None:
                if not self.segments or self.status in ("unreachable", "empty_gripper"):
                    if self.status == "running":
                        self.status = "reached"
                    if self.emitted == 0 and not getattr(self, "_held_once", False):
                        self._held_once = True  # at least one step per action
                        self.emitted += 1
                        return self._row(self.gripper_cmd)
                    return None
                self._start(self.segments.pop(0))
            seg, entry, state = self.current
            kind = seg[0]
            if kind in ("hold", "grip", "policy"):
                if state["left"] <= 0:
                    self.current = None
                    continue
                state["left"] -= 1
                row = self._policy_row(seg, entry, state) if kind == "policy" else self._row(self.gripper_cmd)
            else:
                row = self._osc_row(seg, entry, state)
                if row is None:
                    self.current = None
                    if self.status == "unreachable":
                        self.segments = []
                    continue
            entry["steps"] += 1
            self.emitted += 1
            return row

    def report(self):
        finished = not self.segments and self.current is None
        if self.status in ("unreachable", "empty_gripper"):
            status = self.status
        else:
            status = "reached" if finished else "truncated"
        p, _ = self.ep.tcp_pose()
        opening = gripper_opening(self.ep.finger_values())
        out = {"control": self.control, "status": status, "segments": self.log, "steps": self.emitted,
               "tcp_xyz": [round(float(v), 4) for v in p], "gripper_command": self.gripper_cmd,
               "gripper_opening_m": round(opening, 4)}
        if self.goal is not None:
            out["tcp_error_m"] = round(float(np.linalg.norm(p - np.asarray(self.goal))), 4)
        if self.control == "pick":
            out["grasp_verified"] = is_grasping(opening)
        if self.control == "place":
            out["gripper_opening_before_m"] = round(self.opening_before, 4)
        if self.control == "policy":
            out["vla_calls"] = self.vla_calls
        return out

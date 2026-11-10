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

"""SimplerEnv motion primitives and the VLA control (the action half of the tool layer).

Copy of scripts/e13_vb/sim/primitives.py with SimplerEnv's end-effector delta controllers (env.py) in place of
VLABench's joint-position Franka. Each action is a list of segments run one env step at a time (5 Hz WidowX, 3 Hz
Google robot), each step computed from the state the robot has then (closed loop):
  - "osc": a TCP pose in the action frame (the robot's base frame, env.py). Every step takes the remaining position
    error (capped at MACRO["MAX_STEP_M"]) and the remaining rotation as an axis-angle (capped at MACRO["MAX_STEP_RAD"]),
    applies them to the TCP's measured pose, and sends the arm controller the delta that makes that pose its target
    (env.Episode.tcp_row; the controller's own inverse kinematics, no planner, no collision model). Reached /
    unreachable / contact as in rc, with the step cap SEG_STEPS[family] base + per_m * distance + per_rad *
    angle and the stall test over STALL_STEPS steps.
  - "grip": hold the arm and send one gripper command g for n steps (+1 open, -1 closed; env.Episode.gripper_action:
    WidowX absolute, Google a finger-target delta toward closedness (1 - g) / 2, MACRO_GRIP_GAIN).
  - "hold": a zero arm delta for n steps (WidowX: the target pose kept; Google: the measured pose as the target), the
    gripper command kept.
  - "policy": the VLA (sim.vla.VLAClient, served by scripts/simpler/vla_server.sh) in closed loop for n env steps,
    exactly as the reproduce gate (gate.py) runs it: query with the overlay image, eef_pos and the instruction, map
    the chunk's gripper values (sim.vla.Gripper, the episode's sticky state), run the first VLA_EXEC_STEPS actions.
Rows are the 7-D env actions [dx, dy, dz, axis-angle, gripper] of the base frame.

Orientation: as E7-A and rc, yaw_deg / pitch_deg / roll_deg relative to the top-down TCP, R = Rz(yaw) * R_td *
Ry(pitch) * Rx(roll), R_td = 180 deg about the base x axis (approach straight down, fingers closing along y at yaw 0).
The TCP frame (z approach, y finger-closing) is the end-effector link's frame turned by EE_TO_TCP (WidowX
ee_gripper_link has x along the approach and y along the finger-closing direction; Google link_gripper_tcp already has
z along the approach and y along the finger-closing direction (probe 121296: link_gripper -> link_gripper_tcp and
finger tip to finger tip match its z and y columns); both links sit at the fingertips' centre, so the TCP is the
link's origin). All three angles None keeps
the current orientation.

holding: the gripper closedness (0 open .. 1 closed, SimplerEnv's agent.gripper_closedness) within GRASP[family], i.e.
the fingers stopped by something between them. Macro numbers (MACRO) are our choices for SimplerEnv's small table-top
objects at 3-5 Hz.
"""
import math

import numpy as np

from .vla import EXEC_STEPS, VLAClient

MACRO = {
    "MACRO_HOVER": 0.08,        # pick / push: approach height above the target
    "PICK_CLOSE_STEPS": 3,      # env steps of the closing gripper command in pick
    "PICK_LIFT": 0.08,          # pick: lift above the target after closing
    "PLACE_HOVER": 0.08,        # place: approach and retreat height above the target
    "PLACE_RELEASE": 0.03,      # place: release height above the target
    "GRIPPER_STEPS": 3,         # env steps of a gripper control and of place's opening
    "PUSH_LIFT": 0.06,          # push: rise at the end of the stroke
    "POS_TOL": 0.010,           # osc segment reached: position error (m) ...
    "ORI_TOL_DEG": 10.0,        # ... and orientation error (deg); the WidowX settles 4-7 deg off (probe 121195)
    "CONTACT_TOL": 0.03,        # contact segment: stalled within this (m) of its goal counts as reached
    "STALL_STEPS": 3,           # stalled: over the last STALL_STEPS steps the position error has not shrunk by
    "STALL_MIN_PROGRESS": 0.003,  # this many m and the orientation error not by
    "STALL_MIN_PROGRESS_DEG": 1.5,  # this many degrees
    "MAX_STEP_M": 0.05,         # per-step position command cap
    "MAX_STEP_RAD": 0.25,       # per-step rotation command cap
}
# holding: closedness at least lo and at most hi (open 0; closed on nothing about 1)
# osc segment step cap = base + per_m * distance (m) + per_rad * angle (rad); the Google arm's planner-limited moves cover
# ~0.017 m and ~3.5 deg per env step (probes 121378, 121381), about half the WidowX's. settle_m: a non-contact segment
# that stalls within this distance (and ORI_TOL_DEG) of its target ends as "settled"; the Google arm carrying a can
# stops 0.011-0.025 m short (probe 121388); 0 (off) for the WidowX
SEG_STEPS = {"bridge": {"base": 6, "per_m": 40, "per_rad": 8, "settle_m": 0.0},
             "google": {"base": 6, "per_m": 80, "per_rad": 16, "settle_m": 0.03}}
GRASP = {"bridge": (0.10, 0.90), "google": (0.10, 0.80)}   # Google closed on nothing settles at 0.827 (probe 121296)
ACTION_DIM = 7
MACRO_GRIP_GAIN = 1.0      # Google: finger-target delta per unit of closedness error
GRIP_DEADBAND = 2e-3       # Google: |delta| below this is sent as 0 (the controller keeps its target)
CONTACT_CONTROLS = ("pick", "place", "push")
# columns: the TCP's x, y, z axes in the end-effector link's frame (TCP z = link x, TCP y = link y, TCP x = -link z)
_EE_TO_TCP = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
EE_TO_TCP = {"bridge": _EE_TO_TCP, "google": np.eye(3)}
TOP_DOWN_WXYZ = (0.0, 1.0, 0.0, 0.0)
VLA_EXEC_STEPS = EXEC_STEPS     # actions of each chunk run before the VLA is queried again (the checkpoints' own)


def axis_angle_mat(v):
    """Rotation matrix of an axis-angle vector."""
    v = np.asarray(v, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    axis = v / angle
    half = angle / 2
    return quat_to_mat((math.cos(half), *(axis * math.sin(half))))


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
    """wxyz of R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll) (E7-A)."""
    q = quat_mul(_axis_quat("z", yaw_deg), TOP_DOWN_WXYZ)
    q = quat_mul(q, _axis_quat("y", pitch_deg))
    return quat_mul(q, _axis_quat("x", roll_deg))


def tcp_angles(q):
    """(yaw_deg, pitch_deg, roll_deg) with tcp_quat(*angles) == q (up to sign) (E7-A)."""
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


def is_grasping(family, closedness):
    lo, hi = GRASP[family]
    return bool(lo <= float(closedness) <= hi)


def _infrastructure_error():
    from avo_vla.harness.contracts import InfrastructureError
    return InfrastructureError


class PrimitiveRun:
    """One validated action (contract.validate_action); next_row() returns the next 7-D row, None when done."""

    def __init__(self, ep, action, gripper_hold, refused=False):
        from .contract import MOTIONS
        self.ep, self.control, self.gripper_cmd = ep, action["control"], float(gripper_hold)
        self.segments, self.log = [], []
        self.status, self.emitted, self.current = "running", 0, None
        self.closedness_before = ep.closedness()
        self.goal = None
        self.vla_calls = 0
        self._held_once = False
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
            if not is_grasping(ep.family, self.closedness_before):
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
        R = quat_to_mat(tcp_quat(*(0.0 if a is None else float(a) for a in angles)))
        # The two fingers are alike: R turned 180 deg about the approach axis (local z) is the same grasp; use the
        # one nearer the TCP's current orientation.
        Rc = self.ep.tcp_pose()[1]
        R2 = R @ np.diag([-1.0, -1.0, 1.0])
        return R2 if np.linalg.norm(rotvec(R2 @ Rc.T)) < np.linalg.norm(rotvec(R @ Rc.T)) else R

    # rows ------------------------------------------------------------------------------------------------------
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
                self.ep.vla = VLAClient(error_cls=_infrastructure_error())
            entry = {"kind": "policy", "instruction": seg[1], "status": "Success", "steps": 0, "vla_calls": 0}
            state = {"left": seg[2], "queue": []}
        else:
            _, xyz, R, grip, contact = seg
            p, Rc = self.ep.tcp_pose()
            dist = float(np.linalg.norm(xyz - p))
            ang = float(np.linalg.norm(rotvec(R @ Rc.T)))
            sc = SEG_STEPS[self.ep.family]
            cap = int(sc["base"] + sc["per_m"] * dist + sc["per_rad"] * ang)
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
        if stalled and not contact and err < SEG_STEPS[self.ep.family]["settle_m"] and ang < MACRO["ORI_TOL_DEG"]:
            entry["status"] = "settled"
            return None
        if stalled or entry["steps"] >= state["cap"]:
            entry["status"] = "stalled" if stalled else "step cap"
            self.status = "unreachable"
            return None
        dp = e_p * min(1.0, MACRO["MAX_STEP_M"] / max(np.linalg.norm(e_p), 1e-12))
        dr = e_r * min(1.0, MACRO["MAX_STEP_RAD"] / max(np.linalg.norm(e_r), 1e-12))
        return self.ep.tcp_row(p + dp, axis_angle_mat(dr) @ Rc, grip)

    def _policy_row(self, seg, entry, state):
        ep = self.ep
        if not state["queue"]:
            image, eef_pos = ep.vla_observation()
            chunk = ep.vla.act(image, eef_pos, seg[1])
            state["queue"] = list(ep.vla_gripper.env_actions(chunk)[:VLA_EXEC_STEPS[ep.family]])
            entry["vla_calls"] += 1
            self.vla_calls += 1
        row = np.asarray(state["queue"].pop(0), dtype=np.float64)
        g = float(row[6])
        if ep.family == "bridge":           # absolute: -1 closed, +1 open
            self.gripper_cmd = 1.0 if g > 0 else -1.0
        elif abs(g) > 0.5:                  # Google: a relative command, + closes
            self.gripper_cmd = -1.0 if g > 0 else 1.0
        return row

    def next_row(self):
        while True:
            if self.current is None:
                if not self.segments or self.status in ("unreachable", "empty_gripper"):
                    if self.status == "running":
                        self.status = "reached"
                    if self.emitted == 0 and not self._held_once:
                        self._held_once = True  # at least one step per action
                        self.emitted += 1
                        return self.ep.hold_row(self.gripper_cmd)
                    return None
                self._start(self.segments.pop(0))
            seg, entry, state = self.current
            kind = seg[0]
            if kind in ("hold", "grip", "policy"):
                if state["left"] <= 0:
                    self.current = None
                    continue
                state["left"] -= 1
                row = self._policy_row(seg, entry, state) if kind == "policy" else self.ep.hold_row(self.gripper_cmd)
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
        c = self.ep.closedness()
        out = {"control": self.control, "status": status, "segments": self.log, "steps": self.emitted,
               "tcp_xyz": [round(float(v), 4) for v in p], "gripper_command": self.gripper_cmd,
               "gripper_closedness": round(c, 4)}
        if self.goal is not None:
            out["tcp_error_m"] = round(float(np.linalg.norm(p - np.asarray(self.goal))), 4)
        if self.control == "pick":
            out["grasp_verified"] = is_grasping(self.ep.family, c)
        if self.control == "place":
            out["gripper_closedness_before"] = round(self.closedness_before, 4)
        if self.control == "policy":
            out["vla_calls"] = self.vla_calls
        return out

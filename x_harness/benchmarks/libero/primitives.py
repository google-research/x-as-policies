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

"""LIBERO motion primitives and the policy control (the action half of the tool layer).

Each action is a list of segments run one env step at a time, each step computed from the state the robot has then:
  - "osc": a TCP pose in the action frame (env.py). Every step sends the arm's OSC_POSE controller the remaining
    position error (capped at MACRO["MAX_STEP_M"]) and the remaining rotation as an axis-angle (capped at
    MACRO["MAX_STEP_RAD"]), expressed in the controller's input frame (robosuite 1.4.1 OSC_POSE: the world frame,
    which has the robot base's orientation in every LIBERO scene). No planner and no collision model. A segment is
    reached when the TCP is within POS_TOL of its goal position and ORI_TOL_DEG of its orientation; it is UNREACHABLE
    when it is not reached within its step cap, SEG_BASE_STEPS + SEG_STEPS_PER_M * distance + SEG_STEPS_PER_RAD *
    angle, or when it stalls first (STALL_*); a contact segment (the descent of pick and place, push's descent and
    stroke) also counts as reached ("contact") when it stalls within CONTACT_TOL m of its goal.
  - "grip": hold the arm and send one gripper command for n steps (+1 open, -1 closed; robosuite's sign is the
    opposite and is converted here).
  - "hold": zero arm action for n steps, the gripper command kept.
  - "policy": the base policy (VLAClient: pi0.5 fine-tuned for LIBERO behind an openpi server) in closed loop for n
    env steps.
Rows are the 7-D LIBERO actions: arm OSC delta [0:6] (scaled to [-1, 1] by the controller's 0.05 m / 0.5 rad), gripper
[6]. The policy's rows are its predicted actions as they are.

Orientation: yaw_deg / pitch_deg / roll_deg relative to the top-down TCP, R = Rz(yaw) * R_td * Ry(pitch) * Rx(roll),
R_td = 180 deg about the action frame's x. The TCP is robosuite's grip site (gripper0_grip_site, between the finger
tips), whose z axis is the approach direction and x axis the finger-closing axis; TCP frame = site frame @
SITE_TO_TCP (at the LIBERO start pose the site's z points down and its x along world y).

Policy (as upstream openpi examples/libero/main.py): every VLA_EXEC_STEPS env steps the client sends the agentview and
wrist images (rotated 180 degrees, resized with padding to 224, uint8), the state eef_pos + axis-angle(eef_quat) +
gripper_qpos and the instruction, and runs the first VLA_EXEC_STEPS actions of the predicted chunk. The protocol is
openpi_client's (msgpack over a websocket), with timeouts on connecting and on every reply.
"""
import math
import os
import socket
import time

import numpy as np

MACRO = {
    "MACRO_HOVER": 0.10,        # pick / push: approach height above the target
    "PICK_CLOSE_STEPS": 20,     # env steps of the closing gripper command in pick
    "PICK_LIFT": 0.12,          # pick: lift above the target after closing
    "PLACE_HOVER": 0.12,        # place: approach and retreat height above the target
    "PLACE_RELEASE": 0.04,      # place: release height above the target
    "GRIPPER_STEPS": 15,        # env steps of a gripper control and of place's opening
    "PUSH_LIFT": 0.10,          # push: rise at the end of the stroke
    "GRASP_MIN": 0.004,         # holding: finger distance (m) at least this ...
    "GRASP_MAX": 0.070,         # ... and at most this (open after the settling steps: 0.077)
    "POS_TOL": 0.010,           # osc segment reached: position error (m) ...
    "ORI_TOL_DEG": 5.0,         # ... and orientation error (deg)
    "CONTACT_TOL": 0.030,       # contact segment: stalled within this (m) of its goal counts as reached
    "SEG_BASE_STEPS": 40,       # osc segment step cap = SEG_BASE_STEPS
    "SEG_STEPS_PER_M": 150,     #   + SEG_STEPS_PER_M * distance (m)
    "SEG_STEPS_PER_RAD": 60,    #   + SEG_STEPS_PER_RAD * angle (rad)
    "STALL_STEPS": 15,          # stalled: over the last STALL_STEPS steps the position error has not shrunk by
    "STALL_MIN_PROGRESS": 0.002,  # this many m and the orientation error not by
    "STALL_MIN_PROGRESS_DEG": 1.0,  # this many degrees
    "MAX_STEP_M": 0.05,         # per-step position command cap (= the controller's output_max)
    "MAX_STEP_RAD": 0.5,        # per-step rotation command cap (= the controller's output_max)
}
GRASP_MIN, GRASP_MAX = MACRO["GRASP_MIN"], MACRO["GRASP_MAX"]
OSC_POS_SCALE, OSC_ROT_SCALE = 0.05, 0.5  # robosuite osc_pose.json output_max for input 1
ARM_DIMS, GRIPPER_DIM = slice(0, 6), 6
ACTION_DIM = 7
CONTACT_CONTROLS = ("pick", "place", "push")

# TCP frame = site frame @ SITE_TO_TCP: tcp_x = site_y, tcp_y = -site_x (finger-closing), tcp_z = site_z (approach)
SITE_TO_TCP = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
TOP_DOWN_WXYZ = (0.0, 1.0, 0.0, 0.0)

VLA_EXEC_STEPS = 5         # upstream replan_steps: actions of each chunk run before the VLA is queried again
VLA_TIMEOUT_S = 60.0
VLA_CONNECT_TIMEOUT_S = 30.0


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


def quat2axisangle(quat):
    """xyzw quaternion -> axis-angle (upstream openpi examples/libero/main.py)."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def gripper_opening(finger_qpos):
    """Distance between the fingers in metres: robosuite's two finger joints (+q, -q)."""
    q = [float(v) for v in finger_qpos]
    return float(abs(q[0]) + abs(q[1])) if len(q) >= 2 else 0.0


def is_grasping(opening):
    return GRASP_MIN <= float(opening) <= GRASP_MAX


def _convert_to_uint8(img):
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        if finite.size and float(finite.min()) >= 0.0 and float(finite.max()) <= 1.0:
            return np.rint(finite * 255.0).clip(0, 255).astype(np.uint8)
        return np.rint(finite).clip(0, 255).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _resize_bilinear_numpy(arr, new_h, new_w):
    h, w = arr.shape[:2]
    if (h, w) == (new_h, new_w):
        return arr
    ys = np.linspace(0.0, max(0, h - 1), new_h, dtype=np.float64)
    xs = np.linspace(0.0, max(0, w - 1), new_w, dtype=np.float64)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None] if arr.ndim == 3 else (ys - y0)[:, None]
    wx = (xs - x0)[None, :, None] if arr.ndim == 3 else (xs - x0)[None, :]
    a = arr.astype(np.float64)
    top = a[y0][:, x0] * (1.0 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1.0 - wx) + a[y1][:, x1] * wx
    return np.rint(top * (1.0 - wy) + bot * wy).clip(0, 255).astype(np.uint8)


def resize_with_pad_uint8(img, height, width):
    """Aspect-preserving resize + zero-pad to (height, width, ...) uint8. Uses openpi_client when installed,
    otherwise PIL.Image bilinear resize or a pure-NumPy bilinear fallback."""
    try:
        from openpi_client import image_tools
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, height, width))
    except ImportError:
        pass
    arr = _convert_to_uint8(img)
    h, w = arr.shape[:2]
    if h == height and w == width:
        return arr.copy()
    ratio = max(w / float(width), h / float(height))
    resized_w = max(1, min(width, int(w / ratio)))
    resized_h = max(1, min(height, int(h / ratio)))
    try:
        from PIL import Image
        resized = np.asarray(Image.fromarray(arr).resize((resized_w, resized_h), resample=Image.Resampling.BILINEAR))
    except ImportError:
        resized = _resize_bilinear_numpy(arr, resized_h, resized_w)
    out = np.zeros((height, width, *resized.shape[2:]), dtype=np.uint8)
    pad_h0 = (height - resized_h) // 2
    pad_w0 = (width - resized_w) // 2
    out[pad_h0:pad_h0 + resized_h, pad_w0:pad_w0 + resized_w] = resized
    return out


class VLAClient:
    """openpi websocket client of the policy server at XHARNESS_POLICY_URL (ws://host:port): the server sends its metadata
    on connect; each request is a msgpack observation dict, each reply {"actions": (N, 7), ...}."""

    def __init__(self, url=None):
        from x_harness.core.errors import InfrastructureError
        from x_harness.policies.transports import msgpack_numpy, ws_url_target
        self.InfrastructureError = InfrastructureError
        self.url = (url or os.environ.get("XHARNESS_POLICY_URL") or "").rstrip("/")
        if not self.url:
            raise InfrastructureError("XHARNESS_POLICY_URL is not set: no policy server address (docs/policies_and_tools.md)")
        ws_url, host, port = ws_url_target(self.url)
        self._conn, self._ws = None, None
        try:
            socket.create_connection((host, port), VLA_CONNECT_TIMEOUT_S).close()
            import websockets.sync.client
            self._pack, self._unpack = msgpack_numpy()
            self._conn = websockets.sync.client.connect(ws_url, compression=None, max_size=None,
                                                        open_timeout=VLA_CONNECT_TIMEOUT_S, close_timeout=10)
            self._ws = self._conn.__enter__()
            self.metadata = self._unpack(self._ws.recv(timeout=VLA_TIMEOUT_S))
        except Exception as exc:  # noqa: BLE001  (connection refused, timeout, handshake)
            self.close()
            raise InfrastructureError(f"VLA server {self.url}: cannot connect: {type(exc).__name__}: {exc}") from exc
        self.calls, self.seconds = 0, 0.0

    def act(self, images, state, task):
        element = {"observation/image": images["agentview"], "observation/wrist_image": images["wrist"],
                   "observation/state": np.asarray(state, dtype=np.float64), "prompt": str(task)}
        started = time.monotonic()
        try:
            self._ws.send(self._pack(element))
            reply = self._ws.recv(timeout=VLA_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001  (closed connection, timeout)
            raise self.InfrastructureError(f"VLA server {self.url} failed: {type(exc).__name__}: {exc}") from exc
        finally:
            self.calls += 1
            self.seconds += time.monotonic() - started
        if isinstance(reply, str):
            raise self.InfrastructureError(f"VLA server {self.url} error: {reply[-500:]}")
        out = self._unpack(reply)
        if isinstance(out, dict) and out.get("error"):
            raise self.InfrastructureError(f"VLA server {self.url} error: {out['error']}")
        actions = np.asarray(out.get("actions") if isinstance(out, dict) else None, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or len(actions) < VLA_EXEC_STEPS \
                or not np.isfinite(actions).all():
            raise self.InfrastructureError(f"VLA server returned actions of shape {actions.shape}")
        return actions

    def close(self):
        try:
            if self._conn is not None:
                self._conn.__exit__(None, None, None)
            elif self._ws is not None:
                self._ws.close()
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._conn, self._ws = None, None


class PrimitiveRun:
    """One validated action (contract.validate_action); next_row() returns the next 7-D row, None when done."""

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
        row = np.zeros(ACTION_DIM)
        if arm is not None:
            row[ARM_DIMS] = arm
        row[GRIPPER_DIM] = -float(grip)  # robosuite: +1 closes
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
        Ro = self.ep.origin_rot()
        dp = Ro.T @ e_p
        dr = Ro.T @ e_r
        dp = dp * min(1.0, MACRO["MAX_STEP_M"] / max(np.linalg.norm(dp), 1e-12))
        dr = dr * min(1.0, MACRO["MAX_STEP_RAD"] / max(np.linalg.norm(dr), 1e-12))
        return self._row(grip, np.concatenate([dp / OSC_POS_SCALE, dr / OSC_ROT_SCALE]))

    def _policy_row(self, seg, entry, state):
        if not state["queue"]:
            images, robot_state = self.ep.vla_observation()
            chunk = self.ep.vla.act(images, robot_state, seg[1])
            state["queue"] = list(chunk[:VLA_EXEC_STEPS])
            entry["vla_calls"] += 1
            self.vla_calls += 1
        row = np.asarray(state["queue"].pop(0), dtype=np.float64).copy()
        self.gripper_cmd = -1.0 if row[GRIPPER_DIM] > 0 else 1.0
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

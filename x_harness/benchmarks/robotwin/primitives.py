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

"""RoboTwin 2.0 motion primitives and the policy control (the action half of the tool layer).

Primitives for the two-arm aloha-agilex. Every action is a list
of segments; each step of a segment is one 14-D qpos row [left arm 6, left gripper, right arm 6, right gripper] sent
as one RoboTwin take_action(row, "qpos") call (env.Episode.step_env):
  - "plan": a TCP pose (or one per arm, move_both) in the action frame (RoboTwin's world frame, env.py). RoboTwin's
    CuRobo planner (robot.<arm>_plan_path, max_attempts 10) plans a joint path from the arm's current joints, at
    its interpolation step 1/250 s; the path is resampled at the demo frame interval FRAME_DT = 15 / 250 s (every
    RESAMPLE-th point, plus the last) and each point is one row, the other arm held at its joint targets. CuRobo's
    world is one 0.7 x 2 x 0.04 m "table" cuboid that RoboTwin's planner.py places from the arm base's pose (its
    base y used as x), not the real table: a target inside the table plans, and the arm is stopped by contact (the
    segment then ends off target). The path does not avoid the objects, which the arm can push aside.
    A failed plan makes the action UNREACHABLE: the robot holds for one step and the remaining segments are dropped.
    A segment is "reached" when, after its last row, the TCP is within POS_TOL of its goal; a contact segment (the
    descent of pick and place, push's descent and stroke) that ends farther off counts as "contact" (the fingers met
    what they were sent to); any other segment that ends farther off makes the action unreachable.
  - "grip": the arm's joints held, its gripper target set for n steps (+1 open, -1 closed; RoboTwin's gripper value
    is (g + 1) / 2 in [0, 1], 1 open). take_action moves the gripper linearly to the target within the step.
  - "hold": both arms' joint targets and gripper commands kept for n steps.
  - "policy": the base policy (VLAClient, an HTTP server such as vla_server.py) for n steps: each row is one action of the
    VLA's 50-action chunk (absolute qpos, both arms), every chunk run in full (VLA_EXEC_STEPS = the checkpoint's
    n_action_steps) before the VLA is queried again.
One step = one take_action call. In RoboTwin a call runs a TOPP-timed move of each arm to its row target and returns
early on success; an arm whose target does not change runs a fixed 50 physics steps (0.2 s), so a step lasts at
least 0.2 s of simulated time when either arm holds still (RoboTwin _base_task.take_action, left/right_n_step).

TCP: RoboTwin's tcp pose (robot.get_<arm>_tcp_pose(): 0.12 m along the end link's approach axis, between the finger
tips). Its frame (x approach, y finger-closing, z = x cross y) is turned into ours by RT_TO_TCP: our z = approach, y =
finger-closing, x = y cross z. The plan target is the end-link pose: p_ee = p_tcp - 0.12 * approach, same rotation
(RoboTwin's gripper_bias 0.12 makes _trans_from_gripper_to_endlink the identity on it).

Orientation (the same reference for both arms): yaw_deg / pitch_deg / roll_deg relative to the
top-down reference TCP R_ref = Rz(90 deg) * R_td, R_td = 180 deg about x: the approach points straight down, the
fingers close along world x and the TCP's x axis (the gripper's "front") points along world +y, away from the robot.
R = Rz(yaw) * R_ref * Ry(pitch) * Rx(roll): pitch turns about the finger-closing axis (pitch +90 points the approach
along +y, horizontally away from the robot; the arms' rest pose has that approach turned 180 deg about it, and reads
yaw -180, pitch -90), roll about the TCP's x axis. All three
angles None keeps the arm's current orientation; otherwise a missing angle is 0.

Macro numbers (MACRO) are our choices for the RoboTwin table-top objects.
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
    "PICK_CLOSE_STEPS": 8,      # steps of the closing gripper command in pick
    "PICK_LIFT": 0.10,          # pick: lift above the target after closing
    "PLACE_HOVER": 0.10,        # place: approach and retreat height above the target
    "PLACE_RELEASE": 0.03,      # place: release height above the target
    "GRIPPER_STEPS": 8,         # steps of a gripper control and of place's opening
    "PUSH_LIFT": 0.08,          # push: rise at the end of the stroke
    "GRASP_MIN": 0.004,         # holding: finger opening (m) at least this ...
    "GRASP_MAX": 0.080,         # ... and at most this (fully open is 0.089, closed on nothing 0.000)
    "POS_TOL": 0.015,           # plan segment reached: TCP position error (m) after its last row
}
GRASP_MIN, GRASP_MAX = MACRO["GRASP_MIN"], MACRO["GRASP_MAX"]
ARMS = ("left", "right")
ARM_SLICE = {"left": slice(0, 6), "right": slice(7, 13)}
GRIP_INDEX = {"left": 6, "right": 13}
ACTION_DIM = 14
RESAMPLE = 15               # planner points (1/250 s apart) per row: the demo frame interval
FRAME_DT = RESAMPLE / 250.0
TCP_OFFSET = 0.12           # RoboTwin tcp = end link + 0.12 m along the approach axis
CONTACT_CONTROLS = ("pick", "place", "push")

# our TCP frame = RoboTwin's tcp frame @ RT_TO_TCP: x = -rt_z, y = rt_y (finger-closing), z = rt_x (approach)
RT_TO_TCP = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
REF_WXYZ = (0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0)  # R_ref = Rz(90) * Rx(180)

VLA_EXEC_STEPS = 50        # actions of each 50-action chunk run before the VLA is queried again
VLA_TIMEOUT_S = 60.0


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
    """wxyz of R = Rz(yaw) * R_ref * Ry(pitch) * Rx(roll)."""
    q = quat_mul(_axis_quat("z", yaw_deg), REF_WXYZ)
    q = quat_mul(q, _axis_quat("y", pitch_deg))
    return quat_mul(q, _axis_quat("x", roll_deg))


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def tcp_angles(q):
    """(yaw_deg, pitch_deg, roll_deg) with tcp_quat(*angles) == q (up to sign); yaw in [-180, 180).

    R_ref^T * R = R_ref^T Rz(yaw) R_ref * Ry(pitch) Rx(roll) = Rz(-yaw) Ry(pitch) Rx(roll) (R_ref = Rz(90) Rx(180)
    turns z into -z), a z-y-x Euler product."""
    b = quat_to_mat(REF_WXYZ).T @ quat_to_mat(q)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -b[2, 0]))))
    if math.hypot(b[0, 0], b[1, 0]) < 1e-3:  # pitch within 0.06 deg of +-90: yaw and roll coincide; roll = 0
        return _wrap(-math.degrees(math.atan2(-b[0, 1], b[1, 1]))), pitch, 0.0
    return _wrap(-math.degrees(math.atan2(b[1, 0], b[0, 0]))), pitch, math.degrees(math.atan2(b[2, 1], b[2, 2]))


def gripper_to_rt(g):
    """Our gripper command in [-1, 1] (+1 open) as RoboTwin's gripper value in [0, 1] (1 open)."""
    return float(min(1.0, max(0.0, (float(g) + 1.0) / 2.0)))


def gripper_from_rt(v):
    return float(2.0 * float(v) - 1.0)


def is_grasping(opening):
    return GRASP_MIN <= float(opening) <= GRASP_MAX


class VLAClient:
    """Client of the policy server (vla_server.py) at XHARNESS_POLICY_URL: POST /act {"images", "state", "task"} -> {"actions"}."""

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
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or not len(actions) or not np.isfinite(actions).all():
            raise self.InfrastructureError(f"VLA server returned actions of shape {actions.shape}")
        return actions


def _b64(arr):
    import base64
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode()


def resample(path):
    """Rows of a planned joint path (N x 6 at 1/250 s): every RESAMPLE-th point after the start, and the last."""
    path = np.asarray(path, dtype=np.float64)
    idx = list(range(RESAMPLE, len(path), RESAMPLE))
    if not idx or idx[-1] != len(path) - 1:
        idx.append(len(path) - 1)
    return path[idx]


class PrimitiveRun:
    """One validated action (contract.validate_action); next_row() returns the next 14-D row, None when done.

    ep: env.Episode (tcp_pose, plan, targets, opening); gripper_hold: {"left": g, "right": g}, the current commands.
    """

    def __init__(self, ep, action, gripper_hold, refused=False):
        from .contract import MOTIONS
        self.ep, self.control = ep, action["control"]
        self.arm = action.get("arm")
        self.gripper_cmd = {a: float(gripper_hold[a]) for a in ARMS}
        self.segments, self.log = [], []
        self.status, self.emitted, self.current = "running", 0, None
        self.opening_before = {a: ep.opening(a) for a in ARMS}
        self.goal = {}
        self.vla_calls = 0
        self._held_once = False
        c = self.control
        contact = c in CONTACT_CONTROLS
        if refused and c in MOTIONS:
            self.status = "unreachable"
            self.log.append({"kind": "plan", "status": "refused", "steps": 0})
            return
        a = self.arm
        if c == "hold":
            self.segments.append(("hold", int(action["steps"])))
        elif c == "gripper":
            self.segments.append(("grip", a, float(action["value"]), MACRO["GRIPPER_STEPS"]))
        elif c == "policy":
            self.segments.append(("policy", action["instruction"], int(action["steps"])))
        elif c == "move":
            grip = self.gripper_cmd[a] if action.get("gripper") is None else float(action["gripper"])
            self.segments.append(("plan", {a: (self._at(*action["xyz"]), self._rot(a, action), grip)}, False))
        elif c == "move_both":
            goals = {}
            for arm in ARMS:
                sub = action[arm]
                grip = self.gripper_cmd[arm] if sub.get("gripper") is None else float(sub["gripper"])
                goals[arm] = (self._at(*sub["xyz"]), self._rot(arm, sub), grip)
            self.segments.append(("plan", goals, False))
        elif c == "pick":
            x, y, z = action["xyz"]
            R = self._rot(a, action)
            self.segments += [("plan", {a: (self._at(x, y, z + MACRO["MACRO_HOVER"]), R, 1.0)}, False),
                              ("plan", {a: (self._at(x, y, z), R, 1.0)}, contact),
                              ("grip", a, -1.0, MACRO["PICK_CLOSE_STEPS"]),
                              ("plan", {a: (self._at(x, y, z + MACRO["PICK_LIFT"]), R, -1.0)}, False)]
        elif c == "place":
            if not is_grasping(self.opening_before[a]):
                self.status = "empty_gripper"  # nothing to place: a one-step hold (next_row)
            else:
                x, y, z = action["xyz"]
                R = self._rot(a, action)
                self.segments += [("plan", {a: (self._at(x, y, z + MACRO["PLACE_HOVER"]), R, -1.0)}, False),
                                  ("plan", {a: (self._at(x, y, z + MACRO["PLACE_RELEASE"]), R, -1.0)}, contact),
                                  ("grip", a, 1.0, MACRO["GRIPPER_STEPS"]),
                                  ("plan", {a: (self._at(x, y, z + MACRO["PLACE_HOVER"]), R, 1.0)}, False)]
        elif c == "push":
            (x0, y0, z0), (x1, y1, _) = action["xyz"], action["xyz_end"]
            R = self._rot(a, action)
            grip = self.gripper_cmd[a] if action.get("gripper") is None else float(action["gripper"])
            self.segments += [("plan", {a: (self._at(x0, y0, z0 + MACRO["MACRO_HOVER"]), R, grip)}, False),
                              ("plan", {a: (self._at(x0, y0, z0), R, grip)}, contact),
                              ("plan", {a: (self._at(x1, y1, z0), R, grip)}, contact),
                              ("plan", {a: (self._at(x1, y1, z0 + MACRO["PUSH_LIFT"]), R, grip)}, False)]
        else:
            raise ValueError(f"Not a primitive: {c}")
        for seg in reversed(self.segments):
            if seg[0] == "plan":
                self.goal = {arm: g[0] for arm, g in seg[1].items()}
                break

    @staticmethod
    def _at(x, y, z):
        return np.array([float(x), float(y), float(z)])

    def _rot(self, arm, src):
        angles = [src.get(k) for k in ("yaw_deg", "pitch_deg", "roll_deg")]
        if all(v is None for v in angles):
            return self.ep.tcp_pose(arm)[1]
        return quat_to_mat(tcp_quat(*(0.0 if v is None else float(v) for v in angles)))

    # rows ------------------------------------------------------------------------------------------------------
    def _row(self, joints=None):
        """The held row (both arms' joint targets, the gripper commands), with joints {arm: 6 values} replaced."""
        row = self.ep.targets()
        for arm in ARMS:
            row[GRIP_INDEX[arm]] = gripper_to_rt(self.gripper_cmd[arm])
        for arm, q in (joints or {}).items():
            row[ARM_SLICE[arm]] = q
        return row

    def _start(self, seg):
        kind = seg[0]
        if kind == "hold":
            entry = {"kind": "hold", "status": "Success", "steps": 0}
            state = {"left": seg[1]}
        elif kind == "grip":
            _, arm, value, n = seg
            self.gripper_cmd[arm] = value
            entry = {"kind": "grip", "arm": arm, "gripper": value, "status": "Success", "steps": 0}
            state = {"left": n}
        elif kind == "policy":
            if self.ep.vla is None:
                self.ep.vla = VLAClient(getattr(self.ep, "policy_url", None))
            entry = {"kind": "policy", "instruction": seg[1], "status": "Success", "steps": 0, "vla_calls": 0}
            state = {"left": seg[2], "queue": []}
        else:
            _, goals, contact = seg
            paths, entry = {}, {"kind": "plan", "contact": bool(contact), "steps": 0, "arms": {}}
            for arm, (xyz, R, _) in goals.items():
                path = self.ep.plan(arm, xyz, R)
                entry["arms"][arm] = {"goal": [round(float(v), 4) for v in xyz],
                                      "quat": [round(v, 4) for v in mat_to_quat(R)],
                                      "plan": "Success" if path is not None else "Fail"}
                if path is None:
                    entry["status"] = "plan failed"
                    self.status = "unreachable"
                else:
                    paths[arm] = resample(path)
            if self.status == "unreachable":  # a failed plan commands nothing: no arm moves, no gripper changes
                self.log.append(entry)
                self.current = None
                self.segments = []
                return False
            for arm, (_, _, grip) in goals.items():
                self.gripper_cmd[arm] = grip
            n = max(len(p) for p in paths.values())
            rows = []
            for i in range(n):
                rows.append({arm: p[min(i, len(p) - 1)] for arm, p in paths.items()})
            entry["status"] = "running"
            state = {"rows": rows, "goals": goals}
        self.log.append(entry)
        self.current = (seg, entry, state)
        return True

    def _finish_plan(self, entry, state, contact):
        worst = "reached"
        for arm, (xyz, _, _) in state["goals"].items():
            err = float(np.linalg.norm(self.ep.tcp_pose(arm)[0] - xyz))
            entry["arms"][arm]["error_m"] = round(err, 4)
            if err >= MACRO["POS_TOL"]:
                worst = "contact" if contact else "off target"
        entry["status"] = worst
        if worst == "off target":
            self.status = "unreachable"
            self.segments = []

    def _policy_row(self, seg, entry, state):
        if not state["queue"]:
            images, robot_state = self.ep.vla_observation()
            chunk = self.ep.vla.act(images, robot_state, seg[1])
            state["queue"] = list(chunk[:VLA_EXEC_STEPS])
            entry["vla_calls"] += 1
            self.vla_calls += 1
        row = np.asarray(state["queue"].pop(0), dtype=np.float64).copy()
        for arm in ARMS:
            row[GRIP_INDEX[arm]] = min(1.0, max(0.0, row[GRIP_INDEX[arm]]))
            self.gripper_cmd[arm] = gripper_from_rt(row[GRIP_INDEX[arm]])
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
                        return self._row()
                    return None
                if not self._start(self.segments.pop(0)):
                    continue
            seg, entry, state = self.current
            kind = seg[0]
            if kind in ("hold", "grip", "policy"):
                if state["left"] <= 0:
                    self.current = None
                    continue
                state["left"] -= 1
                row = self._policy_row(seg, entry, state) if kind == "policy" else self._row()
            else:
                if not state["rows"]:
                    self._finish_plan(entry, state, seg[2])
                    self.current = None
                    continue
                row = self._row(state["rows"].pop(0))
            entry["steps"] += 1
            self.emitted += 1
            return row

    def report(self):
        finished = not self.segments and self.current is None
        if self.status in ("unreachable", "empty_gripper"):
            status = self.status
        else:
            status = "reached" if finished else "truncated"
        out = {"control": self.control, "status": status, "segments": self.log, "steps": self.emitted,
               "gripper_command": dict(self.gripper_cmd),
               "tcp": {arm: {"xyz": [round(float(v), 4) for v in self.ep.tcp_pose(arm)[0]],
                             "gripper_opening_m": round(self.ep.opening(arm), 4)} for arm in ARMS}}
        if self.arm is not None:
            out["arm"] = self.arm
            out["tcp_xyz"] = out["tcp"][self.arm]["xyz"]
            out["gripper_opening_m"] = out["tcp"][self.arm]["gripper_opening_m"]
        if self.goal:
            out["tcp_error_m"] = {arm: round(float(np.linalg.norm(self.ep.tcp_pose(arm)[0] - g)), 4)
                                  for arm, g in self.goal.items()}
        if self.control == "pick":
            out["grasp_verified"] = is_grasping(self.ep.opening(self.arm))
        if self.control == "place":
            out["gripper_opening_before_m"] = round(self.opening_before[self.arm], 4)
        if self.control == "policy":
            out["vla_calls"] = self.vla_calls
        return out

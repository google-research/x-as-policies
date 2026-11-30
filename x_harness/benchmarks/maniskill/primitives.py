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

"""Motion primitives on ManiSkill3 (the action half of the tool layer).

Each action is a list of segments planned lazily from the joint positions the robot has when the segment starts:
  - "screw": a TCP pose; mplib plan_screw (tried twice, as ManiSkill's own solver does), then RRTConnect
    (plan_qpos_to_pose) if both fail. Robot model only: self-collision, no scene collision, no object state.
  - "grip": hold the arm and send one gripper command for n steps (+1 open, -1 closed).
Rows are pd_joint_pos actions: 7 arm joints + gripper command (panda, panda_wristcam) or 7 arm joints
(panda_stick, no gripper).

Orientation of a move: yaw_deg / pitch_deg / roll_deg relative to the top-down TCP, R = Rz(yaw) * R_td * Ry(pitch)
* Rx(roll), with R_td = 180 deg about world x (approach straight down, fingers closing along world y at yaw 0),
pitch about the TCP's finger-closing axis and roll about the TCP's other horizontal axis. All three None keeps the
current orientation; the stick robot always keeps it.

Macros pick / place / push use the numbers MACRO_HOVER, PICK_MIN_Z, PICK_LIFT, PLACE_HOVER, PLACE_RELEASE,
GRASP_MIN/MAX, GRIPPER_STEPS. Push runs at the height the program gives and orientation is free in push.
"""
import math

import numpy as np

# The numbers of the pick / place / push macros (metres, env steps). GRASP_MIN..GRASP_MAX is the finger opening
# that counts as holding something: a held 4 cm cube reads 0.036-0.038, and 0.043 when held at a slight yaw.
GRIPPER_STEPS = 6
TABLE_MARGIN = 0.005
TOP_DOWN_WXYZ = (0.0, 1.0, 0.0, 0.0)
MACRO_HOVER = 0.10
PICK_MIN_Z = 0.018
PICK_CLOSE_STEPS = 10
PICK_LIFT = 0.12
PLACE_HOVER = 0.12
PLACE_RELEASE = 0.04
PUSH_LIFT = 0.10
GRASP_MIN, GRASP_MAX = 0.005, 0.050


def quat_mul(a, b):
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


STICK_ROBOTS = ("panda_stick",)
CONTROLS = ("move", "gripper", "pick", "place", "push", "hold")
STICK_CONTROLS = ("move", "push", "hold")


def _np(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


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
    """(yaw_deg, pitch_deg, roll_deg) with tcp_quat(*angles) == q (up to sign).

    R * R_td^T = Rz(yaw) Ry(-pitch) Rx(roll), because R_td Ry(p) R_td^T = Ry(-p) and R_td Rx(r) R_td^T = Rx(r).
    """
    a = quat_to_mat(q) @ quat_to_mat(TOP_DOWN_WXYZ).T
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, a[2, 0]))))
    yaw = math.degrees(math.atan2(a[1, 0], a[0, 0]))
    roll = math.degrees(math.atan2(a[2, 1], a[2, 2]))
    return yaw, pitch, roll


def gripper_opening(qpos):
    """Gripper opening in metres: the sum of the two finger joints (panda qpos dims 7, 8)."""
    q = np.asarray(qpos).reshape(-1)
    return float(q[7] + q[8]) if len(q) >= 9 else 0.0


def is_grasping(opening):
    return GRASP_MIN <= float(opening) <= GRASP_MAX


def build_planner(env):
    """ManiSkill's screw / RRT planner for the episode's robot (no visuals, no printing); after every reset."""
    raw = env.unwrapped
    if raw.robot_uids in STICK_ROBOTS:
        from mani_skill.examples.motionplanning.panda.motionplanner_stick import PandaStickMotionPlanningSolver
        return PandaStickMotionPlanningSolver(env, debug=False, vis=False, base_pose=raw.agent.robot.pose,
                                              visualize_target_grasp_pose=False, print_env_info=False)
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    return PandaArmMotionPlanningSolver(env, debug=False, vis=False, base_pose=raw.agent.robot.pose,
                                        visualize_target_grasp_pose=False, print_env_info=False)


class PrimitiveRun:
    """One validated action (contract.validate_action); next_chunk(n) returns up to n rows, None when done."""

    def __init__(self, solver, action, gripper_hold):
        self.solver, self.raw = solver, solver.base_env
        self.stick = self.raw.robot_uids in STICK_ROBOTS
        self.control, self.gripper_cmd = action["control"], float(gripper_hold)
        self.segments, self.log = [], []
        self.status, self.emitted, self.pending, self.clamped = "running", 0, None, False
        self.opening_before = gripper_opening(self._qpos())
        c = self.control
        if c == "hold":
            self.segments.append(("hold", int(action["steps"])))
        elif c == "gripper":
            self.segments.append(("grip", float(action["value"]), GRIPPER_STEPS))
        elif c == "move":
            grip = self.gripper_cmd if action.get("gripper") is None else float(action["gripper"])
            self.segments.append(("screw", self._at(*action["xyz"]), self._quat(action), grip))
        elif c == "pick":
            x, y, z = action["xyz"]
            q = self._quat(action)
            self.segments += [("screw", self._at(x, y, z + MACRO_HOVER), q, 1.0),
                              ("screw", self._at(x, y, max(z, PICK_MIN_Z)), q, 1.0),
                              ("grip", -1.0, PICK_CLOSE_STEPS), ("screw", self._at(x, y, z + PICK_LIFT), q, -1.0)]
        elif c == "place":
            if not is_grasping(self.opening_before):
                self.status = "empty_gripper"  # nothing to place: a one-step hold (next_chunk)
            else:
                x, y, z = action["xyz"]
                q = self._quat(action)
                self.segments += [("screw", self._at(x, y, z + PLACE_HOVER), q, -1.0),
                                  ("screw", self._at(x, y, z + PLACE_RELEASE), q, -1.0),
                                  ("grip", 1.0, GRIPPER_STEPS), ("screw", self._at(x, y, z + PLACE_HOVER), q, 1.0)]
        elif c == "push":
            (x0, y0, z0), (x1, y1, _) = action["xyz"], action["xyz_end"]
            q = self._quat(action)
            grip = self.gripper_cmd if action.get("gripper") is None else float(action["gripper"])
            self.segments += [("screw", self._at(x0, y0, z0 + MACRO_HOVER), q, grip),
                              ("screw", self._at(x0, y0, z0), q, grip), ("screw", self._at(x1, y1, z0), q, grip),
                              ("screw", self._at(x1, y1, z0 + PUSH_LIFT), q, grip)]
        else:
            raise ValueError(f"Not a primitive: {c}")
        self.goal = next((s[1] for s in reversed(self.segments) if s[0] == "screw"), None)

    def _at(self, x, y, z):
        self.clamped = self.clamped or z < TABLE_MARGIN
        return [float(x), float(y), max(float(z), TABLE_MARGIN)]

    def _quat(self, action):
        angles = [action.get(k) for k in ("yaw_deg", "pitch_deg", "roll_deg")]
        if self.stick or all(a is None for a in angles):
            return self._tcp()[1]
        return tcp_quat(*(0.0 if a is None else float(a) for a in angles))

    def _qpos(self):
        return _np(self.raw.agent.robot.get_qpos())[0].astype(np.float64)

    def _tcp(self):
        pose = self.raw.agent.tcp.pose
        return _np(pose.p).reshape(-1)[:3].astype(np.float64), tuple(float(v) for v in _np(pose.q).reshape(-1)[:4])

    def _row(self, arm, grip):
        return arm if self.stick else np.append(arm, grip)

    def _hold_rows(self, n, grip):
        arm = self._qpos()[:7]
        return np.array([self._row(arm, grip) for _ in range(n)], dtype=np.float32)

    def _plan(self, segment):
        if segment[0] == "hold":
            self.log.append({"kind": "hold", "status": "Success", "steps": segment[1]})
            return self._hold_rows(segment[1], self.gripper_cmd)
        if segment[0] == "grip":
            _, grip, n = segment
            self.gripper_cmd = grip
            self.log.append({"kind": "grip", "gripper": grip, "status": "Success", "steps": n})
            return self._hold_rows(n, grip)
        _, xyz, quat, grip = segment
        pose = np.array([*xyz, *quat], dtype=np.float64)
        planner, dt = self.solver.planner, self.raw.control_timestep
        entry = {"kind": "screw", "goal": [round(v, 4) for v in xyz], "quat": [round(v, 4) for v in quat]}
        result, tried = {"status": "not planned"}, []
        for method in ("screw", "screw", "rrt"):
            try:
                if method == "screw":
                    result = planner.plan_screw(pose, self._qpos(), time_step=dt, use_point_cloud=False)
                else:
                    result = planner.plan_qpos_to_pose(pose, self._qpos(), time_step=dt, use_point_cloud=False,
                                                       wrt_world=True)
            except RuntimeError as exc:  # mplib TOPP "Fail to parameterize path": a failed plan
                result = {"status": f"ParameterizeError: {exc}"}
            tried.append(f"{method}:{result.get('status')}")
            if result.get("status") == "Success":
                break
        entry.update(status=str(result.get("status")), tried=tried)
        self.log.append(entry)
        if result.get("status") != "Success":
            entry["steps"] = 0
            return None
        path = np.asarray(result["position"], dtype=np.float64).reshape(-1, 7)
        entry["steps"] = len(path)
        self.gripper_cmd = grip
        if self.stick:
            return path.astype(np.float32)
        return np.hstack([path, np.full((len(path), 1), grip)]).astype(np.float32)

    def next_chunk(self, n):
        while self.pending is None or len(self.pending) == 0:
            if not self.segments or self.status == "unreachable":
                if self.status == "running":
                    self.status = "reached"
                if self.emitted == 0:
                    self.pending = self._hold_rows(1, self.gripper_cmd)  # at least one step per action
                    break
                return None
            rows = self._plan(self.segments.pop(0))
            if rows is None:
                self.status, self.segments = "unreachable", []
            else:
                self.pending = rows
        out, self.pending = self.pending[:n], self.pending[n:]
        self.emitted += len(out)
        return out

    def report(self):
        done = not self.segments and (self.pending is None or len(self.pending) == 0)
        if self.status in ("unreachable", "empty_gripper"):
            status = self.status
        else:
            status = "reached" if done else "truncated"
        tcp, quat = self._tcp()
        out = {"control": self.control, "status": status, "segments": self.log, "steps": self.emitted,
               "tcp_xyz": [round(float(v), 4) for v in tcp], "target_clamped": self.clamped}
        if self.goal is not None:
            out["tcp_error_m"] = round(float(np.linalg.norm(tcp - np.asarray(self.goal))), 4)
        if not self.stick:
            opening = gripper_opening(self._qpos())
            out.update(gripper_command=self.gripper_cmd, gripper_opening_m=round(opening, 4))
            if self.control == "pick":
                out["grasp_verified"] = is_grasping(opening)
            if self.control == "place":
                out["gripper_opening_before_m"] = round(self.opening_before, 4)
        return out

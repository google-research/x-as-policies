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

"""Non-learned move / press primitives behind ExecutionAction.control (variant E2a), and the e5
pick / place / push macros built from the same segments.

Each action is a list of segments. A "screw" segment is a straight-line (screw) TCP motion
planned by ManiSkill's Panda motion planner (mplib plan_screw, robot model only: self-collision,
no scene collision, no object state). A "grip" segment holds the arm and sends one gripper
command. Segments are planned lazily, each from the joint positions the robot has when it starts,
and executed by RoboMMEEnvTool's own step loop as 8-dim joint-position actions (7 arm joints +
normalized gripper command, +1 open, -1 closed), the same action space as the policy.

Constants follow the RoboMME oracle where one exists (solve_button: 0.15 m approach height,
top-down TCP = 180 deg about world x; ManiSkill open/close_gripper: 6 steps). PRESS_DEPTH,
READY_CLEARANCE and TABLE_MARGIN are our choices (protocol change log, E2a registration).
"""
import math

import numpy as np

GRIPPER_STEPS = 6
READY_HEIGHT = 0.15
READY_CLEARANCE = 0.05
PRESS_DEPTH = 0.015
TABLE_MARGIN = 0.005
TOP_DOWN_WXYZ = (0.0, 1.0, 0.0, 0.0)
STICK_TASKS = ("PatternLock", "RouteStick")
# Panda gripper controller range; the normalized command maps -1..1 onto it.
GRIPPER_LOW, GRIPPER_HIGH = -0.01, 0.04
# e5 macros pick / place / push (adapter macros=True). The numbers come from the e5 design doc
# (docs/e5_expanded_x_and_tools_design.md section 4.1); PUSH_LIFT and the empty-gripper hold of place
# are our choices (protocol change log, e5 registration). GRASP_MAX is amended from the design doc's 0.032
# to 0.050: a held 4 cm cube read 0.036-0.038, and 0.0433 when held at a slight yaw (protocol change log,
# e5 smoke rounds 2-3).
MACRO_HOVER = 0.10
PICK_MIN_Z = 0.018
PICK_CLOSE_STEPS = 10
PICK_LIFT = 0.12
PLACE_HOVER = 0.12
PLACE_RELEASE = 0.04
PUSH_HEIGHT = 0.022
PUSH_LIFT = 0.10
GRASP_MIN, GRASP_MAX = 0.005, 0.050
MACROS = ("pick", "place", "push")


def gripper_opening(qpos):
    """Gripper opening in metres: twice the first finger joint (as the bundled kinematics.py)."""
    return 2.0 * float(np.asarray(qpos).reshape(-1)[7])


def is_grasping(opening):
    return GRASP_MIN <= float(opening) <= GRASP_MAX


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def top_down(yaw=0.0):
    """wxyz of the top-down TCP turned by yaw (rad) about world z; at 0 the fingers close along y."""
    return quat_mul((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)), TOP_DOWN_WXYZ)


def gripper_command_from_state(finger_position):
    """Normalized command that holds the fingers where they are (state dim 7 is one finger, m)."""
    value = 2 * (float(finger_position) - GRIPPER_LOW) / (GRIPPER_HIGH - GRIPPER_LOW) - 1
    return float(np.clip(value, -1.0, 1.0))


def build_planner(env):
    """ManiSkill's Panda screw planner for the current episode's robot (no visuals, no printing)."""
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    return PandaArmMotionPlanningSolver(env, debug=False, vis=False, base_pose=env.unwrapped.agent.robot.pose,
                                        visualize_target_grasp_pose=False, print_env_info=False)


def _np(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


class PrimitiveRun:
    """One move / press action; next_chunk(n) returns up to n action rows, None when it is done."""

    def __init__(self, solver, action, gripper_hold):
        self.solver, self.raw = solver, solver.base_env
        self.control, self.gripper_cmd = action.control, float(gripper_hold)
        self.segments, self.log = [], []
        self.status, self.emitted, self.pending, self.clamped = "running", 0, None, False
        target = None if action.target is None else [float(v) for v in action.target]
        if action.control == "move":
            if target is None:
                self.segments.append(("grip", float(action.gripper), GRIPPER_STEPS))
            else:
                self.clamped = target[2] < TABLE_MARGIN
                target[2] = max(target[2], TABLE_MARGIN)
                quat = self._tcp()[1] if action.yaw is None else top_down(float(action.yaw))
                grip = self.gripper_cmd if action.gripper is None else float(action.gripper)
                self.segments.append(("screw", target, quat, grip))
        elif action.control == "press":
            x, y, z = target
            quat = top_down(float(action.yaw or 0.0))
            ready = [x, y, max(READY_HEIGHT, z + READY_CLEARANCE)]
            down = [x, y, max(z - PRESS_DEPTH, TABLE_MARGIN)]
            self.clamped = z - PRESS_DEPTH < TABLE_MARGIN
            self.segments += [("screw", ready, quat, self.gripper_cmd), ("grip", -1.0, GRIPPER_STEPS),
                              ("screw", down, quat, -1.0), ("screw", ready, quat, -1.0)]
        elif action.control in MACROS:
            self._macro(action, target)
        else:
            raise ValueError(f"Not a primitive: {action.control}")
        self.goal = next((s[1] for s in reversed(self.segments) if s[0] == "screw"), None)

    def _macro(self, action, target):
        x, y, z = target
        quat = top_down(float(action.yaw or 0.0))

        def at(px, py, pz):
            self.clamped = self.clamped or pz < TABLE_MARGIN
            return [px, py, max(pz, TABLE_MARGIN)]

        if action.control == "pick":
            self.segments += [("screw", at(x, y, z + MACRO_HOVER), quat, 1.0),
                              ("screw", at(x, y, max(z, PICK_MIN_Z)), quat, 1.0),
                              ("grip", -1.0, PICK_CLOSE_STEPS), ("screw", at(x, y, z + PICK_LIFT), quat, -1.0)]
        elif action.control == "place":
            self.opening_before = gripper_opening(self._qpos())
            if not is_grasping(self.opening_before):
                # Nothing to place: the action becomes a one-step hold (next_chunk) with this status.
                self.status = "empty_gripper"
                return
            self.segments += [("screw", at(x, y, z + PLACE_HOVER), quat, -1.0),
                              ("screw", at(x, y, z + PLACE_RELEASE), quat, -1.0),
                              ("grip", 1.0, GRIPPER_STEPS), ("screw", at(x, y, z + PLACE_HOVER), quat, 1.0)]
        else:
            x1, y1 = float(action.target_end[0]), float(action.target_end[1])
            grip = self.gripper_cmd if action.gripper is None else float(action.gripper)
            self.segments += [("screw", [x, y, PUSH_HEIGHT + MACRO_HOVER], quat, grip),
                              ("screw", [x, y, PUSH_HEIGHT], quat, grip),
                              ("screw", [x1, y1, PUSH_HEIGHT], quat, grip),
                              ("screw", [x1, y1, PUSH_HEIGHT + PUSH_LIFT], quat, grip)]

    def _qpos(self):
        return _np(self.raw.agent.robot.get_qpos())[0].astype(np.float64)

    def _tcp(self):
        pose = self.raw.agent.tcp.pose
        return _np(pose.p).reshape(-1)[:3].astype(np.float64), tuple(float(v) for v in _np(pose.q).reshape(-1)[:4])

    def _hold_rows(self, n, grip):
        arm = self._qpos()[:7]
        return np.array([np.append(arm, grip) for _ in range(n)], dtype=np.float32)

    def _plan(self, segment):
        if segment[0] == "grip":
            _, grip, n = segment
            self.gripper_cmd = grip
            self.log.append({"kind": "grip", "gripper": grip, "status": "Success", "steps": n})
            return self._hold_rows(n, grip)
        _, xyz, quat, grip = segment
        try:
            result = self.solver.planner.plan_screw(np.array([*xyz, *quat], dtype=np.float64), self._qpos(),
                                                    time_step=self.raw.control_timestep, use_point_cloud=False)
        except RuntimeError as exc:
            # e5 fix A: mplib's time parameterization (Planner.TOPP) raises "Fail to parameterize path" on
            # some screw paths; that is a failed plan like any other (protocol change log, e5 fix A).
            result = {"status": f"ParameterizeError: {exc}"}
        entry = {"kind": "screw", "goal": [round(v, 4) for v in xyz], "status": str(result.get("status"))}
        self.log.append(entry)
        if result.get("status") != "Success":
            entry["steps"] = 0
            return None
        path = np.asarray(result["position"], dtype=np.float64).reshape(-1, 7)
        entry["steps"] = len(path)
        self.gripper_cmd = grip
        return np.hstack([path, np.full((len(path), 1), grip)]).astype(np.float32)

    def next_chunk(self, n):
        while self.pending is None or len(self.pending) == 0:
            if not self.segments or self.status == "unreachable":
                if self.status == "running":
                    self.status = "reached"
                if self.emitted == 0:
                    # The runner needs at least one executed step per action.
                    self.pending = self._hold_rows(1, self.gripper_cmd)
                    break
                return None
            rows = self._plan(self.segments.pop(0))
            if rows is None:
                self.status = "unreachable"
                self.segments = []
            else:
                self.pending = rows
        out, self.pending = self.pending[:n], self.pending[n:]
        self.emitted += len(out)
        return out

    def report(self):
        """Execution fields for the tracker: status, per-segment plans, where the TCP ended up."""
        done = not self.segments and (self.pending is None or len(self.pending) == 0)
        if self.status in ("unreachable", "empty_gripper"):
            status = self.status
        else:
            status = "reached" if done else "truncated"
        tcp = self._tcp()[0]
        out = {"primitive": self.control, "primitive_status": status,
               "primitive_segments": self.log, "primitive_steps": self.emitted,
               "tcp_position": [round(float(v), 4) for v in tcp], "gripper_command": self.gripper_cmd,
               "target_clamped": self.clamped}
        if self.goal is not None:
            out["tcp_error_m"] = round(float(np.linalg.norm(tcp - np.asarray(self.goal))), 4)
        if self.control in MACROS:
            opening = gripper_opening(self._qpos())
            out["gripper_opening"] = round(opening, 4)
            if self.control == "pick":
                out["grasp_verified"] = is_grasping(opening)
            if self.control == "place":
                out["gripper_opening_before"] = round(self.opening_before, 4)
        return out

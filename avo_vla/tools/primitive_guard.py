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

"""Runtime kinematic guard for the move / press primitives (e4 factor D; the kinematic guard specification 4.2).

Active only with an adapter that declares primitive_guard=True. Before a move / press executes any step,
check() applies four rules; any violation rejects the motion, and the env tool runs one policy chunk
instead (RoboMMEEnvTool._guard_fallback):
- R2 workspace: the target lies outside the task's box of train-demo TCP positions, widened by the
  envelope's margin (scripts/e4/guard_envelope.py);
- R3 distance: the action is not marked intercept=True and the target is farther from the current TCP
  than the task's d_task (the farthest the TCP moves within one expert subgoal segment in the demos);
- R4 no-op: a move with a target less than NOOP_DISTANCE from the TCP, yaw None, and gripper None or
  within NOOP_GRIPPER of the last gripper command (a press always descends, so R4 is for move only;
  a move with target=None, a gripper command alone, is never rejected);
- R1 planning: every screw segment, planned in order from the joint positions the previous plan ends
  at, must plan (preplan()). Execution still plans lazily from the actual joint positions, exactly as
  without the guard, so an accepted motion runs the same steps.
R2-R4 are cheap and all evaluated; R1 is planned only when none of them fired. rule is the first
violation in RULE_ORDER, violations all of them.
"""
import hashlib
from pathlib import Path

import numpy as np

RULE_ORDER = ("R2", "R3", "R4", "R1")
NOOP_DISTANCE = 0.01
NOOP_GRIPPER = 0.05
ROOT = Path(__file__).resolve().parents[2]


def load_envelope(path, sha256):
    """The envelope JSON; a relative path is taken from the code tree root. The sha256 must match."""
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    data = p.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if sha256 and digest != sha256:
        raise ValueError(f"guard envelope {p} has sha256 {digest}, adapter expects {sha256}")
    import json
    return json.loads(data)


def preplan(run):
    """(ok, segments): plans every screw segment of a PrimitiveRun that has not started, in order, each
    from the joint positions the previous plan ends at (grip segments do not move the arm). Nothing is
    executed or logged in the run."""
    q = run._qpos()
    out = []
    for index, segment in enumerate(run.segments):
        if segment[0] != "screw":
            continue
        _, xyz, quat, _ = segment
        result = run.solver.planner.plan_screw(np.array([*xyz, *quat], dtype=np.float64), q,
                                               time_step=run.raw.control_timestep, use_point_cloud=False)
        status = str(result.get("status"))
        out.append({"segment": index, "goal": [round(float(v), 4) for v in xyz], "status": status})
        if result.get("status") != "Success":
            return False, out
        path = np.asarray(result["position"], dtype=np.float64).reshape(-1, 7)
        if len(path):
            q = np.concatenate([path[-1], q[7:]])
    return True, out


def check(action, tcp, last_gripper, task_envelope, plan):
    """(rule or None, violations, detail). plan() runs R1 and returns preplan()'s (ok, segments)."""
    violations, detail = [], {}
    if action.target is not None:
        target = np.asarray(action.target, dtype=np.float64)
        distance = float(np.linalg.norm(target - np.asarray(tcp, dtype=np.float64)))
        detail.update(target=[round(float(v), 4) for v in target], tcp=[round(float(v), 4) for v in tcp],
                      target_distance_m=round(distance, 4), intercept=bool(action.intercept))
        lo, hi = task_envelope["box_min_guard"], task_envelope["box_max_guard"]
        outside = [axis for i, axis in enumerate("xyz") if not lo[i] <= target[i] <= hi[i]]
        if outside:
            violations.append("R2")
            detail["outside_axes"] = outside
        if not action.intercept and distance > task_envelope["d_task"]:
            violations.append("R3")
            detail["d_task"] = task_envelope["d_task"]
        if (action.control == "move" and distance < NOOP_DISTANCE and action.yaw is None
                and (action.gripper is None or abs(float(action.gripper) - float(last_gripper)) < NOOP_GRIPPER)):
            violations.append("R4")
    if not violations:
        ok, segments = plan()
        detail["preplan"] = segments
        if not ok:
            violations.append("R1")
    violations.sort(key=RULE_ORDER.index)
    return (violations[0] if violations else None), violations, detail

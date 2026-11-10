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

"""RoboMME motion primitives and the VLA control (the action half of the tool layer).

Motions, gripper and hold: the E7-A primitives (scripts/e7/ms3/primitives.py, imported read-only and unchanged): each
action is a list of segments planned lazily with ManiSkill's mplib screw / RRTConnect planner (robot model only, no
scene collision), rows are pd_joint_pos actions (7 arm joint targets + gripper command, +1 open, -1 closed), which is
also RoboMME's action space (BenchmarkEnvBuilder action_space "joint_angle"). The stress run's refused motion plans
with E7-A's _FailingPlanner (scripts/e7/ms3agent/runtime.py), as the E8 ms test track.

Policy: the VLA E1 ran (MME-VLA GroundSG, mme_vla_suite symbolic-grounded-subgoal step 79999, served by
scripts/e11/serve_mm_policy.py), in closed loop for n env steps, as E1's policy action (avo_vla/tools/env_tools.py
execute_subgoal with the symbolic language mode): every VLA_EXEC_STEPS env steps the client sends the front and wrist
images and the 8-number joint state of the last env step (RoboMME's own observation, env.Episode.vla_element), the
episode's task goal as the prompt and the instruction as the subgoal (None: the task goal alone), and runs the first
VLA_EXEC_STEPS rows of the returned chunk (fewer when the action or the budget has fewer steps left). The rows go to
the env as they are (E1). Each Episode has its own connection, opened at its first policy action and reset with
E1's policy seed POLICY_SEED, so every episode's VLA samples start from the same random state (E1's reset_env).
"""
import os
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np

from avo_vla.tools import primitives as _AP
from x_harness.benchmarks.maniskill import primitives as _M
from x_harness.benchmarks.maniskill.env import _FailingPlanner  # noqa: F401

# the macro numbers the facts texts state (facts.CODE_NUMBERS; check_track.py compares them)
MACRO = {name: getattr(_AP, name) for name in (
    "MACRO_HOVER", "PICK_MIN_Z", "PICK_CLOSE_STEPS", "PICK_LIFT", "PLACE_HOVER", "PLACE_RELEASE", "GRIPPER_STEPS",
    "PUSH_LIFT", "TABLE_MARGIN", "GRASP_MIN", "GRASP_MAX")}
GRASP_MIN, GRASP_MAX = _M.GRASP_MIN, _M.GRASP_MAX
quat_to_mat, mat_to_quat, tcp_quat, tcp_angles = _M.quat_to_mat, _M.mat_to_quat, _M.tcp_quat, _M.tcp_angles
gripper_opening, is_grasping, build_planner, PrimitiveRun = (_M.gripper_opening, _M.is_grasping, _M.build_planner,
                                                             _M.PrimitiveRun)

ACTION_DIM = 8                    # 7 joint targets + gripper (E1's adapter action_dim)
VLA_EXEC_STEPS = 16               # E1's adapter chunk_size: rows of each chunk run before the VLA is queried again
POLICY_SEED = 7                   # E1's reset_env policy_seed
VLA_TIMEOUT_S = 120               # E1's request_timeout
VLA_POLICY_TYPE = "mme_vla_suite"
VLA_CHECKPOINT_TAIL = ("symbolic-grounded-subgoal", "79999")


class VLAClient:
    """E1's websocket client (avo_vla/tools/policy_transport.PolicyTransport) of the server at E8_VLA_URL: checks the
    server's metadata against E1's GroundSG (checkpoint, policy type, symbolic subgoals, no history buffer, the pinned
    XLA numerics) and resets the connection's policy seed. act(element) -> (N, 8) float32 rows, N >= 1 (E1's
    PolicyAdapter.validate_actions)."""

    def __init__(self, url=None):
        from avo_vla.harness.contracts import InfrastructureError
        from avo_vla.tools.policy_numerics import expected_numerics
        from avo_vla.tools.policy_transport import PolicyTransport
        self.InfrastructureError = InfrastructureError
        self.url = (url or (os.environ.get("XHARNESS_POLICY_URL") or os.environ.get("E8_VLA_URL")) or "").rstrip("/")
        if not self.url:
            raise InfrastructureError("XHARNESS_POLICY_URL is not set: the VLA server (tracks/mm/vla_server.sh) is not running")
        parsed = urllib.parse.urlparse(self.url)
        self.transport = PolicyTransport(parsed.hostname, parsed.port, VLA_TIMEOUT_S)
        meta = self.metadata = self.transport.metadata
        checkpoint = Path(str(meta.get("checkpoint", "")))
        expected = {"policy_type": VLA_POLICY_TYPE, "symbolic_subgoals": True, "streaming_history_buffer": False,
                    "seeded_reset": True, "numerics": expected_numerics(VLA_POLICY_TYPE, checkpoint)}
        bad = {k: meta.get(k) for k, v in expected.items() if meta.get(k) != v}
        if (checkpoint.parent.name, checkpoint.name) != VLA_CHECKPOINT_TAIL:
            bad["checkpoint"] = str(checkpoint)
        if bad:
            self.close()
            raise InfrastructureError(f"VLA server {self.url} is not E1's GroundSG: {bad}")
        self.transport.reset(POLICY_SEED)
        self.calls, self.seconds = 0, 0.0

    def act(self, element):
        started = time.monotonic()
        try:
            reply = self.transport.infer(element)
        finally:
            self.calls += 1
            self.seconds += time.monotonic() - started
        try:
            actions = np.asarray(reply.get("actions", []), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise self.InfrastructureError("Non-numeric policy actions") from exc
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != ACTION_DIM \
                or not np.isfinite(actions).all():
            raise self.InfrastructureError(f"VLA server {self.url} returned actions of shape {actions.shape}")
        return actions

    def close(self):
        try:
            self.transport.close()
        except Exception:  # noqa: BLE001
            pass


class PolicyRun:
    """One validated policy action: next_chunk(n) returns up to n rows of the VLA (None when its steps are used up),
    querying the VLA whenever the rows of its last chunk have run."""

    def __init__(self, ep, action, gripper_hold):
        self.ep, self.control, self.gripper_cmd = ep, "policy", float(gripper_hold)
        self.instruction, self.left = action["instruction"], int(action["steps"])
        self.queue, self.emitted, self.vla_calls = [], 0, 0
        self.entry = {"kind": "policy", "instruction": self.instruction, "status": "Success", "steps": 0,
                      "vla_calls": 0}

    def next_chunk(self, n):
        if self.left <= 0 or n <= 0:
            return None
        if not self.queue:
            if self.ep.vla is None:
                self.ep.vla = VLAClient()
            chunk = self.ep.vla.act(self.ep.vla_element(self.instruction))
            self.queue = list(chunk[:min(VLA_EXEC_STEPS, self.left)])
            self.vla_calls += 1
            self.entry["vla_calls"] = self.vla_calls
        out, self.queue = self.queue[:n], self.queue[n:]
        self.left -= len(out)
        self.emitted += len(out)
        self.entry["steps"] = self.emitted
        self.gripper_cmd = float(np.clip(out[-1][ACTION_DIM - 1], -1.0, 1.0))
        return np.asarray(out, dtype=np.float32)

    def report(self):
        tcp = self.ep.tcp_state()
        return {"control": "policy", "status": "reached" if self.left <= 0 else "truncated",
                "segments": [dict(self.entry)], "steps": self.emitted, "tcp_xyz": tcp["xyz"],
                "gripper_command": self.gripper_cmd, "gripper_opening_m": tcp["gripper_opening_m"],
                "vla_calls": self.vla_calls}

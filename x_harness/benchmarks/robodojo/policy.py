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

"""R-X3 / R-X3-prim (Exp C1-a): an offline-synthesized state-machine program drives the R-L2 tools.

No model runs in the episode. A program written before the run (x3_contract.py
defines what it may do) is called at every decision point and picks one of

    policy  hand both arms to pi0.5 for n env steps (R-L2's run_policy, unchanged)
    move    move_eef targets, the Inspect EEF agent's cuRobo motion
    hold    hold both arms and grippers for n env steps

as its arm allows (x3_contract.ARM_CONTROLS: R-X3 all three, R-L2-fm's tools;
R-X3-prim move and hold, R-L3-fm's tools), and may call vision.detect, the
FM server of R-L2-fm and R-L3-fm (Grounding DINO + SAM 2) on any of the three
current camera images. It never sees depth or camera calibration, which keeps
it at their perception. After an action it gets back how many steps ran, the
per-step end-effector states and, for a move, the arrival error.

Program errors (exception, timeout, invalid action) are the candidate's: they end
the episode as a capability failure, scored 0. Server, transport and env errors
are infrastructure, as in R-L2.
"""

from __future__ import annotations

import base64
import hashlib
import threading
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.policy.RoboDojo_Agent_L2_Pi05.policy import (
    RUN_POLICY,
    CompositePolicy,
    FmClient,
    ObsTap,
)
from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect.policy import (
    CapabilityFailure,
    InfrastructureFailure,
    vision_model_view_array,
)
from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect.trace import env_step
from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect.types import (
    Action,
    ActionChunk,
    Observation,
)
from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect_EEF import pose

from . import x3_contract as contract

MOVE_TOOL = "move_eef"


class TrajectoryTap(ObsTap):
    """R-L2's tap, also keeping the end-effector state of every get_obs.

    The deploy loop calls get_obs after every env step, so between two decision
    points this is the per-step trajectory of whatever ran. Entries are deduped
    by env step (the decision-time get_obs repeats the last executed state).
    """

    def __init__(self, task_env: Any) -> None:
        super().__init__(task_env)
        object.__setattr__(self, "_trajectory", [])

    def get_obs(self, *args: Any, **kwargs: Any) -> Any:
        obs = super().get_obs(*args, **kwargs)
        state = obs.get("state") if isinstance(obs, dict) else None
        if isinstance(state, dict):
            entry = {"env_step": self.last_obs_env_step}
            for key in ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"):
                if key in state:
                    entry[key] = np.asarray(state[key], dtype=np.float64).reshape(-1).copy()
            trajectory = self._trajectory
            if trajectory and trajectory[-1]["env_step"] == entry["env_step"]:
                trajectory[-1] = entry
            else:
                trajectory.append(entry)
        return obs

    def drain(self) -> list[dict[str, Any]]:
        out = list(self._trajectory)
        self._trajectory.clear()
        return out


class _NoLLMClient:
    """Stands in for the Azure client: an X3 episode makes no model calls."""

    def complete(self, messages: Any, tools: Any) -> dict[str, Any]:
        raise InfrastructureFailure("the X3 runtime makes no LLM calls")


def _package_sha1() -> str:
    here = Path(__file__).resolve().parent
    digest = hashlib.sha1()
    for path in sorted(here.glob("*")):
        if path.suffix in {".py", ".yml"} and path.is_file():
            digest.update(path.name.encode("utf-8"))
            digest.update(hashlib.sha1(path.read_bytes()).digest())
    return digest.hexdigest()


def _instruction_text(raw: Any) -> str:
    if isinstance(raw, (list, tuple)) and len(raw) == 1:
        raw = raw[0]
    return "" if raw is None else str(raw)


class X3Policy(CompositePolicy):
    """R-L2's composite with the LLM loop replaced by one synthesized program."""

    def __init__(
        self,
        *,
        program_path: Path,
        allow_policy: bool,
        allow_move: bool,
        obs_tap: TrajectoryTap,
        fm_client: FmClient,
        **kwargs: Any,
    ) -> None:
        program_path = Path(program_path)
        if not program_path.is_absolute() or not program_path.is_file():
            raise InfrastructureFailure(f"X3 program {program_path} is not an absolute path to a file")
        self._program_path = program_path
        self._program_bytes = program_path.read_bytes()
        self._program_sha256 = hashlib.sha256(self._program_bytes).hexdigest()
        self._allow_policy = bool(allow_policy)
        self._allow_move = bool(allow_move)
        try:
            self._allowed = contract.arm_controls(allow_policy=self._allow_policy, allow_move=self._allow_move)
        except ValueError as error:
            raise InfrastructureFailure(str(error)) from error
        kwargs.setdefault("client", _NoLLMClient())
        super().__init__(obs_tap=obs_tap, fm_client=fm_client, **kwargs)
        if self._max_steps != contract.MAX_STEPS:
            raise InfrastructureFailure(
                f"move_eef/run_policy cap is {self._max_steps} env steps; the X3 contract "
                f"assumes {contract.MAX_STEPS}"
            )

    def reset(self) -> None:
        self._program: Any = None
        self._decisions = 0
        self._controls = {"policy": 0, "hold": 0, "move": 0}
        self._move_failures = {"unreachable": 0, "invalid": 0}
        self._program_seconds = 0.0
        self._program_max_seconds = 0.0
        self._pending: dict[str, Any] | None = None
        self._vision_infra: BaseException | None = None
        self._vision = contract.Vision(self._detect)
        self._alarm = threading.current_thread() is threading.main_thread()
        super().reset()

    # ------------------------------------------------------------------ #
    # What the program sees
    # ------------------------------------------------------------------ #

    def _detect(self, image: np.ndarray, text: Any, threshold: float | None) -> list:
        assert self._fm is not None
        payload: dict[str, Any] = {
            "image": {
                "__array__": base64.b64encode(image.tobytes()).decode("ascii"),
                "dtype": "uint8",
                "shape": list(image.shape),
            },
            "text": text,
        }
        if threshold is not None:
            payload["threshold"] = threshold
        try:
            return self._fm._post("detect", payload)
        except InfrastructureFailure as error:
            # Kept, so a program that catches BaseException cannot hide it.
            self._vision_infra = error
            raise

    def _arm_values(self, flange: Any, gripper: Any, where: str) -> dict[str, float]:
        flange = np.asarray(flange if flange is not None else [], dtype=np.float64).reshape(-1)
        gripper = np.asarray(gripper if gripper is not None else [], dtype=np.float64).reshape(-1)
        if flange.size < 7 or not np.isfinite(flange[:7]).all() or np.linalg.norm(flange[3:7]) <= 1e-8 \
                or gripper.size < 1 or not np.isfinite(gripper[0]):
            raise InfrastructureFailure(f"RoboDojo reported no usable end-effector state ({where})")
        return contract.arm_state(pose, flange[:7], gripper[0])

    def _program_obs(self, observation: Observation) -> dict[str, Any]:
        state = observation.state
        current = observation.extra.get("env_step")
        if not isinstance(current, int):
            raise InfrastructureFailure("observation carries no env_step")
        try:
            images = contract.canonical_images(
                {name: vision_model_view_array(image, name, self._env)
                 for name, image in observation.images.items()}
            )
        except ValueError as error:
            raise InfrastructureFailure(f"X3 camera mapping failed: {error}") from error
        remaining = observation.remaining_steps
        step_lim = getattr(self._obs_tap, "step_lim", None)
        if remaining is None or step_lim is None:
            raise InfrastructureFailure("RoboDojo reported no step limit")
        return contract.program_obs(
            instruction=_instruction_text(observation.instruction),
            images=images,
            left=self._arm_values(state.get("left_ee_pose"), state.get("left_ee_joint_state"), "left"),
            right=self._arm_values(state.get("right_ee_pose"), state.get("right_ee_joint_state"), "right"),
            env_step=current,
            remaining_steps=int(remaining),
            step_lim=int(step_lim),
            control_hz=float(self.action_spec.control_hz),
            controls=self._allowed,
        )

    def _trajectory(self) -> list[dict[str, Any]]:
        out = []
        for entry in self._obs_tap.drain():
            where = f"env step {entry.get('env_step')}"
            out.append({
                "env_step": entry.get("env_step"),
                "left": self._arm_values(entry.get("left_ee_pose"), entry.get("left_ee_joint_state"), where),
                "right": self._arm_values(entry.get("right_ee_pose"), entry.get("right_ee_joint_state"), where),
            })
        return out

    def _arrival(self, observation: Observation) -> dict[str, dict[str, float]] | None:
        pending, self._last_targets = self._last_targets, {}
        if not pending:
            return None
        out = {}
        for arm, target in sorted(pending.items()):
            measured = self._measured_pose(observation, arm)
            if measured is None:
                raise InfrastructureFailure(f"RoboDojo reported no usable {arm}_ee_pose")
            reached = pose.pose_to_values(measured)
            wanted = pose.pose_to_values(target)
            out[arm] = {
                "position_m": float(np.linalg.norm(
                    [reached[axis] - wanted[axis] for axis in pose.POSITION_AXES])),
                "angle_deg": float(pose.orientation_error_deg(measured[3:7], target[3:7])),
            }
        return out

    def _finish_outcome(self, observation: Observation) -> dict[str, Any]:
        pending = self._pending
        assert pending is not None
        self._pending = None
        executed = int(pending["executed_steps"])
        status = pending["status"]
        if status == "accepted":
            wanted = pending["requested_steps"]
            status = "done" if wanted is None or executed >= wanted else "short"
        return {
            "control": pending["control"],
            "requested_steps": pending["requested_steps"],
            "executed_steps": executed,
            "status": status,
            "detail": pending["detail"],
            "note": pending["note"],
            "targets": pending["targets"],
            "arrival_error": self._arrival(observation) if pending["control"] == "move" else None,
            "trajectory": self._trajectory(),
        }

    # ------------------------------------------------------------------ #
    # Control
    # ------------------------------------------------------------------ #

    def act(self, observation: Observation) -> ActionChunk:
        if self._vla_remaining > 0:
            return self._vla_chunk(observation)
        return self._decide(observation)

    def _call(self, fn: Any, *args: Any) -> Any:
        """One program call, bounded by the call timeout and what is left of the episode budget."""
        left = contract.PROGRAM_SECONDS_PER_EPISODE - self._program_seconds
        budget_bound = left < contract.PROGRAM_CALL_TIMEOUT_S
        if left <= 0:
            raise contract.ProgramError(
                f"the program used its {contract.PROGRAM_SECONDS_PER_EPISODE:g}s episode budget")
        self._vision.start_window()
        started = time.monotonic()
        try:
            return contract.call_program(fn, *args, timeout_s=min(contract.PROGRAM_CALL_TIMEOUT_S, left))
        except contract.ProgramError as error:
            if budget_bound and time.monotonic() - started >= left:
                raise contract.ProgramError(
                    f"{error} (the rest of its {contract.PROGRAM_SECONDS_PER_EPISODE:g}s episode budget)"
                ) from None
            raise
        finally:
            elapsed = time.monotonic() - started
            self._program_seconds += elapsed
            self._program_max_seconds = max(self._program_max_seconds, elapsed)
            if self._vision_infra is not None:
                raise self._vision_infra

    def _decide(self, observation: Observation) -> ActionChunk:
        self.prepare(observation)
        first = self._program is None
        record: dict[str, Any] = {
            "kind": "x3_decision",
            "decision": self._decisions,
            "policy_step": observation.step,
            "env_step": observation.extra.get("env_step"),
            "call": "set_task" if first else "update_step",
        }
        detect_before = self._vision.calls
        try:
            if first:
                self._obs_tap.drain()
                self._program = contract.load_program(self._program_path)
                obs = self._program_obs(observation)
                self._call(self._program.set_task, obs["instruction"], obs, self._vision)
            else:
                outcome = self._finish_outcome(observation)
                record["previous_outcome"] = {
                    key: value for key, value in outcome.items() if key != "trajectory"
                } | {"trajectory_len": len(outcome["trajectory"])}
                obs = self._program_obs(observation)
                self._call(self._program.update_step, outcome, obs, self._vision)
            action = contract.validate_action(
                self._call(self._program.get_action), controls=self._allowed, pose_mod=pose
            )
        except contract.ProgramError as error:
            record["detect_calls"] = self._vision.calls - detect_before
            record["program_error"] = str(error)[:4000]
            self._transcript.append(record)
            raise CapabilityFailure(f"X3 program error: {str(error)[:600]}") from None
        record["detect_calls"] = self._vision.calls - detect_before
        record["action"] = action
        self._decisions += 1
        self._controls[action["control"]] += 1
        chunk, status, detail = self._execute(action, observation)
        record["status"] = status
        if detail:
            record["detail"] = detail
        self._transcript.append(record)
        self._pending = {
            "control": action["control"],
            "requested_steps": action["steps"],
            "targets": action["targets"],
            "note": action["note"],
            "status": status,
            "detail": detail,
            "executed_steps": 0,
        }
        trace = dict(chunk.meta.get("trace") or {})
        trace["x3"] = {key: record[key] for key in ("decision", "call", "action", "status", "detect_calls")}
        return dc_replace(chunk, meta={**chunk.meta, "trace": trace})

    def _execute(
        self, action: dict[str, Any], observation: Observation
    ) -> tuple[ActionChunk, str, str]:
        control = action["control"]
        if control == "policy":
            outcome = super()._handle_motion(
                RUN_POLICY, {"steps": action["steps"], "note": action["note"]}, observation
            )
            if outcome.chunk is None:
                raise InfrastructureFailure(f"run_policy refused a validated request: {outcome.tool_result}")
            return outcome.chunk, "accepted", ""
        if control == "hold":
            return self._hold_chunk(observation, action["steps"]), "accepted", ""
        outcome = super()._handle_motion(
            MOVE_TOOL, {"targets": action["targets"], "note": action["note"]}, observation
        )
        if outcome.chunk is not None:
            return outcome.chunk, "accepted", ""
        # Nothing moved. One held step keeps the episode advancing, so a
        # program that keeps asking for the impossible still runs out of time.
        status = "invalid" if outcome.repairable else "unreachable"
        self._move_failures[status] += 1
        self._last_targets = {}
        return self._hold_chunk(observation, 1), status, outcome.tool_result

    def _hold_chunk(self, observation: Observation, steps: int) -> ActionChunk:
        data = self._held_action_data(observation)
        return ActionChunk(
            actions=[Action(data={k: v.copy() for k, v in data.items()}) for _ in range(steps)],
            control_hz=self.action_spec.control_hz,
            meta={"trace": {"tool": "x3_hold", "planned_waypoints": steps}},
        )

    def confirm_executed(self, played: int) -> None:
        if self._pending is not None:
            self._pending["executed_steps"] += int(played)
        super().confirm_executed(played)

    def audit_config(self) -> dict[str, Any]:
        config = super().audit_config()
        config["adapter"] = "robodojo-agent-x3-pi05"
        config["planner"] = "offline-x3-program"
        config["model"] = None
        config["prompt"] = None
        config["x3_code_sha1"] = _package_sha1()
        config["policy_config"]["perception"] = {
            "tool": "vision.detect",
            "server": self._fm.config if self._fm is not None else None,
            "calls": self._vision.calls,
            "phrases": self._vision.phrases,
            "seconds": round(self._vision.seconds, 3),
        }
        config["policy_config"]["x3"] = {
            "program": str(self._program_path),
            "program_sha256": self._program_sha256,
            "allow_policy": self._allow_policy,
            "allow_move": self._allow_move,
            "allowed_controls": list(self._allowed),
            "decisions": self._decisions,
            "controls": dict(self._controls),
            "move_failures": dict(self._move_failures),
            "program_seconds": round(self._program_seconds, 3),
            "program_max_call_seconds": round(self._program_max_seconds, 3),
            "call_timeout_s": contract.PROGRAM_CALL_TIMEOUT_S,
            "episode_program_budget_s": contract.PROGRAM_SECONDS_PER_EPISODE,
            "timeout_enforced": self._alarm,
            "max_steps": contract.MAX_STEPS,
            "detect_calls_per_program_call": contract.DETECT_CALLS_PER_PROGRAM_CALL,
            "detect_calls_per_episode": contract.DETECT_CALLS_PER_EPISODE,
        }
        return config

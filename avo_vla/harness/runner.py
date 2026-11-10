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

"""Closed-loop episode runner with explicit runtime modes and auditable failure states."""
import hashlib
import inspect
import json
import logging
import time
import types
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np

from avo_vla.harness.contracts import CandidateError, InfrastructureError, runtime_observation
from avo_vla.modules.base_tracker import ExecutionAction

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Control the policy through execute_subgoal(prompt, num_steps).
Use only the declared policy capabilities. Return one JSON tool_call with name
execute_subgoal and args prompt, num_steps. Do not assume atomic text instructions
or text coordinates are supported. The environment reports completion separately."""

class AVOHarnessRunner:
    def __init__(self, frontier_client=None, vlm_judge=None, env_tool=None,
                 knowledge_module_path=None, module_path=None, max_subgoals_per_episode=1200,
                 visual_verify=True, runtime_mode=None, oracle=False, artifact_dir=None, budget=None,
                 oracle_subgoal=None, save_frames=True, subgoal_predictor=None, online_controller=None):
        self.agent = frontier_client
        self.vlm_judge = vlm_judge
        if env_tool is None:
            from avo_vla.tools.env_tools import RoboMMEEnvTool
            env_tool = RoboMMEEnvTool()
        self.env = env_tool
        self.max_subgoals = max_subgoals_per_episode
        self.knowledge_path = knowledge_module_path
        self.module_path = module_path
        disabled = any(str(p).lower() == "none" for p in (module_path, knowledge_module_path) if p is not None)
        self.runtime_mode = runtime_mode or ("native" if disabled else "tracker" if module_path or knowledge_module_path else "agent" if frontier_client else "native")
        if self.runtime_mode not in ("native", "agent", "tracker", "oracle_subgoal", "vlm_subgoal", "online"):
            raise ValueError("runtime_mode must be native, agent, tracker, oracle_subgoal, vlm_subgoal, or online")
        if self.runtime_mode == "agent" and self.agent is None:
            raise ValueError("Agent mode requires a frontier client")
        if self.runtime_mode == "tracker" and (disabled or not (module_path or knowledge_module_path)):
            raise ValueError("Tracker mode requires an explicit module")
        if (self.runtime_mode == "oracle_subgoal") != (oracle_subgoal is not None):
            raise ValueError("oracle_subgoal must be set exactly when runtime_mode is oracle_subgoal")
        if self.runtime_mode == "oracle_subgoal":
            # Upstream OracleSubgoalPredictor protocol: a diagnostic ceiling, never a skill.
            if oracle_subgoal not in ("simple", "grounded"):
                raise ValueError("oracle_subgoal must be simple or grounded")
            if not oracle:
                raise ValueError("Oracle subgoals read privileged benchmark state; pass oracle=True")
            if (module_path or knowledge_module_path) and not disabled:
                raise ValueError("Oracle subgoal mode runs without a tracker module")
        if (self.runtime_mode == "vlm_subgoal") != (subgoal_predictor is not None):
            raise ValueError("subgoal_predictor must be set exactly when runtime_mode is vlm_subgoal")
        if self.runtime_mode == "vlm_subgoal":
            # Upstream VLM-subgoal baseline: public frames only, no tracker.
            if oracle:
                raise ValueError("The VLM subgoal baseline reads public observations only")
            if (module_path or knowledge_module_path) and not disabled:
                raise ValueError("VLM subgoal mode runs without a tracker module")
        if (self.runtime_mode == "online") != (online_controller is not None):
            raise ValueError("online_controller must be set exactly when runtime_mode is online")
        if self.runtime_mode == "online" and (oracle or ((module_path or knowledge_module_path) and not disabled)):
            # e6 Track B: the controller holds any frozen package it runs; it reads public observations only.
            raise ValueError("Online mode runs without oracle state and without a runner tracker module")
        self.online = online_controller
        self.oracle_subgoal = oracle_subgoal
        self.subgoal_predictor = subgoal_predictor
        self.visual_verify = visual_verify
        self.oracle = oracle
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.save_frames = save_frames
        self.budget = budget

    def _load_tracker(self, task_goal, task_name="", init_obs=None, policy_seed=7):
        if self.runtime_mode == "online":
            try:
                self.online.set_task(task_goal, initial_obs=init_obs)
                return self.online
            except InfrastructureError:
                raise
            except Exception as exc:
                raise CandidateError(f"Online controller initialization failed: {exc}") from exc
        if self.runtime_mode != "tracker":
            return None
        path = Path(self.knowledge_path or self.module_path)
        try:
            from avo_vla.evolution.candidate_worker import CandidateProcess
            tracker = CandidateProcess(path, self.vlm_judge, task_name, policy_seed)
            self._call(tracker.set_task, task_goal, initial_obs=init_obs, vision_tool=self.vlm_judge)
            return tracker
        except InfrastructureError:
            raise
        except Exception as exc:
            raise CandidateError(f"Tracker initialization failed: {exc}") from exc

    def _check_perception_error(self):
        client = getattr(self.vlm_judge, "client", None)
        if getattr(client, "last_error", None):
            raise InfrastructureError(client.last_error)

    @staticmethod
    def _call(method, *args, **kwargs):
        params = inspect.signature(method).parameters
        if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        # Do not retry TypeError: the first call may already have mutated state.
        from avo_vla.evolution.execution_limits import deadline
        with deadline():
            return method(*args, **kwargs)

    @staticmethod
    def _call_untimed(method, *args, **kwargs):
        """_call without the deadline: an online controller's calls wait for the model (OnlineLLM bounds them)."""
        params = inspect.signature(method).parameters
        if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        return method(*args, **kwargs)

    def _frame(self, value, directory, name):
        if value is None or directory is None or not self.save_frames:
            return None
        path = directory / (name + ".npy")
        np.save(path, np.asarray(value), allow_pickle=False)
        return str(path.resolve())

    def run_episode(self, task_name, episode_id=0, policy_seed=7):
        started = time.monotonic()
        module = self.knowledge_path or self.module_path
        from avo_vla.evolution.packages import module_hash
        code_hash = module_hash(module) if self.runtime_mode == "tracker" else None
        online = self.runtime_mode == "online"
        if online and self.online.module is not None:
            code_hash = module_hash(self.online.module)
        call = self._call_untimed if online else self._call
        directory = self.artifact_dir / uuid.uuid4().hex if self.artifact_dir else None
        if directory:
            directory.mkdir(parents=True)
        result = {
            "schema_version": 2, "task_name": task_name, "episode_id": episode_id,
            "policy_seed": policy_seed, "dataset": getattr(self.env, "dataset", "unknown"),
            "runtime_mode": self.runtime_mode, "oracle": self.oracle, "oracle_subgoal": self.oracle_subgoal,
            "code_hash": code_hash,
            "success": False, "status": "failure", "termination_reason": "subgoal_budget_exhausted",
            "history": [], "diagnostic_feedback": {}, "task_goal": "", "total_steps": 0,
            "policy": self.env.adapter.describe() if hasattr(self.env, "adapter") else {},
        }
        if self.subgoal_predictor is not None:
            result["subgoal_predictor"] = self.subgoal_predictor.describe()
        tracker = None
        predictor_started = online_started = False
        # Last episode already recorded its failure. Only errors from this attempt
        # may invalidate this rollout, including errors swallowed by a tracker.
        perception_client = getattr(self.vlm_judge, "client", None)
        if perception_client is not None and hasattr(perception_client, "last_error"):
            perception_client.last_error = None
        # FM perception tools (arm I6-fm) count their calls and latency per episode.
        fm_stats = hasattr(self.vlm_judge, "reset_stats") and hasattr(self.vlm_judge, "stats")
        if fm_stats:
            self.vlm_judge.reset_stats()
        try:
            if self.budget:
                self.budget.check()
            if online:  # first, so that the episode's controller stats never hold an earlier episode's
                self.online.start_episode(task_name, episode_id, policy_seed, directory / "online" if directory else None)
                online_started = True
            try:
                obs = self.env.reset_env(task_name, episode_id, policy_seed=policy_seed)
            except Exception as exc:
                raise InfrastructureError(f"Environment reset failed: {exc}") from exc
            result["task_goal"] = obs["task_goal"]
            tracker = self._load_tracker(obs["task_goal"], task_name, runtime_observation(obs, self.oracle), policy_seed)
            self._check_perception_error()
            if self.subgoal_predictor is not None:
                self.subgoal_predictor.start(task_name, obs["task_goal"], obs.get("demo_frames") or [], obs["front_image"])
                predictor_started = True
                self._observe_state()
            result["initial_frame"] = self._frame(obs.get("front_image"), directory, "initial")
            for index in range(1, self.max_subgoals + 1):
                if self.budget:
                    self.budget.check()
                before = call(tracker.get_context_summary) if tracker else ""
                if tracker:
                    action = call(tracker.get_action)
                elif self.runtime_mode == "agent":
                    response = self.agent.query(
                        prompt=json.dumps({"task_goal": obs["task_goal"], "iteration": index,
                                           "capabilities": result["policy"], "history": result["history"][-4:]}, default=str),
                        images=[v for v in (obs.get("front_image"), obs.get("wrist_image")) if v is not None] if self.visual_verify else None,
                        system_prompt=SYSTEM_PROMPT,
                    )
                    if not response.tool_calls or response.tool_calls[0].name != "execute_subgoal":
                        raise InfrastructureError("Frontier response contains no valid execute_subgoal action")
                    args = response.tool_calls[0].args
                    action = ExecutionAction(subgoal_prompt=args.get("prompt"), step_budget=args.get("num_steps", 25))
                elif self.runtime_mode == "oracle_subgoal":
                    # Refreshed every 16-step chunk and passed verbatim, None included,
                    # exactly as upstream eval.py does with OracleSubgoalPredictor.
                    key = f"{self.oracle_subgoal}_subgoal_online"
                    if key not in obs:
                        raise InfrastructureError(f"Environment does not expose {key}")
                    action = ExecutionAction(subgoal_prompt=obs[key], step_budget=16, language_mode="symbolic")
                elif self.runtime_mode == "vlm_subgoal":
                    # Asked before every chunk like upstream get_subgoal; between its scheduled
                    # calls it keeps the last subgoal, None before the first answer.
                    action = ExecutionAction(subgoal_prompt=self.subgoal_predictor.subgoal(self.env.current_step),
                                             step_budget=16, language_mode="symbolic")
                else:
                    action = ExecutionAction(step_budget=16, language_mode="native")
                if not isinstance(action, ExecutionAction):
                    raise CandidateError("get_action() must return ExecutionAction")
                action.validate()
                if action.abort_reason:
                    result["termination_reason"] = action.abort_reason
                    break
                if action.stop_override:
                    result["termination_reason"] = "tracker_stopped_before_success"
                    break
                pre = {k: obs.get(k) for k in ("front_image", "wrist_image")}
                step = self.env.execute_subgoal(action.subgoal_prompt, action.step_budget, action=action)
                if step.get("executed_steps", 0) <= 0:
                    raise InfrastructureError("Environment made no progress")
                vav = {"judgment": "UNKNOWN", "action_completed": False, "reason": "Not verified"}
                terminal = step.get("success_flag") in ("success", "fail") or step.get("stop_flag")
                verify = self.visual_verify and self.vlm_judge is not None and not terminal
                if tracker and hasattr(tracker, "should_verify_step"):
                    verify = verify and call(tracker.should_verify_step)
                if verify:
                    # Timed transitions are explicit tracker policy, never fabricated visual YES.
                    vav = self.vlm_judge.judge_subgoal(
                        task_goal=obs["task_goal"], subgoal=action.subgoal_prompt or obs["task_goal"],
                        pre_front_img=pre.get("front_image"), post_front_img=step.get("front_image"),
                        wrist_img=step.get("wrist_image"), criterion=action.verification_criterion,
                    )
                step["visual_verification"] = vav
                step["action_status"] = {"YES": "completed", "NO": "incomplete"}.get(vav.get("judgment", "").upper(), "unknown")
                record = {
                    "subgoal_index": index, "prompt": action.subgoal_prompt, "action": asdict(action),
                    "steps": step["executed_steps"], "success_flag": step.get("success_flag"),
                    "stop_flag": bool(step.get("stop_flag")), "visual_verification": vav,
                    "state_before": before, "execution": step.get("execution", {}),
                    "pre_front": self._frame(pre.get("front_image"), directory, f"{index}_pre"),
                    "post_front": self._frame(step.get("front_image"), directory, f"{index}_post"),
                    "post_wrist": self._frame(step.get("wrist_image"), directory, f"{index}_wrist"),
                    "sampled_frames": [self._frame(frame, directory, f"{index}_sample{j}") for j, frame in enumerate(step.get("sampled_keyframes", []))] if directory else [],
                }
                result["history"].append(record)
                # Scoring reads benchmark success only, never tracker/VLM belief.
                if step.get("success_flag") == "success":
                    result.update(success=True, status="success", termination_reason="benchmark_success")
                    break
                if terminal:
                    result["termination_reason"] = "environment_terminal"
                    break
                public = runtime_observation(step, self.oracle)
                if tracker:
                    call(tracker.update_step, index, action.subgoal_prompt, public,
                         current_obs=public, vision_tool=self.vlm_judge)
                    record["state_after"] = call(tracker.get_context_summary)
                    self._check_perception_error()
                if self.subgoal_predictor is not None:
                    self.subgoal_predictor.observe(public.get("chunk_frames") or [public["front_image"]])
                    self._observe_state()
                if self.env.current_step >= self.env.max_steps:
                    result["termination_reason"] = "environment_step_budget_exhausted"
                    break
                obs.update(public)
        except InfrastructureError as exc:
            result.update(status="infrastructure_error", termination_reason=str(exc))
        except Exception as exc:
            # Budget exhaustion must propagate to the search driver, preserving best.
            from avo_vla.evolution.experiment_store import BudgetExceeded
            if isinstance(exc, BudgetExceeded):
                raise
            result.update(status="candidate_error", termination_reason=f"{type(exc).__name__}: {exc}")
        finally:
            if online_started:
                result["online"] = self.online.stats()
                self.online.close()
            elif tracker is not None and hasattr(tracker, "close"):
                tracker.close()
            if predictor_started:
                result["vlm_subgoal"] = self.subgoal_predictor.stats()
            if fm_stats:
                result["perception_tools"] = self.vlm_judge.stats()
            result["total_steps"] = getattr(self.env, "current_step", 0)
            result["subgoals_issued"] = len(result["history"])
            try:
                result["diagnostic_feedback"] = self.env.get_diagnostic_feedback()
            except Exception as exc:
                result["diagnostic_error"] = str(exc)
            try:
                result["video"] = self.env.close(success_flag=result["status"])
            except Exception as exc:
                result["artifact_error"] = str(exc)
            result["duration_sec"] = time.monotonic() - started
            if directory:
                (directory / "episode.json").write_text(json.dumps(result, indent=2, default=str))
        return result

    def _observe_state(self):
        """Proprioception for predictors that take it (arm I2-agent)."""
        if hasattr(self.subgoal_predictor, "observe_state"):
            if not hasattr(self.env, "proprio"):
                raise InfrastructureError("Environment does not expose proprioception")
            self.subgoal_predictor.observe_state(self.env.proprio())

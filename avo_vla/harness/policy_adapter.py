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

"""Explicit checkpoint input and execution capabilities."""
import re
from dataclasses import asdict, dataclass
from typing import Literal
import numpy as np
from avo_vla.harness.contracts import InfrastructureError

# Recognizes numeric, named and f-string <y,x> forms without rejecting Python comparisons.
TEXT_COORDINATE = re.compile(r"<\s*[^<>\n,]+\s*,\s*[^<>\n,]+\s*>")

@dataclass(frozen=True)
class PolicyCapabilities:
    policy_type: str = "mme_vla_suite"
    checkpoint: str = "unknown"
    language_mode: Literal["native", "replace", "symbolic"] = "native"
    prompt_granularity: Literal["monolithic_task_goal", "stage_subgoal", "both"] = "monolithic_task_goal"
    supports_text_coordinates: bool = False
    coordinate_syntax: Literal["none", "yx_angle"] = "none"
    streaming_history_buffer: bool = True
    symbolic_subgoals: bool = False
    action_dim: int = 8
    chunk_size: int = 16
    hold: bool = False
    primitives: bool = False  # control="move" / "press" (variant E2a, avo_vla/tools/primitives.py)
    # e4 runtime guard on move / press (avo_vla/tools/primitive_guard.py): the envelope JSON (relative to
    # the code tree root) and its sha256.
    primitive_guard: bool = False
    guard_envelope: str = ""
    guard_envelope_sha256: str = ""
    # e5: control="pick" / "place" / "push" and ExecutionAction.stop_when (avo_vla/tools/primitives.py),
    # and the loop watchdog R5 / R6 (avo_vla/tools/loop_watchdog.py). Both need primitives.
    macros: bool = False
    watchdog: bool = False
    # e5 fix B: the watchdog neither checks nor records waits (avo_vla/tools/loop_watchdog.py is_wait).
    watchdog_wait_exempt: bool = False
    allow_input_experiments: bool = False
    action_space: str = "joint_position"
    numerics: str = "unpinned"

class PolicyAdapter:
    def __init__(self, capabilities=None):
        self.capabilities = capabilities or PolicyCapabilities()
        c = self.capabilities
        if c.chunk_size < 1 or c.action_dim < 1:
            raise ValueError("Invalid policy action shape")
        if c.prompt_granularity not in ("monolithic_task_goal", "stage_subgoal", "both"):
            raise ValueError("Invalid prompt_granularity")
        if c.coordinate_syntax not in ("none", "yx_angle"):
            raise ValueError("Unknown coordinate_syntax")
        if c.supports_text_coordinates != (c.coordinate_syntax == "yx_angle"):
            raise ValueError("Coordinate support and syntax disagree")
        if c.primitive_guard and not (c.primitives and c.guard_envelope and c.guard_envelope_sha256):
            raise ValueError("primitive_guard needs primitives, guard_envelope and guard_envelope_sha256")
        if (c.macros or c.watchdog) and not c.primitives:
            raise ValueError("macros and watchdog need primitives")
        if c.watchdog_wait_exempt and not c.watchdog:
            raise ValueError("watchdog_wait_exempt needs watchdog")
        self._check_mode(c.language_mode)

    def _check_mode(self, mode):
        c = self.capabilities
        if mode not in ("native", "replace", "symbolic"):
            raise ValueError(f"Unknown language mode: {mode}")
        if mode == "native" and c.prompt_granularity == "stage_subgoal":
            raise ValueError("Adapter supports stage subgoals only")
        if mode != "native" and c.prompt_granularity == "monolithic_task_goal":
            raise ValueError("Adapter supports full task goals only; declare both for a controlled replacement experiment")
        if mode == "symbolic" and not c.symbolic_subgoals:
            raise ValueError("Checkpoint does not declare symbolic subgoal support")

    def describe(self):
        return asdict(self.capabilities)

    def validate_prompt(self, prompt):
        if prompt and not self.capabilities.supports_text_coordinates and TEXT_COORDINATE.search(prompt):
            raise ValueError("Checkpoint does not support text coordinates")
        return prompt

    def prepare(self, task_goal, observation, action):
        action.validate()
        mode = action.language_mode or self.capabilities.language_mode
        self._check_mode(mode)
        self.validate_prompt(action.subgoal_prompt)
        prompt = action.subgoal_prompt if mode == "replace" and action.subgoal_prompt else task_goal
        experimental = action.policy_prompt is not None or action.history_stride != 1
        if experimental and not self.capabilities.allow_input_experiments:
            raise ValueError("Controlled input experiments are disabled")
        if action.policy_prompt is not None:
            prompt = action.policy_prompt
        self.validate_prompt(prompt)
        subgoal = action.subgoal_prompt if mode == "symbolic" else None
        return {
            "observation/image": observation["front_image"],
            "observation/wrist_image": observation["wrist_image"],
            "observation/state": observation["robot_state"],
            "prompt": prompt, "simple_subgoal": subgoal, "grounded_subgoal": subgoal,
        }, {"language_mode": mode, "policy_prompt": prompt,
            "symbolic_subgoal": subgoal, "control": action.control,
            "input_experiment": experimental, "history_stride": action.history_stride}

    def select_history(self, images, states, action):
        action.validate()
        if len(images) != len(states):
            raise ValueError("History images/states must stay aligned")
        if action.history_stride != 1 and not self.capabilities.allow_input_experiments:
            raise ValueError("Controlled input experiments are disabled")
        indices = list(range(0, len(images), action.history_stride))
        if images and (not indices or indices[-1] != len(images) - 1):
            indices.append(len(images) - 1)
        return [images[i] for i in indices], [states[i] for i in indices]

    def validate_actions(self, actions):
        try:
            result = np.asarray(actions, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise InfrastructureError("Non-numeric policy actions") from exc
        if result.ndim != 2 or result.shape[0] == 0 or result.shape[1] != self.capabilities.action_dim:
            raise InfrastructureError(f"Invalid/empty actions shape {result.shape}; expected [N, {self.capabilities.action_dim}]")
        if not np.isfinite(result).all():
            raise InfrastructureError("Non-finite policy actions")
        return result

    def hold_actions(self, state, count):
        if not self.capabilities.hold or self.capabilities.action_space != "joint_position":
            raise ValueError("Adapter does not support joint-position hold")
        return self.validate_actions([state] * count)

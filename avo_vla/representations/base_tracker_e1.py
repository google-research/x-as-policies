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

"""Base Abstract Interface for AVO Memory and State Trackers.

Defines the universal contract that any self-evolving tracker synthesized
by the Frontier Agent must implement to interface with AVOHarnessRunner.
"""

import dataclasses
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List

@dataclasses.dataclass
class ExecutionAction:
    """Multi-dimensional execution action issued by the memory tracker."""
    subgoal_prompt: Optional[str] = None  # Specific subgoal text; if None, retains the global task_goal (preventing prompt distribution shift)
    step_budget: int = 25                 # Dynamic step allocation for this atomic rollout (e.g. 15-40 steps)
    spatial_focus: Optional[List[int]] = None  # Optional [ymin, xmin, ymax, xmax] coordinates or bounding box
    stop_override: bool = False           # If True, signals that all stages are satisfied and requests graceful termination
    notes: str = ""                       # High-level tracking status and rationale
    verification_criterion: Optional[str] = None  # Optional stage-specific visual verification criterion for VLM Judge

    language_mode: Optional[str] = None
    control: str = "policy"
    abort_reason: Optional[str] = None
    policy_prompt: Optional[str] = None  # Controlled semantic input experiment, not a capability declaration.
    history_stride: int = 1  # Select incoming history frames; always retain the latest frame.

    def validate(self) -> None:
        if self.policy_prompt is not None and (not isinstance(self.policy_prompt, str) or not self.policy_prompt.strip()):
            raise ValueError("policy_prompt must be a nonempty string or None")
        if type(self.history_stride) is not int or not 1 <= self.history_stride <= 16:
            raise ValueError("history_stride must be an integer in [1, 16]")
        if self.subgoal_prompt is not None and not isinstance(self.subgoal_prompt, str):
            raise ValueError("subgoal_prompt must be a string or None")
        if type(self.step_budget) is not int or not 0 <= self.step_budget <= 300:
            raise ValueError("step_budget must be an integer in [0, 300]")
        if not self.stop_override and not self.abort_reason and self.step_budget == 0:
            raise ValueError("A nonterminal action needs a positive step_budget")
        if type(self.stop_override) is not bool:
            raise ValueError("stop_override must be bool")
        if self.language_mode not in (None, "native", "replace", "symbolic"):
            raise ValueError("Unknown language_mode")
        if self.control not in ("policy", "hold"):
            raise ValueError("Unknown control primitive")

class BaseMemoryTracker(ABC):
    """Abstract base class for all memory and state trackers."""

    @abstractmethod
    def set_task(self, task_goal: str, initial_obs: Optional[Dict[str, Any]] = None, vision_tool: Optional[Any] = None) -> None:
        """Reset internal state, parse the new task goal, and perform optional initial scene grounding.
        
        Args:
            task_goal: The full natural language goal string from the benchmark.
            initial_obs: Optional initial environment observation dict (containing 'front_image', 'wrist_image', 'state').
            vision_tool: Optional active vision head providing .inspect(image, query) and .verify(subgoal, ...).
        """
        pass

    def get_action(self) -> ExecutionAction:
        """Return the next multi-dimensional execution action for the VLA policy.
        
        Subclasses can override this to control prompt retention, dynamic step budgets,
        spatial attention, and termination conditions. Defaults to wrapping get_recommended_subgoal().
        """
        subgoal = self.get_recommended_subgoal()
        return ExecutionAction(subgoal_prompt=subgoal)

    def get_recommended_subgoal(self) -> Optional[str]:
        """Legacy contract: Return the next recommended natural language subgoal for Pi-0.5.
        
        Returns:
            A clean subgoal prompt string (e.g., 'press both buttons on the table',
            'pick up the container hiding the blue cube'), or None if task is complete.
        """
        return None

    @abstractmethod
    def update_step(
        self,
        step_idx: int,
        subgoal: str,
        outcome: Dict[str, Any],
        notes: str = "",
        current_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        """Update tracker state based on the executed subgoal, environment outcome, and active vision.
        
        Args:
            step_idx: Current iteration index (1-based).
            subgoal: The subgoal instruction that was executed.
            outcome: Dict with 'success_flag' ('success', 'ongoing', 'fail', 'timeout'),
                     'executed_steps', 'stop_flag', etc.
            notes: Optional diagnostic notes.
            current_obs: Optional latest camera images and observation state.
            vision_tool: Optional active vision tool for on-demand inspection or verification.
        """
        pass

    def should_verify_step(self) -> bool:
        """Optional hook to indicate whether the current step requires heavy VLM action verification.
        
        Returning False skips redundant VLM calls during routine navigation, saving latency and cost.
        Default is True for full safety.
        """
        return True

    @abstractmethod
    def get_context_summary(self) -> str:
        """Return a concise textual summary of current tracking state and next focus."""
        pass

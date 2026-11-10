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
import math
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
    # Non-learned primitives (variant E2a; the adapter must declare primitives=True):
    #   control="move": screw motion of the TCP to `target` while commanding `gripper`; with
    #     target=None only the gripper command is applied, for 6 steps.
    #   control="press": top-down approach above `target`, close the gripper, push down, come back up.
    # target: world-frame TCP position [x, y, z] in metres. gripper: -1 closed .. +1 open; None keeps
    # the last command. yaw: radians about world z for a top-down TCP (at 0 the fingers close along
    # world y); None keeps the current orientation for move and means 0 for press.
    target: Optional[List[float]] = None
    gripper: Optional[float] = None
    yaw: Optional[float] = None
    # e4 runtime guard (the adapter must declare primitive_guard=True): marks a move / press as a timed
    # interception, which the guard exempts from its distance rule (avo_vla/tools/primitive_guard.py).
    intercept: bool = False
    # e5 macros (the adapter must declare macros=True; avo_vla/tools/primitives.py). yaw None means 0.
    #   control="pick": open, hover 0.10 m above target, descend to z = max(target z, 0.018), close for
    #     10 steps, lift to target z + 0.12; execution["grasp_verified"] is whether the gripper opening
    #     then lies in [0.005, 0.050] m.
    #   control="place": with an empty gripper (opening outside [0.005, 0.050] m) holds 1 step and reports
    #     primitive_status "empty_gripper"; otherwise hover at target z + 0.12, descend to target z + 0.04,
    #     open, retract to target z + 0.12.
    #   control="push": hover 0.10 m above the push height over target, descend to the push height
    #     (z = 0.022), push in a straight line to target_end, lift 0.10 m (z of target and target_end
    #     are not used); gripper as for move.
    # stop_when (control="policy" only): the chunk stops after the first step at which every listed
    # condition holds: "is_grasping": bool (opening in [0.005, 0.050] m), "ee_z_above": z, "ee_z_below":
    # z, "xy_within": [x, y, radius] (TCP within radius of (x, y)); positions are TCP, world frame, m.
    stop_when: Optional[Dict[str, Any]] = None
    target_end: Optional[List[float]] = None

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
        if self.control not in ("policy", "hold", "move", "press", "pick", "place", "push"):
            raise ValueError("Unknown control primitive")
        real = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        point = lambda v: isinstance(v, (list, tuple)) and len(v) == 3 and all(real(x) for x in v)
        if type(self.intercept) is not bool:
            raise ValueError("intercept must be bool")
        # The e5 fields are checked only when set, so actions without them meet the e4 checks in the e4 order.
        if self.stop_when is not None:
            if self.control != "policy":
                raise ValueError("stop_when is for control='policy'")
            keys = {"is_grasping", "ee_z_above", "ee_z_below", "xy_within"}
            if not isinstance(self.stop_when, dict) or not self.stop_when or not set(self.stop_when) <= keys:
                raise ValueError(f"stop_when must be a non-empty dict with keys from {sorted(keys)}")
            if "is_grasping" in self.stop_when and type(self.stop_when["is_grasping"]) is not bool:
                raise ValueError("stop_when['is_grasping'] must be bool")
            if any(k in self.stop_when and not real(self.stop_when[k]) for k in ("ee_z_above", "ee_z_below")):
                raise ValueError("stop_when['ee_z_above'] and ['ee_z_below'] must be finite numbers (metres)")
            if "xy_within" in self.stop_when and not (point(self.stop_when["xy_within"]) and self.stop_when["xy_within"][2] > 0):
                raise ValueError("stop_when['xy_within'] must be [x, y, radius] with radius > 0 (metres)")
        if self.target_end is not None and self.control != "push":
            raise ValueError("target_end is for control='push'")
        if self.control in ("policy", "hold"):
            if self.target is not None or self.gripper is not None or self.yaw is not None:
                raise ValueError("target, gripper and yaw are for control='move' or 'press'")
            if self.intercept:
                raise ValueError("intercept is for control='move' or 'press'")
            return
        if self.intercept and self.control not in ("move", "press"):
            raise ValueError("intercept is for control='move' or 'press'")
        if self.target is not None and not point(self.target):
            raise ValueError("target must be a list of 3 finite numbers (world x, y, z in metres)")
        if self.target_end is not None and not point(self.target_end):
            raise ValueError("target_end must be a list of 3 finite numbers (world x, y, z in metres)")
        if self.gripper is not None and not (real(self.gripper) and -1 <= self.gripper <= 1):
            raise ValueError("gripper must be a number in [-1, 1] or None")
        if self.yaw is not None and not real(self.yaw):
            raise ValueError("yaw must be a finite number (radians) or None")
        if self.control == "move" and self.target is None and self.gripper is None:
            raise ValueError("control='move' needs a target, a gripper command or both")
        if self.control == "press" and (self.target is None or self.gripper is not None):
            raise ValueError("control='press' needs a target and no gripper command")
        if self.control in ("pick", "place") and (self.target is None or self.gripper is not None):
            raise ValueError(f"control='{self.control}' needs a target and no gripper command")
        if self.control == "push" and (self.target is None or self.target_end is None):
            raise ValueError("control='push' needs a target and a target_end")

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

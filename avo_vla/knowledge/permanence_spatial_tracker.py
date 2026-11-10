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

"""Spatial and Working Memory Tracker (Self-Evolvable Module).

Optimized for dynamic multi-step manipulation benchmarks with occlusions,
swaps, and unmasking (e.g., ButtonUnmask, ButtonUnmaskSwap, VideoUnmaskSwap).
Features Phase Progression Lock to prevent repetitive button presses once unlocked.
"""

from typing import Dict, Any, List, Optional
import copy
import re


class WorkingMemoryTracker:
    """Tracks physical scene entities, spatial memory under occlusion,
    container-object hierarchies, swaps, and task progression.
    """

    def __init__(self):
        self.task_goal: str = ""
        self.cycle_count: int = 0
        self.last_action: Optional[str] = None
        self.object_states: Dict[str, Dict[str, Any]] = {}
        self.step_history: List[Dict[str, Any]] = []
        # Spatial association: container_name -> set of contained object names
        self.containment_map: Dict[str, set] = {}

        # Phase Progression Lock attributes
        self.has_buttons: bool = False
        self.left_button_pressed: bool = False
        self.right_button_pressed: bool = False
        self.buttons_unlocked: bool = False
        self.target_cube_color: Optional[str] = None
        self.container_manipulated: bool = False

    def set_task(self, task_goal: str):
        """Reset and initialize memory for a new task episode."""
        self.task_goal = task_goal
        self.cycle_count = 0
        self.last_action = None
        self.step_history = []
        self.object_states = {}
        self.containment_map = {}

        # Initialize Phase Progression Lock
        goal_lower = task_goal.lower()
        self.has_buttons = "button" in goal_lower
        self.left_button_pressed = False
        self.right_button_pressed = False
        self.buttons_unlocked = not self.has_buttons
        self.container_manipulated = False

        # Extract target cube color if mentioned
        self.target_cube_color = None
        for color in ["green", "blue", "red", "yellow"]:
            if f"{color} cube" in goal_lower:
                self.target_cube_color = color
                break

    def update_step(self, step_idx: int, subgoal: str, outcome: Dict[str, Any], notes: str = ""):
        """Update tracker state based on executed subgoal and environment outcome.
        
        Tracks action types including unmasking, picking, placing, swapping, and pressing.
        """
        self.last_action = subgoal
        success_flag = outcome.get("success_flag", "ongoing")
        executed_steps = outcome.get("executed_steps", 0)

        step_record = {
            "step_idx": step_idx,
            "subgoal": subgoal,
            "executed_steps": executed_steps,
            "success_flag": success_flag,
            "notes": notes,
        }
        self.step_history.append(step_record)

        subgoal_lower = subgoal.lower()
        if "press" in subgoal_lower or ("place" in subgoal_lower and "target" in subgoal_lower):
            self.cycle_count += 1

        # Track button presses and update Phase Progression Lock
        if self.has_buttons:
            if "left" in subgoal_lower and "button" in subgoal_lower:
                self.left_button_pressed = True
            elif "right" in subgoal_lower and "button" in subgoal_lower:
                self.right_button_pressed = True
            elif "both buttons" in subgoal_lower or (subgoal_lower.count("button") >= 2):
                if not self.left_button_pressed:
                    self.left_button_pressed = True
                elif not self.right_button_pressed:
                    self.right_button_pressed = True

            # If both have been targeted or marked pressed, unlock
            if self.left_button_pressed and self.right_button_pressed:
                self.buttons_unlocked = True

        if "container" in subgoal_lower and ("pick" in subgoal_lower or "lift" in subgoal_lower or "unmask" in subgoal_lower):
            self.container_manipulated = True

        # Detect explicit swap actions in subgoal to update containment/positions
        if "swap" in subgoal_lower:
            parts = [w.strip() for w in subgoal_lower.replace("swap", "").split("with")]
            if len(parts) == 2:
                obj_a, obj_b = parts[0], parts[1]
                self._swap_entities(obj_a, obj_b)

    def get_context_summary(self) -> str:
        """Return structured context matrix with Phase Progression Lock for Frontier Agent."""
        lines = ["[Working Memory Tracker: Phase Progression Matrix]"]
        
        if self.has_buttons:
            status = "UNLOCKED (Phase 1 Complete)" if self.buttons_unlocked else "LOCKED (Phase 1 Active)"
            lines.append(f"* Phase 1 (Unlock Mechanism): {status}")
            lines.append(f"  - Left Button State:  {'[PRESSED]' if self.left_button_pressed else '[PENDING]'}")
            lines.append(f"  - Right Button State: {'[PRESSED]' if self.right_button_pressed else '[PENDING]'}")
            
            if self.buttons_unlocked:
                lines.append("  >> CRITICAL CONSTRAINT: Both buttons have already been pressed and unlocked! DO NOT output button pressing subgoals anymore. Proceed immediately to Phase 2.")
            else:
                if not self.left_button_pressed:
                    lines.append("  >> DIRECTIVE: Left button is unpressed. Subgoal MUST be: 'press the left button on the table'.")
                elif not self.right_button_pressed:
                    lines.append("  >> DIRECTIVE: Right button is unpressed. Subgoal MUST be: 'press the right button on the table'.")
        
        target_str = f"container hiding the {self.target_cube_color} cube" if self.target_cube_color else "target container"
        phase2_status = "IN PROGRESS" if self.buttons_unlocked else "WAITING FOR PHASE 1"
        lines.append(f"* Phase 2 (Unmasking Target): {phase2_status}")
        lines.append(f"  - Target Goal Object: {target_str}")
        if self.buttons_unlocked:
            lines.append(f"  >> DIRECTIVE: Focus arm entirely on locating, grasping, and lifting the {target_str}.")
            lines.append(f"  >> RECOMMENDED SUBGOAL: 'pick up the {target_str}'")

        return chr(10).join(lines)

    def get_recommended_prompt(self, base_task: str) -> str:
        """Returns the context-conditioned prompt to feed into Pi-0.5."""
        if self.has_buttons:
            if not self.left_button_pressed:
                return "press the left button on the table"
            elif not self.right_button_pressed:
                return "press the right button on the table"
        target_str = f"container hiding the {self.target_cube_color} cube" if self.target_cube_color else "target container"
        return f"pick up the {target_str}"

    def update_observation(self, step: int, detected_objects: Dict[str, Any]):
        """Record newly detected positions, handle occlusions, and preserve spatial memory."""
        current_seen_keys = set(detected_objects.keys())

        # First pass: update seen objects and calculate delta motions for containers
        container_deltas: Dict[str, List[float]] = {}
        for obj_name, data in detected_objects.items():
            new_pos = data.get("pos")
            container = data.get("container", None)
            is_mask = data.get("is_container", False) or "mask" in obj_name or "cup" in obj_name or "box" in obj_name

            if obj_name in self.object_states:
                old_pos = self.object_states[obj_name].get("position")
                if old_pos is not None and new_pos is not None and is_mask:
                    container_deltas[obj_name] = [
                        new_pos[i] - old_pos[i] for i in range(min(len(new_pos), len(old_pos)))
                    ]

                self.object_states[obj_name].update({
                    "last_seen_step": step,
                    "position": copy.deepcopy(new_pos),
                    "is_occluded": False,
                    "container": container,
                    "confidence": data.get("confidence", 1.0),
                    "attributes": data.get("attributes", self.object_states[obj_name].get("attributes", {}))
                })
            else:
                self.object_states[obj_name] = {
                    "first_seen_step": step,
                    "last_seen_step": step,
                    "position": copy.deepcopy(new_pos),
                    "is_occluded": False,
                    "container": container,
                    "confidence": data.get("confidence", 1.0),
                    "attributes": data.get("attributes", {})
                }

            if container:
                self.containment_map.setdefault(container, set()).add(obj_name)

        # Second pass: handle missing (occluded) objects
        for obj_name, state in self.object_states.items():
            if obj_name not in current_seen_keys:
                state["is_occluded"] = True
                assigned_container = state.get("container")

                # If container moved, propagate displacement to occluded object
                if assigned_container and assigned_container in container_deltas:
                    delta = container_deltas[assigned_container]
                    if state.get("position") is not None:
                        for i in range(min(len(state["position"]), len(delta))):
                            state["position"][i] += delta[i]

    def _swap_entities(self, name_a: str, name_b: str):
        """Swap tracked locations and containment relationships of two entities."""
        match_a = self._resolve_entity_name(name_a)
        match_b = self._resolve_entity_name(name_b)
        if match_a and match_b and match_a in self.object_states and match_b in self.object_states:
            pos_a = copy.deepcopy(self.object_states[match_a].get("position"))
            pos_b = copy.deepcopy(self.object_states[match_b].get("position"))
            self.object_states[match_a]["position"] = pos_b
            self.object_states[match_b]["position"] = pos_a

    def _resolve_entity_name(self, query: str) -> Optional[str]:
        """Fuzzy-match object name from subgoal descriptions."""
        query_norm = query.strip().lower()
        if query_norm in self.object_states:
            return query_norm
        for k in self.object_states:
            if query_norm in k.lower() or k.lower() in query_norm:
                return k
        return None

    def get_object(self, obj_name: str) -> Optional[Dict[str, Any]]:
        """Retrieve estimated state for an object (visible or occluded)."""
        match = self._resolve_entity_name(obj_name)
        return copy.deepcopy(self.object_states.get(match)) if match else None

    def get_object_position(self, obj_name: str) -> Optional[List[float]]:
        """Return the best-known 3D coordinates for an object."""
        obj = self.get_object(obj_name)
        return obj.get("position") if obj else None

    def is_occluded(self, obj_name: str) -> bool:
        """Check whether target item is currently occluded / masked."""
        obj = self.get_object(obj_name)
        return obj.get("is_occluded", False) if obj else False

    def get_summary(self) -> Dict[str, Any]:
        """Return a compact state summary for planner and reasoning prompts."""
        return {
            "task_goal": self.task_goal,
            "cycle_count": self.cycle_count,
            "last_action": self.last_action,
            "buttons_unlocked": self.buttons_unlocked,
            "tracked_objects": {
                k: {
                    "pos": v.get("position"),
                    "occluded": v.get("is_occluded", False),
                    "container": v.get("container")
                }
                for k, v in self.object_states.items()
            }
        }

# Backwards compatibility
SpatialTracker = WorkingMemoryTracker

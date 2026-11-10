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

"""Temporal and Count State Automata (Self-Evolvable Module).

Tracks multi-stage execution, repeated counts, and stage locks across the Counting Suite
(e.g., PickXtimes, BinFill, SwingXtimes, StopCube).
Features Action Progression Lock to prevent premature stop button presses.
"""

from typing import Dict, Any, List, Optional
import re


class ActionAutomata:
    """Tracks state transitions and execution count across long-horizon repetitive actions."""

    def __init__(self, target_count: int = 1):
        self.task_goal: str = ""
        self.target_count = target_count
        self.completed_count = 0
        self.current_phase = "INIT"
        self.is_completed = False
        self.task_type = "generic"
        self.target_color: Optional[str] = None
        self.step_history: List[Dict[str, Any]] = []

    def set_task(self, task_goal: str):
        """Parse task description and initialize counting targets and constraints."""
        self.task_goal = task_goal
        self.completed_count = 0
        self.current_phase = "INIT"
        self.is_completed = False
        self.step_history = []

        goal_lower = task_goal.lower()

        # Detect target count (robust to multi-color combinations and plurals)
        count = 1
        word_to_num = {
            "one": 1, "once": 1, "two": 2, "twice": 2, "three": 3,
            "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8
        }
        matches = re.findall(
            r"\b(one|two|three|four|five|six|seven|eight|\d+)\s+(?:(?:red|green|blue|yellow|orange|purple)\s+)?(?:cube|cubes|block|blocks)\b",
            goal_lower
        )
        if matches:
            count = sum(word_to_num.get(m, int(m) if m.isdigit() else 1) for m in matches)
        else:
            for word, val in word_to_num.items():
                if f"{word} time" in goal_lower:
                    count = val
                    break
            digits = re.findall(r"\b(\d+)\b", goal_lower)
            if digits:
                count = int(digits[0])

        self.target_count = max(1, count)

        # Detect task type
        if "bin" in goal_lower:
            self.task_type = "bin_fill"
        elif "swing" in goal_lower:
            self.task_type = "swing"
        elif "repeat" in goal_lower or "pick" in goal_lower:
            self.task_type = "pick_repeat"
        else:
            self.task_type = "generic"

        # Detect target color if mentioned
        self.target_color = None
        for color in ["green", "blue", "red", "yellow"]:
            if color in goal_lower:
                self.target_color = color
                break

    def update_step(self, step_idx: int, subgoal: str, outcome: Dict[str, Any], notes: str = ""):
        """Update count state when a subgoal finishes."""
        subgoal_lower = subgoal.lower()
        success_flag = outcome.get("success_flag", "ongoing")
        executed_steps = outcome.get("executed_steps", 0)

        self.step_history.append({
            "step_idx": step_idx,
            "subgoal": subgoal,
            "executed_steps": executed_steps,
            "success_flag": success_flag
        })

        if self.task_type == "bin_fill":
            if "pick" in subgoal_lower:
                self.current_phase = "PICKED"
            elif "bin" in subgoal_lower and ("put" in subgoal_lower or "place" in subgoal_lower or "drop" in subgoal_lower):
                if self.current_phase == "PICKED":
                    self.completed_count += 1
                    self.current_phase = "PLACED_IN_BIN"
                    if self.completed_count >= self.target_count:
                        self.is_completed = True
                        self.current_phase = "READY_TO_STOP"
            elif "button" in subgoal_lower and "press" in subgoal_lower:
                if self.is_completed:
                    self.current_phase = "STOP_BUTTON_PRESSED"

        elif self.task_type == "pick_repeat":
            if "pick" in subgoal_lower:
                self.current_phase = "PICKED"
            elif "place" in subgoal_lower and "target" in subgoal_lower:
                if self.current_phase == "PICKED":
                    self.completed_count += 1
                    self.current_phase = "PLACED"
                    if self.completed_count >= self.target_count:
                        self.is_completed = True
                        self.current_phase = "READY_TO_STOP"
            elif "button" in subgoal_lower and "press" in subgoal_lower:
                if self.is_completed:
                    self.current_phase = "STOP_BUTTON_PRESSED"

        elif self.task_type == "swing":
            if "swing" in subgoal_lower:
                self.completed_count += 1
                if self.completed_count >= self.target_count:
                    self.is_completed = True
                    self.current_phase = "READY_TO_STOP"

    def get_context_summary(self) -> str:
        """Return structured context matrix and progression directives for Frontier Agent."""
        lines = ["[Temporal Counter Automata: Execution Progression Matrix]"]
        lines.append(f"* Task Type: {self.task_type.upper()}")
        lines.append(f"* Target Repetitions: {self.target_count}")
        lines.append(f"* Completed Count:   {self.completed_count} / {self.target_count}")
        lines.append(f"* Current Phase:     {self.current_phase}")

        color_str = f" {self.target_color}" if self.target_color else ""

        if not self.is_completed:
            lines.append("  >> CRITICAL CONSTRAINT: DO NOT press the stop button yet! Premature button press will immediately cause task failure.")
            if self.task_type == "bin_fill":
                if self.current_phase in ["INIT", "PLACED_IN_BIN"]:
                    lines.append(f"  >> DIRECTIVE: Grasp cube #{self.completed_count + 1}.")
                    lines.append(f"  >> RECOMMENDED SUBGOAL: 'pick up the{color_str} cube'")
                elif self.current_phase == "PICKED":
                    lines.append(f"  >> DIRECTIVE: Transport and place grasped cube into the bin.")
                    lines.append(f"  >> RECOMMENDED SUBGOAL: 'put it into the bin'")
            elif self.task_type == "pick_repeat":
                if self.current_phase in ["INIT", "PLACED"]:
                    lines.append(f"  >> DIRECTIVE: Pick up target cube (round {self.completed_count + 1}/{self.target_count}).")
                    lines.append(f"  >> RECOMMENDED SUBGOAL: 'pick up the{color_str} cube'")
                elif self.current_phase == "PICKED":
                    lines.append(f"  >> DIRECTIVE: Place target cube on designated target location.")
                    lines.append(f"  >> RECOMMENDED SUBGOAL: 'place the{color_str} cube on the target'")
            elif self.task_type == "swing":
                lines.append(f"  >> RECOMMENDED SUBGOAL: 'swing the mug'")
        else:
            lines.append(f"  >> ALL REPETITIONS COMPLETED ({self.completed_count}/{self.target_count})!")
            lines.append("  >> DIRECTIVE: Move arm immediately to press the stop button to conclude the task.")
            lines.append("  >> RECOMMENDED SUBGOAL: 'press the button to stop'")

        return chr(10).join(lines)

    def get_recommended_prompt(self, base_task: str) -> str:
        """Returns the context-conditioned prompt to feed into Pi-0.5."""
        if self.is_completed:
            return "press the button to stop"
        color_str = f" {self.target_color}" if self.target_color else ""
        if self.task_type == "bin_fill":
            if self.current_phase in ["INIT", "PLACED_IN_BIN"]:
                return f"pick up the{color_str} cube"
            elif self.current_phase == "PICKED":
                return "put it into the bin"
        elif self.task_type == "pick_repeat":
            if self.current_phase in ["INIT", "PLACED"]:
                return f"pick up the{color_str} cube (round {self.completed_count + 1}/{self.target_count})"
            elif self.current_phase == "PICKED":
                return f"place the{color_str} cube on the target"
        return base_task

# Backwards compatibility alias
WorkingMemoryTracker = ActionAutomata

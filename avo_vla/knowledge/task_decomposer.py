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

"""Universal Multi-Target Goal Decomposer for RoboMME Benchmark.

Parses natural language task goals into structured semantic entities:
- Ordered list of target objects (colors, types, clauses)
- Repetition counts ("repeating this action X times")
- Multi-item quantities ("two red cubes and one blue cube")
- Initial / terminal buttons and dynamic swap indicators
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class TargetEntity:
    """Represents a specific physical object target identified in the goal."""
    color: str
    object_type: str = "cube"
    index: int = 0
    role: str = "primary"
    point: Optional[List[int]] = None
    formatted_coord: str = ""
    relative_position: str = ""
    extra_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def at_coord(self) -> str:
        return f" at {self.formatted_coord}" if self.formatted_coord else ""

    @property
    def pos_clause(self) -> str:
        if self.relative_position in ("left", "right"):
            return f" on the {self.relative_position}"
        elif self.relative_position == "middle":
            return " in the middle"
        return ""

    @property
    def spatial_clause(self) -> str:
        if self.formatted_coord:
            return f" at {self.formatted_coord}"
        if self.pos_clause:
            return self.pos_clause
        return ""

    @property
    def label(self) -> str:
        return f"{self.color} {self.object_type}"

    @property
    def target_query(self) -> str:
        # At t=0, objects on the table are exposed cubes before containers drop
        return f"the {self.color} cube"

@dataclass
class ParsedTaskGoal:
    """Structured decomposition of a compound task goal."""
    raw_goal: str
    task_family: str
    targets: List[TargetEntity] = field(default_factory=list)
    repetitions: int = 1
    target_pass: int = 1
    quantities: Dict[str, int] = field(default_factory=dict)
    has_initial_button: bool = False
    has_second_button: bool = False
    has_swap: bool = False
    has_terminal_button: bool = False
    notes: List[str] = field(default_factory=list)

class TaskDecomposer:
    """Universal semantic parser for robotic task goals."""

    COLOR_MAP = ["red", "green", "blue", "yellow", "purple", "white", "black"]
    NUMBER_WORD_MAP = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "first": 1,
        "second": 2, "third": 3, "fourth": 4, "fifth": 5
    }

    @classmethod
    def parse(cls, task_goal: str, task_family: str = "") -> ParsedTaskGoal:
        goal_lower = task_goal.lower().strip()
        parsed = ParsedTaskGoal(raw_goal=task_goal, task_family=task_family.lower())

        # 1. Detect button actions
        if "both buttons" in goal_lower:
            parsed.has_initial_button = True
            parsed.has_second_button = True
            parsed.has_swap = True
        elif "press the first button" in goal_lower or "first button" in goal_lower:
            parsed.has_initial_button = True
            if "second button" in goal_lower:
                parsed.has_second_button = True
        elif "press the button to stop" in goal_lower or "button to stop" in goal_lower or "stop the cube" in goal_lower:
            parsed.has_terminal_button = True
        elif "press the button" in goal_lower:
            parsed.has_initial_button = True

        if "swap" in goal_lower or "buttonunmaskswap" in parsed.task_family:
            parsed.has_swap = True

        # 2. Detect repetition counts (e.g. "repeating this action five times")
        rep_match = re.search(r"repeating\s+this\s+action\s+(\w+)\s+times?", goal_lower)
        if rep_match:
            word = rep_match.group(1)
            parsed.repetitions = cls.NUMBER_WORD_MAP.get(word, int(word) if word.isdigit() else 1)
        else:
            rep_digit_match = re.search(r"repeat(?:ing)?\s+(\d+)\s+times?", goal_lower)
            if rep_digit_match:
                parsed.repetitions = int(rep_digit_match.group(1))

        # 2b. Detect dynamic event pass counts (e.g. "passes the target for the second time")
        pass_match = re.search(r"for\s+the\s+(\w+)\s+times?", goal_lower)
        if pass_match:
            word = pass_match.group(1)
            parsed.target_pass = cls.NUMBER_WORD_MAP.get(word, int(word) if word.isdigit() else 1)
        else:
            parsed.target_pass = parsed.repetitions

        # 3. Detect multi-item quantities (e.g. "two red cubes, one blue cube and two green cubes")
        for num_word, count in cls.NUMBER_WORD_MAP.items():
            for color in cls.COLOR_MAP:
                pattern = rf"\b{num_word}\s+{color}\s+cubes?"
                if re.search(pattern, goal_lower):
                    parsed.quantities[color] = count

        # Also search for digits e.g. "2 red cubes"
        digit_qty_matches = re.findall(r"\b(\d+)\s+(red|green|blue|yellow|purple)\s+cubes?", goal_lower)
        for d_str, col in digit_qty_matches:
            parsed.quantities[col] = int(d_str)

        # 4. Extract ordered target entities
        # Split goal by sequential clauses: "then", "finally", "and"
        clauses = re.split(r",\s*then\s*|,\s*finally\s*|\bthen\s*|\bfinally\s*", goal_lower)
        target_idx = 0
        seen_targets = []

        for clause in clauses:
            clause_colors = []
            for col in cls.COLOR_MAP:
                if re.search(rf"\b{col}\b", clause):
                    # Record position of color in clause to maintain order
                    idx = clause.find(col)
                    clause_colors.append((idx, col))
            clause_colors.sort(key=lambda x: x[0])

            for _, col in clause_colors:
                # If clause specifies quantity for this color, expand targets
                qty = parsed.quantities.get(col, 1)
                obj_type = "cube"
                if "container" in clause:
                    obj_type = "container"
                elif "stick" in clause:
                    obj_type = "stick"
                elif "peg" in clause:
                    obj_type = "peg"

                for _ in range(qty):
                    target_key = f"{col}_{obj_type}_{target_idx}"
                    if target_key not in seen_targets:
                        entity = TargetEntity(
                            color=col,
                            object_type=obj_type,
                            index=target_idx,
                            role="secondary" if target_idx > 0 else "primary"
                        )
                        parsed.targets.append(entity)
                        seen_targets.append(target_key)
                        target_idx += 1

        # Fallback if no targets found via clauses
        if not parsed.targets:
            for col in cls.COLOR_MAP:
                if re.search(rf"\b{col}\b", goal_lower):
                    qty = parsed.quantities.get(col, 1)
                    for q in range(qty):
                        parsed.targets.append(TargetEntity(color=col, index=q))
                    break

        return parsed

    decompose = parse

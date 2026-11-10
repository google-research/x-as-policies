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

"""Declarative State Machine Engine for AVO-VLA.

Provides structured, robust state machine execution with guaranteed variable binding:
- StageSpec: declarative stage template with step budget, retry limits, and advance triggers
- DeclarativeStateMachine: BaseMemoryTracker executor handling multi-target loops,
  active visual grounding at t=0, and reactive in-episode retries.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Callable
import numpy as np

logger = logging.getLogger(__name__)

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction
from avo_vla.knowledge.task_decomposer import TaskDecomposer, ParsedTaskGoal, TargetEntity

@dataclass
class StageSpec:
    """Declarative specification for an atomic stage in a manipulation workflow."""
    name: str
    action_template: str
    step_budget: int = 100
    min_steps_before_check: int = 20
    advance_on: str = "VLM_YES"   # "VLM_YES" | "STAGE_DONE" | "STEP_BUDGET"
    retry_limit: int = 2
    retry_budget: int = 60
    loop_over: Optional[str] = None  # "targets" | "repetitions" | None
    condition: Optional[str] = None   # "has_initial_button" | "has_second_button" | "has_swap" | "has_terminal_button" | "multiple_targets"
    verification_criterion: Optional[str] = None  # Explicit physical verification condition for VLM Judge
    wait_until: bool = False  # Event-Driven Wait loop: executes action_template in step_budget chunks until verification_criterion is confirmed by VLM Judge
    max_wait_steps: int = 400

    @property
    def advance_criterion(self) -> str:
        return self.advance_on

@dataclass
class RuntimeStage:
    """Concrete instantiated stage ready for policy execution."""
    name: str
    subgoal_prompt: str
    step_budget: int
    min_steps: int
    advance_on: str
    retry_limit: int
    retry_budget: int
    target_ref: Optional[TargetEntity] = None
    template: str = ""
    retries_used: int = 0
    completed: bool = False
    verification_criterion: Optional[str] = None  # Instantiated physical verification condition
    wait_until: bool = False
    max_wait_steps: int = 400
    accumulated_wait_steps: int = 0

    @property
    def advance_criterion(self) -> str:
        return self.advance_on

class DeclarativeStateMachine(BaseMemoryTracker):
    """Execution engine for declarative state machines with guaranteed coordinate grounding."""

    ORDINAL_MAP = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}

    def __init__(self, stage_specs: Optional[List[StageSpec]] = None, task_family: str = ""):
        self.stage_specs: List[StageSpec] = stage_specs or []
        self.task_family: str = task_family
        self.task_goal: str = ""
        self.parsed_goal: Optional[ParsedTaskGoal] = None
        self.runtime_stages: List[RuntimeStage] = []
        self.current_stage_idx: int = 0
        self.step_history: List[Dict[str, Any]] = []
        self.symbol_table: Dict[str, Any] = {}
        self.in_retry: bool = False
        self.failure_reason = None

    @property
    def stages(self) -> List[str]:
        """Return list of subgoal prompts for all instantiated runtime stages."""
        return [s.subgoal_prompt for s in self.runtime_stages]

    def set_specs(self, stage_specs: List[StageSpec]) -> None:
        """Dynamically set or update stage specifications."""
        self.stage_specs = stage_specs

    def set_task(
        self,
        task_goal: str,
        initial_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        """Parse compound task goal, execute t=0 spatial perception, and instantiate runtime stages."""
        self.task_goal = task_goal
        self.current_stage_idx = 0
        self.step_history = []
        self.runtime_stages = []
        self.in_retry = False
        self.failure_reason = None
        self.symbol_table.clear()

        # 1. Universal Goal Decomposition
        self.parsed_goal = TaskDecomposer.parse(task_goal, task_family=self.task_family)

        self.pre_swap_img = None
        # 2. Active Spatial Grounding at t=0 before occlusions or interactions
        if initial_obs is not None and vision_tool is not None:
            # Prefer first_frame (pre-occlusion/pre-drop) so covered objects are visible at t=0
            grounding_img = initial_obs.get('first_frame')
            if grounding_img is None:
                grounding_img = initial_obs.get('front_image')
            if grounding_img is None:
                grounding_img = initial_obs.get('wrist_image')

            front_img = initial_obs.get('front_image', grounding_img)
            if front_img is None:
                front_img = initial_obs.get('wrist_image')

            if front_img is not None:
                self.pre_swap_img = front_img.copy() if hasattr(front_img, "copy") else front_img

            if grounding_img is not None and (hasattr(vision_tool, "locate") or hasattr(vision_tool, "locate_all")):
                is_unmask_task = "unmask" in self.task_family.lower()
                is_bin_task = "bin" in self.task_family.lower() or "fill" in self.task_family.lower()
                # 1. Collect target object queries on grounding_img (pre-occlusion/first_frame)
                queries = [t.target_query for t in self.parsed_goal.targets]

                # Also locate bin or tray if applicable
                if is_bin_task:
                    queries.append("the bin")

                # Also locate buttons if applicable
                if self.parsed_goal.has_initial_button or self.parsed_goal.has_terminal_button or "stopcube" in self.task_family.lower():
                    queries.append("button")

                # Perform structured localization of targets on grounding image
                if hasattr(vision_tool, "locate_all") and len(queries) > 1:
                    locations = vision_tool.locate_all(grounding_img, queries)
                else:
                    locations = {q: vision_tool.locate(grounding_img, q) for q in queries}
                locations = locations or {}

                # 2. For unmask tasks, locate containers on front_img (where containers are resting on table)
                container_pts = []
                if is_unmask_task:
                    c_queries = ["the leftmost container", "the middle container", "the rightmost container"]
                    c_img = front_img if front_img is not None else grounding_img
                    if hasattr(vision_tool, "locate_all"):
                        c_locs = vision_tool.locate_all(c_img, c_queries)
                    else:
                        c_locs = {q: vision_tool.locate(c_img, q) for q in c_queries}
                    c_locs = c_locs or {}
                    for qk in c_queries:
                        loc = c_locs.get(qk, {})
                        if loc.get("detected") and loc.get("point"):
                            container_pts.append(loc["point"])

                if is_unmask_task and container_pts:
                    # Sort by horizontal x coordinate (index 1)
                    sorted_pts = sorted(container_pts, key=lambda p: p[1])
                    pos_labels = ["left", "middle", "right"]
                    container_locs = {}
                    for idx, pt in enumerate(sorted_pts):
                        pos_name = pos_labels[idx] if idx < len(pos_labels) else f"pos_{idx}"
                        coord_str = f"<{int(pt[0])}, {int(pt[1])}>"
                        container_locs[pos_name] = {"point": pt, "formatted_coord": coord_str, "position": pos_name}
                        self.symbol_table[f"container_{pos_name}_coord"] = coord_str
                        self.symbol_table[f"container_{pos_name}_pos"] = pos_name

                    for t_idx, target in enumerate(self.parsed_goal.targets):
                        chosen_pos = None

                        # Primary: Match target cube to covering container via horizontal nearest-neighbor
                        cube_loc = locations.get(target.target_query, {})
                        if not cube_loc.get("detected"):
                            for qk, qloc in locations.items():
                                if target.color and target.color in qk and qloc.get("detected"):
                                    cube_loc = qloc
                                    break
                        if cube_loc.get("detected") and cube_loc.get("point") and container_locs:
                            cube_pt = cube_loc["point"]
                            # Container dropped vertically over cube; match container with closest x-coordinate
                            chosen_pos = min(
                                container_locs.keys(),
                                key=lambda c_pos: abs(container_locs[c_pos]["point"][1] - cube_pt[1])
                            )
                        elif cube_loc.get("detected") and cube_loc.get("position") in container_locs:
                            chosen_pos = cube_loc.get("position")

                        # Secondary fallback: If perception missed this cube, fallback to remaining container positions in order
                        if not chosen_pos:
                            available_positions = [p for p in pos_labels if p in container_locs]
                            chosen_pos = available_positions[t_idx] if t_idx < len(available_positions) else (available_positions[0] if available_positions else "middle")

                        if chosen_pos in container_locs:
                            target.point = container_locs[chosen_pos]["point"]
                            target.formatted_coord = container_locs[chosen_pos]["formatted_coord"]
                            target.relative_position = chosen_pos
                            self.symbol_table[f"{target.color}_coord"] = target.formatted_coord
                            self.symbol_table[f"{target.color}_pos"] = target.relative_position
                else:
                    # Bind spatial coordinates directly to targets
                    for target in self.parsed_goal.targets:
                        loc = locations.get(target.target_query, {})
                        if not loc.get("detected"):
                            for qk, qloc in locations.items():
                                if target.color and target.color in qk and qloc.get("detected"):
                                    loc = qloc
                                    break
                        if loc.get("detected"):
                            target.point = loc.get("point")
                            target.formatted_coord = loc.get("formatted_coord", "")
                            target.relative_position = loc.get("position", "middle")
                            self.symbol_table[f"{target.color}_coord"] = target.formatted_coord
                            self.symbol_table[f"{target.color}_pos"] = target.relative_position

                bin_loc = locations.get("the bin", {})
                if not bin_loc.get("detected"):
                    bin_loc = locations.get("bin", {})
                if bin_loc.get("detected"):
                    self.symbol_table["bin_coord"] = bin_loc.get("formatted_coord", "")
                    self.symbol_table["bin_pos"] = bin_loc.get("position", "middle")

                btn_loc = locations.get("button", {})
                if btn_loc.get("detected"):
                    self.symbol_table["button_coord"] = btn_loc.get("formatted_coord", "")
                    self.symbol_table["button_pos"] = btn_loc.get("position", "middle")

        # 3. Instantiate Concrete Runtime Stages from Specifications
        self._build_runtime_stages()

    def _build_runtime_stages(self) -> None:
        """Expand declarative specs into ordered, variable-substituted runtime stages with interleaved target cycles."""
        if not self.stage_specs:
            self._build_default_stages()
            return

        self.runtime_stages = []
        i = 0
        n = len(self.stage_specs)
        while i < n:
            spec = self.stage_specs[i]

            if spec.loop_over == "targets":
                # Collect all contiguous specs that loop over targets (an atomic target manipulation cycle)
                target_block = []
                while i < n and self.stage_specs[i].loop_over == "targets":
                    target_block.append(self.stage_specs[i])
                    i += 1

                total_targets = len(self.parsed_goal.targets)
                for t_idx, target in enumerate(self.parsed_goal.targets):
                    is_last_target = (t_idx == total_targets - 1)
                    for t_spec in target_block:
                        if t_spec.condition:
                            if t_spec.condition == "not_last_target" and is_last_target:
                                continue
                            elif t_spec.condition == "multiple_targets" and total_targets <= 1:
                                continue
                            elif not self._evaluate_condition(t_spec.condition):
                                continue

                        prompt = self._substitute_template(t_spec.action_template, target=target)
                        crit = self._substitute_template(t_spec.verification_criterion, target=target) if t_spec.verification_criterion else None
                        self.runtime_stages.append(RuntimeStage(
                            name=f"{t_spec.name}_{target.color}_{t_idx}",
                            subgoal_prompt=prompt,
                            step_budget=t_spec.step_budget,
                            min_steps=t_spec.min_steps_before_check,
                            advance_on=t_spec.advance_on,
                            retry_limit=t_spec.retry_limit,
                            retry_budget=t_spec.retry_budget,
                            target_ref=target,
                            template=t_spec.action_template,
                            verification_criterion=crit,
                            wait_until=t_spec.wait_until,
                            max_wait_steps=t_spec.max_wait_steps
                        ))

            elif spec.loop_over == "repetitions":
                # Collect all contiguous specs that loop over repetitions
                rep_block = []
                while i < n and self.stage_specs[i].loop_over == "repetitions":
                    rep_block.append(self.stage_specs[i])
                    i += 1

                target = self.parsed_goal.targets[0] if self.parsed_goal.targets else TargetEntity(color="target")
                for rep in range(1, self.parsed_goal.repetitions + 1):
                    ordinal = self.ORDINAL_MAP.get(rep, f"{rep}th")
                    for r_spec in rep_block:
                        if r_spec.condition and not self._evaluate_condition(r_spec.condition):
                            continue
                        prompt = self._substitute_template(r_spec.action_template, target=target, rep_idx=rep, rep_ordinal=ordinal)
                        crit = self._substitute_template(r_spec.verification_criterion, target=target, rep_idx=rep, rep_ordinal=ordinal) if r_spec.verification_criterion else None
                        self.runtime_stages.append(RuntimeStage(
                            name=f"{r_spec.name}_{rep}",
                            subgoal_prompt=prompt,
                            step_budget=r_spec.step_budget,
                            min_steps=r_spec.min_steps_before_check,
                            advance_on=r_spec.advance_on,
                            retry_limit=r_spec.retry_limit,
                            retry_budget=r_spec.retry_budget,
                            target_ref=target,
                            template=r_spec.action_template,
                            verification_criterion=crit,
                            wait_until=r_spec.wait_until,
                            max_wait_steps=r_spec.max_wait_steps
                        ))

            else:
                # Single non-looping stage
                if spec.condition and not self._evaluate_condition(spec.condition):
                    i += 1
                    continue

                target = self.parsed_goal.targets[0] if self.parsed_goal.targets else None
                prompt = self._substitute_template(spec.action_template, target=target)
                crit = self._substitute_template(spec.verification_criterion, target=target) if spec.verification_criterion else None
                self.runtime_stages.append(RuntimeStage(
                    name=spec.name,
                    subgoal_prompt=prompt,
                    step_budget=spec.step_budget,
                    min_steps=spec.min_steps_before_check,
                    advance_on=spec.advance_on,
                    retry_limit=spec.retry_limit,
                    retry_budget=spec.retry_budget,
                    target_ref=target,
                    template=spec.action_template,
                    verification_criterion=crit,
                    wait_until=spec.wait_until,
                    max_wait_steps=spec.max_wait_steps
                ))
                i += 1

        print(f"[Declarative State Machine] Built {len(self.runtime_stages)} concrete stages for '{self.task_goal[:50]}...'", flush=True)
        for idx, s in enumerate(self.runtime_stages, 1):
            crit_note = f", crit: '{s.verification_criterion}'" if s.verification_criterion else ""
            print(f"  Stage {idx}: '{s.subgoal_prompt}' (budget: {s.step_budget} steps, advance: {s.advance_on}{crit_note})", flush=True)

    def _evaluate_condition(self, condition: str) -> bool:
        if not self.parsed_goal:
            return True
        if condition == "has_initial_button":
            return self.parsed_goal.has_initial_button
        elif condition == "has_second_button":
            return self.parsed_goal.has_second_button
        elif condition == "has_swap":
            return self.parsed_goal.has_swap
        elif condition == "has_terminal_button":
            return self.parsed_goal.has_terminal_button
        elif condition == "multiple_targets":
            return len(self.parsed_goal.targets) > 1
        elif condition == "not_last_target":
            return True
        return True

    def _substitute_template(
        self,
        template: str,
        target: Optional[TargetEntity] = None,
        rep_idx: int = 1,
        rep_ordinal: str = "first"
    ) -> str:
        """Inject structured spatial coordinates and variables into canonical subgoals."""
        res = template
        if target:
            res = res.replace("{target.color}", target.color)
            res = res.replace("{target.label}", target.label)
            # Guaranteed coordinate formatting
            if target.formatted_coord:
                res = res.replace("{target.at_coord}", f" at {target.formatted_coord}")
                res = res.replace("{target.coord}", target.formatted_coord)
            else:
                res = res.replace("{target.at_coord}", "")
                res = res.replace("{target.coord}", "")

            pos = getattr(target, "relative_position", "") or ""
            pos_clause = getattr(target, "pos_clause", "")
            if "unmask" in self.task_family.lower():
                # For container occlusion tasks, topological spatial clause ('on the left', 'in the middle', 'on the right')
                # perfectly matches the discrete container layout and avoids pixel coordinate distribution shift
                spatial_clause = pos_clause or getattr(target, "spatial_clause", "")
            else:
                spatial_clause = getattr(target, "spatial_clause", "")
            res = res.replace("{target.position}", pos)
            res = res.replace("{target.pos_clause}", pos_clause)
            res = res.replace("{target.spatial_clause}", spatial_clause)

        res = res.replace("{rep.idx}", str(rep_idx))
        res = res.replace("{rep.ordinal}", rep_ordinal)

        # Button substitutions
        btn_coord = self.symbol_table.get("button_coord", "")
        if btn_coord:
            res = res.replace("{button_coord}", btn_coord)
            res = res.replace("{button.at_coord}", f" at {btn_coord}")
            res = res.replace("{button.coord}", btn_coord)
        else:
            res = res.replace("{button_coord}", "")
            res = res.replace("{button.at_coord}", "")
            res = res.replace("{button.coord}", "")
        btn_pos = self.symbol_table.get("button_pos", "")
        res = res.replace("{button.position}", btn_pos)

        # Bin substitutions
        bin_coord = self.symbol_table.get("bin_coord", "")
        if bin_coord:
            res = res.replace("{bin_coord}", bin_coord)
            res = res.replace("{bin.at_coord}", f" at {bin_coord}")
            res = res.replace("{bin.coord}", bin_coord)
        else:
            res = res.replace("{bin_coord}", "")
            res = res.replace("{bin.at_coord}", "")
            res = res.replace("{bin.coord}", "")
        bin_pos = self.symbol_table.get("bin_pos", "")
        res = res.replace("{bin.position}", bin_pos)

        # Clean up any duplicate spacing
        res = " ".join(res.split())
        return res

    def _build_default_stages(self) -> None:
        """Task-family specific default canonical state machine templates."""
        tf = self.task_family.lower()
        if "buttonunmaskswap" in tf:
            specs = [
                StageSpec("press_btn1", "press the first button", step_budget=50, advance_on="STEP_BUDGET"),
                StageSpec("press_btn2", "press the second button", step_budget=220, advance_on="STEP_BUDGET"), # Swap settlement lock
                StageSpec("pick_container", "pick up the container{target.spatial_clause} that hides the {target.color} cube", step_budget=120, loop_over="targets"),
                StageSpec("putdown", "put down the container", step_budget=50, loop_over="targets", condition="not_last_target")
            ]
        elif "buttonunmask" in tf:
            specs = [
                StageSpec("press_btn", "press the button", step_budget=50, advance_on="STEP_BUDGET", condition="has_initial_button"),
                StageSpec("pick_container", "pick up the container{target.spatial_clause} that hides the {target.color} cube", step_budget=120, loop_over="targets"),
                StageSpec("putdown", "put down the container", step_budget=50, loop_over="targets", condition="not_last_target")
            ]
        elif "binfill" in tf:
            specs = [
                StageSpec("pick_cube", "pick up the {target.color} cube", step_budget=120, loop_over="targets"),
                StageSpec("put_bin", "put it into the bin", step_budget=100, loop_over="targets", verification_criterion="The object was released into the bin and is no longer resting on the tabletop."),
                StageSpec("term_btn", "press the button", step_budget=50, advance_on="STEP_BUDGET", condition="has_terminal_button")
            ]
        elif "pickxtimes" in tf:
            specs = [
                StageSpec("pick_rep", "pick up the {target.color} cube for the {rep.ordinal} time", step_budget=120, loop_over="repetitions"),
                StageSpec("place_target", "place the {target.color} cube onto the target", step_budget=80, loop_over="repetitions"),
                StageSpec("term_btn", "press the button", step_budget=50, advance_on="STEP_BUDGET", condition="has_terminal_button")
            ]
        elif "stopcube" in tf:
            specs = [
                StageSpec("prepare", "move to the top of the button to prepare", step_budget=35, advance_on="STEP_BUDGET"),
                StageSpec("wait_target", "remain static", step_budget=15, wait_until=True, max_wait_steps=350, verification_criterion="The moving cube has reached and is centered directly over the purple circular target disk."),
                StageSpec("press", "press button to stop the cube", step_budget=45, advance_on="STEP_BUDGET")
            ]
        else:
            specs = [
                StageSpec("action", self.task_goal, step_budget=100)
            ]
        self.stage_specs = specs
        self._build_runtime_stages()

    def get_action(self) -> ExecutionAction:
        """Emit next atomic subgoal with guaranteed step budget and retry handling."""
        if self.failure_reason:
            return ExecutionAction(step_budget=0, abort_reason=self.failure_reason, notes=self.failure_reason)
        if self.current_stage_idx < len(self.runtime_stages):
            stage = self.runtime_stages[self.current_stage_idx]
            if stage.wait_until or getattr(stage, "advance_on", "") == "WAIT_UNTIL":
                budget = stage.step_budget
                notes = f"Stage {self.current_stage_idx+1}/{len(self.runtime_stages)}: '{stage.name}' [WAIT_UNTIL: {stage.accumulated_wait_steps}/{stage.max_wait_steps} steps]"
            else:
                budget = stage.retry_budget if self.in_retry else stage.step_budget
                notes = f"Stage {self.current_stage_idx+1}/{len(self.runtime_stages)}: '{stage.name}'"
                if self.in_retry:
                    notes += f" [RETRY {stage.retries_used}/{stage.retry_limit}]"
            return ExecutionAction(
                subgoal_prompt=stage.subgoal_prompt,
                step_budget=budget,
                stop_override=False,
                notes=notes,
                verification_criterion=stage.verification_criterion
            )
        else:
            # All planned stages successfully completed! Signal immediate graceful termination.
            return ExecutionAction(
                subgoal_prompt=None,
                step_budget=0,
                stop_override=True,
                notes="All stages completed. Immediate graceful episode termination."
            )

    def update_step(
        self,
        step_idx: int,
        subgoal: str,
        outcome: Dict[str, Any],
        notes: str = "",
        current_obs: Optional[Dict[str, Any]] = None,
        vision_tool: Optional[Any] = None
    ) -> None:
        """Advance state machine on verified success, or trigger in-episode retry."""
        self.step_history.append({
            "step_idx": step_idx,
            "subgoal": subgoal,
            "outcome": outcome,
            "stage_idx": self.current_stage_idx
        })

        if self.current_stage_idx >= len(self.runtime_stages):
            return

        stage = self.runtime_stages[self.current_stage_idx]
        vav = outcome.get("visual_verification", {}) or {}
        vj_verdict = vav.get("judgment", "UNKNOWN").upper()

        # Handle Event-Driven Wait Loop (Continuous observation without retry penalty)
        if stage.wait_until or getattr(stage, "advance_on", "") == "WAIT_UNTIL":
            executed = outcome.get("executed_steps", stage.step_budget)
            stage.accumulated_wait_steps += executed
            min_met = (stage.accumulated_wait_steps >= getattr(stage, "min_steps", 0))
            if (min_met and vj_verdict in ("YES", "SUCCESS")) or outcome.get("stage_complete", False):
                stage.completed = True
                self.in_retry = False
                self.current_stage_idx += 1
                print(f"[State Machine - Event Trigger] Stage '{stage.name}' condition MET after {stage.accumulated_wait_steps} steps! Advancing to stage {self.current_stage_idx+1}/{len(self.runtime_stages)}.", flush=True)
            elif stage.accumulated_wait_steps >= stage.max_wait_steps:
                self.failure_reason = f"wait_budget_exhausted:{stage.name}"
                self.in_retry = False
            else:
                print(f"[State Machine - Event Wait] Stage '{stage.name}' condition not met yet (waited {stage.accumulated_wait_steps}/{stage.max_wait_steps} steps). Continuing observation...", flush=True)
            return

        if getattr(stage, "advance_on", getattr(stage, "advance_criterion", "")) == "STEP_BUDGET":
            # A timed action may advance only after its entire requested duration.
            requested = stage.retry_budget if self.in_retry else stage.step_budget
            is_success = outcome.get("executed_steps", 0) >= requested and not outcome.get("stop_flag", False)
        elif stage.advance_on == "STAGE_DONE":
            is_success = outcome.get("action_status") == "completed"
        elif vj_verdict in ("YES", "SUCCESS"):
            is_success = True
        elif vj_verdict in ("NO", "FAIL"):
            is_success = False
        else:
            # Fallback only when visual verification is disabled or unconfigured
            is_success = (outcome.get("success_flag") == "success")

        if is_success:
            # Stage succeeded! Advance to next stage
            stage.completed = True
            self.in_retry = False
            self.current_stage_idx += 1
            print(f"[State Machine] Stage {stage.name} SUCCEEDED. Advancing to stage {self.current_stage_idx+1}/{len(self.runtime_stages)}.", flush=True)

            # Dynamic Re-Grounding between sequential stages:
            # Refresh coordinates or track swap for the upcoming target using the latest camera observation
            if self.current_stage_idx < len(self.runtime_stages):
                next_stage = self.runtime_stages[self.current_stage_idx]
                if next_stage.target_ref and current_obs and vision_tool:
                    img = current_obs.get('front_image')
                    if img is None:
                        img = current_obs.get('wrist_image')
                    if img is not None:
                        # If first button stage just succeeded before swap starts, record pristine pre-swap container layout
                        if ("first" in stage.name or stage.name in ("press_btn", "press_first_btn")) and getattr(self.parsed_goal, "has_swap", False):
                            self.pre_swap_img = img.copy()

                        target = next_stage.target_ref
                        # 1. Post-swap tracking for dynamic shell game tasks (after swap button/animation settles)
                        is_swap_settled = (outcome.get("total_steps", 0) >= 150) or (stage.name in ("press_second_btn", "press_btn2") or "second" in stage.name)
                        if getattr(self.parsed_goal, "has_swap", False) and hasattr(vision_tool, "track_swap") and getattr(self, "pre_swap_img", None) is not None and is_swap_settled:
                            try:
                                old_pos = target.relative_position or "middle"
                                keyframes = outcome.get("sampled_keyframes") if isinstance(outcome, dict) else None
                                try:
                                    new_pos = vision_tool.track_swap(self.pre_swap_img, img, old_pos, trajectory_frames=keyframes)
                                except TypeError:
                                    new_pos = vision_tool.track_swap(self.pre_swap_img, img, old_pos)
                                if new_pos and new_pos != old_pos:
                                    target.relative_position = new_pos
                                    target.formatted_coord = ""  # Clear stale pre-swap coordinates
                                    self.symbol_table[f"{target.color}_pos"] = target.relative_position
                                    for future_stage in self.runtime_stages[self.current_stage_idx:]:
                                        if future_stage.target_ref == target:
                                            base_tmpl = future_stage.template or future_stage.subgoal_prompt
                                            future_stage.subgoal_prompt = self._substitute_template(base_tmpl, target=target)
                                    print(f"[Post-Swap Re-Grounding] Target '{target.label}' updated from '{old_pos}' to '{new_pos}' -> next prompt: '{next_stage.subgoal_prompt}'", flush=True)
                            except Exception as e:
                                logger.debug(f"Post-swap tracking failed: {e}")

                        # 2. General dynamic re-grounding for visible target objects (preserve positions for swap tasks)
                        elif hasattr(vision_tool, "locate"):
                            if not getattr(self.parsed_goal, "has_swap", False):
                                try:
                                    base_tmpl = next_stage.template or next_stage.subgoal_prompt
                                    if any(k in base_tmpl for k in ("{target.at_coord}", "{target.coord}", "{target.spatial_clause}", "{target.pos_clause}", "{target.position}")):
                                        loc = vision_tool.locate(img, target.target_query)
                                        if loc.get("detected") and loc.get("point"):
                                            target.point = loc.get("point")
                                            target.formatted_coord = loc.get("formatted_coord", "")
                                            target.relative_position = loc.get("position", "middle")
                                            next_stage.subgoal_prompt = self._substitute_template(base_tmpl, target=target)
                                            print(f"[Dynamic Re-Grounding] Refreshed target '{target.label}' coordinates to {target.formatted_coord} ({target.relative_position})", flush=True)
                                except Exception as e:
                                    logger.debug(f"Dynamic re-grounding failed: {e}")
        else:
            # Stage failed or incomplete. Check retry eligibility
            if stage.retries_used < stage.retry_limit:
                stage.retries_used += 1
                self.in_retry = True
                print(f"[State Machine] Stage {stage.name} not completed. Retrying ({stage.retries_used}/{stage.retry_limit}) with {stage.retry_budget} steps.", flush=True)
            else:
                self.in_retry = False
                self.failure_reason = f"retry_budget_exhausted:{stage.name}"

    def should_verify_step(self) -> bool:
        """Every discrete stage requires closed-loop verification."""
        return True

    def get_context_summary(self) -> str:
        curr = f"Stage {self.current_stage_idx+1}/{len(self.runtime_stages)}" if self.current_stage_idx < len(self.runtime_stages) else "Done"
        return f"{curr} | Task: {self.task_goal[:40]}"

SpatialTracker = DeclarativeStateMachine
WorkingMemoryTracker = DeclarativeStateMachine

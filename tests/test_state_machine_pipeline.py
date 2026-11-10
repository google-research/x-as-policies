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

"""Comprehensive Verification Suite for Declarative State Machine and Task Decomposition.

Tests:
1. Multi-quantity expansion (e.g. "four green cubes" -> 4 TargetEntities)
2. Compound sequence parsing across all 5 benchmark families
3. Stage interleaving in DeclarativeStateMachine (guaranteeing Pick -> Put per target)
4. Container putdown sequencing in ButtonUnmask / ButtonUnmaskSwap
"""

from pathlib import Path
import numpy as np
from avo_vla.knowledge.task_decomposer import TaskDecomposer
from avo_vla.modules.state_machine import DeclarativeStateMachine

def test_task_decomposer():
    print("=== Test 1: TaskDecomposer Multi-Quantity Expansion ===")
    
    # 1. BinFill with 4 green cubes and terminal button
    goal_binfill_4 = "put four green cubes into the bin, then press the button to stop"
    parsed = TaskDecomposer.decompose(goal_binfill_4, task_family="BinFill")
    print(f"Goal: '{goal_binfill_4}'")
    print(f"  Targets: {[t.label for t in parsed.targets]}")
    print(f"  Has terminal button: {parsed.has_terminal_button}")
    assert len(parsed.targets) == 4, f"Expected 4 targets for 'four green cubes', got {len(parsed.targets)}"
    assert all(t.color == "green" for t in parsed.targets), "All targets must be green"
    assert parsed.has_terminal_button is True, "Must detect terminal button"

    # 2. ButtonUnmask with multiple sequential containers
    goal_bu = "first press the button, then pick up the container hiding the red cube, finally pick up another container hiding the green cube"
    parsed_bu = TaskDecomposer.decompose(goal_bu, task_family="ButtonUnmask")
    print(f"\nGoal: '{goal_bu}'")
    print(f"  Targets: {[t.label for t in parsed_bu.targets]}")
    print(f"  Has initial button: {parsed_bu.has_initial_button}")
    assert len(parsed_bu.targets) == 2, f"Expected 2 targets, got {len(parsed_bu.targets)}"
    assert parsed_bu.targets[0].color == "red"
    assert parsed_bu.targets[1].color == "green"
    assert parsed_bu.has_initial_button is True

    # 3. ButtonUnmaskSwap with 2 buttons and swap
    goal_bus = "first press both buttons on the table, then pick up the container hiding the green cube, finally pick up another container hiding the blue cube"
    parsed_bus = TaskDecomposer.decompose(goal_bus, task_family="ButtonUnmaskSwap")
    print(f"\nGoal: '{goal_bus}'")
    print(f"  Targets: {[t.label for t in parsed_bus.targets]}")
    print(f"  Has initial button: {parsed_bus.has_initial_button}, Has second button: {parsed_bus.has_second_button}, Has swap: {parsed_bus.has_swap}")
    assert len(parsed_bus.targets) == 2
    assert parsed_bus.has_initial_button is True
    assert parsed_bus.has_second_button is True
    assert parsed_bus.has_swap is True

    # 4. PickXtimes with repetition
    goal_pickx = "pick up the green cube and place it onto the target, repeating this action three times, then press the button to stop"
    parsed_pickx = TaskDecomposer.decompose(goal_pickx, task_family="PickXtimes")
    print(f"\nGoal: '{goal_pickx}'")
    print(f"  Repetitions: {parsed_pickx.repetitions}")
    print(f"  Has terminal button: {parsed_pickx.has_terminal_button}")
    assert parsed_pickx.repetitions == 3
    assert parsed_pickx.has_terminal_button is True
    print("-> Test 1 PASSED!\n")


def test_state_machine_interleaving():
    print("=== Test 2: DeclarativeStateMachine Stage Interleaving ===")

    # 1. BinFill (4 green cubes + button)
    sm_binfill = DeclarativeStateMachine(task_family="BinFill")
    sm_binfill.set_task("put four green cubes into the bin, then press the button to stop")
    stages = [s.subgoal_prompt for s in sm_binfill.runtime_stages]
    print(f"BinFill 4-cubes stages ({len(stages)} total):")
    for i, s in enumerate(stages, 1):
        print(f"  {i}. {s}")
    
    expected_binfill = [
        "pick up the green cube", "put it into the bin",
        "pick up the green cube", "put it into the bin",
        "pick up the green cube", "put it into the bin",
        "pick up the green cube", "put it into the bin",
        "press the button"
    ]
    assert stages == expected_binfill, f"BinFill stages mismatch!\nGot: {stages}\nExpected: {expected_binfill}"
    print("-> BinFill Interleaving PASSED!")

    # 2. ButtonUnmask (2 containers, 1 button)
    sm_bu = DeclarativeStateMachine(task_family="ButtonUnmask")
    sm_bu.set_task("first press the button, then pick up the container hiding the red cube, finally pick up another container hiding the green cube")
    stages_bu = [s.subgoal_prompt for s in sm_bu.runtime_stages]
    print(f"\nButtonUnmask 2-container stages ({len(stages_bu)} total):")
    for i, s in enumerate(stages_bu, 1):
        print(f"  {i}. {s}")
    
    expected_bu = [
        "press the button",
        "pick up the container that hides the red cube",
        "put down the container",
        "pick up the container that hides the green cube"
    ]
    assert stages_bu == expected_bu, f"ButtonUnmask stages mismatch!\nGot: {stages_bu}\nExpected: {expected_bu}"
    print("-> ButtonUnmask Interleaving PASSED!")

    # 3. ButtonUnmask (1 container, 1 button)
    sm_bu_single = DeclarativeStateMachine(task_family="ButtonUnmask")
    sm_bu_single.set_task("first press the button, then pick up the container hiding the red cube")
    stages_bu_single = [s.subgoal_prompt for s in sm_bu_single.runtime_stages]
    print(f"\nButtonUnmask 1-container stages ({len(stages_bu_single)} total):")
    for i, s in enumerate(stages_bu_single, 1):
        print(f"  {i}. {s}")
    
    expected_bu_single = [
        "press the button",
        "pick up the container that hides the red cube"
    ]
    assert stages_bu_single == expected_bu_single, f"ButtonUnmask single container stages mismatch!\nGot: {stages_bu_single}\nExpected: {expected_bu_single}"
    print("-> ButtonUnmask Single Container PASSED!")

    # 4. ButtonUnmaskSwap (2 containers, 2 buttons, swap)
    sm_bus = DeclarativeStateMachine(task_family="ButtonUnmaskSwap")
    sm_bus.set_task("first press both buttons on the table, then pick up the container hiding the green cube, finally pick up another container hiding the blue cube")
    stages_bus = [s.subgoal_prompt for s in sm_bus.runtime_stages]
    print(f"\nButtonUnmaskSwap 2-container stages ({len(stages_bus)} total):")
    for i, s in enumerate(stages_bus, 1):
        print(f"  {i}. {s}")
    
    expected_bus = [
        "press the first button",
        "press the second button",
        "pick up the container that hides the green cube",
        "put down the container",
        "pick up the container that hides the blue cube"
    ]
    assert stages_bus == expected_bus, f"ButtonUnmaskSwap stages mismatch!\nGot: {stages_bus}\nExpected: {expected_bus}"
    print("-> ButtonUnmaskSwap Interleaving PASSED!")

    # 5. PickXtimes (3 repetitions, terminal button)
    sm_pickx = DeclarativeStateMachine(task_family="PickXtimes")
    sm_pickx.set_task("pick up the green cube and place it onto the target, repeating this action three times, then press the button to stop")
    stages_pickx = [s.subgoal_prompt for s in sm_pickx.runtime_stages]
    print(f"\nPickXtimes 3-reps stages ({len(stages_pickx)} total):")
    for i, s in enumerate(stages_pickx, 1):
        print(f"  {i}. {s}")
    
    expected_pickx = [
        "pick up the green cube for the first time",
        "place the green cube onto the target",
        "pick up the green cube for the second time",
        "place the green cube onto the target",
        "pick up the green cube for the third time",
        "place the green cube onto the target",
        "press the button"
    ]
    assert stages_pickx == expected_pickx, f"PickXtimes stages mismatch!\nGot: {stages_pickx}\nExpected: {expected_pickx}"
    print("-> PickXtimes Repetition PASSED!")

def test_terminal_state_stop_override():
    print("\n=== Test 3: Terminal State Stop Override ===")
    sm = DeclarativeStateMachine(task_family="ButtonUnmask")
    sm.set_task("first press the button, then pick up the container hiding the red cube")
    assert len(sm.runtime_stages) == 2

    # Advance stage 1
    act1 = sm.get_action()
    assert act1.stop_override is False
    sm.update_step(1, act1.subgoal_prompt, {"executed_steps": sm.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}})
    assert sm.current_stage_idx == 1

    # Advance stage 2
    act2 = sm.get_action()
    assert act2.stop_override is False
    sm.update_step(2, act2.subgoal_prompt, {"executed_steps": sm.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}})
    assert sm.current_stage_idx == 2

    # All stages completed!
    terminal_act = sm.get_action()
    assert terminal_act.stop_override is True, f"Expected stop_override=True, got {terminal_act.stop_override}"
    assert terminal_act.step_budget == 0, f"Expected step_budget=0, got {terminal_act.step_budget}"
    assert terminal_act.subgoal_prompt is None, f"Expected subgoal_prompt=None, got {terminal_act.subgoal_prompt}"
    print("-> Terminal State Stop Override PASSED!")

def test_dynamic_regrounding():
    print("\n=== Test 4: Dynamic Re-Grounding ===")
    sm = DeclarativeStateMachine(task_family="ButtonUnmask")
    sm.set_task("first press the button, then pick up the container hiding the green cube, finally pick up another container hiding the blue cube")
    # 4 stages: press_btn, pick_container_green, putdown, pick_container_blue
    assert len(sm.runtime_stages) == 4

    # Create a mock vision tool
    class MockVisionTool:
        def locate(self, img, query):
            if "blue" in query:
                return {"detected": True, "point": [450, 780], "formatted_coord": "<450, 780>", "position": "right"}
            return {"detected": False}

    vision_tool = MockVisionTool()
    dummy_obs = {"front_image": np.zeros((100, 100, 3), dtype=np.uint8)}

    # Advance through stage 1 (press button)
    sm.update_step(1, "press the button", {"executed_steps": sm.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}}, current_obs=dummy_obs, vision_tool=vision_tool)
    # Advance through stage 2 (pick green container)
    sm.update_step(2, "pick up green", {"executed_steps": sm.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}}, current_obs=dummy_obs, vision_tool=vision_tool)
    # Advance through stage 3 (putdown green container) -> Should trigger dynamic re-grounding for stage 4 (blue container)!
    sm.update_step(3, "put down the container", {"executed_steps": sm.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}}, current_obs=dummy_obs, vision_tool=vision_tool)

    stage4_prompt = sm.runtime_stages[3].subgoal_prompt
    assert "<450, 780>" in stage4_prompt or "on the right" in stage4_prompt, f"Expected spatial grounding in refreshed stage 4 prompt, got: {stage4_prompt}"
    print(f"-> Dynamic Re-Grounding updated prompt to: '{stage4_prompt}'")
    print("-> Dynamic Re-Grounding PASSED!")

def test_stopcube_tracker():
    from avo_vla.modules.state_tracker_stopcube import WorkingMemoryTracker
    tracker = WorkingMemoryTracker()
    tracker.set_task("press the button on the second pass")
    for i in range(4):
        action = tracker.get_action()
        action.validate()
        assert action.subgoal_prompt is None and action.language_mode == "native"
        assert not action.stop_override
        tracker.update_step(i, None, {"executed_steps": 25})
    assert tracker.step_count == 4
    tracker.set_task("another goal")
    assert tracker.step_count == 0


def test_vlm_judge_no_does_not_advance():
    print("\n=== Test 6: VLM Judge NO Prevents False Advancement ===")
    sm = DeclarativeStateMachine(task_family="ButtonUnmask")
    sm.set_task("first press the button, then pick up the container hiding the red cube")
    assert len(sm.runtime_stages) == 2

    # Advance stage 1 successfully
    act1 = sm.get_action()
    sm.update_step(1, act1.subgoal_prompt, {"executed_steps": sm.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}})
    assert sm.current_stage_idx == 1

    # Stage 2: VLM Judge explicitly says NO
    # Even if an erroneous stage_complete=True or other noise is present in outcome, VLM Judge NO MUST reject it!
    act2 = sm.get_action()
    sm.update_step(2, act2.subgoal_prompt, {
        "visual_verification": {
            "judgment": "NO",
            "reason": "The robot gripper is holding the button instead of picking up the container."
        },
        "stage_complete": True  # Erroneous legacy flag
    })
    # MUST NOT advance! Must enter retry!
    assert sm.current_stage_idx == 1, f"Expected current_stage_idx=1 (holding for retry), got {sm.current_stage_idx}"
    assert sm.in_retry is True, "Expected in_retry=True"
    print("-> VLM Judge NO correctly blocked false advance and triggered retry!")
    print("-> Test 6 PASSED!")

def test_runner_loads_derived_tracker_with_criteria():
    print("\n=== Test 7: Runner Priority Loading & Verification Criteria Pass-Through ===")
    from avo_vla.harness.runner import AVOHarnessRunner
    runner = AVOHarnessRunner(
        frontier_client=None,
        env_tool=None,
        module_path="avo_vla/modules/state_tracker_buttonunmask.py"
    )
    tracker = runner._load_tracker("first press the button, then pick up the container hiding the red cube", "ButtonUnmask")
    assert tracker is not None, "Failed to load tracker"
    # Ensure it is WorkingMemoryTracker, NOT base DeclarativeStateMachine
    assert tracker.class_name == "WorkingMemoryTracker", f"Expected WorkingMemoryTracker, got {tracker.class_name}"

    # Check stage 1 action
    act1 = tracker.get_action()
    assert act1.step_budget in (50, 60), f"Expected step_budget in (50, 60) for press_btn, got {act1.step_budget}"
    assert act1.verification_criterion is not None and "button" in act1.verification_criterion.lower(), f"Wrong crit: {act1.verification_criterion}"

    # Simulate step 1 success
    tracker.update_step(1, act1.subgoal_prompt, {"executed_steps": tracker.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}})
    act2 = tracker.get_action()
    if act2.subgoal_prompt == "move to the top of the container to prepare":
        assert 20 <= act2.step_budget <= 80
        tracker.update_step(2, act2.subgoal_prompt, {"executed_steps": tracker.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}})
        act3 = tracker.get_action()
        assert 100 <= act3.step_budget <= 180, f"Expected step_budget in [100, 180] for pick_container, got {act3.step_budget}"
        assert act3.verification_criterion is not None and "lifted" in act3.verification_criterion, f"Wrong crit: {act3.verification_criterion}"
    else:
        assert 100 <= act2.step_budget <= 180, f"Expected step_budget in [100, 180] for pick_container, got {act2.step_budget}"
        assert act2.verification_criterion is not None and "lifted" in act2.verification_criterion, f"Wrong crit: {act2.verification_criterion}"
    tracker.close()
    print("-> Derived WorkingMemoryTracker loaded with custom step_budgets and verification_criterion successfully!")
    print("-> Test 7 PASSED!")

def test_agent_reflection_prompt_formatting(tmp_path):
    from types import SimpleNamespace
    from avo_vla.evolution.vary_loop import AVOVariationLoop
    from avo_vla.evolution.experiment_store import ExperimentStore, ExperimentBudget
    from avo_vla.harness.policy_adapter import PolicyAdapter
    from avo_vla.agent.experiment_client import AgentResponse, ToolCall

    class Client:
        def query(self, prompt, **kwargs):
            # Static context is in the system instruction; the turn message carries state and results.
            prompt = kwargs["system_prompt"] + prompt
            assert "prompt_granularity" in prompt
            assert "supports_text_coordinates" in prompt
            assert "read_trace" in prompt and "inspect_component" in prompt
            assert "CRITICAL INVARIANT TASK ONTOLOGY" not in prompt
            return AgentResponse("finish", [ToolCall("finish", {})])

    adapter = PolicyAdapter()
    loop = AVOVariationLoop(Client(), env_tool=SimpleNamespace(adapter=adapter))
    store = ExperimentStore(tmp_path, {})
    try:
        code = Path("avo_vla/modules/native_tracker.py").read_text()
        store.manifest["best"] = store.add_candidate(code)
        loop.store = store
        loop.budget = ExperimentBudget(store)
        loop.protocol = {"policy": adapter.describe(), "dataset": "val"}
        assert loop._query({}).tool_calls[0].name == "finish"
    finally:
        store.close()


def test_post_swap_future_stages_and_button_substitution():
    print("\n=== Test 9: Post-Swap Multi-Stage Re-Grounding & Button Substitution ===")
    from avo_vla.modules.state_tracker_buttonunmaskswap import WorkingMemoryTracker as SwapTracker

    tracker = SwapTracker()
    dummy_obs = {"front_image": np.zeros((100, 100, 3), dtype=np.uint8)}

    class MockSwapVisionTool:
        def locate(self, img, query):
            if "button" in query:
                return {"detected": True, "formatted_coord": "<200, 300>", "position": "left"}
            elif "blue" in query:
                return {"detected": True, "formatted_coord": "<400, 500>", "position": "left"}
            return {"detected": False}

        def locate_all(self, img, queries):
            return {q: self.locate(img, q) for q in queries}

        def track_swap(self, before_img, after_img, old_pos):
            assert old_pos == "left"
            return "right"

    vision_tool = MockSwapVisionTool()
    tracker.set_task(
        "first press both buttons on the table, then pick up the container hiding the blue cube",
        initial_obs=dummy_obs,
        vision_tool=vision_tool
    )

    # Check button coordination was grounded
    assert tracker.symbol_table.get("button_coord") == "<200, 300>"

    # 4 runtime stages: press_first_btn, press_second_btn, pre_pose, pick_container
    assert len(tracker.runtime_stages) == 4
    # Pre-swap, target was on the left
    assert "left" in tracker.runtime_stages[2].subgoal_prompt or "<400, 500>" in tracker.runtime_stages[2].subgoal_prompt

    # Advance stage 1 (press first button)
    tracker.update_step(1, tracker.get_action().subgoal_prompt, {"executed_steps": tracker.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}}, current_obs=dummy_obs, vision_tool=vision_tool)

    # Advance stage 2 (press second button) -> Triggers track_swap!
    tracker.update_step(2, tracker.get_action().subgoal_prompt, {"executed_steps": tracker.get_action().step_budget, "stop_flag": False, "visual_verification": {"judgment": "YES"}}, current_obs=dummy_obs, vision_tool=vision_tool)

    # Both stage 3 (pre-pose) AND stage 4 (pick_container) MUST be updated to 'right'!
    stage3_prompt = tracker.runtime_stages[2].subgoal_prompt
    stage4_prompt = tracker.runtime_stages[3].subgoal_prompt
    assert "right" in stage3_prompt, f"Expected 'right' in stage 3 prompt, got: {stage3_prompt}"
    assert "right" in stage4_prompt, f"Expected 'right' in stage 4 prompt, got: {stage4_prompt}"
    assert "<400, 500>" not in stage3_prompt, f"Stale coordinate not cleared in stage 3: {stage3_prompt}"
    assert "<400, 500>" not in stage4_prompt, f"Stale coordinate not cleared in stage 4: {stage4_prompt}"
    print(f"-> Post-Swap Stage 3 updated to: '{stage3_prompt}'")
    print(f"-> Post-Swap Stage 4 updated to: '{stage4_prompt}'")
    print("-> Test 9 PASSED!")

def test_binfill_bin_and_button_grounding():
    print("\n=== Test 10: BinFill Bin and Button Grounding ===")
    from avo_vla.knowledge.crystallized_binfill import WorkingMemoryTracker as BinFillTracker
    
    tracker = BinFillTracker()
    task_goal = "put two red cubes into the bin, then press the button to stop"
    
    class MockVisionTool:
        def inspect(self, image, query):
            return "Cubes, bin and button visible"

        def locate(self, img, query):
            if "red cube" in query:
                return {"detected": True, "point": [100, 200], "formatted_coord": "<100, 200>", "position": "middle"}
            elif "bin" in query:
                return {"detected": True, "point": [350, 450], "formatted_coord": "<350, 450>", "position": "right"}
            elif "button" in query:
                return {"detected": True, "point": [50, 50], "formatted_coord": "<50, 50>", "position": "left"}
            return {"detected": False}
        
        def locate_all(self, img, queries):
            return {q: self.locate(img, q) for q in queries}

    dummy_obs = {"front_image": np.zeros((256, 256, 3), dtype=np.uint8)}
    vision = MockVisionTool()
    tracker.set_task(task_goal, initial_obs=dummy_obs, vision_tool=vision)

    assert len(tracker.runtime_stages) == 5  # pick1, put1, pick2, put2, btn
    
    # Stage 1: pick cube 1
    assert tracker.runtime_stages[0].subgoal_prompt == "pick up the red cube"
    # Stage 2: put in bin using clean canonical vocabulary (point: null in benchmark)
    assert tracker.runtime_stages[1].subgoal_prompt == "put it into the bin"
    # Stage 3: pick cube 2
    assert tracker.runtime_stages[2].subgoal_prompt == "pick up the red cube"
    # Stage 4: put in bin using clean canonical vocabulary
    assert tracker.runtime_stages[3].subgoal_prompt == "put it into the bin"
    # Stage 5: press button using canonical stop prompt (point: null in benchmark)
    assert tracker.runtime_stages[4].subgoal_prompt == "press the button to stop"
    assert tracker.runtime_stages[4].advance_on == "STEP_BUDGET"

    print(f"-> Pick Subgoal: '{tracker.runtime_stages[0].subgoal_prompt}'")
    print(f"-> Put Subgoal: '{tracker.runtime_stages[1].subgoal_prompt}'")
    print(f"-> Button Subgoal: '{tracker.runtime_stages[4].subgoal_prompt}'")
    print("-> Test 10 PASSED!")

def test_unmask_spatial_proximity_binding():
    print("\n=== Test 11: Unmask Spatial Proximity Binding ===")
    from avo_vla.modules.state_tracker_buttonunmaskswap import WorkingMemoryTracker
    tracker = WorkingMemoryTracker()
    task_goal = "first press both buttons on the table, then pick up the container hiding the red cube, finally pick up another container hiding the green cube"
    
    class MockUnmaskVision:
        def locate_all(self, img, queries):
            # If queries are for cubes (on first_frame)
            if "the red cube" in queries or "the green cube" in queries:
                return {
                    "the red cube": {"detected": True, "point": [400, 480], "position": "middle"},
                    "the green cube": {"detected": True, "point": [400, 650], "position": "right"},
                }
            # If queries are for containers (on front_image)
            if "the leftmost container" in queries:
                return {
                    "the leftmost container": {"detected": True, "point": [420, 330], "position": "left"},
                    "the middle container": {"detected": True, "point": [400, 480], "position": "middle"},
                    "the rightmost container": {"detected": True, "point": [340, 650], "position": "right"}
                }
            return {}

    dummy_obs = {
        "first_frame": np.zeros((256, 256, 3), dtype=np.uint8),
        "front_image": np.zeros((256, 256, 3), dtype=np.uint8),
        "episode_id": 0
    }
    tracker.set_task(task_goal, initial_obs=dummy_obs, vision_tool=MockUnmaskVision())

    # Verify target 0 (red) matched to middle container (<400, 480>)
    # and target 1 (green) matched to right container (<340, 650>)
    red_target = tracker.parsed_goal.targets[0]
    green_target = tracker.parsed_goal.targets[1]
    assert red_target.color == "red"
    assert red_target.relative_position == "middle", f"Expected middle, got {red_target.relative_position}"
    assert red_target.formatted_coord == "<400, 480>", f"Expected <400, 480>, got {red_target.formatted_coord}"

    assert green_target.color == "green"
    assert green_target.relative_position == "right", f"Expected right, got {green_target.relative_position}"
    assert green_target.formatted_coord == "<340, 650>", f"Expected <340, 650>, got {green_target.formatted_coord}"

    print(f"-> Red Target ({red_target.color}): {red_target.relative_position} at {red_target.formatted_coord}")
    print(f"-> Green Target ({green_target.color}): {green_target.relative_position} at {green_target.formatted_coord}")
    print("-> Test 11 PASSED!")

if __name__ == "__main__":
    test_task_decomposer()
    test_state_machine_interleaving()
    test_terminal_state_stop_override()
    test_dynamic_regrounding()
    test_stopcube_tracker()
    test_vlm_judge_no_does_not_advance()
    test_runner_loads_derived_tracker_with_criteria()
    test_agent_reflection_prompt_formatting()
    test_post_swap_future_stages_and_button_substitution()
    test_binfill_bin_and_button_grounding()
    test_unmask_spatial_proximity_binding()
    print("\nALL 11 TESTS PASSED SUCCESSFULLY! ===")


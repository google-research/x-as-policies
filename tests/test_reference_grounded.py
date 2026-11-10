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

"""Human-written reference tracker: perception helpers and stage switching on synthetic scenes."""
import numpy as np

import avo_vla.modules.reference_grounded as rg

# A recorded BinFill joint state (train episode 0, step 100) and its obs/eef_state_raw height.
RECORDED_JOINTS = [-0.03562775, 0.48039913, -0.01780841, -1.8915861, 0.01203901, 2.3747027, 0.6788051]
RECORDED_Z = 0.14661501
HELD, OPEN, EMPTY = 0.0183, 0.04, 0.0


def joints_at(z):
    """Tilt the recorded pose at the shoulder until the TCP sits at height z."""
    lo, hi = 0.0, 1.2  # larger shoulder pitch leans the arm down toward the table
    for _ in range(60):
        q = np.array(RECORDED_JOINTS)
        q[1] = (lo + hi) / 2
        lo, hi = (q[1], hi) if rg.tcp_height(q) > z else (lo, q[1])
    assert abs(rg.tcp_height(q) - z) < 1e-4
    return q


def state(width, z):
    return np.concatenate([joints_at(z), [width]]).astype(np.float32)


def scene(*squares):
    img = np.full((256, 256, 3), (120, 110, 100), dtype=np.uint8)
    for (r0, r1, c0, c1), color in squares:
        img[r0:r1 + 1, c0:c1 + 1] = color
    return img


RED, BLUE, GRAY, DARK = (200, 10, 10), (10, 10, 200), (180, 180, 180), (20, 20, 20)
BUTTON = ((60, 64, 150, 154), GRAY)  # centroid (62, 152)


def run(tracker, states, frames=None):
    """One chunk; frames align with the last states."""
    tracker.update_step(0, None, {"executed_steps": len(states), "robot_state": states[-1],
                                  "chunk_states": states, "chunk_frames": frames or []})
    return tracker.get_action().subgoal_prompt


def step(tracker, width, z, frames=None, steps=16):
    """One chunk with the fingers at width and the TCP at height z throughout."""
    return run(tracker, [state(width, z)] * steps, frames)


def test_tcp_height_matches_recorded_end_effector():
    assert abs(rg.tcp_height(RECORDED_JOINTS) - RECORDED_Z) < 1e-4


def test_binfill_walks_stages_and_refetches_a_dropped_cube():
    bin_hole = ((100, 110, 170, 180), DARK)        # centroid (105, 175) -> bin label <106, 174>
    small = ((150, 154, 60, 64), RED)              # centroid (152, 62)
    large = ((150, 156, 100, 106), RED)            # centroid (153, 103), the first target
    first = scene(bin_hole, BUTTON, small, large)
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("put two red cubes into the bin, then press the button to stop",
                     initial_obs={"first_frame": first, "front_image": first})
    action = tracker.get_action()
    assert action.language_mode == "symbolic" and action.step_budget == rg.CHUNK
    assert action.subgoal_prompt == "pick up the first red cube at <153, 103>"
    assert step(tracker, HELD, 0.03) == "pick up the first red cube at <153, 103>"  # grasped, not yet lifted
    assert step(tracker, HELD, 0.15) == "put it into the bin at <106, 174>"
    assert step(tracker, EMPTY, 0.15, [first]) == "pick up the first red cube at <153, 103>"  # slipped out
    assert step(tracker, HELD, 0.15) == "put it into the bin at <106, 174>"
    after = scene(bin_hole, BUTTON, small)  # the first cube is gone into the bin
    assert step(tracker, OPEN, 0.2, [after]) == "pick up the second red cube at <152, 62>"
    assert step(tracker, HELD, 0.15) == "put it into the bin at <106, 174>"
    assert step(tracker, OPEN, 0.2, [scene(bin_hole, BUTTON)]) == "press the button at <62, 152>"


def test_binfill_ignores_cubes_already_in_the_bin():
    in_bin = ((103, 107, 173, 177), RED)
    frame = scene(((100, 110, 170, 180), DARK), in_bin, ((150, 154, 60, 64), RED))
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("put one red cube into the bin, then press the button to stop", initial_obs={"first_frame": frame})
    assert tracker.get_action().subgoal_prompt == "pick up the first red cube at <152, 62>"


def test_binfill_prefers_cubes_clear_of_the_bin_board():
    bin_hole = ((100, 110, 170, 180), DARK)   # bin label <106, 174>
    by_bin = ((84, 92, 170, 178), RED)        # larger, 19 px from the bin label
    far = ((150, 154, 60, 64), RED)
    goal = "put one red cube into the bin, then press the button to stop"
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task(goal, initial_obs={"first_frame": scene(bin_hole, by_bin, far)})
    assert tracker.get_action().subgoal_prompt == "pick up the first red cube at <152, 62>"
    tracker.set_task(goal, initial_obs={"first_frame": scene(bin_hole, by_bin)})  # the only one left
    assert tracker.get_action().subgoal_prompt == "pick up the first red cube at <88, 174>"


def test_binfill_takes_cubes_in_the_order_they_appeared():
    bin_hole = ((100, 110, 170, 180), DARK)
    first = ((150, 154, 60, 64), RED)          # <152, 62>, on the table from the start
    early = ((120, 124, 30, 34), RED)          # <122, 32>, appears during the first chunk
    late = ((180, 188, 100, 108), RED)         # <184, 104>, larger, appears later
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("put two red cubes into the bin, then press the button to stop",
                     initial_obs={"first_frame": scene(bin_hole, first)})
    assert tracker.get_action().subgoal_prompt == "pick up the first red cube at <152, 62>"
    frames = [scene(bin_hole, first)] * 4 + [scene(bin_hole, first, early)] * 12
    assert step(tracker, OPEN, 0.07, frames) == "pick up the first red cube at <152, 62>"
    assert step(tracker, HELD, 0.15, [scene(bin_hole, early, late)] * 16) == "put it into the bin at <106, 174>"
    assert step(tracker, OPEN, 0.2, [scene(bin_hole, early, late)]) == "pick up the second red cube at <122, 32>"


def test_binfill_moves_on_from_a_cube_it_cannot_grasp():
    first = scene(((100, 110, 170, 180), DARK), ((150, 156, 100, 106), RED), ((150, 154, 60, 64), RED))
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("put one red cube into the bin, then press the button to stop", initial_obs={"first_frame": first})
    stuck = "pick up the first red cube at <153, 103>"
    assert tracker.get_action().subgoal_prompt == stuck
    for _ in range(rg.STUCK_CHUNKS - 1):  # v4's successful cube stages took at most 22 chunks
        assert step(tracker, OPEN, 0.07, [first]) == stuck
    assert step(tracker, OPEN, 0.07, [first]) == "pick up the first red cube at <152, 62>"

    tracker.set_task("put one red cube into the bin, then press the button to stop", initial_obs={"first_frame": first})
    for _ in range(rg.STUCK_CHUNKS + 2):  # grasped but not lifted yet: keep the target
        assert step(tracker, HELD, 0.03, [first]) == stuck


def test_button_unmask_switches_on_press_depth_lift_height_and_release():
    red, blue = ((150, 154, 80, 85), RED), ((150, 154, 140, 145), BLUE)  # containers 3 px above the cubes
    first = scene(BUTTON, red, blue)
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("first press the button, then pick up the container hiding the red cube, "
                     "finally pick up another container hiding the blue cube", initial_obs={"first_frame": first})
    assert tracker.get_action().subgoal_prompt == "press the button at <62, 152>"
    assert step(tracker, OPEN, 0.10) == "press the button at <62, 152>"
    container_red = "pick up the container at <149, 82> that hides the red cube"
    assert step(tracker, EMPTY, 0.025) == container_red  # pressed below the registration height
    assert step(tracker, HELD, 0.10) == container_red
    assert step(tracker, HELD, 0.19) == "put down the container"
    container_blue = "pick up the container at <149, 142> that hides the blue cube"
    assert step(tracker, EMPTY, 0.10) == container_blue  # dropped counts as put down
    assert step(tracker, HELD, 0.19) == container_blue  # last stage holds


def test_unmask_waits_for_lift_height_even_when_the_hidden_cube_shows():
    # v4 regression: a tilted grasp (width 0.028) exposed the cube with the TCP at 0.114-0.149, the
    # reveal rule switched to "put down" before the container cleared 0.15, and the episode failed.
    red = ((150, 154, 80, 85), RED)
    first = scene(red)
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("watch the video carefully, then pick up the container hiding the red cube, "
                     "finally pick up another container hiding the red cube", initial_obs={"first_frame": first})
    prompt = tracker.get_action().subgoal_prompt
    for z in (0.114, 0.13, 0.149, 0.18):
        assert step(tracker, 0.028, z, [first] * 16) == prompt
    assert step(tracker, 0.028, 0.19, [first] * 16) == "put down the container"


def test_closed_loop_hold_widths_count_once_the_fingers_settle():
    first = scene(((150, 154, 80, 85), RED))
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("watch the video carefully, then pick up the container hiding the red cube, "
                     "finally pick up another container hiding the red cube", initial_obs={"first_frame": first})
    prompt = tracker.get_action().subgoal_prompt
    closing = [state(w, 0.19) for w in np.linspace(OPEN, 0.028, 8)]  # still moving: not a hold yet
    assert run(tracker, closing) == prompt
    assert run(tracker, closing[-1:] * 2 + [state(0.028, 0.19)]) == "put down the container"  # container at 0.028

    tracker = rg.WorkingMemoryTracker()
    frame = scene(((150, 154, 60, 64), RED))
    tracker.set_task("put one red cube into the bin, then press the button to stop", initial_obs={"first_frame": frame})
    assert step(tracker, 0.0203, 0.15) == "put it into the bin"  # cube settled at 0.0203; v3 required < 0.0192


def test_press_waits_for_the_tcp_to_reach_the_button():
    first = scene(BUTTON, ((150, 154, 80, 85), RED))
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("first press the button, then pick up the container hiding the red cube",
                     initial_obs={"first_frame": first})
    press = "press the button at <62, 152>"
    for _ in range(4):  # closed gripper hovering above the button
        assert step(tracker, EMPTY, 0.155) == press
    assert step(tracker, EMPTY, 0.054) == press  # aborted descent
    assert step(tracker, OPEN, 0.15) == press    # and reopened
    descent = [state(EMPTY, z) for z in np.linspace(0.06, 0.024, 10)] + [state(EMPTY, 0.03)] * 6
    assert run(tracker, descent) == "pick up the container at <149, 82> that hides the red cube"


def test_one_chunk_can_finish_several_stages():
    bin_hole = ((100, 110, 170, 180), DARK)
    first = scene(bin_hole, BUTTON, ((150, 154, 60, 64), RED), ((150, 156, 100, 106), RED))
    after = scene(bin_hole, BUTTON, ((150, 154, 60, 64), RED))
    tracker = rg.WorkingMemoryTracker()
    tracker.set_task("put two red cubes into the bin, then press the button to stop",
                     initial_obs={"first_frame": first, "front_image": first})
    carried = [state(HELD, 0.15)] * 6 + [state(OPEN, 0.2)] * 10  # lifted, carried and released
    assert run(tracker, carried, [after]) == "pick up the second red cube at <152, 62>"

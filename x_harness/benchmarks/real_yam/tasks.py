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
"""The two Real YAM tasks: run settings only (standard library only). Nothing here decides anything about a scene.

two_bin      Two-Bin Object Memory. The operator shows the contents of two bins, covers them, and only then names
             the object to retrieve; the program must have seen and remembered which bin holds it. Phases:
             observe -> cover_check -> query. The first two are masked: the program gets no instruction and no
             query, may only hold / done / abort, and the policy cannot run.
bean_scoop   LED-Counted Bean Scooping. A lamp blinks green a number of times, then shows yellow; the robot scoops
             beans once per green blink. One phase.

Fields: phases and masked (see above); confirm: the word the operator types before the robot may move; confirm_at:
"first_motion" (asked before the first command) or "start" (asked before the episode); step_lim: the step budget of
the task phase (30 steps per second); phase_budget: the budgets of the masked phases; require_verified: phases the
program must report done before the next one starts; passive_prefixes: prompts during which the trained policy
stands still (run as a hold, without inference); policy_frames: whether a moving policy action returns head frames
(the program watches the lamp while it moves); memory_boundary: where the memory-removed control replaces the
program instance by a fresh one; operator: what the operator is asked at the start of a phase.

Recordings are not shipped. A train / test split of recordings is the caller's (splits by recording id; the
evolution code in x_harness/harness/evolution.py refuses test ids).
"""

TASKS = {
    "two_bin": {
        "display_name": "Two-Bin Object Memory",
        "phases": ("observe", "cover_check", "query"), "masked": ("observe", "cover_check"),
        "confirm": "OPEN", "confirm_at": "first_motion", "step_lim": 420,
        "phase_budget": {"observe": 150, "cover_check": 150}, "require_verified": ("cover_check",),
        "passive_prefixes": ("wait",), "passive_policy": "hold", "policy_frames": False,
        "memory_boundary": "query", "instruction": None,
        "query_instruction": "the operator asked for: {query}. Open only the bin that holds it.",
        "operator": {"observe": "Open both lids by hand so both objects are visible. Withdraw hands and keep the "
                                "view clear. Press Enter.",
                     "cover_check": "Cover both bins without changing their contents. Keep the arms at the "
                                    "starting pose. Press Enter.",
                     "query": "Which object should be retrieved? (name the object, never a side): "},
    },
    "bean_scoop": {
        "display_name": "LED-Counted Bean Scooping",
        "phases": ("run",), "masked": (), "confirm": "START", "confirm_at": "start",
        "step_lim": 1800, "phase_budget": {}, "require_verified": (),
        "passive_prefixes": ("wait", "light "), "passive_policy": "hold", "policy_frames": True,
        "memory_boundary": "first_motion",
        "instruction": "Watch the lamp and count its green blinks. After the yellow light, pick up the scoop and "
                       "scoop beans into the dish once per green blink, then put the scoop down and return.",
        "operator": {},
    },
}

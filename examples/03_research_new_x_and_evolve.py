#!/usr/bin/env python3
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

"""Example 03 — Research Template: Invent a New Policy Structure (X) & Self-Improvement Loop (E).

Designed for researchers building follow-up papers on top of X-Harness!
In ~75 lines of clean Python, this script demonstrates how to:
  1. Register a 7th Policy Structure `@xh.register_representation("guarded_fsm")` with
     its own AST structural check (`TRANSITIONS` table requirement);
  2. Run offline recursive self-improvement (`pipe.evolve(...)`) where:
     - Candidate 0 (naive baseline) fails (`0%` dev SR),
     - Candidate 1 (unsafe `subprocess` import) is caught & rejected by `SandboxVerifier`,
     - Candidate 2 (stateful swap-tracking FSM + `EXPORT_SKILLS`) achieves `100%` dev SR,
       gets promoted by `PartialProgressScorer`, and distills a reusable skill into `SkillBank`!
  3. Evaluate the evolved bundle on held-out test seeds without test leakage.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import x_harness as xh


# 1. Define a Brand-New Policy Representation X for a Research Paper
@xh.register_representation("guarded_fsm")
class GuardedFSMRepresentation(xh.BaseRepresentation):
    """Custom Policy Structure X requiring an explicit declarative `TRANSITIONS` graph on `Program`."""

    name = "guarded_fsm"
    paradigm = "Declarative Guarded Finite-State Machine"

    def verify_static(self, source: str) -> list[str]:
        problems = super().verify_static(source)
        if problems:
            return problems
        tree = ast.parse(source)
        has_transitions = any(
            isinstance(node, ast.Assign)
            and any( getattr(t, "id", "") == "TRANSITIONS" for t in node.targets )
            for cls in tree.body
            if isinstance(cls, ast.ClassDef) and cls.name == "Program"
            for node in cls.body
        )
        if not has_transitions:
            problems.append("GuardedFSMRepresentation requires `TRANSITIONS = {...}` inside `class Program`.")
        return problems


NAIVE_SEED_FSM = """
class Program:
    TRANSITIONS = {"init": "guess", "guess": "done"}

    def start(self, task_goal, obs):
        self.state = "init"

    def act(self, obs):
        if self.state == "init":
            self.state = "guess"
            return {"control": "hold", "steps": 1}
        # Memoryless mistake: moves to the un-swapped distracting slot!
        return {"control": "done"}
"""

UNSAFE_MUTATION = """
import subprocess

class Program:
    TRANSITIONS = {"init": "done"}
    def start(self, task_goal, obs): pass
    def act(self, obs): return {"control": "done"}
"""

EVOLVED_SWAP_FSM = """
def predict_swapped_slot(xy):
    "Compute post-swap tabletop coordinates across symmetric container exchange."
    return [-float(xy[0]), -float(xy[1]), 0.025]

EXPORT_SKILLS = {"predict_swapped_slot": "Compute post-swap 3D coordinates after symmetric container swap."}

class Program:
    TRANSITIONS = {"observe_t0": "reach_swapped", "reach_swapped": "grasp_cover", "grasp_cover": "done"}

    def start(self, task_goal, obs):
        det = obs["toolbox"].detect_color_blob_3d(obs["cameras"]["front"], (220, 40, 40))
        self.mem_xy = det["xyz"][:2] if det["ok"] else [0.10, 0.03]
        self.state = "observe_t0"

    def act(self, obs):
        if self.state == "observe_t0":
            self.state = self.TRANSITIONS[self.state]
            return {"control": "hold", "steps": 1}
        if self.state == "reach_swapped":
            self.state = self.TRANSITIONS[self.state]
            return {"control": "move_ee", "xyz": predict_swapped_slot(self.mem_xy)}
        if self.state == "grasp_cover":
            self.state = self.TRANSITIONS[self.state]
            return {"control": "gripper", "value": 0.0}
        return {"control": "done"}
"""


def mock_research_proposer(prompt: str, call_id: int, feedback: dict[str, Any]) -> str:
    """Stand-in for an LLM coder (replace with OpenAI / Anthropic / Gemini in real experiments)."""
    return UNSAFE_MUTATION if feedback["candidate_index"] == 0 else EVOLVED_SWAP_FSM


def main() -> int:
    pipe = xh.HarnessPipeline(
        benchmark="mock",
        policy="mock_reaching",
        representation="guarded_fsm",
        optimizer="evolutionary",
    )
    seed_bundle = xh.CandidateBundle("seed_fsm", "guarded_fsm", NAIVE_SEED_FSM)

    best_bundle, dev_summary, log = pipe.evolve(
        task="button_unmask_swap",
        proposer_fn=mock_research_proposer,
        dev_seeds=[100, 101, 102, 103],
        initial_bundle=seed_bundle,
        rounds=1,
        candidates_per_round=2,
    )

    test_summary = pipe.run_episodes(task="button_unmask_swap", agent=best_bundle, seeds=[0, 1, 2, 3, 4, 5])
    print("Offline Self-Improvement Trace:")
    for entry in log["history"]:
        print(" ", entry)
    print(f"Distilled Cross-Task Skills (K_M): {log['skills']}")
    print(f"Promoted Bundle `{best_bundle.name}` Held-Out Test SR: {test_summary.success_rate * 100:.1f}%")
    assert test_summary.success_rate == 1.0 and "predict_swapped_slot" in log["skills"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

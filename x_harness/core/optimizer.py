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

"""Axis 4 — Pluggable Offline Self-Improvement Compiler (E).

Decouples the search/optimization algorithm (e.g., Greedy Mutation, Beam Search,
MCTS, Island Evolution, or RL/GRPO code synthesis) from X-Harness's three reusable
evaluation pillars:
  1. :class:`SandboxVerifier` — AST safety & representation structural checks;
  2. :class:`PartialProgressScorer` — Reward-free 8-component physical progress tuple ``J_dev``;
  3. :class:`SkillDistiller` — Validated helper extraction into the cross-task skill bank ``K_M``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from x_harness.compiler import progress, sandbox as _verifier
from x_harness.core.representation import BaseRepresentation, make_representation
from x_harness.core.tools import ToolBox
from x_harness.core.types import CandidateBundle, EpisodeRecord, EvalSummary, Registry
from x_harness.skill_bank import base_bank

OPTIMIZER_REGISTRY: Registry[type["BaseOptimizer"]] = Registry("optimizer")


def register_optimizer(
    name: str, **metadata: Any
) -> Callable[[type["BaseOptimizer"]], type["BaseOptimizer"]]:
    """Decorator registering a self-improvement optimizer E."""
    return OPTIMIZER_REGISTRY.register(name, **metadata)


def list_optimizers() -> list[dict[str, Any]]:
    return OPTIMIZER_REGISTRY.describe()


class SandboxVerifier:
    """Reusable AST & structural safety gate for synthesized policy candidates."""

    def verify(self, source: str, representation: str | BaseRepresentation = "coro") -> list[str]:
        rep = make_representation(representation)
        return rep.verify_static(source)


class PartialProgressScorer:
    """Reward-free partial-progress scorer ``J_dev`` ranking candidates on development rollouts."""

    def score_records(self, records: list[EpisodeRecord], benchmark: str = "rc") -> tuple[tuple[float, ...], dict[str, Any]]:
        if not records:
            return (0.0,), {"empty": True}
        episodes = {r.episode_id: r.to_progress_dict() for r in records}
        report = {
            "records": [{"episode_id": r.episode_id} for r in records],
            "metrics": {"successes": sum(1 for r in records if r.success)},
        }
        bench_tag = "rc" if benchmark not in ("rd", "rc") else benchmark
        tup, detail = progress.tuple_of(report, episodes, {}, bench_tag)
        return tuple(float(x) for x in tup), detail


class SkillDistiller:
    """Extracts reusable helper functions marked via ``EXPORT_SKILLS`` into a cross-task library."""

    def __init__(self) -> None:
        self.skills: dict[str, dict[str, str]] = {}

    def distill(self, bundle: CandidateBundle) -> list[str]:
        extracted = base_bank.extract(bundle.tools_source or bundle.program_source)
        added: list[str] = []
        for fn_info in extracted.get("functions", []):
            name = fn_info["name"]
            self.skills[name] = {
                "name": name,
                "doc": fn_info.get("doc", ""),
                "code": fn_info["code"],
                "origin": bundle.name,
            }
            added.append(name)
        return added

    def format_library_prompt(self) -> str:
        if not self.skills:
            return ""
        lines = ["### Validated Cross-Task Skill Bank (`K_M`)"]
        for name, item in sorted(self.skills.items()):
            lines.append(f"- `{name}`: {item['doc']}")
        return "\n".join(lines)


class BaseOptimizer(ABC):
    """Abstract base class for offline policy-residual self-improvement algorithms (E)."""

    name: str = "base_optimizer"

    def __init__(
        self,
        *,
        verifier: SandboxVerifier | None = None,
        scorer: PartialProgressScorer | None = None,
        distiller: SkillDistiller | None = None,
    ) -> None:
        self.verifier = verifier or SandboxVerifier()
        self.scorer = scorer or PartialProgressScorer()
        self.distiller = distiller or SkillDistiller()

    @abstractmethod
    def optimize(
        self,
        *,
        task_goal: str,
        representation: BaseRepresentation,
        toolbox: ToolBox,
        evaluate_fn: Callable[[CandidateBundle], EvalSummary],
        proposer_fn: Callable[[str, int, dict[str, Any]], str | tuple[str, str]],
        initial_bundle: CandidateBundle | None = None,
        rounds: int = 2,
        candidates_per_round: int = 2,
    ) -> tuple[CandidateBundle, EvalSummary, dict[str, Any]]:
        """Run offline self-improvement and return ``(best_bundle, best_summary, history_dict)``."""


@register_optimizer(
    "evolutionary",
    description="Reference Propose -> AST Sandbox -> Dev Rollout -> Partial-Progress Score -> Skill Distill loop.",
)
class EvolutionaryHarnessOptimizer(BaseOptimizer):
    """Clean reference implementation of the X-Harness recursive self-improvement loop."""

    name = "evolutionary"

    def optimize(
        self,
        *,
        task_goal: str,
        representation: BaseRepresentation,
        toolbox: ToolBox,
        evaluate_fn: Callable[[CandidateBundle], EvalSummary],
        proposer_fn: Callable[[str, int, dict[str, Any]], str | tuple[str, str]],
        initial_bundle: CandidateBundle | None = None,
        rounds: int = 2,
        candidates_per_round: int = 2,
    ) -> tuple[CandidateBundle, EvalSummary, dict[str, Any]]:
        history: list[dict[str, Any]] = []
        best_bundle = initial_bundle
        best_summary: EvalSummary | None = None
        best_key: tuple[Any, ...] = (-1, ())

        if best_bundle is not None:
            best_summary = evaluate_fn(best_bundle)
            best_key = (best_summary.successes, best_summary.progress_tuple)
            history.append(
                {
                    "round": 0,
                    "candidate": best_bundle.name,
                    "accepted_static": True,
                    "success_rate": best_summary.success_rate,
                    "progress_tuple": list(best_summary.progress_tuple),
                    "promoted": True,
                }
            )

        for r in range(1, rounds + 1):
            for k in range(candidates_per_round):
                cand_name = f"r{r}_c{k}"
                base_prompt = representation.synthesis_prompt(task_goal, toolbox.describe_for_prompt())
                skill_prompt = self.distiller.format_library_prompt()
                if skill_prompt:
                    base_prompt = f"{base_prompt}\n{skill_prompt}\n"
                feedback = {
                    "round": r,
                    "candidate_index": k,
                    "incumbent_name": best_bundle.name if best_bundle else None,
                    "incumbent_source": best_bundle.program_source if best_bundle else None,
                    "incumbent_sr": best_summary.success_rate if best_summary else None,
                    "incumbent_progress": list(best_summary.progress_tuple) if best_summary else [],
                    "history": history[-4:],
                }
                proposed = proposer_fn(base_prompt, r * 100 + k, feedback)
                prog_src, tools_src = proposed if isinstance(proposed, tuple) else (proposed, "")
                problems = self.verifier.verify(prog_src, representation)
                if problems:
                    history.append(
                        {
                            "round": r,
                            "candidate": cand_name,
                            "accepted_static": False,
                            "problems": problems,
                            "promoted": False,
                        }
                    )
                    continue

                bundle = CandidateBundle(
                    name=cand_name,
                    representation=representation.name,
                    program_source=prog_src,
                    tools_source=tools_src,
                )
                summary = evaluate_fn(bundle)
                cand_key = (summary.successes, summary.progress_tuple)
                promoted = cand_key > best_key
                distilled: list[str] = []
                if promoted:
                    best_bundle = bundle
                    best_summary = summary
                    best_key = cand_key
                    distilled = self.distiller.distill(bundle)

                history.append(
                    {
                        "round": r,
                        "candidate": cand_name,
                        "accepted_static": True,
                        "success_rate": summary.success_rate,
                        "progress_tuple": list(summary.progress_tuple),
                        "promoted": promoted,
                        "distilled_skills": distilled,
                    }
                )

        if best_bundle is None or best_summary is None:
            raise _verifier.ProgramError("No statically valid candidate was produced during optimization.")
        return best_bundle, best_summary, {"history": history, "skills": list(self.distiller.skills.keys())}


def make_optimizer(optimizer: str | BaseOptimizer, **kwargs: Any) -> BaseOptimizer:
    if isinstance(optimizer, BaseOptimizer):
        return optimizer
    cls = OPTIMIZER_REGISTRY.get(optimizer)
    return cls(**kwargs)

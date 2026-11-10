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

"""Unified Researcher Pipeline (`HarnessPipeline`) connecting all 6 X-Harness Axes.

Ties together:
  - Base Policy ``pi`` (:mod:`x_harness.core.policy`)
  - Embodied ToolBox ``T`` (:mod:`x_harness.core.tools`)
  - Policy Structure ``X`` & Agents (:mod:`x_harness.core.representation`)
  - Self-Improvement Optimizer ``E`` (:mod:`x_harness.core.optimizer`)
  - Runtime Router ``G`` (:mod:`x_harness.core.router`)
  - Simulator Benchmark ``B`` (:mod:`x_harness.core.benchmarks`)
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

from x_harness.core.benchmarks import BaseBenchmark, make_benchmark
from x_harness.core.optimizer import BaseOptimizer, PartialProgressScorer, make_optimizer
from x_harness.core.policy import BasePolicy, make_policy
from x_harness.core.representation import (
    BaseAgent,
    BaseRepresentation,
    NativePolicyAgent,
    make_agent,
    make_representation,
)
from x_harness.core.router import BaseRouter, make_router
from x_harness.core.tools import ToolBox
from x_harness.core.types import CandidateBundle, EpisodeRecord, EvalSummary, PrimitiveAction, RoutingDecision


class HarnessPipeline:
    """End-to-end orchestrator for evaluating, evolving, and routing Agent Policy Harnesses."""

    def __init__(
        self,
        *,
        benchmark: str | BaseBenchmark = "mock",
        policy: str | BasePolicy = "mock_reaching",
        representation: str | BaseRepresentation = "coro",
        toolbox: ToolBox | None = None,
        optimizer: str | BaseOptimizer = "evolutionary",
        router: str | BaseRouter = "x_adaptive",
    ) -> None:
        self.benchmark = make_benchmark(benchmark)
        self.policy = make_policy(policy)
        self.representation = make_representation(representation)
        self.toolbox = toolbox or ToolBox()
        self.optimizer = make_optimizer(optimizer)
        self.router = make_router(router)
        self.scorer = PartialProgressScorer()

    def run_episodes(
        self,
        *,
        task: str,
        agent: str | BaseAgent | CandidateBundle | None = None,
        seeds: Sequence[int] = (0, 1, 2, 3),
        max_primitive_calls: int = 32,
    ) -> EvalSummary:
        """Run closed-loop rollouts across ``seeds`` and compute success + partial-progress metrics."""
        if agent is None or agent == "native_policy":
            resolved_agent: BaseAgent = NativePolicyAgent(self.policy)
            mode_name = "native_policy"
        elif isinstance(agent, CandidateBundle):
            resolved_agent = self.representation.compile(agent.program_source, toolbox=self.toolbox)
            mode_name = f"{agent.representation}:{agent.name}"
        elif isinstance(agent, str):
            resolved_agent = make_agent(agent)
            mode_name = agent
        else:
            resolved_agent = agent
            mode_name = getattr(agent, "name", type(agent).__name__)

        records: list[EpisodeRecord] = []
        for idx, seed in enumerate(seeds):
            self.policy.reset(seed=int(seed))
            instruction, obs = self.benchmark.reset(task=task, seed=int(seed))
            trace: list[dict[str, Any]] = []
            gt_timeline: list[dict[str, Any]] = []
            first_gt = self.benchmark.get_gt_snapshot()
            if first_gt:
                gt_timeline.append(first_gt)

            status = "ok"
            err_msg: str | None = None
            success = False
            calls = 0

            try:
                resolved_agent.reset(instruction, obs)
                while calls < max_primitive_calls:
                    calls += 1
                    raw_act = resolved_agent.act(obs)
                    act = PrimitiveAction.from_any(raw_act)
                    obs, outcome, done = self.benchmark.step_primitive(act, policy=self.policy)
                    resolved_agent.observe_outcome(outcome)
                    trace.append({"action": act.to_dict(), "report": outcome.to_dict()})
                    snap = self.benchmark.get_gt_snapshot()
                    if snap:
                        gt_timeline.append(snap)
                    if outcome.success:
                        success = True
                    if done:
                        break
            except Exception as exc:
                status = "program_error"
                err_msg = f"{type(exc).__name__}: {exc}"

            records.append(
                EpisodeRecord(
                    episode_id=idx,
                    seed=int(seed),
                    benchmark=self.benchmark.spec.name,
                    task=task,
                    success=success,
                    steps=obs.step,
                    max_score=1.0 if success else 0.0,
                    status=status,
                    trace=trace,
                    gt_timeline=gt_timeline,
                    error=err_msg,
                )
            )

        successes = sum(1 for r in records if r.success and r.status == "ok")
        sr = successes / len(records) if records else 0.0
        prog_tuple, _ = self.scorer.score_records(records, benchmark=self.benchmark.spec.name)
        return EvalSummary(
            benchmark=self.benchmark.spec.name,
            task=task,
            mode=mode_name,
            episodes=len(records),
            successes=successes,
            success_rate=sr,
            progress_tuple=prog_tuple,
            records=records,
        )

    def evolve(
        self,
        *,
        task: str,
        proposer_fn: Callable[[str, int, dict[str, Any]], str | tuple[str, str]],
        dev_seeds: Sequence[int] = (100, 101, 102, 103),
        initial_bundle: CandidateBundle | None = None,
        rounds: int = 2,
        candidates_per_round: int = 2,
    ) -> tuple[CandidateBundle, EvalSummary, dict[str, Any]]:
        """Run offline self-improvement E on ``dev_seeds`` without touching held-out test seeds."""
        instruction, _ = self.benchmark.reset(task=task, seed=int(dev_seeds[0]))
        return self.optimizer.optimize(
            task_goal=instruction,
            representation=self.representation,
            toolbox=self.toolbox,
            evaluate_fn=lambda bundle: self.run_episodes(task=task, agent=bundle, seeds=dev_seeds),
            proposer_fn=proposer_fn,
            initial_bundle=initial_bundle,
            rounds=rounds,
            candidates_per_round=candidates_per_round,
        )

    def route(
        self,
        *,
        task: str,
        sr_dev_policy: float | None,
        sr_dev_compiled: float,
    ) -> RoutingDecision:
        """Select the optimal runtime execution mode strictly from development-split rates."""
        cell_id = f"{self.benchmark.spec.name}|{self.policy.name}|{task}"
        return self.router.select_mode(
            cell_id,
            sr_dev_policy=sr_dev_policy,
            sr_dev_compiled=sr_dev_compiled,
        )


def run_episodes(
    *,
    benchmark: str | BaseBenchmark = "mock",
    task: str = "pick_cube",
    policy: str | BasePolicy = "mock_reaching",
    agent: str | BaseAgent | CandidateBundle | None = None,
    toolbox: ToolBox | None = None,
    seeds: Sequence[int] = (0, 1, 2, 3),
) -> EvalSummary:
    """One-call functional helper wrapping :meth:`HarnessPipeline.run_episodes`."""
    pipe = HarnessPipeline(benchmark=benchmark, policy=policy, toolbox=toolbox)
    return pipe.run_episodes(task=task, agent=agent, seeds=seeds)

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

"""X-Harness: Modular Agent Policy Harness for Recursive Robot Self-Improvement.

Paper formulation: H = (X, T, E, G) wrapping frozen Base Policy pi across Benchmarks B.

Quick import for researchers::

    import x_harness as xh

    # 1. Inspect all registered plug-and-play components
    print(xh.list_benchmarks())
    print(xh.list_representations())

    # 2. Run a closed-loop 3D tabletop episode in 2 lines (zero simulator install)
    pipe = xh.HarnessPipeline(benchmark="mock", policy="mock_reaching")
    summary = pipe.run_episodes(task="pick_cube", seeds=[0, 1, 2])
"""
from x_harness.core import (
    AGENT_REGISTRY,
    BENCHMARK_REGISTRY,
    OPTIMIZER_REGISTRY,
    POLICY_REGISTRY,
    REPRESENTATION_REGISTRY,
    ROUTER_REGISTRY,
     BaseAgent,
    BaseBenchmark,
    BaseOptimizer,
    BasePolicy,
    BaseRepresentation,
    BaseRouter,
    BenchmarkSpec,
    CallablePolicy,
    CameraFrame,
    CandidateBundle,
    CompiledProgramAgent,
    EpisodeRecord,
    EvalSummary,
    EvolutionaryHarnessOptimizer,
    FixedModeRouter,
    HTTPPolicyClient,
    HarnessPipeline,
    MockReachingPolicy,
    MockTabletopEnv,
    NativePolicyAgent,
    Observation,
    OnlineVLMAgent,
    PartialProgressScorer,
    PrimitiveAction,
    PyTorchPolicyAdapter,
    Registry,
    RoutingDecision,
    SandboxVerifier,
    SkillDistiller,
    StepOutcome,
    ToolBox,
    ToolSpec,
    WebSocketPolicyClient,
    XAdaptiveRouter,
    check_benchmark_env,
    get_benchmark_spec,
    get_registered_tool_names,
    get_registered_tools,
    list_agents,
    list_benchmarks,
    list_optimizers,
    list_policies,
    list_representations,
    list_routers,
    make_agent,
    make_benchmark,
    make_optimizer,
    make_policy,
    make_representation,
    make_router,
    register_agent,
    register_benchmark,
    register_optimizer,
    register_policy,
    register_representation,
    register_router,
    register_tool,
    run_episodes,
    serve_policy_http,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "Registry",
    "CameraFrame",
    "Observation",
    "PrimitiveAction",
    "StepOutcome",
    "EpisodeRecord",
    "CandidateBundle",
    "EvalSummary",
    "RoutingDecision",
    "POLICY_REGISTRY",
    "BasePolicy",
    "CallablePolicy",
    "PyTorchPolicyAdapter",
    "HTTPPolicyClient",
    "WebSocketPolicyClient",
    "MockReachingPolicy",
    "register_policy",
    "make_policy",
    "list_policies",
    "serve_policy_http",
    "ToolSpec",
    "ToolBox",
    "register_tool",
    "get_registered_tools",
    "get_registered_tool_names",
    "REPRESENTATION_REGISTRY",
    "AGENT_REGISTRY",
    "BaseAgent",
    "NativePolicyAgent",
    "CompiledProgramAgent",
    "OnlineVLMAgent",
    "BaseRepresentation",
    "register_representation",
    "make_representation",
    "list_representations",
    "register_agent",
    "make_agent",
    "list_agents",
    "OPTIMIZER_REGISTRY",
    "SandboxVerifier",
    "PartialProgressScorer",
    "SkillDistiller",
    "BaseOptimizer",
    "EvolutionaryHarnessOptimizer",
    "register_optimizer",
    "make_optimizer",
    "list_optimizers",
    "ROUTER_REGISTRY",
    "BaseRouter",
    "XAdaptiveRouter",
    "FixedModeRouter",
    "register_router",
    "make_router",
    "list_routers",
    "BENCHMARK_REGISTRY",
    "BenchmarkSpec",
    "BaseBenchmark",
    "MockTabletopEnv",
    "register_benchmark",
    "make_benchmark",
    "list_benchmarks",
    "get_benchmark_spec",
    "check_benchmark_env",
    "HarnessPipeline",
    "run_episodes",
]

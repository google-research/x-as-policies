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

"""Core extensible interfaces for X-Harness: H = (X, T, E, G) + Policy pi + Benchmark B."""
from x_harness.core.benchmarks import (
    BENCHMARK_REGISTRY,
    BaseBenchmark,
    BenchmarkSpec,
    MockTabletopEnv,
    check_benchmark_env,
    get_benchmark_spec,
    list_benchmarks,
    make_benchmark,
    register_benchmark,
)
from x_harness.core.optimizer import (
    OPTIMIZER_REGISTRY,
    BaseOptimizer,
    EvolutionaryHarnessOptimizer,
    PartialProgressScorer,
    SandboxVerifier,
    SkillDistiller,
    list_optimizers,
    make_optimizer,
    register_optimizer,
)
from x_harness.core.pipeline import HarnessPipeline, run_episodes
from x_harness.core.policy import (
    POLICY_REGISTRY,
    BasePolicy,
    CallablePolicy,
    HTTPPolicyClient,
    MockReachingPolicy,
    PyTorchPolicyAdapter,
    WebSocketPolicyClient,
    list_policies,
    make_policy,
    register_policy,
    serve_policy_http,
)
from x_harness.core.representation import (
    AGENT_REGISTRY,
    REPRESENTATION_REGISTRY,
    BaseAgent,
    BaseRepresentation,
    CompiledProgramAgent,
    NativePolicyAgent,
    OnlineVLMAgent,
    list_agents,
    list_representations,
    make_agent,
    make_representation,
    register_agent,
    register_representation,
)
from x_harness.core.router import (
    ROUTER_REGISTRY,
    BaseRouter,
    FixedModeRouter,
    XAdaptiveRouter,
    list_routers,
    make_router,
    register_router,
)
from x_harness.core.tools import (
    ToolBox,
    ToolSpec,
    get_registered_tool_names,
    get_registered_tools,
    register_tool,
)
from x_harness.core.types import (
    CameraFrame,
    CandidateBundle,
    EpisodeRecord,
    EvalSummary,
    Observation,
    PrimitiveAction,
    Registry,
    RoutingDecision,
    StepOutcome,
)

__all__ = [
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

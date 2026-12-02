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
"""X-Harness: policy code between a vision-language model and a robot's base policy.

    import x_harness as xh

    benchmark = xh.make_benchmark("mock")                       # a CPU benchmark that needs nothing but numpy
    report = xh.evaluate(benchmark, open("program.py").read(), "pick_cube", benchmark.seeds("train"))

The six parts:
  x_harness.program      the program contract, the audited host, the six code forms
  x_harness.tools        vision, the tool registry, perception client and server, geometry, skill cards
  x_harness.policies     the base-policy interface, the paper's checkpoint catalog, transports
  x_harness.harness      the episode loop and tiers, rescue, evolution, the model clients
  x_harness.benchmarks   the benchmark interface, the mock benchmark, the simulator adapters
  x_harness.core         errors, the train / test split guard, paired statistics

Only numpy is needed to import this package and to run the mock benchmark, the tests' core and the examples.
"""
__version__ = "0.3.0"

from x_harness.benchmarks import (Benchmark, BenchmarkSpec, Episode, check_requirements, get_spec, list_specs,
                                  make_benchmark, register_benchmark)
from x_harness.core.errors import InfrastructureError, ProgramError, SplitViolation, ToolInputError
from x_harness.core.split_guard import SplitGuard
from x_harness.harness.evolution import EvolutionLoop, SelectionGate, load_frozen
from x_harness.harness.replay import export_replay
from x_harness.harness.rescue import Rescue, Thresholds, Watchdog
from x_harness.harness.runner import evaluate, recommend_tier, run_episode, run_full_online
from x_harness.harness.vlm import CachedVLM, ReplyCache, ScriptedVLM, make_vlm
from x_harness.policies import (POLICY_CATALOG, CallablePolicy, HTTPPolicy, MockPolicy, PolicySpec, list_policies,
                                make_policy)
from x_harness.program.contract import CONTRACT_TEXT
from x_harness.program.host import AuditError, ProgramHost, audit_source
from x_harness.tools import ColorPerception, ToolBox, Vision, register_tool
from x_harness.tools.skill_cards import SkillCardLibrary
from x_harness.tools.tool_bank import BankedHost, ToolBank

__all__ = [
    "AuditError", "BankedHost", "Benchmark", "BenchmarkSpec", "CONTRACT_TEXT", "CachedVLM", "CallablePolicy",
    "ColorPerception", "Episode", "EvolutionLoop", "HTTPPolicy", "InfrastructureError", "MockPolicy",
    "POLICY_CATALOG", "PolicySpec", "ProgramError", "ProgramHost", "ReplyCache", "Rescue", "ScriptedVLM",
    "SelectionGate", "SkillCardLibrary", "SplitGuard", "SplitViolation", "Thresholds", "ToolBank", "ToolBox",
    "ToolInputError", "Vision", "Watchdog", "audit_source", "check_requirements", "evaluate", "export_replay",
    "get_spec", "list_policies", "list_specs", "load_frozen", "make_benchmark", "make_policy", "make_vlm",
    "recommend_tier", "register_benchmark", "register_tool", "run_episode", "run_full_online",
]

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
"""Benchmarks: the shared interface (base.py), the simulator adapter (sim.py), and one package per benchmark.

    from x_harness.benchmarks import make_benchmark, list_specs
    benchmark = make_benchmark("mock")

Every package has tasks.py and contract.py that import with numpy alone, so listing and checking benchmarks never
needs a simulator. Status of each (BenchmarkSpec.status): mock is verified on a CPU by this repository's tests; the
seven simulator packages are adapters that need their external simulator; real_yam ships a replay environment and a
live client; robodojo is a specification.
"""
from x_harness.benchmarks.base import (STATUS_ADAPTER, STATUS_REPLAY, STATUS_SPEC, STATUS_VERIFIED, STATUSES,
                                       ActionContract, Benchmark, BenchmarkSpec, Episode, benchmark_names,
                                       check_requirements, get_spec, list_specs, make_benchmark, register_benchmark)

BUILT_IN = ("mock", "robomme", "libero", "maniskill", "robotwin", "robocasa", "robodojo", "simpler", "vlabench",
            "real_yam")
for _name in BUILT_IN:
    register_benchmark(_name, f"x_harness.benchmarks.{_name}:make", f"x_harness.benchmarks.{_name}:SPEC")

__all__ = ["BUILT_IN", "STATUSES", "STATUS_ADAPTER", "STATUS_REPLAY", "STATUS_SPEC", "STATUS_VERIFIED",
           "ActionContract", "Benchmark", "BenchmarkSpec", "Episode", "benchmark_names", "check_requirements",
           "get_spec", "list_specs", "make_benchmark", "register_benchmark"]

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

"""End-to-end tests for X-Harness's 6 research extension axes, benchmark import hygiene, and runnable examples."""
from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import numpy as np
import pytest

import x_harness as xh
from avo_vla.evolution import candidate_worker
from scripts import run_xharness

ROOT = Path(__file__).resolve().parents[1]


def _run_example_script(filename: str, argv: list[str] | None = None) -> int:
    path = ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(f"_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(argv) if argv is not None else mod.main())


def test_all_six_research_registries_populated_and_extensible():
    assert {"callable", "pytorch", "http", "websocket", "mock_reaching"} <= set(xh.POLICY_REGISTRY.names())
    assert {"coro", "tr", "bt", "pddl", "pddl_online", "rekep"} <= set(xh.REPRESENTATION_REGISTRY.names())
    assert {"evolutionary"} <= set(xh.OPTIMIZER_REGISTRY.names())
    assert {"x_adaptive", "fixed"} <= set(xh.ROUTER_REGISTRY.names())
    assert {"mock", "maniskill", "libero", "robomme", "robocasa", "robotwin", "robodojo", "simpler", "vlabench"} <= set(
        xh.BENCHMARK_REGISTRY.names()
    )

    @xh.register_tool(category="unit_test")
    def _probe_xy_norm(xy: list[float]) -> float:
        """Compute planar Euclidean norm of [x, y]."""
        return float(np.hypot(xy[0], xy[1]))

    tb = xh.ToolBox()
    assert "_probe_xy_norm" in tb.names()
    assert "_probe_xy_norm" in tb.describe_for_prompt()
    assert np.isclose(tb._probe_xy_norm([3.0, 4.0]), 5.0)
    # Dynamically visible to sandboxed candidate_worker RPC allowlist!
    assert "_probe_xy_norm" in candidate_worker._allowed_vision_tools()


def test_http_policy_server_roundtrip():
    @xh.register_policy("test_const_policy")
    class _ConstPolicy(xh.BasePolicy):
        name = "test_const_policy"
        action_dim = 4

        def predict(self, observation, instruction: str) -> np.ndarray:
            return np.array([[0.01, -0.02, 0.03, 1.0]], dtype=np.float64)

    srv = xh.serve_policy_http("test_const_policy", host="127.0.0.1", port=0, background=True)
    host, port = srv.server_address
    try:
        client = xh.HTTPPolicyClient(url=f"http://{host}:{port}", action_dim=4)
        _, obs = xh.MockTabletopEnv(image_size=32).reset("pick_cube", seed=0)
        act = client.predict_step(obs, "pick red cube")
        assert np.allclose(act, [0.01, -0.02, 0.03, 1.0])
    finally:
        srv.shutdown()
        srv.server_close()


def test_benchmark_task_and_contract_modules_import_without_env_vars(monkeypatch: pytest.MonkeyPatch):
    for var in ("LB_COND", "LIBERO_COND", "VLABENCH_ROOT", "ROBOTWIN_ROOT", "XHARNESS_POLICY_URL", "E8_VLA_URL"):
        monkeypatch.delenv(var, raising=False)

    # Previously libero.tasks raised RuntimeError when LB_COND was unset!
    lb_tasks = importlib.reload(importlib.import_module("x_harness.benchmarks.libero.tasks"))
    assert lb_tasks.COND == "std" and len(lb_tasks.TASKS) == 8

    # Robotwin rtbase should resolve cleanly to a portable local or env-configured path
    rt_base = importlib.reload(importlib.import_module("x_harness.benchmarks.robotwin.rtbase"))
    assert isinstance(rt_base.ROOT, str) and rt_base.ROOT.endswith("RoboTwin")

    # Contract & task modules across benchmarks must import cleanly offline
    for mod_name in (
        "x_harness.benchmarks.maniskill.tasks",
        "x_harness.benchmarks.maniskill.contract",
        "x_harness.benchmarks.robocasa.tasks",
        "x_harness.benchmarks.robocasa.contract",
        "x_harness.benchmarks.robotwin.tasks",
        "x_harness.benchmarks.robotwin.contract",
        "x_harness.benchmarks.robomme.tasks",
        "x_harness.benchmarks.robomme.contract",
        "x_harness.benchmarks.simpler.tasks",
        "x_harness.benchmarks.vlabench.tasks",
        "x_harness.benchmarks.vlabench.contract",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_all_four_examples_and_cli_execute_cleanly():
    assert _run_example_script("01_quickstart_pipeline.py") == 0
    assert _run_example_script("02_custom_policy_and_tool.py") == 0
    assert _run_example_script("03_research_new_x_and_evolve.py") == 0
    assert _run_example_script("04_run_benchmarks.py", ["--doctor"]) == 0
    assert _run_example_script("04_run_benchmarks.py", ["--benchmark", "mock", "--task", "push_to_goal", "--episodes", "2"]) == 0

    assert run_xharness.main(["list", "--json"]) == 0
    assert run_xharness.main(["benchmarks"]) == 0
    assert run_xharness.main(["run", "--benchmark", "mock", "--task", "pick_cube", "--episodes", "2"]) == 0


def test_human_and_agent_documentation_entrypoints_complete():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    agents_md = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    human_guide = (ROOT / "docs" / "HUMAN_GUIDE.md").read_text(encoding="utf-8")
    agent_ref = (ROOT / "docs" / "AGENT_REFERENCE.md").read_text(encoding="utf-8")

    # 1. Both tracks exist, use vendor-neutral AGENTS.md, and cross-reference cleanly
    assert not (ROOT / "CLAUDE.md").exists()
    assert "docs/HUMAN_GUIDE.md" in readme
    assert "AGENTS.md" in readme and "docs/AGENT_REFERENCE.md" in readme
    assert "docs/AGENT_REFERENCE.md" in agents_md and "docs/HUMAN_GUIDE.md" in agents_md
    assert "AGENT_REFERENCE.md" in human_guide
    assert "HUMAN_GUIDE.md" in agent_ref

    # 1b. Paper visual figures in assets/ exist, are non-empty, and are embedded in README.md
    expected_assets = (
        "fig1_teaser.png",
        "fig2_taxonomy_space.png",
        "fig4_xharness_arch.png",
        "fig6_qualitative_rollouts.png",
        "fig_study_knobs.png",
    )
    for asset_name in expected_assets:
        asset_path = ROOT / "assets" / asset_name
        assert asset_path.is_file() and asset_path.stat().st_size > 10_000, f"Missing or empty {asset_path}"
        assert f"assets/{asset_name}" in readme, f"assets/{asset_name} not embedded in README.md"

    # 2. Prevent documentation drift: every built-in component across all 6 axes appears in AGENT_REFERENCE.md
    example_or_test_names = {"test_const_policy", "my_proportional_vla", "guarded_fsm", "locate_pick_and_place_targets"}
    for name in xh.POLICY_REGISTRY.names():
        if not name.startswith(("test_", "_")) and name not in example_or_test_names:
            assert f"`{name}`" in agent_ref, f"Policy {name!r} missing from docs/AGENT_REFERENCE.md"
    for name in xh.REPRESENTATION_REGISTRY.names():
        if not name.startswith(("test_", "_")) and name not in example_or_test_names:
            assert f"`{name}`" in agent_ref, f"Representation {name!r} missing from docs/AGENT_REFERENCE.md"
    for name in xh.OPTIMIZER_REGISTRY.names():
        if not name.startswith(("test_", "_")) and name not in example_or_test_names:
            assert f"`{name}`" in agent_ref, f"Optimizer {name!r} missing from docs/AGENT_REFERENCE.md"
    for name in xh.ROUTER_REGISTRY.names():
        if not name.startswith(("test_", "_")) and name not in example_or_test_names:
            assert f"`{name}`" in agent_ref, f"Router {name!r} missing from docs/AGENT_REFERENCE.md"
    for name in xh.BENCHMARK_REGISTRY.names():
        if not name.startswith(("test_", "_")) and name not in example_or_test_names:
            assert f"`{name}`" in agent_ref, f"Benchmark {name!r} missing from docs/AGENT_REFERENCE.md"
    for spec in xh.get_registered_tools().values():
        if spec.category not in ("unit_test", "custom_perception") and spec.name not in example_or_test_names and not spec.name.startswith(("_", "test_")):
            assert f"`{spec.name}`" in agent_ref, f"Built-in tool {spec.name!r} missing from docs/AGENT_REFERENCE.md"

    # 3. Verify ExternalSimulatorBenchmark normalizes high-level core aliases while passing native controls through
    bench = xh.make_benchmark("maniskill")
    received: list[dict] = []

    class _StubEpisode:
        instruction = "stack the red cube"
        success = False

        def step(self, action_dict: dict) -> dict:
            received.append(dict(action_dict))
            return {"status": "reached", "success": action_dict.get("control") == "done", "tcp_xyz": [0.1, 0.2, 0.3]}

    bench._ep_handle = _StubEpisode()
    bench.step_primitive({"control": "move_ee", "xyz": [0.1, 0.2, 0.3]})
    bench.step_primitive({"control": "call_vla", "steps": 6})
    bench.step_primitive({"control": "gripper", "open": 0.0})
    bench.step_primitive({"control": "gripper", "open": 1.0})
    bench.step_primitive({"control": "pick", "xyz": [0.1, 0.2, 0.05]})
    bench.step_primitive({"control": "move_both", "left": {"xyz": [-0.1, 0.0, 0.8]}, "right": {"xyz": [0.1, 0.0, 0.8]}})

    assert received[0]["control"] == "move" and received[0]["xyz"] == [0.1, 0.2, 0.3]
    assert received[1] == {"control": "policy", "steps": 6, "instruction": "stack the red cube"}
    assert received[2] == {"control": "gripper", "value": -1.0}
    assert received[3] == {"control": "gripper", "value": 1.0}
    assert received[4] == {"control": "pick", "xyz": [0.1, 0.2, 0.05]}
    assert received[5]["control"] == "move_both"

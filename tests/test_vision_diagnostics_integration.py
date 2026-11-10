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

"""Optional seeded policy / simulator / perception smoke test on validation data."""
import os
from pathlib import Path

import numpy as np
import pytest

from avo_vla.agent.experiment_client import ExperimentClient, ExperimentVision
from avo_vla.evolution.experiment_store import ExperimentBudget, ExperimentStore
from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
from avo_vla.harness.runner import AVOHarnessRunner
from avo_vla.tools.env_tools import RoboMMEEnvTool
from avo_vla.tools.policy_numerics import expected_numerics


def test_seeded_policy_and_live_vision(tmp_path):
    checkpoint = os.environ.get("VLA_LIVE_CHECKPOINT")
    model = os.environ.get("VLA_LIVE_MODEL")
    if not checkpoint or not model:
        pytest.skip("Set VLA_LIVE_CHECKPOINT and VLA_LIVE_MODEL; start the seeded server separately")
    policy_type = os.environ.get("VLA_LIVE_POLICY_TYPE", "mme_vla_suite")
    adapter = PolicyAdapter(PolicyCapabilities(
        checkpoint=str(Path(checkpoint).resolve()), policy_type=policy_type,
        numerics=expected_numerics(policy_type, checkpoint),
        streaming_history_buffer=policy_type == "mme_vla_suite"))
    env = RoboMMEEnvTool(
        host=os.environ.get("VLA_LIVE_HOST", "127.0.0.1"),
        port=int(os.environ.get("VLA_LIVE_PORT", "8000")),
        video_dir=str(tmp_path / "videos"), dataset="val", max_steps=32, adapter=adapter)
    store = ExperimentStore(tmp_path / "run", {"model": model, "policy": adapter.describe()})
    budget = ExperimentBudget(store, rollouts=1, model_calls=4, wall_seconds=300)
    budget.bind_environment(env)
    try:
        vision = ExperimentVision(ExperimentClient(model, budget=budget, temperature=0))
        env.connect_policy_server()
        runner = AVOHarnessRunner(
            env_tool=env, vlm_judge=vision,
            module_path="avo_vla/modules/native_tracker.py", runtime_mode="tracker",
            max_subgoals_per_episode=2, visual_verify=True,
            artifact_dir=tmp_path / "traces", budget=budget)
        budget.charge("rollouts")
        result = runner.run_episode("ButtonUnmask", episode_id=0, policy_seed=7)
        assert result["status"] in {"success", "failure"}, result.get("error")
        assert result["history"]
        assert all(step["execution"]["policy_prompt"] == result["task_goal"]
                   for step in result["history"])
        # Native tracking intentionally skips action verification. Test perception explicitly.
        frame = np.load(result["history"][0]["pre_front"], allow_pickle=False)
        inspection = vision.inspect(frame, "Describe visible objects and any occlusion. Report uncertainty.")
        assert inspection.strip()
        assert store.manifest["usage"]["model_calls"] == 1
    finally:
        try:
            env.close()
            if env.policy_client is not None:
                env.policy_client.close()
            budget.flush()
        finally:
            store.close()

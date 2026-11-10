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

"""Optional live API smoke test; routine verification is offline."""
import os

import numpy as np
import pytest

from avo_vla.agent.experiment_client import ExperimentClient, ExperimentVision
from avo_vla.evolution.experiment_store import ExperimentBudget, ExperimentStore


def test_vlm_judge(tmp_path):
    model = os.environ.get("VLA_LIVE_MODEL")
    if not model:
        pytest.skip("Set VLA_LIVE_MODEL explicitly for the live API smoke test")
    store = ExperimentStore(tmp_path, {"model": model})
    budget = ExperimentBudget(store, model_calls=1, wall_seconds=120)
    try:
        vision = ExperimentVision(ExperimentClient(model, budget=budget, temperature=0))
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        verdict = vision.judge_subgoal(
            "move the object", "pick up the object", image, image, image)
        assert verdict["judgment"] in {"YES", "NO", "UNKNOWN"}
        assert verdict["action_completed"] == (verdict["judgment"] == "YES")
        assert store.manifest["usage"]["model_calls"] == 1
    finally:
        try:
            budget.flush()
        finally:
            store.close()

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

"""main.py eval: --invalid_passes 1 stops at the first invalid episode; N > 1 reruns invalid episodes."""
import json
from types import SimpleNamespace

import pytest

from avo_vla import main as cli


@pytest.fixture
def fake_eval(tmp_path, monkeypatch):
    import avo_vla.harness.runner as runner_module
    import avo_vla.tools.env_tools as env_tools

    script = {}

    class Env:
        policy_client = None

        def __init__(self, *args, **kwargs):
            pass

        def connect_policy_server(self):
            pass

    class Runner:
        def __init__(self, *args, **kwargs):
            pass

        def run_episode(self, task, episode, policy_seed):
            status = script[(episode, policy_seed)].pop(0)
            return {"episode_id": episode, "policy_seed": policy_seed, "status": status, "success": status == "success"}

    monkeypatch.setattr(env_tools, "RoboMMEEnvTool", Env)
    monkeypatch.setattr(runner_module, "AVOHarnessRunner", Runner)
    monkeypatch.setattr(cli, "resolve_adapter", lambda args: SimpleNamespace(
        describe=lambda: {}, capabilities=SimpleNamespace(supports_text_coordinates=False)))

    def run(outcomes, *extra):
        script.clear()
        script.update({(e, 7): list(v) for e, v in enumerate(outcomes)})
        argv = ["--mode", "eval", "--runtime_mode", "native", "--task", "PickXtimes", "--dataset", "val",
                "--episodes", str(len(outcomes)), "--policy_seeds", "7", "--no_vision", "--no_frames",
                "--output_dir", str(tmp_path / "out"), "--video_dir", str(tmp_path / "videos"), *extra]
        result = cli.main(argv)["PickXtimes"]
        saved = json.loads(next((tmp_path / "out").glob("*/summary.json")).read_text())
        for path in (tmp_path / "out").glob("*/summary.json"):
            path.unlink()
        return result, saved
    return run


def test_default_stops_at_first_invalid_episode(fake_eval):
    result, saved = fake_eval([["infrastructure_error"], ["success"]])
    assert result["status"] == "error" and len(result["episode_results"]) == 1
    assert saved["status"] == "error" and "invalid_attempts" not in saved


def test_invalid_passes_rerun_and_report_what_stays_invalid(fake_eval):
    result, saved = fake_eval([["infrastructure_error", "success"], ["failure"],
                               ["infrastructure_error", "candidate_error"]], "--invalid_passes", "2")
    assert [(r["episode_id"], r["status"]) for r in result["episode_results"]] == [
        (1, "failure"), (0, "success"), (2, "candidate_error")]
    assert [r["episode_id"] for r in result["invalid_attempts"]] == [0, 2]
    assert result["status"] == "completed_with_invalid" and result["invalid_episodes"] == [(2, 7)]
    m = result["metrics"]
    assert (m["episodes"], m["valid_episodes"], m["errors"], m["successes"], m["complete"]) == (3, 2, 1, 1, False)
    assert saved["status"] == "completed_with_invalid" and saved["invalid_episodes"] == [[2, 7]]


def test_invalid_passes_complete_when_reruns_succeed(fake_eval):
    result, _ = fake_eval([["infrastructure_error", "failure"], ["success"]], "--invalid_passes", "3")
    assert result["status"] == "completed" and result["metrics"]["complete"] and result["successes"] == 1

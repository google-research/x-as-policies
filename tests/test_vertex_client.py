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

"""Provider factory and judgment robustness; the genai client is faked, no network."""
import json
from types import SimpleNamespace

import pytest

from avo_vla.agent import experiment_client as ec
from avo_vla.agent.experiment_client import (ExperimentClient, ExperimentVision, JUDGMENT_SCHEMA,
                                             make_genai_client)
from avo_vla.evolution.experiment_store import ExperimentStore, ExperimentBudget
from avo_vla.harness.contracts import InfrastructureError, RecoverableInfrastructureError
from avo_vla.main import parse_args
from test_exploration_recovery import HTTPError, client, response


class FakeGenai:
    """Stands in for google.genai.Client and records construction and request configs."""
    made = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.configs = []
        self.outcomes = iter(kwargs.pop("_outcomes", []))
        FakeGenai.made.append(self)
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        self.configs.append(config)
        return response('{"judgment":"NO","confidence":0.9,"reason":"cube still on table"}')


@pytest.fixture
def fake_genai(monkeypatch):
    FakeGenai.made = []
    monkeypatch.setattr("google.genai.Client", FakeGenai)
    return FakeGenai


def test_vertex_requires_project(monkeypatch, fake_genai):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(InfrastructureError, match="GOOGLE_CLOUD_PROJECT"):
        make_genai_client("vertex", 30)
    assert fake_genai.made == []


def test_vertex_uses_adc_without_reading_a_key(monkeypatch, tmp_path, fake_genai):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-x")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "must-not-be-used")
    made, endpoint, secret = make_genai_client("vertex", 30, api_key_path=str(tmp_path / "missing.json"))
    assert secret is None
    assert endpoint == {"provider": "vertex", "project": "proj-x", "location": "global"}
    assert made.kwargs["vertexai"] is True and made.kwargs["project"] == "proj-x"
    assert made.kwargs["location"] == "global" and "api_key" not in made.kwargs
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    assert make_genai_client("vertex", 30)[1]["location"] == "us-central1"


def test_gemini_still_requires_a_key(monkeypatch, tmp_path, fake_genai):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(InfrastructureError, match="Missing Gemini credentials"):
        make_genai_client("gemini", 30, api_key_path=str(tmp_path / "missing.json"))
    with pytest.raises(ValueError):
        make_genai_client("openai", 30)


def test_vertex_client_records_endpoint_and_forwards_schema(monkeypatch, tmp_path, fake_genai):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-x")
    store = ExperimentStore(tmp_path / "run", {})
    try:
        c = ExperimentClient("gemini-test", budget=ExperimentBudget(store, model_calls=5, wall_seconds=60),
                             temperature=0, provider="vertex")
        verdict = ExperimentVision(c).judge_subgoal("task", "pick up the cube")
        assert verdict["judgment"] == "NO" and not verdict["action_completed"]
        config = fake_genai.made[0].configs[0]
        assert config.response_mime_type == "application/json"
        schema = config.response_schema
        required = schema["required"] if isinstance(schema, dict) else schema.required
        assert set(required) == set(JUDGMENT_SCHEMA["required"])
        events = [json.loads(p.read_text()) for p in (store.root / "experiments").glob("*.json")]
        assert [e["endpoint"] for e in events] == [{"provider": "vertex", "project": "proj-x", "location": "global"}]
        assert events[0]["provider"] == "vertex"
    finally:
        store.close()


def test_judgment_never_in_shape_degrades_to_unknown(tmp_path, monkeypatch):
    c, store = client(tmp_path, monkeypatch, ["not json", '{"judgment":"maybe"}', "", '{"reason":"x"}'])
    try:
        result = ExperimentVision(c).judge_subgoal("task", "action")
        assert result["judgment"] == "UNKNOWN" and result["action_completed"] is False
        assert result["degraded"] == "malformed_response" and result["model"] == "fake-service"
        assert c.last_error is None
        assert store.manifest["usage"]["model_calls_by_role"] == {"vision": 4}
    finally:
        store.close()


def test_judgment_transport_exhaustion_still_raises(tmp_path, monkeypatch):
    c, store = client(tmp_path, monkeypatch, [TimeoutError("timeout")] * 4)
    try:
        with pytest.raises(RecoverableInfrastructureError):
            ExperimentVision(c).judge_subgoal("task", "action")
        assert c.last_error and "timeout" in c.last_error
    finally:
        store.close()


def test_retry_delay_is_jittered(tmp_path, monkeypatch):
    c, store = client(tmp_path, monkeypatch, ["", "", "ok"])
    delays = []
    monkeypatch.setattr(ec.time, "sleep", delays.append)
    try:
        c.query("request")
        assert 1.0 <= delays[0] <= 3.0 and 2.0 <= delays[1] <= 6.0
    finally:
        store.close()


def native(*calls, text=None, finish="STOP"):
    parts = [SimpleNamespace(text=None, thought=False, function_call=SimpleNamespace(name=n, args=a)) for n, a in calls]
    return SimpleNamespace(text=text, usage_metadata=None, candidates=[
        SimpleNamespace(finish_reason=finish, finish_message=None, content=SimpleNamespace(parts=parts))])


def test_native_function_calls_are_read_as_text_protocol_calls(tmp_path, monkeypatch):
    # Observed from gemini-3-flash-preview past ~180k prompt tokens: a malformed call, then text-free calls.
    calls = [("read_demonstration", {"dataset_id": 0, "episode": 3}), ("search_skills", {"query": "swap"})]
    outcomes = iter([native(finish="MALFORMED_FUNCTION_CALL"), native(*calls),
                     native(*calls, text='{"tool_call": {"name": "read_reference", "path": "a.py"}}')])
    c, store = client(tmp_path, monkeypatch, [])
    c.client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: next(outcomes)))
    try:
        c.start_scene_session(session_path=tmp_path / "conversation.json")
        result = c.query("request")
        assert [(t.name, t.args) for t in result.tool_calls] == calls
        assert store.manifest["usage"]["model_calls"] == 2
        assert json.loads(c.history[-1]["text"]) == {"tool_calls": [{"name": n, "args": a} for n, a in calls]}
        events = sorted((json.loads(p.read_text()) for p in (store.root / "experiments").glob("*.json")),
                        key=lambda e: e["attempt"])
        assert [e["ok"] for e in events] == [False, True]
        assert [p["function_name"] for p in events[1]["candidates"][0]["parts"]] == [n for n, _ in calls]
        # Text, when the model wrote any, stays the answer.
        assert [(t.name, t.args) for t in c.query("again").tool_calls] == [("read_reference", {"path": "a.py"})]
    finally:
        store.close()


def test_search_requests_end_with_the_format_reminder_and_retries_with_the_nudge(tmp_path, monkeypatch):
    # Replayed pilot prompts: the trailing reminder cut MALFORMED_FUNCTION_CALL replies, the nudge more so.
    good = response('{"tool_calls": [{"name": "list_files", "args": {}}]}')
    judged = response('{"judgment":"NO","confidence":0.9,"reason":"cube still on table"}')
    sent, outcomes = [], iter([native(finish="MALFORMED_FUNCTION_CALL"), HTTPError(503), good, good, judged])
    def generate(**kw):
        sent.append(kw["contents"])
        item = next(outcomes)
        if isinstance(item, Exception): raise item
        return item
    c, store = client(tmp_path, monkeypatch, [])
    c.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    try:
        c.start_scene_session(session_path=tmp_path / "conversation.json")
        assert [t.name for t in c.query("request", format_reminder=True).tool_calls] == ["list_files"]
        tails = [contents[-1].parts[-1].text for contents in sent]
        assert tails == [ec.FORMAT_REMINDER, ec.RETRY_NUDGE, ec.FORMAT_REMINDER]  # Only an empty reply earns the nudge.
        assert [[p.text for p in contents[-1].parts] for contents in sent] == [["request", t] for t in tails]
        assert [m["text"] for m in c.history if m["role"] == "user"] == ["request"]
        c.query("plain")
        ExperimentVision(c).judge_subgoal("task", "action")
        for contents in sent[3:]:
            assert ec.FORMAT_REMINDER not in str(contents) and ec.RETRY_NUDGE not in str(contents)
    finally:
        store.close()


def test_quota_errors_back_off_past_a_minute(tmp_path, monkeypatch):
    # Four 429s inside 17 s ended a pilot turn; quota windows are per minute.
    shards = []
    for shard in range(2):
        # A long wall budget so its clamp on each delay does not hide the schedule.
        c, store = client(tmp_path / str(shard), monkeypatch, [HTTPError(429)] * 5 + ["ok"], wall_seconds=3600)
        c.max_attempts = 6
        delays = []
        monkeypatch.setattr(ec.time, "sleep", delays.append)
        try:
            c.query("request")
            assert len(delays) == 5 and sum(delays[:3]) > 60 and all(d <= 75 for d in delays)
            shards.append(delays)
        finally:
            store.close()
    assert shards[0] != shards[1]  # Concurrent searches that share a quota must not retry in lockstep.


def test_quota_rejections_do_not_spend_the_model_call_budget(tmp_path, monkeypatch):
    # Searches share one quota; charging its 429s would make each search's budget depend on the others.
    c, store = client(tmp_path, monkeypatch, [HTTPError(429), HTTPError(503), HTTPError(429), "ok"])
    try:
        c.query("request")
        events = sorted((json.loads(p.read_text()) for p in (store.root / "experiments").glob("*.json")),
                        key=lambda e: e["attempt"])
        assert [(e["status_code"], e["charged"]) for e in events] == [(429, False), (503, True), (429, False), (None, True)]
        assert store.manifest["usage"]["model_calls"] == 2
        assert store.manifest["usage"]["model_calls_by_role"] == {"search": 2}
        with pytest.raises(ValueError):
            c.budget.refund("model_calls", 1, role="vision")
        assert store.manifest["usage"]["model_calls"] == 2
    finally:
        store.close()


def test_media_resolution_is_set_per_client(monkeypatch, fake_genai):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-x")
    ExperimentClient("m", provider="vertex", media_resolution="low").query("q")
    ExperimentClient("m", provider="vertex").query("q")
    low, default = (made.configs[0] for made in fake_genai.made)
    assert str(low.media_resolution).endswith("MEDIA_RESOLUTION_LOW") and default.media_resolution is None
    with pytest.raises(ValueError):
        ExperimentClient("m", provider="vertex", media_resolution="ultra")


def test_main_gives_only_the_search_agent_low_resolution_images(monkeypatch, tmp_path):
    from avo_vla import main as cli
    made = []
    class Recorded(Exception):
        pass
    class Client:
        def __init__(self, model, **kwargs):
            made.append((model, kwargs.get("media_resolution")))
            if len(made) == 2:
                raise Recorded
    monkeypatch.setattr(ec, "ExperimentClient", Client)
    monkeypatch.setattr("avo_vla.tools.env_tools.RoboMMEEnvTool", lambda *a, **kw: None)
    with pytest.raises(Recorded):
        cli.main(["--mode", "evolve", "--dataset", "val", "--task", "BinFill", "--episodes", "20",
                  "--model", "search-model", "--judge_model", "judge-model", "--run_dir", str(tmp_path / "run")])
    assert made == [("search-model", "low"), ("judge-model", None)]


def test_cli_passes_vertex_to_both_roles():
    args = parse_args(["--dataset", "val", "--provider", "vertex", "--judge_provider", "vertex"])
    assert args.provider == "vertex" and args.judge_provider == "vertex"
    with pytest.raises(SystemExit):
        parse_args(["--dataset", "val", "--judge_provider", "invalid"])

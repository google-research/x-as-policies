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

"""Search-loop turn mechanics: batched tool calls, per-turn context and the evaluation ledger."""
import json

from avo_vla.agent.context_memory import conversation_context
from avo_vla.agent.experiment_client import AgentResponse, ToolCall, parse_tool_calls
from avo_vla.evolution.vary_loop import MAX_TOOL_CALLS, AVOVariationLoop
from test_harness_reliability import FakeEnv, SEED

LONGER = SEED.replace("step_budget=16", "step_budget=32")  # Succeeds in FakeEnv (threshold 32).


class Scripted:
    """Returns one scripted batch per turn, then finish; records what each turn was sent."""
    model_name = "fake"

    def __init__(self, *turns):
        self.turns, self.sent = list(turns), []

    def query(self, prompt, **kwargs):
        self.sent.append((kwargs.get("system_prompt"), prompt))
        calls = self.turns.pop(0) if self.turns else [("finish", {"reason": "script done"})]
        return AgentResponse("", [ToolCall(name, args) for name, args in calls])


def result_of(prompt):
    return json.loads(prompt.split("Latest tool result: ", 1)[1])


def run(tmp_path, agent, seeds=(7,), **kwargs):
    return AVOVariationLoop(agent, env_tool=FakeEnv(), run_dir=tmp_path / "run", defer_baseline=True,
                            policy_seeds=list(seeds), eval_episodes=1, **kwargs).run_evolution()


def events(tmp_path, kind):
    found = [json.loads(p.read_text()) for p in (tmp_path / "run/experiments").glob("*.json")]
    return [e for e in found if e.get("event") == kind]


def test_parse_tool_calls_accepts_batches_and_the_single_form():
    batch = parse_tool_calls('{"tool_calls":[{"name":"list_files","args":{}},{"name":"read_file","path":"tracker.py"}]}')
    assert [(c.name, c.args) for c in batch] == [("list_files", {}), ("read_file", {"path": "tracker.py"})]
    single = parse_tool_calls('```json\n{"tool_call":{"name":"finish","args":{"reason":"r"}}}\n```')
    assert [(c.name, c.args) for c in single] == [("finish", {"reason": "r"})]
    assert parse_tool_calls("no json") == [] and parse_tool_calls('{"other": 1}') == []


def test_all_calls_in_a_turn_run_in_order_for_one_model_call(tmp_path):
    agent = Scripted([("write_notebook", {"content": "first note"}), ("list_files", {}), ("read_file", {"path": "tracker.py"})])
    result = run(tmp_path, agent)
    batch = result_of(agent.sent[1][1])
    assert [r["tool"] for r in batch["tool_results"]] == ["write_notebook", "list_files", "read_file"]
    assert "skipped" not in batch and "tracker.py" in batch["tool_results"][1]["result"]["files"]
    assert (tmp_path / "run/notebook.md").read_text() == "first note"
    # One batch turn, then finish twice (the first untested finish is answered with a reminder).
    assert result["usage"]["model_calls"] == len(agent.sent) == 3


def test_a_failed_call_skips_the_rest_of_the_turn(tmp_path):
    agent = Scripted([("read_file", {"path": "missing.py"}), ("write_notebook", {"content": "not written"})])
    run(tmp_path, agent)
    batch = result_of(agent.sent[1][1])
    assert "error" in batch["tool_results"][0]["result"]
    assert batch["skipped"] == ["write_notebook"] and "failed call" in batch["skip_reason"]
    assert not (tmp_path / "run/notebook.md").exists()


def test_an_invalid_candidate_skips_the_rest_of_the_turn(tmp_path):
    agent = Scripted([("submit_candidate", {"code": "def broken(:\n", "hypothesis": "h", "change": "c"}),
                      ("write_notebook", {"content": "not written"})])
    run(tmp_path, agent)
    batch = result_of(agent.sent[1][1])
    assert batch["tool_results"][0]["result"]["valid"] is False
    assert batch["skipped"] == ["write_notebook"] and not (tmp_path / "run/notebook.md").exists()


def test_calls_beyond_the_per_turn_cap_are_reported_not_run(tmp_path):
    agent = Scripted([("list_files", {})] * (MAX_TOOL_CALLS + 2))
    run(tmp_path, agent)
    batch = result_of(agent.sent[1][1])
    assert len(batch["tool_results"]) == MAX_TOOL_CALLS and batch["skipped"] == ["list_files"] * 2
    assert "at most" in batch["skip_reason"]


def test_working_names_a_candidate_frozen_earlier_in_the_same_turn(tmp_path):
    agent = Scripted([("write_file", {"path": "tracker.py", "content": LONGER}),
                      ("freeze_workspace", {"hypothesis": "longer chunks finish the task", "change": "step_budget 32"}),
                      ("evaluate_candidate", {"candidate_id": "working", "episodes": [0], "policy_seeds": [7]})])
    result = run(tmp_path, agent)
    frozen, evaluated = [r["result"] for r in result_of(agent.sent[1][1])["tool_results"][1:]]
    assert frozen["valid"] and evaluated["candidate_id"] == frozen["candidate_id"]
    assert evaluated["metrics"]["successes"] == 1 and result["candidate_evaluations"] == 1


def test_turn_messages_carry_state_and_results_but_not_static_context(tmp_path):
    agent = Scripted([("write_notebook", {"content": "hypothesis: longer chunks"})])
    run(tmp_path, agent)
    (system1, turn1), (system2, turn2) = agent.sent[:2]
    for system in (system1, system2):
        assert '"read_trace"' in system and "Protocol:" in system and "Evaluation ledger" in system
    for turn in (turn1, turn2):
        assert '"read_trace"' not in turn and "Protocol:" not in turn and "Remaining budget" in turn
    assert "hypothesis: longer chunks" not in system1 and "hypothesis: longer chunks" in system2
    assert "hypothesis: longer chunks" not in turn2
    # The system instruction is archived once per distinct revision, not once per turn.
    assert len(agent.sent) == 3 and len(events(tmp_path, "system_prompt")) == 2


def test_ledger_counts_come_from_rollout_records(tmp_path):
    agent = Scripted([("submit_candidate", {"code": LONGER, "hypothesis": "longer chunks", "change": "step_budget 32"})],
                     [("evaluate_candidate", {}), ("evaluate_candidate", {"candidate_id": "working"}),
                      ("write_notebook", {"content": "candidate 2/2 (100.0%), reference 3/4"})])
    run(tmp_path, agent, seeds=(7, 17))
    candidate = result_of(agent.sent[1][1])["candidate_id"]
    batch = result_of(agent.sent[2][1])
    assert batch["tool_results"][2]["result"]["numbers_not_in_ledger"] == ["3/4"]
    ledger = agent.sent[2][0].split("Evaluation ledger", 1)[1]
    lines = {line.split()[1]: line for line in ledger.splitlines() if line.startswith("[eval]")}
    assert "2/2 success (100.0%)" in lines[candidate] and "failed (episode, seed): []" in lines[candidate]
    reference = next(cid for cid in lines if cid != candidate)
    assert "0/2 success (0.0%)" in lines[reference] and "[[0, 7], [0, 17]]" in lines[reference]


def test_compaction_keeps_facts_from_batched_calls_and_results():
    model = {"role": "model", "text": json.dumps({"tool_calls": [
        {"name": "freeze_workspace", "args": {"hypothesis": "wider search radius", "change": "radius"}},
        {"name": "evaluate_candidate", "args": {"candidate_id": "working"}}]})}
    user = {"role": "user", "text": "Latest tool result: " + json.dumps({"tool_results": [
        {"tool": "compare_candidate", "result": {"candidate_id": "c1", "accepted": False, "reason": "no_improvement"}},
        {"tool": "evaluate_candidate", "result": {"last_result": {"candidate_id": "c2", "valid": True},
                                                  "supervisor": "Several comparisons found no improvement."}}]})}
    history = [model, user] + [{"role": "user", "text": "recent " * 2000} for _ in range(10)]
    _, memory, summary = conversation_context(history, max_chars=20000)
    assert memory["archived_messages"] >= 2
    assert "wider search radius" in summary and '"tool": "evaluate_candidate"' in summary
    assert "no_improvement" in summary and '"candidate_id": "c2"' in summary

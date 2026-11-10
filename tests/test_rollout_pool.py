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

"""Pooled search rollouts: in-process workers and fake runners; no simulator or GPU."""
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from avo_vla.evolution import rollout_pool
from avo_vla.evolution.evaluation import PairedEvaluator, RolloutCache
from avo_vla.evolution.experiment_store import BudgetExceeded, ExperimentBudget, ExperimentStore
from avo_vla.evolution.packages import module_hash
from avo_vla.evolution.rollout_pool import PoolWorker, RolloutPool, create_pool, pool_identity

POLICY = {"checkpoint": "ckpt"}
PROTOCOL = {"dataset": "val", "task": "BinFill", "episodes": [0, 1, 2], "seeds": [7, 17],
            "policy": POLICY, "max_steps": 1300, "max_subgoals": 1200,
            "oracle": False, "vision": False, "judge_model": None, "judge_models": [],
            "acceptance": {"rule": "paired_p_better", "min_p_better": 0.9}}
FAST = {"poll_seconds": 0.01}
WALL = 20


@pytest.fixture(autouse=True)
def fixed_runtime(monkeypatch):
    monkeypatch.setattr(rollout_pool, "runtime_hash", lambda: "runtime")


@pytest.fixture(autouse=True)
def nfs_clients(monkeypatch, tmp_path):
    """Each thread sees the pool as one NFS v3 client does (measured across interna3m hosts,
    runs/debug/nfs_probe.py): a name it looked up while absent stays absent to its by-name lookups
    until it lists that directory or writes the file itself. Listings are always fresh."""
    root, absent, lock = (tmp_path / "pool").resolve(), {}, threading.Lock()
    read, names, write, exists = rollout_pool._read, rollout_pool._names, rollout_pool.atomic_json, Path.exists

    def stale(lookup, missing):
        def by_name(path, *args, **kwargs):
            path = Path(path)
            if root not in path.parents:
                return lookup(path, *args, **kwargs)
            with lock:
                if path in absent.setdefault(threading.get_ident(), set()):
                    return missing
            found = lookup(path, *args, **kwargs)
            if found == missing:
                with lock:
                    absent[threading.get_ident()].add(path)
            return found
        return by_name

    def listing(directory):
        with lock:
            mine = absent.setdefault(threading.get_ident(), set())
            mine.difference_update({p for p in mine if p.parent == Path(directory)})
        return names(directory)

    def own_write(path, value):
        write(path, value)
        with lock:
            absent.setdefault(threading.get_ident(), set()).discard(Path(path))

    monkeypatch.setattr(rollout_pool, "_read", stale(read, None))
    monkeypatch.setattr(rollout_pool, "_names", listing)
    monkeypatch.setattr(rollout_pool, "atomic_json", own_write)
    monkeypatch.setattr(Path, "exists", stale(exists, False))


def make_pool(tmp_path, **overrides):
    identity = {**pool_identity(POLICY, "val", 1300), **overrides}
    return create_pool(tmp_path / "pool", identity)


def fake_env():
    return SimpleNamespace(adapter=SimpleNamespace(describe=lambda: dict(POLICY)), dataset="val",
                           max_steps=1300, video_dir=None, check_budget=lambda: None)


class Outcomes:
    """Shared fake rollout outcomes: status per (episode, seed, attempt), success on episode 0."""

    def __init__(self, statuses=None, delay=0.0, code_hash=None):
        self.statuses, self.delay, self.code_hash = statuses or {}, delay, code_hash
        self.calls, self.requests, self.lock = [], [], threading.Lock()

    def factory(self, request, budget):
        outcomes = self

        class Runner:
            def run_episode(self, task, episode, policy_seed):
                with outcomes.lock:
                    outcomes.calls.append((episode, policy_seed))
                    outcomes.requests.append(request)
                    attempt = sum(c == (episode, policy_seed) for c in outcomes.calls)
                time.sleep(outcomes.delay)
                status = outcomes.statuses.get((episode, policy_seed, attempt),
                                               outcomes.statuses.get((episode, policy_seed),
                                                                     "success" if episode == 0 else "failure"))
                if status == "budget":
                    raise BudgetExceeded("wall_seconds")
                return {"episode_id": episode, "policy_seed": policy_seed, "status": status,
                        "success": status == "success", "task_name": task,
                        "code_hash": outcomes.code_hash or module_hash(request["module_path"])}
        return Runner()


def request_for(coordinator, episode=0, **overrides):
    return {"schema_version": 1, "id": f"{episode:04d}_x_0000", "coordinator": coordinator, "task": "BinFill",
            "episode_id": episode, "policy_seed": 7, "module_path": "m.py", "code_hash": "h", "max_subgoals": 5,
            "artifact_dir": None, "video_dir": None, "save_frames": False, "deadline": time.time() + 60,
            "attempt": 1, **overrides}


def phantom_submit(coordinator, pair, write):
    """Route the first attempt of one rollout through `write(pool, request)` instead of the queue."""
    original = coordinator._submit

    def submit(item):
        if item["request"]["attempt"] == 1 and item["pair"] == pair:
            write(coordinator.root, item["request"])
            item.update(claimed_since=None, missing=0)
        else:
            original(item)
    coordinator._submit = submit


def start_workers(pool, outcomes, count=2, **kw):
    workers, threads = [], []
    for i in range(count):
        worker = PoolWorker(pool, fake_env(), name=f"w{i}", heartbeat_seconds=0.05,
                            runner_factory=outcomes.factory, **kw)
        thread = threading.Thread(target=worker.serve, kwargs={"idle_exit": 30, "poll_seconds": 0.01}, daemon=True)
        thread.start()
        workers.append(worker)
        threads.append(thread)
    return workers, threads


def stop_workers(pool, threads):
    (Path(pool) / "STOP").touch()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()


def evaluate(tmp_path, name, pool=None, runner=None, cache=None, rollouts=20, code="X = 1\n", protocol=PROTOCOL,
             episodes=None, wall_seconds=WALL):
    store = ExperimentStore(tmp_path / name, {})
    # The wall-clock budget also bounds a coordinator that would otherwise wait forever.
    budget = ExperimentBudget(store, rollouts=rollouts, wall_seconds=wall_seconds)
    runner = runner or SimpleNamespace(max_subgoals=1200, artifact_dir=None, save_frames=False,
                                       env=SimpleNamespace(video_dir=None), module_path=None)
    candidate = store.add_candidate(code)
    try:
        report = PairedEvaluator(store, budget, runner, protocol, cache=cache, pool=pool).evaluate(candidate, episodes)
    finally:
        usage = store.manifest["usage"]["rollouts"]
        store.close()
    return report, usage


def test_pooled_evaluation_matches_the_sequential_grid(tmp_path):
    pool = make_pool(tmp_path)
    outcomes = Outcomes(delay=0.02)
    _, threads = start_workers(pool, outcomes, count=3)
    try:
        report, usage = evaluate(tmp_path, "run", RolloutPool(pool, **FAST))
    finally:
        stop_workers(pool, threads)
    keys = [(r["episode_id"], r["policy_seed"]) for r in report["records"]]
    assert keys == [(0, 7), (0, 17), (1, 7), (1, 17), (2, 7), (2, 17)]
    assert sorted(outcomes.calls) == sorted(keys)  # Each rollout ran exactly once.
    assert report["metrics"]["complete"] and report["metrics"]["successes"] == 2 and usage == 6
    assert report["executor"]["cancelled"] == []
    assert {r["rollout_pool"]["worker"] for r in report["records"]} <= {"w0", "w1", "w2"}
    # Workers stop at the search's own wall-clock limit.
    assert all(r["deadline"] <= time.time() + WALL for r in outcomes.requests)
    assert not any(list((pool / d).glob("*.json")) for d in ("requests", "claimed", "results", "coordinators"))


def test_competing_workers_claim_each_request_once(tmp_path):
    pool = make_pool(tmp_path)
    outcomes = Outcomes()
    _, threads = start_workers(pool, outcomes, count=6)
    protocol = {**PROTOCOL, "episodes": list(range(20)), "seeds": [7, 17]}
    try:
        report, _ = evaluate(tmp_path, "run", RolloutPool(pool, **FAST), protocol=protocol, rollouts=40)
    finally:
        stop_workers(pool, threads)
    assert len(outcomes.calls) == 40 == len(set(outcomes.calls)) and report["metrics"]["complete"]
    assert not list((pool / "claimed").glob("*.json"))  # A lost claim race would leave a stray claim.


def test_first_invalid_rollout_cancels_queued_work_and_refunds_it(tmp_path):
    pool = make_pool(tmp_path)
    outcomes = Outcomes({(0, 7): "candidate_error"}, delay=0.3)
    # One slow worker: at most the second request is claimed when the first one fails.
    _, threads = start_workers(pool, outcomes, count=1)
    try:
        report, usage = evaluate(tmp_path, "run", RolloutPool(pool, **FAST))
    finally:
        stop_workers(pool, threads)
    assert [r["status"] for r in report["records"]][0] == "candidate_error"
    assert not report["metrics"]["complete"]
    assert usage == len(report["records"]) == len(outcomes.calls) <= 2
    assert len(report["executor"]["cancelled"]) == 6 - usage
    assert not list((pool / "requests").glob("*.json")) and not list((pool / "results").glob("*.json"))


def test_infrastructure_error_is_retried_once_then_final(tmp_path):
    pool = make_pool(tmp_path)
    outcomes = Outcomes({(1, 7, 1): "infrastructure_error", (2, 17): "infrastructure_error"})
    # One FIFO worker: the retry of (1, 7) runs before (2, 17) can end the batch.
    _, threads = start_workers(pool, outcomes, count=1, max_infrastructure_errors=99)
    try:
        report, _ = evaluate(tmp_path, "run", RolloutPool(pool, **FAST))
    finally:
        stop_workers(pool, threads)
    by_key = {(r["episode_id"], r["policy_seed"]): r for r in report["records"]}
    assert by_key[(1, 7)]["status"] == "failure" and by_key[(1, 7)]["rollout_pool"]["attempt"] == 2
    assert by_key[(2, 17)]["status"] == "infrastructure_error"
    assert outcomes.calls.count((2, 17)) == 2 and not report["metrics"]["complete"]


def test_lost_worker_claim_is_requeued(tmp_path):
    pool = make_pool(tmp_path)
    coordinator = RolloutPool(pool, stale_seconds=0.5, **FAST)
    # A dead worker holds a claim with a stale heartbeat.
    rollout_pool.atomic_json(pool / "workers" / "dead.json", {"state": "running", "time": time.time() - 60})
    phantom_submit(coordinator, (0, 7), lambda root, request: rollout_pool.atomic_json(
        root / "claimed" / f"{request['id']}__dead.json", request))
    outcomes = Outcomes()
    _, threads = start_workers(pool, outcomes, count=1)
    try:
        report, _ = evaluate(tmp_path, "run", coordinator)
    finally:
        stop_workers(pool, threads)
    assert report["metrics"]["complete"] and report["records"][0]["rollout_pool"]["attempt"] == 2
    assert not list((pool / "claimed").glob("*.json"))


def test_claim_of_an_exited_worker_is_requeued(tmp_path):
    pool = make_pool(tmp_path)
    coordinator = RolloutPool(pool, **FAST)
    # A worker interrupted mid-rollout: its last heartbeat is fresh but says it exited.
    rollout_pool.atomic_json(pool / "workers" / "gone.json", {"state": "exited", "time": time.time()})
    phantom_submit(coordinator, (0, 7), lambda root, request: rollout_pool.atomic_json(
        root / "claimed" / f"{request['id']}__gone.json", request))
    outcomes = Outcomes()
    _, threads = start_workers(pool, outcomes, count=1)
    try:
        report, _ = evaluate(tmp_path, "run", coordinator)
    finally:
        stop_workers(pool, threads)
    assert report["metrics"]["complete"] and report["records"][0]["rollout_pool"]["attempt"] == 2
    assert not list((pool / "claimed").glob("*.json"))


def test_claim_held_past_the_claim_timeout_is_requeued(tmp_path):
    pool = make_pool(tmp_path)
    coordinator = RolloutPool(pool, claim_timeout=0.3, **FAST)
    # A live worker (fresh heartbeat) whose rollout never finishes, e.g. a hung simulator.
    rollout_pool.atomic_json(pool / "workers" / "stuck.json", {"state": "running", "time": time.time()})
    phantom_submit(coordinator, (0, 7), lambda root, request: rollout_pool.atomic_json(
        root / "claimed" / f"{request['id']}__stuck.json", request))
    outcomes = Outcomes()
    _, threads = start_workers(pool, outcomes, count=1)
    try:
        report, _ = evaluate(tmp_path, "run", coordinator)
    finally:
        stop_workers(pool, threads)
    assert report["metrics"]["complete"] and report["records"][0]["rollout_pool"]["attempt"] == 2
    assert not list((pool / "claimed").glob("*.json"))


def test_vanished_request_is_requeued(tmp_path):
    pool = make_pool(tmp_path)
    coordinator = RolloutPool(pool, **FAST)
    # Neither queued, claimed nor finished: e.g. a worker dropped a claim it could not read.
    phantom_submit(coordinator, (1, 17), lambda root, request: None)
    outcomes = Outcomes()
    _, threads = start_workers(pool, outcomes, count=1)
    try:
        report, _ = evaluate(tmp_path, "run", coordinator)
    finally:
        stop_workers(pool, threads)
    by_key = {(r["episode_id"], r["policy_seed"]): r for r in report["records"]}
    assert report["metrics"]["complete"] and by_key[(1, 17)]["rollout_pool"]["attempt"] == 2


def test_worker_heartbeat_keeps_long_rollouts_claimed(tmp_path):
    pool = make_pool(tmp_path)
    outcomes = Outcomes(delay=0.5)
    # Each rollout outlasts the coordinator's staleness limit.
    _, threads = start_workers(pool, outcomes, count=3)
    try:
        report, _ = evaluate(tmp_path, "run", RolloutPool(pool, stale_seconds=0.25, **FAST))
    finally:
        stop_workers(pool, threads)
    assert report["metrics"]["complete"] and len(outcomes.calls) == 6 == len(set(outcomes.calls))
    assert {r["rollout_pool"]["attempt"] for r in report["records"]} == {1}


def test_coordinator_heartbeat_keeps_a_long_search_served(tmp_path):
    pool = make_pool(tmp_path)
    outcomes = Outcomes(delay=0.15)
    # The batch takes much longer than workers wait for a silent coordinator.
    _, threads = start_workers(pool, outcomes, count=1, coordinator_stale=0.3)
    try:
        report, _ = evaluate(tmp_path, "run", RolloutPool(pool, heartbeat_seconds=0.05, **FAST))
    finally:
        stop_workers(pool, threads)
    assert report["metrics"]["complete"] and len(outcomes.calls) == 6 == len(set(outcomes.calls))


def test_no_live_worker_yields_infrastructure_errors(tmp_path):
    pool = make_pool(tmp_path)
    report, usage = evaluate(tmp_path, "run", RolloutPool(pool, no_worker_timeout=0.1, **FAST))
    assert [r["status"] for r in report["records"]] == ["infrastructure_error"]
    assert "no live worker" in report["records"][0]["termination_reason"]
    # The error stops the batch: the other five never ran and are refunded.
    assert usage == 1 and len(report["executor"]["cancelled"]) == 5
    assert not list((pool / "requests").glob("*.json"))


def test_search_wall_clock_limit_bounds_the_wait(tmp_path):
    pool = make_pool(tmp_path)
    outcome = {}

    def search():
        try:
            evaluate(tmp_path, "run", RolloutPool(pool, **FAST), wall_seconds=0.5)
        except BudgetExceeded as exc:
            outcome["raised"] = exc
    thread = threading.Thread(target=search, daemon=True)
    thread.start()
    thread.join(timeout=10)
    # No worker ever answers and the no-worker timeout is 15 min: only the search's own limit ends the wait.
    assert not thread.is_alive(), "coordinator still waiting past its wall-clock limit"
    assert "raised" in outcome and not list((pool / "requests").glob("*.json"))


def test_worker_deadline_ends_the_search_and_clears_the_queue(tmp_path):
    pool = make_pool(tmp_path)
    outcomes, released = Outcomes({(0, 7): "budget"}), threading.Event()
    factory = outcomes.factory

    def held(request, budget):
        # Later rollouts wait for the search to stop, so requests are still queued when it does;
        # a fast worker could otherwise drain the queue first and hide a missing cleanup.
        runner = factory(request, budget)
        run = runner.run_episode
        def run_episode(task, episode, policy_seed):
            if (episode, policy_seed) != (0, 7):
                released.wait(WALL)
            return run(task, episode, policy_seed)
        runner.run_episode = run_episode
        return runner
    outcomes.factory = held
    _, threads = start_workers(pool, outcomes, count=1)
    started = time.monotonic()
    try:
        with pytest.raises(BudgetExceeded):
            evaluate(tmp_path, "run", RolloutPool(pool, **FAST))
    finally:
        released.set()
        stop_workers(pool, threads)
    # Ended by the worker's record, not by the search's own wall clock running out.
    assert time.monotonic() - started < WALL / 2
    assert not list((pool / "requests").glob("*.json")) and not list((pool / "coordinators").glob("*.json"))


def test_worker_does_not_start_a_rollout_past_the_deadline(tmp_path):
    outcomes = Outcomes(code_hash="h")
    worker = PoolWorker(make_pool(tmp_path), fake_env(), name="w", runner_factory=outcomes.factory)
    assert worker.process(request_for("c", deadline=time.time() - 1))["status"] == "budget_exceeded"
    assert outcomes.calls == []


def test_worker_does_not_run_edited_harness_source(tmp_path, monkeypatch):
    outcomes = Outcomes(code_hash="h")
    worker = PoolWorker(make_pool(tmp_path), fake_env(), name="w", runner_factory=outcomes.factory)
    monkeypatch.setattr(rollout_pool, "runtime_hash", lambda: "edited")
    record = worker.process(request_for("c"))
    assert record["status"] == "infrastructure_error" and outcomes.calls == []


def test_worker_binds_the_deadline_to_its_environment(tmp_path):
    env = fake_env()

    class Runner:
        def run_episode(self, task, episode, policy_seed):
            time.sleep(0.3)
            env.check_budget()  # RoboMMEEnvTool calls this before every policy request.
            return {"episode_id": episode, "policy_seed": policy_seed, "status": "success", "success": True}
    worker = PoolWorker(make_pool(tmp_path), env, name="w", runner_factory=lambda request, budget: Runner())
    assert worker.process(request_for("c", deadline=time.time() + 0.2))["status"] == "budget_exceeded"


def test_worker_writes_videos_where_the_search_asks(tmp_path):
    env = fake_env()
    worker = PoolWorker(make_pool(tmp_path), env, name="w", runner_factory=Outcomes(code_hash="h").factory)
    worker.process(request_for("c", video_dir=str(tmp_path / "videos")))
    assert env.video_dir == tmp_path / "videos" and env.video_dir.is_dir()


def serve_queued(pool, requests, outcomes, **kw):
    for request in requests:
        rollout_pool.atomic_json(pool / "requests" / f"{request['id']}.json", request)
    worker = PoolWorker(pool, fake_env(), name="w", heartbeat_seconds=0.05, runner_factory=outcomes.factory)
    return worker.serve(idle_exit=kw.get("idle_exit", 0.1), poll_seconds=0.01)


def test_worker_claims_the_oldest_request_first(tmp_path):
    pool = make_pool(tmp_path)
    # Written newest first. A retry keeps its request id, so it runs before later batches.
    ids = ["00000000000000000002_b_0000", "00000000000000000001_a_0001", "00000000000000000001_a_0000"]
    for request_id in ids:
        rollout_pool.atomic_json(pool / "requests" / f"{request_id}.json", request_for("c", id=request_id))
    worker = PoolWorker(pool, fake_env(), name="w")
    assert [worker.claim()[0]["id"] for _ in ids] == sorted(ids)


def test_worker_drops_requests_of_a_finished_search(tmp_path):
    pool = make_pool(tmp_path)
    outcomes = Outcomes(code_hash="h")
    assert serve_queued(pool, [request_for("gone")], outcomes)["served"] == 0
    assert outcomes.calls == [] and not list((pool / "claimed").glob("*.json"))


def test_worker_serves_a_search_that_waits_again(tmp_path):
    pool = make_pool(tmp_path)
    outcomes = Outcomes(code_hash="h")
    # Between two evaluations a search has no heartbeat, so its late request is dropped.
    assert serve_queued(pool, [request_for("c", 0)], outcomes)["served"] == 0
    # Its next evaluation writes the heartbeat again, from the search's host.
    (pool / "coordinators" / "c.json").write_text(json.dumps({"time": time.time()}))
    assert serve_queued(pool, [request_for("c", 1)], outcomes)["served"] == 1


def test_worker_drops_requests_of_a_silent_search(tmp_path):
    pool = make_pool(tmp_path)
    rollout_pool.atomic_json(pool / "coordinators" / "silent.json", {"time": time.time() - 3600})
    outcomes = Outcomes(code_hash="h")
    assert serve_queued(pool, [request_for("silent")], outcomes)["served"] == 0
    assert outcomes.calls == []


def test_broken_worker_exits_instead_of_draining_the_queue(tmp_path):
    pool = make_pool(tmp_path)
    rollout_pool.atomic_json(pool / "coordinators" / "c.json", {"time": time.time()})
    for i in range(4):
        rollout_pool.atomic_json(pool / "requests" / f"{i:04d}_x_0000.json", request_for("c", i))
    worker = PoolWorker(pool, fake_env(), name="w", heartbeat_seconds=0.05,
                        runner_factory=lambda request, budget: 1 / 0)
    outcome = worker.serve(idle_exit=5, poll_seconds=0.01)
    assert outcome == {"served": 2, "reason": "infrastructure_errors"}
    assert len(list((pool / "requests").glob("*.json"))) == 2
    beat = json.loads((pool / "workers" / "w.json").read_text())
    assert beat["state"] == "exited" and beat["reason"] == "infrastructure_errors"


def test_isolated_rollout_errors_do_not_stop_a_worker(tmp_path):
    pool = make_pool(tmp_path)
    rollout_pool.atomic_json(pool / "coordinators" / "c.json", {"time": time.time()})
    outcomes = Outcomes({(0, 7): "infrastructure_error", (2, 7): "infrastructure_error"}, code_hash="h")
    assert serve_queued(pool, [request_for("c", i) for i in range(4)], outcomes) == {"served": 4, "reason": "idle"}


def test_pool_directory_keeps_one_identity(tmp_path):
    pool = make_pool(tmp_path)
    assert create_pool(pool, pool_identity(POLICY, "val", 1300)) == pool
    with pytest.raises(ValueError):
        create_pool(pool, pool_identity(POLICY, "val", 900))


def test_coordinator_refuses_a_protocol_the_pool_does_not_serve(tmp_path, monkeypatch):
    coordinator = RolloutPool(make_pool(tmp_path))
    coordinator.check_protocol(PROTOCOL)
    for change in ({"vision": True}, {"oracle": True}, {"policy": {"checkpoint": "other"}},
                   {"dataset": "train"}, {"max_steps": 900}):
        with pytest.raises(ValueError):
            coordinator.check_protocol({**PROTOCOL, **change})
    monkeypatch.setattr(rollout_pool, "runtime_hash", lambda: "edited")
    with pytest.raises(ValueError):
        coordinator.check_protocol(PROTOCOL)


def test_evaluator_checks_the_pool_before_any_rollout(tmp_path):
    pool = make_pool(tmp_path)
    with pytest.raises(ValueError):
        evaluate(tmp_path, "run", RolloutPool(pool, **FAST), protocol={**PROTOCOL, "vision": True})
    assert not list((pool / "requests").glob("*.json"))


def test_worker_refuses_to_serve_a_different_setup(tmp_path, monkeypatch):
    pool = make_pool(tmp_path)
    for field, value in (("adapter", SimpleNamespace(describe=lambda: {"checkpoint": "other"})),
                         ("dataset", "train"), ("max_steps", 900)):
        env = fake_env()
        setattr(env, field, value)
        with pytest.raises(rollout_pool.InfrastructureError):
            PoolWorker(pool, env, name="w").serve(idle_exit=0)
    monkeypatch.setattr(rollout_pool, "runtime_hash", lambda: "edited")
    with pytest.raises(rollout_pool.InfrastructureError):
        PoolWorker(pool, fake_env(), name="w").serve(idle_exit=0)


def test_refund_returns_only_charged_rollouts(tmp_path):
    store = ExperimentStore(tmp_path / "run", {})
    budget = ExperimentBudget(store, rollouts=5, wall_seconds=60)
    budget.charge("rollouts", 2)
    for amount in (-1, 3):
        with pytest.raises(ValueError):
            budget.refund("rollouts", amount)
    budget.refund("rollouts", 2)
    assert store.manifest["usage"]["rollouts"] == 0
    store.close()


def test_pooled_record_of_other_code_is_a_candidate_error(tmp_path):
    pool = make_pool(tmp_path)
    cache = RolloutCache(tmp_path / "cache")
    outcomes = Outcomes(code_hash="stale")  # e.g. a worker that read an edited module file
    _, threads = start_workers(pool, outcomes, count=1)
    try:
        report, _ = evaluate(tmp_path, "run", RolloutPool(pool, **FAST), cache=cache)
    finally:
        stop_workers(pool, threads)
    first = report["records"][0]
    assert first["status"] == "candidate_error" and first["termination_reason"] == "code_hash_mismatch"
    assert not list((tmp_path / "cache").rglob("*.json"))


def test_pooled_evaluation_runs_and_charges_only_cache_misses(tmp_path):
    pool = make_pool(tmp_path)
    cache = RolloutCache(tmp_path / "cache")
    outcomes = Outcomes()
    _, threads = start_workers(pool, outcomes, count=2)
    try:
        evaluate(tmp_path, "one", RolloutPool(pool, **FAST), cache=cache, episodes=[1])
        report, usage = evaluate(tmp_path, "two", RolloutPool(pool, **FAST), cache=cache)
    finally:
        stop_workers(pool, threads)
    assert report["cache_hits"] == 2 and usage == 4 and len(outcomes.calls) == 6
    keys = [(r["episode_id"], r["policy_seed"]) for r in report["records"]]
    assert keys == [(0, 7), (0, 17), (1, 7), (1, 17), (2, 7), (2, 17)]


def test_pooled_rollouts_fill_the_cache_the_sequential_evaluator_reads(tmp_path):
    pool = make_pool(tmp_path)
    cache = RolloutCache(tmp_path / "cache")
    outcomes = Outcomes()
    _, threads = start_workers(pool, outcomes, count=2)
    try:
        first, _ = evaluate(tmp_path, "one", RolloutPool(pool, **FAST), cache=cache)
    finally:
        stop_workers(pool, threads)
    runner = SimpleNamespace(max_subgoals=1200, artifact_dir=None, save_frames=False, module_path=None,
                             env=None, run_episode=lambda *a, **k: pytest.fail("cache miss"))
    second, usage = evaluate(tmp_path, "two", runner=runner, cache=cache)
    assert usage == 0 and second["cache_hits"] == 6
    assert [r["success"] for r in second["records"]] == [r["success"] for r in first["records"]]


def test_search_loop_runs_its_rollouts_on_the_pool(tmp_path, monkeypatch):
    """End to end in one process: the real harness runner on a worker, the search loop as coordinator."""
    from functools import partialmethod
    from test_harness_reliability import FakeEnv
    from avo_vla.evolution.vary_loop import AVOVariationLoop
    from avo_vla.harness.policy_adapter import PolicyAdapter
    monkeypatch.setattr(RolloutPool, "__init__", partialmethod(RolloutPool.__init__, poll_seconds=0.01))
    pool = create_pool(tmp_path / "pool", pool_identity(PolicyAdapter().describe(), "val", 1200))
    worker_env = FakeEnv()
    outcome = {}

    def search():
        try:
            outcome["result"] = AVOVariationLoop(
                env_tool=rollout_pool.RemoteEnvironment(PolicyAdapter(), "val", 1200), strategy="simple",
                eval_episodes=1, max_generations=1, run_dir=tmp_path / "run", policy_seeds=[7],
                enable_vision=False, rollout_pool=pool).run_evolution()
        finally:
            (pool / "STOP").touch()
    thread = threading.Thread(target=search, daemon=True)
    thread.start()
    # Rollouts run on the main thread, as on a worker worker: candidate hook deadlines use SIGALRM.
    PoolWorker(pool, worker_env, name="w0", heartbeat_seconds=0.05).serve(idle_exit=60, poll_seconds=0.01)
    thread.join(timeout=10)
    assert not thread.is_alive() and outcome["result"]["status"] == "completed"
    events = [json.loads(p.read_text()) for p in (tmp_path / "run" / "experiments").glob("*.json")]
    records = [r for e in events if e["event"] == "evaluation" for r in e["report"]["records"]]
    assert records and all(r["rollout_pool"]["worker"] == "w0" for r in records)
    assert len(worker_env.resets) == len(records)


def test_rollout_pool_flag_needs_evolve_without_vision_or_oracle():
    from avo_vla.main import parse_args
    for argv in (["--mode", "evolve"], ["--mode", "evolve", "--no_vision", "--oracle"],
                 ["--mode", "eval", "--dataset", "val", "--no_vision"]):
        with pytest.raises(SystemExit):
            parse_args([*argv, "--rollout_pool", "p"])
    assert parse_args(["--mode", "evolve", "--no_vision", "--rollout_pool", "p"]).rollout_pool == "p"

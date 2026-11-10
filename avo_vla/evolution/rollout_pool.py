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

"""Parallel search rollouts: a shared-directory queue served by worker GPU workers.

A search run (the coordinator) writes one request per (episode, seed) rollout. Each worker
serves its own policy server, claims requests by atomic rename, runs them with the same
AVOHarnessRunner the sequential evaluator uses, and writes the record back. Only rollouts
whose outcome cannot depend on the executing process are pooled: tracker mode, no vision
judge, no oracle state, and the harness runtime, policy, split and step limit fixed in the
pool identity. The policy entry includes the server's pinned GPU kernel set
(avo_vla/tools/policy_numerics.py); before it was pinned, each worker process autotuned its own
kernels and the same rollout took different actions on different workers.

Layout under the pool root:
  identity.json                 what every rollout served here shares
  requests/<id>.json            unclaimed; FIFO by name
  claimed/<id>__<worker>.json   being run
  results/<id>.json             finished record, read and removed by the coordinator
  workers/<worker>.json         worker heartbeat
  coordinators/<id>.json        heartbeat of a search run that is waiting for rollouts
  STOP                          workers exit after their current rollout

The pool lives on NFS, where a by-name lookup of a file another host created or moved can stay
stale for up to a minute (measured 27 s on interna3m, runs/debug/nfs_probe.py) while a directory
listing is fresh. Every existence check therefore lists the directory, and files are read only
after a listing shows them.
"""
import json
import logging
import os
from pathlib import Path
import socket
import threading
import time
import uuid

from avo_vla.evolution.experiment_store import BudgetExceeded, atomic_json, runtime_hash
from avo_vla.harness.contracts import InfrastructureError

DIRS = ("requests", "claimed", "results", "workers", "coordinators")
log = logging.getLogger(__name__)


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _names(directory):
    """Fresh names in a directory; opening it revalidates NFS lookups under it."""
    try:
        return set(os.listdir(directory))
    except FileNotFoundError:
        return set()


def _normal(value):
    return json.loads(json.dumps(value, default=str))


def pool_identity(policy, dataset, max_steps):
    return {"schema_version": 1, "runtime_hash": runtime_hash(), "policy": _normal(policy),
            "dataset": dataset, "max_steps": max_steps}


def create_pool(root, identity):
    """Create a pool, or reopen one with the same identity."""
    root = Path(root).resolve()
    path = root / "identity.json"
    existing = _read(path)
    if existing is not None and existing != _normal(identity):
        raise ValueError(f"Pool {root} serves a different identity; use a new pool directory")
    if existing is None:
        atomic_json(path, identity)
    for name in DIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def error_record(request, reason):
    return {"episode_id": request["episode_id"], "policy_seed": request["policy_seed"],
            "status": "infrastructure_error", "success": False, "termination_reason": reason,
            "code_hash": request["code_hash"]}


class RemoteEnvironment:
    """What the search loop reads from its environment when rollouts run in a pool."""
    policy_client = None

    def __init__(self, adapter, dataset, max_steps, video_dir=None, request_timeout=120):
        self.adapter, self.dataset, self.max_steps = adapter, dataset, max_steps
        self.video_dir = Path(video_dir) if video_dir else None
        self.request_timeout = request_timeout
        self.check_budget = lambda: None

    def connect_policy_server(self):
        return True


class RolloutPool:
    """Coordinator side: submit rollouts, wait for workers, recover lost claims."""

    def __init__(self, root, poll_seconds=2.0, stale_seconds=180.0, claim_timeout=3600.0,
                 no_worker_timeout=900.0, max_attempts=2, heartbeat_seconds=30.0):
        self.root = Path(root).resolve()
        self.identity = _read(self.root / "identity.json")
        if self.identity is None:
            raise ValueError(f"No rollout pool at {self.root}; create it with worker pool")
        self.poll_seconds, self.stale_seconds = poll_seconds, stale_seconds
        self.heartbeat_seconds = heartbeat_seconds  # Workers drop requests of a coordinator silent for 600 s.
        self.claim_timeout, self.no_worker_timeout = claim_timeout, no_worker_timeout
        self.max_attempts = max_attempts
        self.coordinator = uuid.uuid4().hex
        self._last_beat = 0.0

    def check_protocol(self, protocol):
        if protocol.get("vision") or protocol.get("oracle"):
            raise ValueError("Pooled rollouts run without a vision judge or oracle state; use --no_vision")
        wanted = {"runtime_hash": runtime_hash(), "policy": _normal(protocol["policy"]),
                  "dataset": protocol["dataset"], "max_steps": protocol["max_steps"]}
        differs = sorted(k for k, v in wanted.items() if self.identity.get(k) != v)
        if differs:
            raise ValueError(f"Rollout pool {self.root} does not match this protocol: {', '.join(differs)}")

    def live_workers(self):
        now, live = time.time(), {}
        for name in _names(self.root / "workers"):
            beat = _read(self.root / "workers" / name) if name.endswith(".json") else None
            if beat and beat.get("state") != "exited" and now - beat.get("time", 0) <= self.stale_seconds:
                live[name[:-len(".json")]] = beat
        return live

    def _beat(self, force=False):
        if force or time.monotonic() - self._last_beat >= self.heartbeat_seconds:
            atomic_json(self.root / "coordinators" / f"{self.coordinator}.json",
                        {"time": time.time(), "host": socket.gethostname(), "pid": os.getpid()})
            self._last_beat = time.monotonic()

    def _submit(self, item):
        atomic_json(self.root / "requests" / f"{item['request']['id']}.json", item["request"])
        item.update(claimed_since=None, missing=0)

    def _requeue(self, item):
        item["request"] = {**item["request"], "attempt": item["request"]["attempt"] + 1}
        self._submit(item)

    def run(self, task, pairs, *, module_path, code_hash, max_subgoals, artifact_dir, video_dir,
            save_frames, deadline, check=None):
        """Run (episode, seed) rollouts. Returns ({pair: record}, cancelled pairs). Like the
        sequential evaluator, work still queued stops being handed out at the first invalid
        record; claimed rollouts finish and are returned."""
        stamp, batch = time.time_ns(), uuid.uuid4().hex[:12]
        pending = {}
        for index, (episode, seed) in enumerate(pairs):
            request_id = f"{stamp:020d}_{batch}_{index:04d}"
            pending[request_id] = {"pair": (episode, seed), "request": {
                "schema_version": 1, "id": request_id, "coordinator": self.coordinator,
                "task": task, "episode_id": episode, "policy_seed": seed,
                "module_path": str(module_path), "code_hash": code_hash, "max_subgoals": max_subgoals,
                "artifact_dir": str(artifact_dir) if artifact_dir else None,
                "video_dir": str(video_dir) if video_dir else None,
                "save_frames": bool(save_frames), "deadline": deadline, "attempt": 1}}
        results, cancelled, stopping = {}, [], False
        self._beat(force=True)
        for item in pending.values():
            self._submit(item)
        worker_seen = time.monotonic()

        def finish(request_id, record):
            nonlocal stopping
            item = pending.pop(request_id)
            (self.root / "requests" / f"{request_id}.json").unlink(missing_ok=True)
            results[item["pair"]] = record
            stopping = stopping or record.get("status") not in ("success", "failure")

        try:
            while pending:
                if check:
                    check()
                self._beat()
                live = self.live_workers()
                if live:
                    worker_seen = time.monotonic()
                orphaned = time.monotonic() - worker_seen > self.no_worker_timeout
                # Listed in the order a request moves, so one missing from all three was lost.
                queued = _names(self.root / "requests")
                claimed = {}
                for name in _names(self.root / "claimed"):
                    if name.endswith(".json"):
                        request_id, _, worker = name[:-len(".json")].partition("__")
                        claimed.setdefault(request_id, worker)
                finished = _names(self.root / "results")
                for request_id in list(pending):
                    item = pending[request_id]
                    result_path = self.root / "results" / f"{request_id}.json"
                    record = _read(result_path) if result_path.name in finished else None
                    if record is not None:
                        result_path.unlink(missing_ok=True)
                        if record.get("status") == "budget_exceeded":
                            raise BudgetExceeded("wall_seconds")
                        if (record.get("status") == "infrastructure_error" and not stopping
                                and item["request"]["attempt"] < self.max_attempts):
                            self._requeue(item)
                        else:
                            finish(request_id, record)
                        continue
                    if f"{request_id}.json" in queued:
                        if orphaned and not stopping:
                            # One error record stops the batch; the rest is cancelled, never run.
                            finish(request_id, error_record(item["request"],
                                   f"rollout pool {self.root}: no live worker for {self.no_worker_timeout:.0f} s"))
                        continue
                    if request_id in claimed:
                        worker = claimed[request_id]
                        item["missing"] = 0
                        item["claimed_since"] = item["claimed_since"] or time.monotonic()
                        if worker in live and time.monotonic() - item["claimed_since"] <= self.claim_timeout:
                            continue
                        (self.root / "claimed" / f"{request_id}__{worker}.json").unlink(missing_ok=True)
                        reason = f"rollout worker {worker} lost"
                    else:
                        # A worker writes the result before it drops the claim, so a request with
                        # neither is either between those two steps or lost; give it a few polls.
                        item["missing"] += 1
                        if item["missing"] < 3:
                            continue
                        reason = "rollout request vanished from the pool"
                    if not stopping and item["request"]["attempt"] < self.max_attempts:
                        self._requeue(item)
                    else:
                        finish(request_id, error_record(item["request"], reason))
                if stopping:
                    for request_id in list(pending):
                        try:
                            (self.root / "requests" / f"{request_id}.json").unlink()
                        except FileNotFoundError:
                            continue  # Claimed; let it finish.
                        cancelled.append(pending.pop(request_id)["pair"])
                if pending:
                    time.sleep(self.poll_seconds)
        finally:
            # Nothing may keep running for a search that stopped waiting.
            for request_id in pending:
                (self.root / "requests" / f"{request_id}.json").unlink(missing_ok=True)
            (self.root / "coordinators" / f"{self.coordinator}.json").unlink(missing_ok=True)
        return results, cancelled


class DeadlineBudget:
    """The coordinator's wall-clock limit, enforced where the rollout runs."""

    def __init__(self, deadline):
        self.deadline = deadline

    def remaining_seconds(self):
        left = self.deadline - time.time()
        if left <= 0:
            raise BudgetExceeded("wall_seconds")
        return left

    def check(self):
        self.remaining_seconds()

    def bind_environment(self, env):
        def check():
            left = self.remaining_seconds()
            transport = getattr(env, "policy_client", None)
            if transport is not None and hasattr(transport, "timeout"):
                transport.timeout = min(getattr(env, "request_timeout", 120), left)
        env.check_budget = check
        return check


class PoolWorker:
    """Worker side: claim requests and run them on this process's environment. serve() must run on
    the main thread: the harness enforces candidate hook deadlines with SIGALRM."""

    def __init__(self, root, env, name=None, heartbeat_seconds=30.0, coordinator_stale=600.0,
                 max_infrastructure_errors=2, runner_factory=None):
        self.root = Path(root).resolve()
        self.identity = _read(self.root / "identity.json")
        if self.identity is None:
            raise ValueError(f"No rollout pool at {self.root}")
        self.env = env
        self.name = name or "_".join([socket.gethostname(), os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "local",
                                      os.environ.get("SLURM_ARRAY_TASK_ID", "0"), str(os.getpid())])
        if "__" in self.name:
            raise ValueError("Worker names may not contain '__'")
        self.heartbeat_seconds, self.coordinator_stale = heartbeat_seconds, coordinator_stale
        self.max_infrastructure_errors = max_infrastructure_errors
        self.runner_factory = runner_factory or self._runner
        self.state = {"name": self.name, "host": socket.gethostname(), "pid": os.getpid(),
                      "worker_job_id": os.environ.get("SLURM_JOB_ID"), "state": "starting",
                      "current": None, "served": 0, "started": time.time()}
        self._lock = threading.Lock()

    def verify(self):
        if runtime_hash() != self.identity["runtime_hash"]:
            raise InfrastructureError("Harness source differs from the pool identity")
        if _normal(self.env.adapter.describe()) != self.identity["policy"]:
            raise InfrastructureError("Worker policy differs from the pool identity")
        if self.env.dataset != self.identity["dataset"] or self.env.max_steps != self.identity["max_steps"]:
            raise InfrastructureError("Worker split or step limit differs from the pool identity")

    def _runner(self, request, budget):
        from avo_vla.harness.runner import AVOHarnessRunner
        return AVOHarnessRunner(None, None, self.env, module_path=request["module_path"],
                                max_subgoals_per_episode=request["max_subgoals"], runtime_mode="tracker",
                                visual_verify=False, oracle=False, artifact_dir=request["artifact_dir"],
                                budget=budget, save_frames=request["save_frames"])

    def _write_beat(self):
        with self._lock:
            atomic_json(self.root / "workers" / f"{self.name}.json", {**self.state, "time": time.time()})

    def _heartbeat(self, stop):
        while not stop.wait(self.heartbeat_seconds):
            self._write_beat()

    def claim(self):
        for name in sorted(n for n in _names(self.root / "requests") if n.endswith(".json")):
            path = self.root / "requests" / name
            target = self.root / "claimed" / f"{path.stem}__{self.name}.json"
            try:
                os.rename(path, target)
            except FileNotFoundError:
                continue  # Another worker won, or the coordinator cancelled it.
            request = _read(target)
            if request is None:
                target.unlink(missing_ok=True)
                continue
            return request, target
        return None, None

    def _coordinator_alive(self, request):
        # A search re-creates its heartbeat for every evaluation; a by-name lookup could still
        # see the gap between two of them.
        name = f"{request['coordinator']}.json"
        beat = _read(self.root / "coordinators" / name) if name in _names(self.root / "coordinators") else None
        return beat is not None and time.time() - beat.get("time", 0) <= self.coordinator_stale

    def process(self, request):
        started = time.time()
        episode, seed = request["episode_id"], request["policy_seed"]
        if time.time() >= request["deadline"]:
            record = {"episode_id": episode, "policy_seed": seed, "status": "budget_exceeded", "success": False}
        elif runtime_hash() != self.identity["runtime_hash"]:
            record = error_record(request, "Harness source changed while the pool was serving")
        else:
            if request.get("video_dir"):
                self.env.video_dir = Path(request["video_dir"])
                self.env.video_dir.mkdir(parents=True, exist_ok=True)
            budget = DeadlineBudget(request["deadline"])
            budget.bind_environment(self.env)
            try:
                record = self.runner_factory(request, budget).run_episode(request["task"], episode, policy_seed=seed)
            except BudgetExceeded:
                record = {"episode_id": episode, "policy_seed": seed, "status": "budget_exceeded", "success": False}
            except Exception as exc:
                record = error_record(request, f"Rollout worker error: {type(exc).__name__}: {exc}")
        record["rollout_pool"] = {"worker": self.name, "request": request["id"], "attempt": request["attempt"],
                                  "claimed": started, "finished": time.time()}
        return record

    def serve(self, idle_exit=1800.0, poll_seconds=5.0, max_requests=None):
        self.verify()
        stop = threading.Event()
        self._write_beat()
        beating = threading.Thread(target=self._heartbeat, args=(stop,), daemon=True)
        beating.start()
        served, infrastructure_errors, reason = 0, 0, "stopped"
        idle_since = time.monotonic()
        try:
            with self._lock:
                self.state["state"] = "idle"
            while "STOP" not in _names(self.root):
                request, claim = self.claim()
                if request is None:
                    if time.monotonic() - idle_since > idle_exit:
                        reason = "idle"
                        break
                    time.sleep(poll_seconds)
                    continue
                if not self._coordinator_alive(request):
                    claim.unlink(missing_ok=True)  # Its search stopped waiting.
                    log.info("dropped %s: its search is no longer waiting", request["id"])
                    continue
                with self._lock:
                    self.state.update(state="running", current=request["id"])
                record = self.process(request)
                atomic_json(self.root / "results" / f"{request['id']}.json", record)
                claim.unlink(missing_ok=True)
                served += 1
                timing = record["rollout_pool"]
                log.info("%s %s episode %s seed %s attempt %s: %s in %.0f s", request["task"], request["id"],
                         request["episode_id"], request["policy_seed"], request["attempt"], record["status"],
                         timing["finished"] - timing["claimed"])
                idle_since = time.monotonic()
                with self._lock:
                    self.state.update(state="idle", current=None, served=served)
                infrastructure_errors = infrastructure_errors + 1 if record["status"] == "infrastructure_error" else 0
                if infrastructure_errors >= self.max_infrastructure_errors:
                    # A broken worker would otherwise drain the queue with errors.
                    reason = "infrastructure_errors"
                    break
                if max_requests and served >= max_requests:
                    reason = "max_requests"
                    break
        finally:
            stop.set()
            beating.join()
            with self._lock:
                self.state.update(state="exited", reason=reason, current=None)
            self._write_beat()
        return {"served": served, "reason": reason}

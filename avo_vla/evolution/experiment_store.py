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

"""Immutable candidates, atomic manifests and durable experiment budgets."""
import ast
import fcntl
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

SCHEMA_VERSION = 2

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("w") as stream:
            json.dump(value, stream, indent=2, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def source_hash(code):
    return hashlib.sha256(code.encode()).hexdigest()

# The rollout entry point, the seeded policy server, and the harness modules candidates may
# import. Candidate and knowledge modules loaded by path are hashed on their own
# (packages.module_hash).
RUNTIME_ROOTS = ("main.py", "tools/seeded_policy_server.py", "modules/base_tracker.py",
                 "modules/state_machine.py", "knowledge/task_decomposer.py",
                 "knowledge/task_ontologies.py")
# main.py imports the search loop for evolve mode; it shapes rollouts only through the
# evaluation protocol (policy, limits, vision), which the manifest and rollout cache key on.
SEARCH_ONLY = ("evolution/vary_loop.py",)


def _module_file(root, name):
    parts = name.split(".")
    if parts[0] != root.name:
        return None
    base = root.parent.joinpath(*parts)
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def runtime_files(root=None):
    """Package sources a rollout can execute: the static import closure of RUNTIME_ROOTS,
    counting function-level imports, without SEARCH_ONLY modules."""
    root = Path(root or Path(__file__).resolve().parents[1])
    skip = {root / p for p in SEARCH_ONLY}
    seen, stack = set(), [root / p for p in RUNTIME_ROOTS]
    while stack:
        path = stack.pop()
        if path in seen or path in skip or not path.is_file():
            continue
        seen.add(path)
        package = ".".join(path.relative_to(root.parent).with_suffix("").parts)
        if path.name != "__init__.py":
            package = package.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = ".".join(filter(None, [package.rsplit(".", node.level - 1)[0] if node.level > 1 else package, base]))
                names = [base] + [f"{base}.{a.name}" for a in node.names]
            else:
                continue
            for name in names:
                parts = name.split(".")
                for i in range(1, len(parts) + 1):  # parent packages run their __init__ too
                    found = _module_file(root, ".".join(parts[:i]))
                    if found is not None and found not in seen:
                        stack.append(found)
    return sorted(seen)


def source_tree_hash():
    """Every package source, search code included; pins what a resumed search run executes."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        digest.update(str(p.relative_to(root)).encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def runtime_hash():
    """Sources that shape a single rollout. Editing search code or unrelated tracker modules
    leaves it, and therefore running evaluations and cached rollouts, valid."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for p in runtime_files(root):
        digest.update(str(p.relative_to(root)).encode())
        digest.update(p.read_bytes())
    project = root.parent
    # These sources define task success, observations, and the environment wrapper.
    for directory in (project / "robomme_benchmark/src/robomme", project / "robomme_policy_learning/examples/robomme"):
        for p in sorted(directory.rglob("*.py")):
            digest.update(str(p.relative_to(project)).encode())
            digest.update(p.read_bytes())
    return digest.hexdigest()

class BudgetExceeded(BaseException):
    """Control-flow signal; candidate/VLM retry handlers must not swallow it."""

class ExperimentStore:
    def __init__(self, root, config, resume=False):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root / ".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise ValueError("Another process owns this run")
        path = self.root / "manifest.json"
        try:
            if path.exists():
                if not resume:
                    raise ValueError("Run already exists; use --resume")
                self.manifest = json.loads(path.read_text())
                if self.manifest.get("schema_version") != SCHEMA_VERSION or self.manifest["config"] != config:
                    raise ValueError("Resume config/runtime mismatch; start a new run")
            else:
                if resume:
                    raise ValueError("Cannot resume an absent manifest")
                self.manifest = {"schema_version": SCHEMA_VERSION, "config": config,
                    "accepted": None, "best": None, "baseline": None, "status": "created",
                    "usage": {"rollouts": 0, "model_calls": 0, "elapsed_sec": 0}}
                self.save()
        except BaseException:
            self.close()
            raise

    def save(self):
        atomic_json(self.root / "manifest.json", self.manifest)

    def close(self):
        if not self.lock.closed:
            fcntl.flock(self.lock, fcntl.LOCK_UN)
            self.lock.close()

    def add_candidate(self, code, parent=None, hypothesis="", change=""):
        candidate_id = uuid.uuid4().hex
        directory = self.root / "candidates" / candidate_id
        directory.mkdir(parents=True)
        path = directory / "tracker.py"
        path.write_text(code)
        meta = {"id": candidate_id, "parent": parent, "code_hash": source_hash(code),
                "hypothesis": hypothesis, "change": change, "status": "proposed"}
        atomic_json(directory / "candidate.json", meta)
        return candidate_id

    def add_package(self, files, parent=None, hypothesis="", change="", entrypoint="tracker.py"):
        from avo_vla.evolution.packages import write_package, package_hash
        candidate_id = uuid.uuid4().hex
        directory = self.root / "candidates" / candidate_id
        write_package(directory, files, entrypoint)
        meta = {"id": candidate_id, "parent": parent, "code_hash": package_hash(files, entrypoint),
                "entrypoint": entrypoint, "hypothesis": hypothesis, "change": change, "status": "proposed"}
        atomic_json(directory / "candidate.json", meta)
        return candidate_id

    def candidate(self, candidate_id):
        # IDs, not arbitrary filesystem paths, are the tool boundary.
        if not isinstance(candidate_id, str) or len(candidate_id) != 32 or any(c not in "0123456789abcdef" for c in candidate_id):
            raise ValueError("Invalid candidate ID")
        directory = self.root / "candidates" / candidate_id
        meta = json.loads((directory / "candidate.json").read_text())
        from avo_vla.evolution.packages import module_hash
        path = directory / meta.get("entrypoint", "tracker.py")
        code = path.read_text()
        if module_hash(path) != meta["code_hash"]:
            raise ValueError("Candidate source changed after creation")
        return meta, code, path

    def annotate(self, candidate_id, **fields):
        meta, _, path = self.candidate(candidate_id)
        meta.update(fields)
        atomic_json(self.root / "candidates" / candidate_id / "candidate.json", meta)

    def record(self, event):
        entry = {"schema_version": SCHEMA_VERSION, "time": time.time(), **event}
        directory = self.root / "experiments"
        directory.mkdir(exist_ok=True)
        atomic_json(directory / (str(time.time_ns()) + "_" + uuid.uuid4().hex + ".json"), entry)
        return entry

    def search(self, query="", limit=10, skip_tools=()):
        records = []
        terms = query.lower().split()
        for p in (self.root / "experiments").glob("*.json"):
            item = json.loads(p.read_text())
            if item.get("event") in {"agent_turn", "model_attempt", "system_prompt"}:
                continue
            if item.get("event") == "tool_result" and item.get("tool") in skip_tools:
                continue
            content = json.dumps(item).lower()
            if all(term in content for term in terms):
                records.append(item)
        return sorted(records, key=lambda r: r["time"], reverse=True)[:min(max(limit, 1), 50)]

    def publish(self):
        best = self.manifest["best"]
        if not best:
            return None
        meta, _, path = self.candidate(best)
        if meta.get("status") != "accepted":
            return None
        publication = {"candidate_id": best, "code_hash": meta["code_hash"],
                       "module_path": str(path), "run": str(self.root),
                       "config": self.manifest["config"], "evaluation": meta.get("evaluation")}
        atomic_json(self.root / "published.json", publication)
        return publication

class ExperimentBudget:
    def __init__(self, store, rollouts=256, model_calls=200, wall_seconds=21600):
        if min(rollouts, model_calls, wall_seconds) <= 0:
            raise ValueError("Budgets must be positive")
        self.store = store
        self.limits = {"rollouts": rollouts, "model_calls": model_calls}
        self.wall_seconds = wall_seconds
        self.started = time.monotonic()
        self.prior_elapsed = store.manifest["usage"]["elapsed_sec"]

    def flush(self):
        """Persist elapsed work, including the final operation, without raising a limit signal."""
        elapsed = self.prior_elapsed + time.monotonic() - self.started
        self.store.manifest["usage"]["elapsed_sec"] = elapsed
        self.store.save()
        return elapsed

    def check(self):
        if self.flush() >= self.wall_seconds:
            raise BudgetExceeded("wall_seconds")

    def remaining(self):
        self.flush()
        usage = self.store.manifest["usage"]
        return {**{k: max(0, limit - usage[k]) for k, limit in self.limits.items()},
                "wall_seconds": max(0, self.wall_seconds - usage["elapsed_sec"])}

    def ensure_available(self, kind, amount=1):
        self.check()
        if self.store.manifest["usage"][kind] + amount > self.limits[kind]:
            raise BudgetExceeded(kind)

    def charge(self, kind, amount=1, role=None):
        self.ensure_available(kind, amount)
        usage = self.store.manifest["usage"]
        usage[kind] += amount  # Attempt costs are charged before execution.
        if kind == "model_calls" and role:
            roles = usage.setdefault("model_calls_by_role", {})
            roles[role] = roles.get(role, 0) + amount
        self.store.save()

    def refund(self, kind, amount, role=None):
        """Return charges for work cancelled or rejected before it started."""
        usage = self.store.manifest["usage"]
        roles = usage.get("model_calls_by_role", {})
        if amount < 0 or amount > usage[kind] or (role and amount > roles.get(role, 0)):
            raise ValueError("Refund exceeds charged usage")
        usage[kind] -= amount
        if role:
            roles[role] -= amount
        self.store.save()

    def bind_environment(self, env):
        def check():
            self.check()
            transport = getattr(env, "policy_client", None)
            if transport is not None and hasattr(transport, "timeout"):
                transport.timeout = min(getattr(env, "request_timeout", 120), self.remaining_seconds())
        env.check_budget = check
        return check

    def remaining_seconds(self):
        self.check()
        return max(0.001, self.wall_seconds - self.store.manifest["usage"]["elapsed_sec"])

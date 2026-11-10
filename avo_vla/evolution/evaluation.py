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

"""Fixed paired evaluation; incomplete and legacy results cannot be promoted."""
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import time
from avo_vla.evolution.experiment_store import atomic_json, runtime_hash
from avo_vla.harness.contracts import InfrastructureError

# Promotion needs P(candidate wins a discordant pair) >= this, e.g. 3 gains and no regression,
# or 5 gains against 1 regression. Rollouts are stochastic, so zero regressions is not required.
MIN_P_BETTER = 0.9
DEFAULT_MAX_REGRESSION_RATE = 0.20
VALID_GATE_MODES = ("bayesian", "strict_zero", "soft_margin", "regression_guided_merge")


def p_better(gains, regressions):
    """P(q > 1/2) for q ~ Beta(gains + 1, regressions + 1): uniform prior on the chance that the
    candidate, not the parent, is the one succeeding in a discordant (episode, seed) pair."""
    n = gains + regressions + 1
    return sum(math.comb(n, k) for k in range(gains + 1)) / 2 ** n


def build_merge_guidance(p_map, c_map, gains, regressions, protected_regressions, accepted):
    """Construct actionable counterfactual & branch-merge diagnostics for Regression-Guided Branch Merge."""
    reg_details = []
    for k in regressions:
        tk = tuple(k)
        pr = p_map.get(tk, {})
        cr = c_map.get(tk, {})
        reg_details.append({
            "pair": list(k),
            "parent_steps": pr.get("total_steps"),
            "parent_termination": pr.get("termination_reason", "success"),
            "candidate_steps": cr.get("total_steps"),
            "candidate_termination": cr.get("termination_reason", "failure"),
            "candidate_failure_reason": (cr.get("diagnostic_feedback") or {}).get("failure_reason"),
        })
    gain_details = []
    for k in gains:
        tk = tuple(k)
        pr = p_map.get(tk, {})
        cr = c_map.get(tk, {})
        gain_details.append({
            "pair": list(k),
            "parent_termination": pr.get("termination_reason", "failure"),
            "candidate_steps": cr.get("total_steps"),
        })
    if accepted and regressions:
        action = "repair_regressions_on_promoted_best"
        instruction = (
            f"Candidate PROMOTED with net gain +{len(gains) - len(regressions)} "
            f"(+{len(gains)} gains on {gains} vs -{len(regressions)} regressions on {regressions}). "
            f"NEXT STEP (Regression-Guided Branch Merge): inspect regressed traces {regressions} via read_trace, "
            f"and add a targeted state-guard / precondition branch from the parent so {regressions} recover "
            f"WITHOUT altering the new logic that solved {gains}."
        )
    elif not accepted and gains:
        action = "merge_specialized_branch_into_parent"
        instruction = (
            f"Candidate was NOT promoted overall (+{len(gains)} gains on {gains} vs -{len(regressions)} regressions on {regressions}), "
            f"but it successfully solved NEW episode-seed pairs {gains} that the current best parent failed! "
            f"NEXT STEP (Regression-Guided Branch Merge): do NOT discard the mechanism that solved {gains}. "
            f"Checkout the best parent or merge the parent's handling of {regressions} with this candidate's branch for {gains}."
        )
    else:
        action = "none"
        instruction = ""
    return {
        "action": action,
        "branch_merge_candidate": bool(gains and (regressions or not accepted)),
        "net_gain": len(gains) - len(regressions),
        "gains": gains,
        "regressions": regressions,
        "protected_regressions": protected_regressions,
        "regression_details": reg_details,
        "gain_details": gain_details,
        "instruction": instruction,
    }


def validate_protocol(dataset, episodes, seeds):
    if dataset not in ("train", "val"):
        raise ValueError("Evolution is restricted to train/val; test is frozen evaluation only")
    if not episodes or not seeds or len(set(episodes)) != len(episodes) or len(set(seeds)) != len(seeds):
        raise ValueError("Use nonempty, unique episode and seed lists")
    if any(type(i) is not int or i < 0 for i in episodes + seeds):
        raise ValueError("Episodes/seeds must be nonnegative integers")

def summarize(records, expected=None):
    valid = [r for r in records if r.get("status") in ("success", "failure")]
    complete = len(valid) == len(records) and (expected is None or len(records) == expected) and bool(records)
    violations = sum(bool(r.get("diagnostic_feedback", {}).get("task_failed")) or
                     r.get("diagnostic_feedback", {}).get("failure_reason") == "fatal_action_constraint_violated" for r in valid)
    return {"schema_version": 2, "complete": complete, "episodes": len(records),
            "valid_episodes": len(valid), "errors": len(records) - len(valid),
            "successes": sum(bool(r.get("success")) for r in valid),
            "success_rate": sum(bool(r.get("success")) for r in valid) / len(valid) if valid else None,
            "violation_rate": violations / len(valid) if valid else None}

def compare(parent, candidate, protected_pairs=(), min_p_better=MIN_P_BETTER,
            gate_mode="bayesian", max_regression_rate=DEFAULT_MAX_REGRESSION_RATE):
    """Paired verdict on identical (episode, seed) keys.
    Supports gate_mode in ('bayesian', 'strict_zero', 'soft_margin', 'regression_guided_merge').
    In 'regression_guided_merge' (SOTA X-Harness default), any strictly positive net gain
    (len(gains) > len(regressions)) within max_regression_rate (default 20%) is promoted,
    while attaching structured counterfactual & branch-merge diagnostics for any regressed
    or newly solved episode-seed pairs."""
    if gate_mode not in VALID_GATE_MODES:
        raise ValueError(f"Unknown gate_mode: {gate_mode}; choose from {VALID_GATE_MODES}")
    def keyed(report):
        return {(r["episode_id"], r["policy_seed"]): r for r in report["records"]}
    if any(x.get("schema_version") != 2 or not x.get("metrics", {}).get("complete") for x in (parent, candidate)):
        return {"accepted": False, "reason": "incomplete_or_legacy_evaluation"}
    if parent.get("protocol") != candidate.get("protocol"):
        return {"accepted": False, "reason": "protocol_mismatch"}
    p, c = keyed(parent), keyed(candidate)
    if p.keys() != c.keys() or len(p) != len(parent["records"]) or len(c) != len(candidate["records"]):
        return {"accepted": False, "reason": "unpaired_evaluation"}
    gains = [list(k) for k in p if c[k]["success"] and not p[k]["success"]]
    regressions = [list(k) for k in p if p[k]["success"] and not c[k]["success"]]
    protected_regressions = [list(k) for k in sorted(set(map(tuple, protected_pairs)))
                             if k in c and not c[k]["success"]]
    probability = p_better(len(gains), len(regressions))
    better = candidate["metrics"]["success_rate"] > parent["metrics"]["success_rate"]
    regression_rate = (len(regressions) / len(p)) if p else 0.0
    if gate_mode == "strict_zero":
        preserved = not regressions and not protected_regressions
        accepted = better and preserved
        reason = ("protected_scene_regression" if not preserved else
                  ("paired_improvement" if better else "no_improvement"))
    elif gate_mode in ("soft_margin", "regression_guided_merge"):
        within_margin = regression_rate <= max_regression_rate + 1e-9
        accepted = better and within_margin
        if accepted:
            reason = ("paired_improvement_with_merge_guidance"
                      if (gate_mode == "regression_guided_merge" and regressions)
                      else "paired_improvement")
        elif not within_margin and gains and gate_mode == "regression_guided_merge":
            reason = "branch_merge_candidate"
        elif not better and gains and gate_mode == "regression_guided_merge":
            reason = "branch_merge_candidate"
        elif not within_margin:
            reason = "regression_exceeds_soft_margin"
        else:
            reason = "no_improvement"
    else:
        # Legacy 'bayesian' discordant-pair test (MIN_P_BETTER = 0.90)
        confident = probability >= min_p_better
        accepted = better and confident
        if not better:
            reason = "no_improvement"
        elif not confident:
            reason = "improvement_not_significant"
        else:
            reason = "paired_improvement"
    verdict = {"accepted": accepted, "reason": reason, "gate_mode": gate_mode,
               "p_better": probability, "min_p_better": min_p_better,
               "regression_rate": regression_rate, "max_regression_rate": max_regression_rate,
               "protected_regressions": protected_regressions,
               "gains": gains, "regressions": regressions,
               "parent_metrics": parent["metrics"], "candidate_metrics": candidate["metrics"]}
    if gate_mode == "regression_guided_merge":
        verdict["merge_guidance"] = build_merge_guidance(
            p, c, gains, regressions, protected_regressions, accepted
        )
    return verdict

def screen(parent, candidate, min_p_better=MIN_P_BETTER,
           gate_mode="bayesian", max_regression_rate=DEFAULT_MAX_REGRESSION_RATE):
    """Early rejection on part of the paired grid: stop when the parent is already better by the
    confidence a promotion needs. It never accepts; promotion still needs the complete compare()."""
    if any(x.get("schema_version") != 2 for x in (parent, candidate)) or not parent["metrics"]["complete"]:
        return {"accepted": False, "passed": False, "stage": "screen", "reason": "incomplete_or_legacy_evaluation"}
    p = {(r["episode_id"], r["policy_seed"]): r for r in parent["records"]}
    c = {(r["episode_id"], r["policy_seed"]): r for r in candidate["records"]}
    if not c or not c.keys() <= p.keys() or len(c) != len(candidate["records"]):
        return {"accepted": False, "passed": False, "stage": "screen", "reason": "unpaired_evaluation"}
    if not candidate["metrics"]["complete"]:
        # A crashed or invalid rollout also fails the complete comparison; spend no more on it.
        return {"accepted": False, "passed": False, "stage": "screen", "reason": "incomplete_or_legacy_evaluation",
                "candidate_metrics": candidate["metrics"]}
    gains = [list(k) for k in c if c[k]["success"] and not p[k]["success"]]
    regressions = [list(k) for k in c if p[k]["success"] and not c[k]["success"]]
    parent_better = p_better(len(regressions), len(gains))
    if gate_mode in ("soft_margin", "regression_guided_merge"):
        # Under soft_margin / regression_guided_merge, preserve any candidate with at least 1 gain
        # or whose screen regressions stay within the full-grid soft margin budget.
        max_allowed_regs = int(math.floor((max_regression_rate + 1e-9) * len(p)))
        passed = bool(gains) or (len(regressions) <= max_allowed_regs and parent_better < min_p_better)
    else:
        passed = parent_better < min_p_better
    return {"accepted": False, "passed": passed, "stage": "screen", "gate_mode": gate_mode,
            "reason": "screen_passed" if passed else "screen_regression",
            "p_better": p_better(len(gains), len(regressions)), "min_p_better": min_p_better,
            "screen_pairs": sorted(map(list, c)), "gains": gains, "regressions": regressions,
            "parent_metrics": summarize([p[k] for k in c], len(c)), "candidate_metrics": candidate["metrics"]}

class RolloutCache:
    """Completed rollouts shared across search runs. The key holds everything that shapes one
    rollout; the (episode, seed) grid and the acceptance rule belong to the comparison."""
    GRID_FIELDS = ("episodes", "seeds", "acceptance")

    def __init__(self, root):
        self.root = Path(root)

    def key(self, protocol, code_hash, runtime, episode, seed):
        fields = {k: v for k, v in protocol.items() if k not in self.GRID_FIELDS}
        return {"schema_version": 1, "runtime_hash": runtime, "code_hash": code_hash,
                "episode_id": episode, "policy_seed": seed, **fields}

    def _path(self, key):
        canonical = json.dumps(key, sort_keys=True, default=str)
        return self.root / (hashlib.sha256(canonical.encode()).hexdigest() + ".json")

    def get(self, key):
        path = self._path(key)
        if not path.is_file():
            return None
        entry = json.loads(path.read_text())
        if entry.get("key") != json.loads(json.dumps(key, default=str)):
            return None
        return {**entry["record"], "cached": True}

    def put(self, key, record):
        # Errors are not policy outcomes, and a record from other code must never be reused.
        if record.get("status") in ("success", "failure") and record.get("code_hash") == key["code_hash"]:
            atomic_json(self._path(key), {"key": key, "record": record})


class PairedEvaluator:
    def __init__(self, store, budget, runner, protocol, cache=None, pool=None):
        validate_protocol(protocol["dataset"], protocol["episodes"], protocol["seeds"])
        self.store, self.budget, self.runner, self.protocol = store, budget, runner, protocol
        self.cache = cache
        # rollout_pool.RolloutPool: run cache misses in parallel on Slurm workers.
        self.pool = pool
        if pool is not None:
            pool.check_protocol(protocol)

    def _runtime(self):
        current = runtime_hash()
        expected = self.store.manifest["config"].get("runtime_hash")
        if expected and current != expected:
            raise InfrastructureError("Harness source changed during evaluation")
        return current

    def misses(self, candidate_id):
        """Full-grid rollouts an evaluation would still run; cache hits cost no budget."""
        pairs = list(product(self.protocol["episodes"], self.protocol["seeds"]))
        if not self.cache:
            return len(pairs)
        meta, _, _ = self.store.candidate(candidate_id)
        runtime = self._runtime()
        return sum(self.cache.get(self.cache.key(self.protocol, meta["code_hash"], runtime, *pair)) is None
                   for pair in pairs)

    def _pooled(self, meta, path, pairs, report):
        """All cache misses at once on the pool; records keep the (episode, seed) grid order."""
        runtime = self._runtime()
        keys = {pair: self.cache.key(self.protocol, meta["code_hash"], runtime, *pair) for pair in pairs} if self.cache else {}
        cached = {pair: self.cache.get(key) for pair, key in keys.items()}
        misses = [pair for pair in pairs if cached.get(pair) is None]
        fresh, cancelled = {}, []
        if misses:
            self.budget.charge("rollouts", len(misses))
            fresh, cancelled = self.pool.run(
                self.protocol["task"], misses, module_path=path, code_hash=meta["code_hash"],
                max_subgoals=self.runner.max_subgoals, artifact_dir=self.runner.artifact_dir,
                video_dir=getattr(self.runner.env, "video_dir", None), save_frames=self.runner.save_frames,
                deadline=time.time() + self.budget.remaining_seconds(), check=self.budget.check)
            self.budget.refund("rollouts", len(cancelled))
        report["executor"] = {"rollout_pool": str(self.pool.root), "cancelled": [list(p) for p in cancelled]}
        records = []
        for pair in pairs:
            record = cached.get(pair)
            if record is not None:
                report["cache_hits"] += 1
            elif pair in fresh:
                record = fresh[pair]
                if record.get("code_hash") != meta["code_hash"]:
                    record.update(status="candidate_error", success=False, termination_reason="code_hash_mismatch")
                elif self.cache:
                    self.cache.put(keys[pair], record)
            else:
                continue  # Cancelled after an invalid rollout, like the sequential early stop.
            records.append(record)
        return records

    def evaluate(self, candidate_id, episodes=None, seeds=None):
        meta, _, path = self.store.candidate(candidate_id)
        selected = self.protocol["episodes"] if episodes is None else episodes
        if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(self.protocol["episodes"]):
            raise ValueError("Diagnostic rollouts may only use configured development episodes")
        selected_seeds = self.protocol["seeds"] if seeds is None else seeds
        if not selected_seeds or len(set(selected_seeds)) != len(selected_seeds) or not set(selected_seeds).issubset(self.protocol["seeds"]):
            raise ValueError("Diagnostic resets may only use configured policy seeds")
        validate_protocol(self.protocol["dataset"], selected, selected_seeds)
        self.runner.module_path = str(path)
        self.runner.knowledge_path = None
        self.runner.runtime_mode = "tracker"
        protocol = {**self.protocol, "episodes": selected, "seeds": selected_seeds}
        records = []
        report = {"schema_version": 2, "candidate_id": candidate_id, "code_hash": meta["code_hash"],
                  "protocol": protocol, "records": records, "cache_hits": 0}
        import uuid
        report_path = path.parent / ("evaluation_" + uuid.uuid4().hex + ".json")
        expected = len(selected) * len(selected_seeds)
        if self.pool is not None:
            records.extend(self._pooled(meta, path, list(product(selected, selected_seeds)), report))
            report["metrics"] = summarize(records, expected)
            atomic_json(report_path, report)
            self.store.candidate(candidate_id)  # Detect self-modifying code.
        else:
            for episode, seed in product(selected, selected_seeds):
                current_runtime = self._runtime()
                key = self.cache and self.cache.key(self.protocol, meta["code_hash"], current_runtime, episode, seed)
                record = self.cache.get(key) if self.cache else None
                if record is not None:
                    report["cache_hits"] += 1
                else:
                    self.budget.charge("rollouts")
                    record = self.runner.run_episode(self.protocol["task"], episode, policy_seed=seed)
                    if record.get("code_hash") != meta["code_hash"]:
                        record.update(status="candidate_error", success=False, termination_reason="code_hash_mismatch")
                    elif self.cache:
                        self.cache.put(key, record)
                records.append(record)
                report["metrics"] = summarize(records, expected)
                atomic_json(report_path, report)
                self.store.candidate(candidate_id)  # Detect self-modifying code.
                if record["status"] not in ("success", "failure"):
                    break
        report["path"] = str(report_path)
        self.store.record({"event": "evaluation", "candidate_id": candidate_id, "parent": meta["parent"],
                           "hypothesis": meta["hypothesis"], "report": report,
                           "policy": self.protocol.get("policy"), "usage": dict(self.store.manifest["usage"])})
        return report

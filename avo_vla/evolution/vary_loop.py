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

"""Autonomous variation with immutable candidates and a fixed acceptance evaluator."""
import json
import os
import random
import re
import signal
import subprocess
import sys
import uuid
import time
from pathlib import Path

from avo_vla.agent.experiment_client import ToolCall
from avo_vla.evolution.code_verifier import CodeVerifier
from avo_vla.evolution.evaluation import (
    DEFAULT_MAX_REGRESSION_RATE, MIN_P_BETTER, VALID_GATE_MODES, PairedEvaluator,
    RolloutCache, compare, screen, validate_protocol,
)
from avo_vla.evolution.experiment_store import (
    BudgetExceeded, ExperimentBudget, ExperimentStore, atomic_json, runtime_hash, source_hash,
    source_tree_hash,
)
from avo_vla.harness.contracts import InfrastructureError, RecoverableInfrastructureError
from avo_vla.harness.runner import AVOHarnessRunner
from avo_vla.evolution.ledger import evaluation_ledger, unlisted_numbers
from avo_vla.evolution.packages import CandidateWorkspace, read_package, module_hash
from avo_vla.knowledge.skill_library import SkillLibrary
from avo_vla.tools.demonstrations import DemonstrationCatalog

TOOLS = {
    "read_candidate": {"candidate_id": "ID (default best)"},
    "search_experiments": {"query": "words to match", "limit": "1..50"},
    "inspect_component": {"candidate_id": "ID; run AST and bounded contract checks only"},
    "submit_candidate": {"code": "complete Python module", "hypothesis": "falsifiable claim", "change": "minimal change description"},
    "evaluate_candidate": {"candidate_id": "ID", "episodes": "optional subset of configured development IDs", "policy_seeds": "optional subset of configured reset seeds"},
    "compare_candidate": {"candidate_id": "ID; fresh paired full evaluation and possible promotion. With protocol acceptance.screen_seeds it first runs those seeds on every episode and stops, rejected, when the parent is already better there with the promotion confidence"},
    "read_trace": {"candidate_id": "ID", "episode_id": "integer", "policy_seed": "integer", "step_index": "optional 1-based subgoal index"},
    "list_files": {},
    "read_reference": {"path": "base_tracker.py, policy_adapter.py, state_machine.py or contracts.py; trusted read-only interfaces"},
    "read_file": {"path": "workspace relative file"},
    "write_file": {"path": "workspace relative file", "content": "complete text"},
    "checkout_candidate": {"candidate_id": "restore a candidate to the working branch"},
    "freeze_workspace": {"hypothesis": "falsifiable claim", "change": "change description", "entrypoint": "tracker.py"},
    "run_diagnostic": {"candidate_id": "frozen candidate", "path": "tests/test_*.py; no-argument test_* functions"},
    "score_offline": {"candidate_id": "verified candidate", "episodes": "train demonstration episodes, e.g. \"0-19\" (default)",
                      "phases": "optional first-chunk lengths shifting chunk boundaries, e.g. \"0,4,8\" (default \"0\"; at most 4; episodes x phases at most 50)"},
    "list_demonstrations": {},
    "read_demonstration": {"dataset_id": "integer", "episode": "integer", "steps": "optional 1..8 timestep IDs"},
    "read_session": {"start": "message index", "limit": "1..8"},
    "write_notebook": {"content": "hypotheses, observations, evidence references and next experiments"},
    "search_skills": {"query": "applicability keywords"},
    "load_skill": {"skill_id": "immutable ID; returns files without overwriting workspace"},
    "publish_skill": {"candidate_id": "accepted candidate with SKILL.md and tests", "description": "summary", "applicability": "conditions", "limitations": "failure conditions"},
    "complete_skill": {"candidate_id": "accepted candidate ID", "documentation": "Agent-authored SKILL.md text with evidence, applicability and limits", "tests": "object mapping tests/test_*.py to executable Python tests; runtime code cannot change", "description": "learned mechanism", "applicability": "when reusable", "limitations": "known failure cases"},
    "finish": {"reason": "evidence-backed reason to stop; untested search is not a success"},
}
MAX_TOOL_CALLS = 8
# Their results restate material the agent can read again; searching them nests each search
# result inside the next (a pilot's second search returned the first's 58k chars).
REREADABLE = {"read_candidate", "search_experiments", "read_trace", "list_files", "read_reference", "read_file",
              "list_demonstrations", "read_demonstration", "read_session", "search_skills", "load_skill"}
OFFLINE_MAX_REPLAYS, OFFLINE_SECONDS = 50, 900  # An isolated replay takes ~9 s on BinFill.
# A search once returned 4.8M chars of evaluation records with every step, which put the next
# request past the model's 1M-token input limit and ended the run. The agent sees bounded
# results; full records stay on disk and read_trace reads one trajectory.
MAX_RESULT_CHARS = 200_000
MAX_TURN_RESULT_CHARS = 400_000
SEARCH_RECORD_FIELDS = ("episode_id", "policy_seed", "success", "termination_reason", "total_steps")


def canonical_call(call):
    """Undo native function-call artifacts seen in pilots: "avo_vla:read_demonstration",
    "read_session,args:" and quoted argument keys such as '"episode"'."""
    name, args = call.name, call.args
    if isinstance(name, str) and name not in TOOLS:
        match = re.match(r"[\w.:]+", name.strip())
        short = match.group(0).replace(".", ":").rsplit(":", 1)[-1] if match else name
        if short in TOOLS:
            name = short
    if isinstance(args, dict):
        unquoted = {k[1:-1] if isinstance(k, str) and len(k) >= 2 and k[0] == k[-1] and k[0] in "\"'" else k: v
                    for k, v in args.items()}
        if len(unquoted) == len(args):  # never merge a quoted key into an unquoted one
            args = unquoted
    return ToolCall(name, args)

INTRO = (
    "You are the autonomous coding researcher optimizing a general VLA harness. "
    'Return one JSON object: {"tool_calls":[{"name":"TOOL_NAME","args":{"ARG_NAME":"VALUE"}}, ...]}. '
    f"Up to {MAX_TOOL_CALLS} calls run in order in one turn; the turn stops at the first error or failed check, and later calls are reported as skipped. "
    'Candidate IDs created in this turn are not known yet; candidate_id "working" names the working parent, which submit_candidate and freeze_workspace update. '
    "Infrastructure failures are not evidence against a candidate; inspect their diagnostics and retry the same experiment when appropriate. "
    "Your job is to investigate demonstrations and real failures, write and test executable knowledge, "
    "revise unsuccessful attempts, and publish reusable skills with evidence. No task-specific tactic is supplied. "
    "Choose your own experiments and small development subsets; reserve budget for full paired comparison. "
    "Work in multiple files with relative imports. Entry tracker.py defines WorkingMemoryTracker: "
    "set_task(task_goal, initial_obs=None, vision_tool=None), get_action()->ExecutionAction, "
    "update_step(step_idx, subgoal, outcome, current_obs=None, vision_tool=None), get_context_summary()->str. "
    "Use read_candidate for a working example. ExecutionAction is from avo_vla.modules.base_tracker. "
    "get_action can use memory to choose step_budget, verification_criterion, policy_prompt and history_stride. "
    "policy_prompt and history_stride!=1 require allow_input_experiments; they are empirical experiments, "
    "not claims about training support. Original full goal and stride=1 remain the default. "
    "Unsupported text coordinates are forbidden at the Policy boundary; internal spatial tracking is legal. "
    "Internal imports: typing, dataclasses, collections, math, re, enum, numpy; package modules use relative imports. "
    "No environment secrets, filesystem/network/process access in runtime code; evaluator and budgets are fixed. "
    "Diagnostics are package tests/*.py files with no-argument test_* functions and assertions. "
    "score_offline, when available, replays expert train demonstrations open-loop through your tracker and compares each subgoal with the expert's grounded label: "
    "it measures perception and switch timing in minutes without rollouts, but cannot show recovery, so paired rollouts still decide acceptance. "
    "A frozen candidate can fail and be revised; the working branch is independent of the accepted best. "
    "Preserve discoveries and failed hypotheses in write_notebook; success counts belong to the generated evaluation ledger, not to your notes. "
    "Consult read_session for archived evidence. "
    "After a paired improvement, finish the complete_skill phase: provide your SKILL.md and executable tests for the frozen accepted runtime. The harness registers the skill automatically after checks; no rollout is needed for these separate attachments. "
    "A verified reusable skill needs Agent-authored SKILL.md, tests, and an accepted complete paired evaluation; "
    "use publish_skill. Document applicability and limitations honestly. Do not infer success from intentions. "
    "Premature finish may be rejected while budget remains; use failure feedback to investigate another hypothesis. finish with no evaluated modification is classified not_explored. Tools operate on development data only."
)

VALID_EVOLVE_VARIANTS = ("avo_unprivileged", "rpg_symbolic", "avo_rpg_vla")
EVOLVE_VARIANT_SPECS = {
    "avo_unprivileged": {
        "name": "AVO-Unprivileged@N",
        "privileged_counterfactual": False,
        "allow_vla_tool": True,
        "evolve_system_prompt": False,
        "default_gate_mode": "regression_guided_merge",
        "description": "Unprivileged rollout trace + expert demo diagnosis; evolves state-machine & skills with VLA-as-Tool.",
    },
    "rpg_symbolic": {
        "name": "RPG-Symbolic@N (arXiv:2610.02204)",
        "privileged_counterfactual": True,
        "allow_vla_tool": False,
        "evolve_system_prompt": True,
        "default_gate_mode": "soft_margin",
        "description": "Asymmetric Runtime-vs-Privileged counterfactual diagnosis + Video Analyzer + Prompt & Symbolic Skill co-evolution (no VLA tool).",
    },
    "avo_rpg_vla": {
        "name": "AVO-RPG-VLA@N (SOTA X-Harness)",
        "privileged_counterfactual": True,
        "allow_vla_tool": True,
        "evolve_system_prompt": True,
        "default_gate_mode": "regression_guided_merge",
        "description": "SOTA X-Harness: Asymmetric counterfactual diagnosis + Prompt & Skill co-evolution + VLA-as-Tool + 20Hz Guards + Regression-Guided Branch Merge gate.",
    },
}

class AVOVariationLoop:
    def __init__(self, frontier_client=None, vlm_judge=None, env_tool=None,
                 target_task="ButtonUnmaskSwap", eval_episodes=8, max_generations=3,
                 max_subgoals=1200, module_path=None, enable_vision=False, *,
                 run_dir=None, resume=False, policy_seeds=None, max_rollouts=256,
                 max_model_calls=200, wall_seconds=21600, strategy="agent", oracle=False,
                 demonstration_manifest=None, skill_library=None, require_demonstrations=False,
                 cold_start=False, cross_task_only=False, defer_baseline=False, early_finish_retries=0,
                 min_p_better=MIN_P_BETTER, rollout_cache=None, offline_h5_dir=None,
                 rollout_pool=None, screen_gate=True, gate_mode=None,
                 max_regression_rate=DEFAULT_MAX_REGRESSION_RATE, evolve_variant=None):
        if env_tool is None:
            raise ValueError("Evolution needs an explicit environment adapter")
        if strategy not in ("agent", "repair", "simple"):
            raise ValueError("Unknown exploration strategy")
        if strategy != "simple" and frontier_client is None:
            raise ValueError("Agent/repair exploration needs a frontier client")
        if max_generations < 1:
            raise ValueError("max_generations must be positive")
        if evolve_variant is not None and evolve_variant not in VALID_EVOLVE_VARIANTS:
            raise ValueError(f"Unknown evolve_variant: {evolve_variant}; choose from {VALID_EVOLVE_VARIANTS}")
        self.evolve_variant = evolve_variant
        self.variant_spec = EVOLVE_VARIANT_SPECS.get(evolve_variant)
        resolved_gate = gate_mode or (self.variant_spec["default_gate_mode"] if self.variant_spec else "bayesian")
        if resolved_gate not in VALID_GATE_MODES:
            raise ValueError(f"Unknown gate_mode: {resolved_gate}; choose from {VALID_GATE_MODES}")
        self.gate_mode = resolved_gate
        self._explicit_gate = gate_mode is not None or evolve_variant is not None
        self.max_regression_rate = float(max_regression_rate)
        self.client, self.vlm_judge, self.env = frontier_client, vlm_judge, env_tool
        self.target_task, self.eval_episodes = target_task, eval_episodes
        self.max_generations, self.max_subgoals = max_generations, max_subgoals
        self.seed_path = Path(module_path) if module_path and str(module_path).lower() != "none" else Path(__file__).resolve().parents[1] / "modules/native_tracker.py"
        self.module_path = str(self.seed_path)
        self.run_dir = Path(run_dir or Path("runs/evolution") / uuid.uuid4().hex)
        self.resume = resume
        self.seeds = policy_seeds or [7, 17, 27]
        self.min_p_better = min_p_better
        # A screen saves rollouts only when the full grid can reuse its rollouts from the cache.
        self.screen_seeds = self.seeds[:1] if screen_gate and rollout_cache and len(self.seeds) > 1 else None
        self.rollout_cache = str(Path(rollout_cache).resolve()) if rollout_cache else None
        self.offline_h5_dir = str(Path(offline_h5_dir).resolve()) if offline_h5_dir else None
        # Rollouts run on Slurm workers; the pool identity, not this path, shapes them.
        self.rollout_pool = str(Path(rollout_pool).resolve()) if rollout_pool else None
        if self.offline_h5_dir and "test" in Path(self.offline_h5_dir).parts:
            raise ValueError("Offline scoring reads train demonstrations only")
        self.limits = {"rollouts": max_rollouts, "model_calls": max_model_calls, "wall_seconds": wall_seconds}
        self.strategy, self.oracle = strategy, oracle
        self.defer_baseline = bool(defer_baseline and strategy != "simple")
        if not 0 <= early_finish_retries <= 8:
            raise ValueError("early_finish_retries must be between 0 and 8")
        self.early_finish_retries = early_finish_retries
        self.enable_vision = enable_vision
        self.pending_images = []
        self.store = None
        self.demonstrations = DemonstrationCatalog(demonstration_manifest, target_task) if demonstration_manifest else None
        if require_demonstrations and self.demonstrations is None:
            raise ValueError("Expert demonstrations are required; configure --demonstration_manifest before exploration")
        self.library = SkillLibrary(skill_library or self.run_dir.parent / "skills")
        snapshot_path = self.run_dir / "knowledge_snapshot.json"
        if cold_start and not snapshot_path.exists():
            atomic_json(snapshot_path, [])
        self.snapshot = self.library.snapshot(snapshot_path)
        if cross_task_only:
            self.snapshot = [x for x in self.snapshot if x.get("protocol", {}).get("task") != target_task]
        self.workspace = CandidateWorkspace(self.run_dir / "workspace")
        self.notebook_path = self.run_dir / "notebook.md"

    def _preflight(self, candidate_id):
        meta, code, entry = self.store.candidate(candidate_id)
        valid, error = CodeVerifier.verify_package(entry, self.env.adapter.describe(),
            timeout=min(15, self.budget.remaining_seconds()), task_goals=self._contract_goals())
        self.store.annotate(candidate_id, status="verified" if valid else "invalid", preflight_error=error)
        self.store.record({"event": "preflight", "candidate_id": candidate_id,
                          "parent": meta["parent"], "hypothesis": meta["hypothesis"],
                          "valid": valid, "error": error})
        return {"candidate_id": candidate_id, "valid": valid, "error": error}

    def _contract_goals(self):
        baseline = self.store.manifest.get("baseline")
        if baseline:
            meta, _, _ = self.store.candidate(baseline)
            if meta.get("evaluation") or meta.get("diagnostic_evaluation"):
                report = json.loads(Path(meta.get("evaluation") or meta["diagnostic_evaluation"]).read_text())
                return list(dict.fromkeys(r["task_goal"] for r in report["records"]))
        return None

    def _ensure_verified(self, candidate_id):
        meta, _, _ = self.store.candidate(candidate_id)
        if meta.get("status") not in ("verified", "accepted", "baseline", "rejected"):
            raise ValueError("Candidate must pass preflight before any rollout")

    def _compare(self, candidate_id):
        self._ensure_verified(candidate_id)
        if self.strategy != "simple":
            self.budget.ensure_available("model_calls", min(12, max(1, self.limits["model_calls"] // 4)))
        parent_id = self.store.manifest["best"]
        meta, _, _ = self.store.candidate(candidate_id)
        if candidate_id == parent_id:
            raise ValueError("Compare a modified candidate against the best, not the best with itself")
        # Reserve the whole comparison up front, so the budget never ends one halfway.
        self.budget.ensure_available("rollouts", self.evaluator.misses(parent_id) + self.evaluator.misses(candidate_id))
        parent = self.evaluator.evaluate(parent_id)
        if not parent["metrics"]["complete"]:
            if any(r["status"] == "infrastructure_error" for r in parent["records"]):
                raise RecoverableInfrastructureError("Parent evaluation infrastructure failure; evidence: " + parent["path"])
            raise ValueError("Parent evaluation incomplete; inspect evidence: " + parent["path"])
        self.store.annotate(parent_id, evaluation=parent["path"])
        self._protect_successes(parent)
        screen_seeds = self.protocol["acceptance"].get("screen_seeds")
        if screen_seeds:
            # The screen rollouts land in the rollout cache, so the full grid below reruns none of them.
            early = self.evaluator.evaluate(candidate_id, seeds=screen_seeds)
            if any(r["status"] == "infrastructure_error" for r in early["records"]):
                self.store.annotate(candidate_id, diagnostic_evaluation=early["path"])
                raise RecoverableInfrastructureError("Candidate infrastructure failure; no rejection or promotion; evidence: " + early["path"])
            gate = screen(parent, early, self.min_p_better, gate_mode=self.gate_mode,
                          max_regression_rate=self.max_regression_rate)
            if not gate["passed"]:
                self.store.record({"event": "comparison", "candidate_id": candidate_id, "parent": parent_id,
                                  "hypothesis": meta["hypothesis"], "change": meta["change"],
                                  "comparison_parent": parent_id, "verdict": gate, "parent_report": parent["path"], "candidate_report": early["path"]})
                self.store.annotate(candidate_id, status="rejected", diagnostic_evaluation=early["path"], verdict=gate)
                return gate
        candidate = self.evaluator.evaluate(candidate_id)
        verdict = compare(parent, candidate, self.store.manifest.get("protected_pairs", []),
                          self.min_p_better, gate_mode=self.gate_mode,
                          max_regression_rate=self.max_regression_rate)
        if screen_seeds:
            verdict["screen"] = {k: gate[k] for k in ("p_better", "gains", "regressions")}
        # Both reports, including gains/regressions, remain bound to their exact source.
        self.store.record({"event": "comparison", "candidate_id": candidate_id, "parent": parent_id,
                          "hypothesis": meta["hypothesis"], "change": meta["change"],
                          "comparison_parent": parent_id, "verdict": verdict, "parent_report": parent["path"], "candidate_report": candidate["path"]})
        if any(r["status"] == "infrastructure_error" for r in candidate["records"]):
            self.store.annotate(candidate_id, diagnostic_evaluation=candidate["path"])
            raise RecoverableInfrastructureError("Candidate infrastructure failure; no rejection or promotion; evidence: " + candidate["path"])
        self.store.annotate(candidate_id, status="accepted" if verdict["accepted"] else "rejected",
                            evaluation=candidate["path"], verdict=verdict)
        guidance = verdict.get("merge_guidance")
        if guidance and guidance.get("branch_merge_candidate"):
            branches = self.store.manifest.setdefault("merge_branches", [])
            branches.append({"candidate_id": candidate_id, "parent_id": parent_id,
                             "accepted": verdict["accepted"], "gains": verdict["gains"],
                             "regressions": verdict["regressions"], "action": guidance["action"]})
            self.store.manifest["pending_merge_guidance"] = {
                "candidate_id": candidate_id, "parent_id": parent_id, **guidance
            }
            self.store.save()
        elif verdict["accepted"] and not verdict["regressions"]:
            self.store.manifest["pending_merge_guidance"] = None
            self.store.save()
        if verdict["accepted"]:
            self.store.manifest.update(accepted=candidate_id, best=candidate_id)
            self.store.save()
            self.store.publish()
            self._protect_successes(candidate)
            self.store.manifest["pending_skill"] = candidate_id
            self.store.save()
            verdict["skill_completion"] = self._auto_publish_skill(candidate_id)
        return verdict

    def _protect_successes(self, report):
        if report['metrics']['complete']:
            pairs = set(map(tuple, self.store.manifest.get('protected_pairs', [])))
            pairs.update((r['episode_id'], r['policy_seed']) for r in report['records'] if r['success'])
            self.store.manifest['protected_pairs'] = [list(p) for p in sorted(pairs)]
            self.store.save()

    def _auto_publish_skill(self, candidate_id):
        meta, _, entry = self.store.candidate(candidate_id)
        files, _, _ = read_package(entry)
        try:
            if 'SKILL.md' not in files or not any(p.startswith('tests/') and p.endswith('.py') for p in files):
                raise ValueError('Write documentation and executable tests through complete_skill')
            result = self.library.publish(self.store, candidate_id,
                meta.get('hypothesis') or 'Agent-evaluated improvement',
                'See Agent-authored SKILL.md for applicability',
                'Validated on the recorded development protocol; cross-task transfer remains unvalidated')
        except (ValueError, OSError) as exc:
            pending = {'candidate_id': candidate_id, 'required': True, 'tool': 'complete_skill',
                       'error': str(exc), 'message': 'Complete Agent-authored documentation and tests before finishing or starting another rollout. The evaluated runtime is retained unchanged.'}
            self.store.record({'event': 'skill_completion_pending', **pending})
            return pending
        self.store.manifest['pending_skill'] = None
        self.store.save()
        return {'required': False, 'skill_id': result['skill_id']}

    def _score_offline(self, candidate_id, episodes, phases):
        """Open-loop replay of train demonstrations in a child process; the report stays with the candidate."""
        if not self.offline_h5_dir:
            raise ValueError("Offline scoring is unavailable: no expert H5 directory configured")
        self._ensure_verified(candidate_id)
        from avo_vla.evolution.offline_scorer import parse_episodes
        spec = lambda v: ",".join(map(str, v)) if isinstance(v, list) else str(v)
        ids, offsets = parse_episodes(spec(episodes)), [int(x) for x in spec(phases).split(",")]
        if not 1 <= len(offsets) <= 4 or not 1 <= len(ids) * len(offsets) <= OFFLINE_MAX_REPLAYS or min(ids + offsets) < 0:
            raise ValueError(f"score_offline takes 1..4 non-negative phases and at most {OFFLINE_MAX_REPLAYS} replays (episodes x phases)")
        _, _, entry = self.store.candidate(candidate_id)
        out = self.store.root / "candidates" / candidate_id / f"offline_{time.time_ns()}.json"
        project = Path(__file__).resolve().parents[2]
        timeout = min(OFFLINE_SECONDS, self.budget.remaining_seconds())
        command = [sys.executable, "-m", "avo_vla.evolution.offline_scorer", "--module", str(entry),
                   "--task", self.protocol["task"], "--h5_dir", self.offline_h5_dir, "--episodes", spec(ids),
                   "--phases", spec(offsets), "--isolate", "--out", str(out)]
        # Own process group, so a timeout also stops the scorer's candidate worker.
        scorer = subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True, env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(project),
                                         "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        try:
            _, stderr = scorer.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(scorer.pid, signal.SIGKILL)
            scorer.communicate()
            raise ValueError(f"Offline scoring exceeded {timeout:.0f}s; score fewer episodes or phases") from None
        if scorer.returncode != 0 or not out.exists():
            raise ValueError("Offline scorer failed: " + stderr[-1500:])
        report = json.loads(out.read_text())
        self.store.record({"event": "offline_score", "candidate_id": candidate_id, "path": str(out), "summary": report["summary"]})
        return {"candidate_id": candidate_id, "summary": report["summary"], "first_mismatches": report["first_mismatches"],
                "scope": "Open-loop replay of expert train demonstrations: ranks perception and switch timing only; the trajectory never reacts to your subgoals."}

    def _search(self, query="", limit=10):
        # This experiment protocol deliberately excludes live or historical sibling runs.
        hits = self.store.search(query, int(limit), skip_tools=REREADABLE)
        shown, size = [], 1000  # Room for the wrapper below, so the prompt bound never cuts a search.
        for hit in hits:
            item = self._feedback_view(hit, brief=True)
            size += len(json.dumps(item, default=str)) + 2
            if shown and size > MAX_RESULT_CHARS:
                break
            shown.append(item)
        if len(shown) == len(hits):
            return shown
        return {"results": shown, "omitted": len(hits) - len(shown),
                "note": f"Later matches exceeded {MAX_RESULT_CHARS} characters; use more specific query words or a lower limit."}

    def _tool(self, name, args):
        self.budget.check()
        if not isinstance(name, str) or name not in TOOLS:
            raise ValueError("Unknown tool name; choose a documented tool")
        if not isinstance(args, dict):
            raise ValueError("Tool args must be a JSON object")
        required = {
            "submit_candidate": ("code", "hypothesis", "change"),
            "read_reference": ("path",), "read_file": ("path",),
            "write_file": ("path", "content"), "read_trace": ("episode_id", "policy_seed"),
            "freeze_workspace": ("hypothesis", "change"), "run_diagnostic": ("path",),
            "read_demonstration": ("dataset_id", "episode"), "load_skill": ("skill_id",),
            "write_notebook": ("content",),
            "publish_skill": ("description", "applicability", "limitations"),
            "complete_skill": ("documentation", "tests", "description", "applicability", "limitations"),
        }
        missing = [key for key in required.get(name, ()) if key not in args]
        if missing:
            raise ValueError(f"{name} missing required arguments: {', '.join(missing)}. "
                             + 'Use {"tool_call":{"name":"' + name + '","args":{...}}}. '
                             + "Argument descriptions: " + json.dumps(TOOLS[name]))
        candidate_id = args.get("candidate_id", self.store.manifest["best"])
        if candidate_id == "working":
            candidate_id = self.store.manifest.get("working_parent") or self.store.manifest["best"]
        if self.store.manifest.get("pending_skill") and name in {"evaluate_candidate", "compare_candidate"}:
            raise ValueError("An accepted improvement needs skill completion first. Use complete_skill with documentation and tests; no further rollout is needed for documentation-only completion.")
        if name == "read_candidate":
            meta, code, entry = self.store.candidate(candidate_id)
            files, main, _ = read_package(entry)
            return {"metadata": meta, "code": code, "files": files, "entrypoint": main}
        if name == "search_experiments":
            return self._search(args.get("query", ""), args.get("limit", 10))
        if name == "inspect_component":
            # Do not overwrite accepted status during repeated offline checks.
            meta, code, entry = self.store.candidate(candidate_id)
            valid, error = CodeVerifier.verify_package(entry, self.env.adapter.describe(),
                timeout=min(15, self.budget.remaining_seconds()), task_goals=self._contract_goals())
            return {"valid": valid, "error": error, "candidate_id": candidate_id}
        if name == "submit_candidate":
            if not args.get("hypothesis") or not args.get("change"):
                raise ValueError("Provide hypothesis and change")
            new_id = self.store.add_candidate(args["code"], self.store.manifest.get("working_parent") or self.store.manifest["best"], args["hypothesis"], args["change"])
            self.store.manifest["working_parent"] = new_id
            self.store.save()
            return self._preflight(new_id)
        if name == "evaluate_candidate":
            self._ensure_verified(candidate_id)
            if args.get("policy_seeds") is not None:
                report = self.evaluator.evaluate(candidate_id, args.get("episodes"), seeds=args["policy_seeds"])
            else:
                report = self.evaluator.evaluate(candidate_id, args.get("episodes"))
            self.store.annotate(candidate_id, diagnostic_evaluation=report["path"])
            if candidate_id == self.store.manifest["baseline"] and report["protocol"] == self.protocol and report["metrics"]["complete"]:
                self.store.annotate(candidate_id, evaluation=report["path"])
            if any(r["status"] == "infrastructure_error" for r in report["records"]):
                raise RecoverableInfrastructureError("Diagnostic infrastructure failure; candidate has no valid score; evidence: " + report["path"])
            return report
        if name == "compare_candidate":
            return self._compare(candidate_id)
        if name == "read_trace":
            _, _, path = self.store.candidate(candidate_id)
            reports = sorted(path.parent.glob("evaluation_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            for report_path in reports:
                report = json.loads(report_path.read_text())
                for record in report["records"]:
                    if record["episode_id"] == args["episode_id"] and record["policy_seed"] == args["policy_seed"]:
                        history = record["history"]
                        index = args.get("step_index", len(history))
                        if not 1 <= index <= len(history):
                            return record
                        step = history[index - 1]
                        import numpy as np
                        images = [step.get("pre_front"), *(step.get("sampled_frames") or []), step.get("post_front"), step.get("post_wrist")]
                        for image in images:
                            if image:
                                image_path = Path(image).resolve()
                                if not image_path.is_relative_to(self.store.root):
                                    raise ValueError("Trace image outside run")
                                self.pending_images.append(np.load(image_path, allow_pickle=False))
                        return {"candidate_id": candidate_id, "code_hash": record["code_hash"],
                                "task_goal": record["task_goal"], "status": record["status"],
                                "step": step, "diagnostics": record["diagnostic_feedback"]}
            raise ValueError("No matching development trace")
        if name == "read_reference":
            root = Path(__file__).resolve().parents[1]
            sources = {"base_tracker.py": root / "modules/base_tracker.py", "policy_adapter.py": root / "harness/policy_adapter.py",
                       "state_machine.py": root / "modules/state_machine.py", "contracts.py": root / "harness/contracts.py"}
            if args["path"] not in sources:
                raise ValueError("Reference is outside the public runtime interface catalog")
            return {"path": args["path"], "code": sources[args["path"]].read_text()}
        if name == "list_files":
            return {"files": sorted(self.workspace.files()), "working_parent": self.store.manifest.get("working_parent")}
        if name == "read_file":
            return {"path": args["path"], "content": self.workspace.files()[args["path"]]}
        if name == "write_file":
            return self.workspace.write(args["path"], args["content"])
        if name == "checkout_candidate":
            _, _, entry = self.store.candidate(candidate_id)
            files, main, _ = read_package(entry)
            self.workspace.checkout(files)
            self.store.manifest["working_parent"] = candidate_id
            self.store.save()
            return {"files": sorted(files), "entrypoint": main}
        if name == "freeze_workspace":
            if not args.get("hypothesis") or not args.get("change"):
                raise ValueError("Supply a hypothesis and change description")
            new_id = self.store.add_package(self.workspace.files(),
                self.store.manifest.get("working_parent") or self.store.manifest["best"],
                args["hypothesis"], args["change"], args.get("entrypoint", "tracker.py"))
            self.store.manifest["working_parent"] = new_id
            self.store.save()
            return self._preflight(new_id)
        if name == "run_diagnostic":
            _, _, entry = self.store.candidate(candidate_id)
            valid, error = CodeVerifier.verify_package(entry, self.env.adapter.describe(),
                timeout=min(15, self.budget.remaining_seconds()), diagnostic=args["path"])
            result = {"candidate_id": candidate_id, "valid": valid, "details": error}
            self.store.record({"event": "diagnostic", **result})
            return result
        if name == "score_offline":
            return self._score_offline(candidate_id, args.get("episodes", "0-19"), args.get("phases", "0"))
        if name == "list_demonstrations":
            return self.demonstrations.list() if self.demonstrations else {"unavailable": "No expert dataset configured"}
        if name == "read_demonstration":
            if not self.demonstrations:
                raise ValueError("No expert dataset configured; cannot invent demonstrations")
            steps = args.get("steps")
            if steps is not None and not (isinstance(steps, list) and all(type(s) is int for s in steps)):
                raise ValueError("steps must be a list of 1..8 integer timestep IDs, e.g. [0, 40, 80]")
            try:
                result, images = self.demonstrations.read(args["dataset_id"], args["episode"], steps)
            except ValueError as exc:
                if steps is None or "existing demonstration timesteps" not in str(exc):
                    raise
                # Episodes differ in length; name this one's steps instead of letting the agent guess again.
                available = self.demonstrations.read(args["dataset_id"], args["episode"])[0]["available_steps"]
                missing = [s for s in steps if s not in available]
                raise ValueError(f"{exc}. Episode {args['episode']} has {len(available)} timesteps, "
                                 f"{available[0]}..{available[-1]}; not present: {missing[:8]}") from None
            self.pending_images.extend(images)
            self.store.record({"event": "demonstration_read", "dataset_id": args["dataset_id"], "episode": args["episode"], "provenance": result["provenance"]})
            return result
        if name == "read_session":
            path = self.run_dir / "conversation.json"
            history = json.loads(path.read_text()) if path.exists() else []
            start, limit = max(0, int(args.get("start", 0))), max(1, min(8, int(args.get("limit", 4))))
            selected = history[start:start + limit]
            import numpy as np
            for message in selected:
                for image_path in message.get("images", [])[:2]:
                    if Path(image_path).resolve().is_relative_to(self.run_dir.resolve()):
                        self.pending_images.append(np.load(image_path, allow_pickle=False))
            return {"total": len(history), "messages": selected}
        if name == "write_notebook":
            text = args["content"]
            if not isinstance(text, str) or len(text) > 32000:
                raise ValueError("Notebook must be text up to 32000 characters")
            # Keep revisions as evidence; current notebook is convenience context.
            self.store.record({"event": "notebook", "content": text})
            self.notebook_path.write_text(text)
            unlisted = unlisted_numbers(text, evaluation_ledger(self.store.root, max_lines=10**6))
            if unlisted:
                return {"saved": True, "numbers_not_in_ledger": unlisted,
                        "warning": "These figures do not appear in the evaluation ledger. If they are success counts or rates, cite the ledger entry instead of restating them."}
            return {"saved": True}
        if name == "search_skills":
            return self.library.search(self.snapshot, args.get("query", ""))
        if name == "load_skill":
            meta, files, main = self.library.load(self.snapshot, args["skill_id"])
            self.store.record({"event": "skill_loaded", "skill_id": args["skill_id"]})
            return {"metadata": meta, "files": files, "entrypoint": main}
        if name in {"publish_skill", "complete_skill"}:
            if name == "complete_skill":
                result = self.library.publish(self.store, candidate_id, args["description"], args["applicability"], args["limitations"],
                                              documentation=args["documentation"], tests=args["tests"])
            else:
                result = self.library.publish(self.store, candidate_id, args["description"], args["applicability"], args["limitations"])
            if self.store.manifest.get("pending_skill") == candidate_id:
                self.store.manifest["pending_skill"] = None
                self.store.save()
            return result
        if name == "finish":
            if self.store.manifest.get("pending_skill"):
                return {"finished": False, "phase": "skill_completion", "candidate_id": self.store.manifest["pending_skill"],
                        "error": "Improvement is saved, but reusable knowledge is not complete. Call complete_skill with your documentation and tests. Do not change the accepted runtime or rerun evaluation merely to add documentation."}
            # Durable progress is incremented by the dispatcher, not inferred from a truncated result view.
            progress = self.store.manifest["search_progress"]
            evaluated = progress.get("candidate_evaluations", 0)
            comparisons = progress.get("comparisons", 0)
            accepted, at_ceiling = self.store.manifest.get("accepted"), self._best_at_ceiling()
            if not accepted and at_ceiling:
                return {"finished": True, "search_status": "at_ceiling", "reason": args.get("reason", "The best succeeded on every configured episode and seed")}
            # An accepted improvement below the ceiling is a new starting point, not a stopping point.
            if self.early_finish_retries and not at_ceiling:
                remaining = self.budget.remaining()
                if remaining["model_calls"] >= 4 and remaining["rollouts"] >= 1 and remaining["wall_seconds"] >= 60:
                    evidence = [evaluated, comparisons]
                    recovery = progress.setdefault("early_finish_recovery", {"evidence": evidence, "attempts": 0})
                    if recovery["evidence"] != evidence:
                        recovery.update(evidence=evidence, attempts=0)
                    if recovery["attempts"] < self.early_finish_retries:
                        recovery["attempts"] += 1
                        # A second premature stop may be a search-model failure, not a task limit.
                        models = getattr(self.client, "models", [])
                        if recovery["attempts"] == 2 and len(models) > 1:
                            old = getattr(self.client, "active_model", models[0])
                            self.client.active_model = models[(models.index(old) + 1) % len(models)] if old in models else models[0]
                            self.store.record({"event": "search_model_recovery", "previous_model": old, "model": self.client.active_model})
                        if accepted:
                            return {"finished": False, "phase": "continue_improving", "attempt": recovery["attempts"],
                                    "remaining_budget": remaining, "candidate_evaluations": evaluated, "comparisons": comparisons,
                                    "error": "The accepted improvement is saved as the current best, but it still fails configured episodes and budget remains. Read the best's failed traces, then test a modification aimed at a failure it still has; compare_candidate measures it against the new best. Finish is final once the budget is spent, the best succeeds everywhere, or further reminders bring no new evaluated evidence."}
                        return {"finished": False, "phase": "continue_exploration", "attempt": recovery["attempts"],
                                "remaining_budget": remaining, "candidate_evaluations": evaluated, "comparisons": comparisons,
                                "error": "No accepted improvement yet and exploration budget remains. One failed hypothesis or a successful reference does not establish a policy limit. Read failure traces or demonstrations, record what the evidence supports, and choose a different testable modification. Do not repeat an unchanged evaluation merely to extend the run."}
                    if not accepted:
                        return {"finished": True, "search_status": "search_stalled", "reason": "Agent repeatedly stopped without new evaluated evidence after bounded continuation feedback: " + str(args.get("reason", ""))}
            if not evaluated and not comparisons and not progress.get("finish_reminded"):
                progress["finish_reminded"] = True
                return {"finished": False, "error": "No modified candidate has been evaluated. Inspect a failure/demo, test a hypothesis, or finish again with an explicit limitation; an untested run is not completed exploration."}
            status = "not_explored" if not evaluated and not comparisons else "explored_no_improvement"
            if self.store.manifest.get("accepted"):
                status = "improved_with_skill" if self.store.manifest.get("published_skills") else "improved_unpublished"
            return {"finished": True, "search_status": status, "reason": args.get("reason", "Agent stopped without further explanation")}
        raise ValueError(f"Unknown tool: {name}")

    @staticmethod
    def _feedback_view(feedback, brief=False):
        """Evaluation reports at any depth without per-step trajectories; brief also drops
        per-episode diagnostics, for search hits that restate earlier results."""
        view = AVOVariationLoop._feedback_view
        if isinstance(feedback, list):
            return [view(x, brief) for x in feedback]
        if not isinstance(feedback, dict):
            return feedback
        if "metrics" in feedback and isinstance(feedback.get("records"), list):
            # Exact trajectories remain in read_trace; avoid resending every frame path on every turn.
            fields = SEARCH_RECORD_FIELDS if brief else (
                "episode_id", "policy_seed", "task_goal", "status", "success", "termination_reason", "total_steps", "diagnostic_feedback")
            # Only present fields, so an already compact search hit is not padded out again.
            return {k: view(v, brief) for k, v in feedback.items() if k != "records"} | {
                "records": [{k: r[k] for k in fields if k in r} | ({"trace_steps": len(r["history"])} if not brief and "history" in r else {})
                            for r in feedback["records"]]}
        return {k: view(v, brief) for k, v in feedback.items()}

    @staticmethod
    def _bounded(result, limit):
        text = json.dumps(result, default=str)
        if len(text) <= limit:
            return result
        preview = text[:limit]
        while preview and len(json.dumps(preview)) > limit:  # Its quotes are escaped again inside the prompt.
            preview = preview[:len(preview) * limit // len(json.dumps(preview)) - 1]
        return {"truncated": True, "chars": len(text), "preview": preview,
                "note": f"Result exceeded {limit} characters and was cut; request less (fewer steps, a narrower query, one trace)."}

    @classmethod
    def _prompt_view(cls, feedback):
        view = cls._feedback_view(feedback)
        if not (isinstance(view, dict) and isinstance(view.get("tool_results"), list)):
            return cls._bounded(view, MAX_RESULT_CHARS)
        results, left = [], MAX_TURN_RESULT_CHARS
        for r in view["tool_results"]:
            bounded = cls._bounded(r.get("result"), max(min(MAX_RESULT_CHARS, left), 2000))
            left -= len(json.dumps(bounded, default=str))
            results.append({**r, "result": bounded})
        return {**view, "tool_results": results}

    def _best_at_ceiling(self):
        """The best already succeeded on every configured (episode, seed): a paired comparison
        can then accept nothing, so continued search spends budget it can never promote."""
        meta, _, path = self.store.candidate(self.store.manifest["best"])
        for report_path in path.parent.glob("evaluation_*.json"):
            report = json.loads(report_path.read_text())
            protocol, metrics = report.get("protocol", {}), report.get("metrics", {})
            if (report.get("code_hash") == meta["code_hash"] and metrics.get("complete")
                    and protocol.get("episodes") == self.protocol["episodes"] and protocol.get("seeds") == self.protocol["seeds"]
                    and metrics.get("success_rate") == 1.0):
                return True
        return False

    def _system_prompt(self):
        # Static context and current notes live here, so the conversation history only
        # accumulates per-turn state and tool results instead of repeated copies of both.
        notebook = self.notebook_path.read_text() if self.notebook_path.exists() else "No notebook yet."
        return (INTRO + "\n"
            f"Policy capabilities: {json.dumps(self.protocol['policy'])}\n"
            f"Protocol: {json.dumps(self.protocol)}\n"
            f"Tools: {json.dumps(TOOLS)}\n"
            f"Notebook (your notes, current revision): {notebook}\n"
            "Evaluation ledger (generated from rollout and offline replay records; authoritative, cite it rather than restating numbers):\n"
            + evaluation_ledger(self.store.root))

    def _query(self, feedback):
        if not getattr(self.client, "manages_budget", False):
            self.budget.charge("model_calls", role="search")
        self.store.candidate(self.store.manifest["best"])  # Detect a modified best before asking.
        progress = self.store.manifest.setdefault("search_progress", {})
        system_instruction = self._system_prompt()
        digest = source_hash(system_instruction)
        if digest != progress.get("system_prompt_hash"):
            self.store.record({"event": "system_prompt", "hash": digest, "content": system_instruction})
            progress["system_prompt_hash"] = digest
            self.store.save()
        opening = ("Begin the autonomous investigation." if progress.get("turns", 1) <= 1 else
                   "Continue the autonomous investigation; revise based on results.")
        prompt = (opening + "\n"
            f"Remaining budget: {json.dumps(self.budget.remaining())}\n"
            f"Best candidate ID: {self.store.manifest['best']}\n"
            f"Working parent: {self.store.manifest.get('working_parent')}\n"
            f"Latest tool result: {json.dumps(self._prompt_view(feedback), default=str)}"
        )
        images, self.pending_images = self.pending_images, []
        response = self.client.query(prompt=prompt, images=images or None, system_prompt=system_instruction,
                                     response_mime_type="application/json", format_reminder=True)
        self.store.record({"event": "agent_turn", "prompt": prompt, "system_prompt_hash": digest, "response": response.text,
                           "model": getattr(self.client, "last_model", None) or getattr(self.client, "model_name", "unknown"),
                           "provider": getattr(self.client, "_request_provider", "gemini")})
        return response

    def _recover_infrastructure(self, progress, lane, exc):
        counts = progress.setdefault("infrastructure_failures", {})
        counts[lane] = counts.get(lane, 0) + 1
        feedback = {"error": str(exc), "error_scope": "infrastructure", "candidate_fault": False,
                    "consecutive_failures": counts[lane],
                    "message": "No valid score was produced. Preserve the candidate; inspect diagnostics and retry or choose another investigation. Do not rewrite task logic to fix a service/transport error."}
        self.store.record({"event": "infrastructure_recovery", "lane": lane, **feedback})
        progress["feedback"] = feedback
        self.store.save()
        if counts[lane] >= 3:
            raise InfrastructureError(f"Persistent {lane} infrastructure failure after 3 recovery cycles: {exc}") from exc
        time.sleep(min(5 * counts[lane], self.budget.remaining_seconds()))
        self.budget.check()
        return feedback

    def _wait_for_quota(self, progress, feedback, exc):
        # Sixteen searches share one quota; about 12 straight 429s ended a search that had done
        # nothing wrong. A rejected request did no model work, so it neither spends a turn nor
        # counts as an outage: only the wall-clock budget bounds the wait.
        progress["turns"] -= 1
        if not getattr(self.client, "manages_budget", False):
            self.budget.refund("model_calls", 1, role="search")  # Charged by _query; a managing client refunds its own.
        progress["quota_waits"] = progress.get("quota_waits", 0) + 1
        self.store.record({"event": "quota_wait", "error": str(exc), "quota_waits": progress["quota_waits"]})
        self.store.save()
        time.sleep(min(60 * random.uniform(0.75, 1.25), self.budget.remaining_seconds()))
        self.budget.check()
        if not getattr(self.client, "session_path", None):
            return feedback  # Without a conversation the rejected prompt is the only copy.
        # The conversation already holds the rejected prompt; resending a large result each wait
        # would fill the context with copies.
        return {"error_scope": "model_quota", "candidate_fault": False, "quota_waits": progress["quota_waits"],
                "message": "The model quota rejected your previous request before you saw it. Nothing ran and no "
                           "tool result was lost: continue from the most recent tool result above."}

    def _run_call(self, progress, call):
        """Execute one tool call; returns (feedback, stop) where stop ends the rest of the turn."""
        stop = False
        call = canonical_call(call)
        try:
            feedback = self._tool(call.name, call.args)
            if call.name in {"evaluate_candidate", "compare_candidate"}:
                progress.setdefault("infrastructure_failures", {})["evaluation"] = 0
            self.store.record({"event": "tool_result", "tool": call.name, "result": feedback})
            if call.name == "evaluate_candidate" and feedback.get("candidate_id") != self.store.manifest["baseline"]:
                progress["candidate_evaluations"] = progress.get("candidate_evaluations", 0) + 1
            if call.name == "compare_candidate":
                progress["comparisons"] = progress.get("comparisons", 0) + 1
            if call.name == "score_offline":
                progress["offline_scores"] = progress.get("offline_scores", 0) + 1
            if call.name == "finish":
                if feedback.get("finished"):
                    progress["finished"] = True
                    progress["search_status"] = feedback["search_status"]
                    return feedback, True
                stop = True
            if self.strategy == "repair" and call.name == "submit_candidate" and feedback.get("valid"):
                feedback = self._compare(feedback["candidate_id"])
                progress["comparisons"] = progress.get("comparisons", 0) + 1
            # Later calls in a batch may depend on this one, e.g. evaluating a candidate that failed preflight.
            stop = stop or (isinstance(feedback, dict) and feedback.get("valid") is False)
        except RecoverableInfrastructureError as exc:
            feedback, stop = self._recover_infrastructure(progress, "evaluation", exc), True
        except (ValueError, KeyError, TypeError, OSError) as exc:
            feedback, stop = {"error": str(exc)}, True
            self.store.record({"event": "tool_error", "tool": call.name, "error": str(exc)})
        progress["feedback"] = feedback
        from avo_vla.agent.supervisor import AVOSupervisor
        intervention = AVOSupervisor.observe_search(progress, call.name, feedback)
        if intervention:
            feedback = {"last_result": feedback, "supervisor": intervention}
            # The result itself is already recorded; a copy here would be searchable and nest.
            self.store.record({"event": "supervisor_intervention", "tool": call.name, "supervisor": intervention})
            progress["feedback"] = feedback
        self.store.save()
        return feedback, stop

    def _run_calls(self, progress, calls):
        executed, stop = [], False
        for call in calls[:MAX_TOOL_CALLS]:
            feedback, stop = self._run_call(progress, call)
            executed.append({"tool": call.name, "result": feedback})
            if stop:
                break
        skipped = [c.name for c in calls[len(executed):]]
        if len(executed) == 1 and not skipped:
            return executed[0]["result"]
        batch = {"tool_results": executed}
        if skipped:
            batch["skipped"] = skipped
            batch["skip_reason"] = ("the turn stopped at a failed call or finish" if stop
                                    else f"at most {MAX_TOOL_CALLS} calls run per turn")
        return batch

    def run_evolution(self):
        return self.run_sequential_evolution()

    def run_sequential_evolution(self, task_name=None, episodes=None, max_repairs_per_episode=8):
        # Compatibility entrypoint: selection is now a fixed suite, never an ever-solved counter.
        task = task_name or self.target_task
        episodes = episodes if episodes is not None else list(range(self.eval_episodes))
        validate_protocol(self.env.dataset, episodes, self.seeds)
        if self.demonstrations:
            self.demonstrations.validate_exploration_split(self.env.dataset, episodes)
        acceptance = {"rule": "paired_p_better", "min_p_better": self.min_p_better,
                      **({"screen_seeds": self.screen_seeds} if self.screen_seeds else {}),
                      **({"gate_mode": self.gate_mode, "max_regression_rate": self.max_regression_rate}
                         if self._explicit_gate else {}),
                      **({"evolve_variant": self.evolve_variant, "variant_spec": self.variant_spec}
                         if self.evolve_variant else {})}
        self.protocol = {"dataset": self.env.dataset, "task": task, "episodes": episodes,
                         "seeds": self.seeds, "policy": self.env.adapter.describe(),
                         "max_steps": self.env.max_steps, "max_subgoals": self.max_subgoals,
                         "oracle": self.oracle, "vision": self.enable_vision,
                         "judge_model": getattr(self.vlm_judge, "model_name", None),
                         "acceptance": acceptance,
                         "judge_models": getattr(getattr(self.vlm_judge, "client", None), "models", [])}
        config = {**self.protocol, "runtime_hash": runtime_hash(), "source_tree_hash": source_tree_hash(),
                  "rollout_cache": self.rollout_cache, "offline_h5_dir": self.offline_h5_dir, "seed_hash": module_hash(self.seed_path),
                  "strategy": self.strategy, "limits": self.limits, "simple_candidates": self.max_generations if self.strategy == "simple" else None,
                  "frontier_model": getattr(self.client, "model_name", None),
                  "frontier_models": getattr(self.client, "models", []),
                  "frontier_provider": getattr(self.client, "provider", "gemini"),
                  "retrieval_scope": "published_snapshot", "retrieval_snapshot_hash": source_hash(json.dumps(self.snapshot, sort_keys=True)),
                  "demonstration_fingerprint": self.demonstrations.fingerprint if self.demonstrations else None,
                  "skill_library": str(self.library.root), "defer_baseline": self.defer_baseline, "early_finish_retries": self.early_finish_retries}
        self.store = ExperimentStore(self.run_dir, config, self.resume)
        self.budget = ExperimentBudget(self.store, **self.limits)
        if self.client and hasattr(self.client, "budget"):
            self.client.budget = self.budget
        if self.vlm_judge and hasattr(self.vlm_judge, "client"):
            self.vlm_judge.client.budget = self.budget
        self.budget.bind_environment(self.env)
        runner = AVOHarnessRunner(self.client, self.vlm_judge, self.env, module_path=self.module_path,
            max_subgoals_per_episode=self.max_subgoals, runtime_mode="tracker",
            visual_verify=self.enable_vision, oracle=self.oracle, artifact_dir=self.store.root / "traces", budget=self.budget)
        pool = None
        if self.rollout_pool:
            from avo_vla.evolution.rollout_pool import RolloutPool
            pool = RolloutPool(self.rollout_pool)
        self.evaluator = PairedEvaluator(self.store, self.budget, runner, self.protocol,
            cache=RolloutCache(self.rollout_cache) if self.rollout_cache else None, pool=pool)
        progress = self.store.manifest.setdefault("search_progress",
            {"turns": 0, "simple_index": 0, "simple_candidates": {}, "feedback": {}})
        if self.client and hasattr(self.client, "start_scene_session"):
            self.client.start_scene_session(task, session_path=self.run_dir / "conversation.json")
        feedback = progress["feedback"]
        reason = "completed"
        try:
            self.store.manifest["status"] = "running"
            self.store.save()
            if not self.store.manifest["best"]:
                baseline = self.store.manifest.get("baseline")
                if not baseline:
                    files, main, _ = read_package(self.seed_path)
                    baseline = (self.store.add_package(files, hypothesis="Initial reference", change="none", entrypoint=main)
                                if len(files) > 1 else self.store.add_candidate(self.seed_path.read_text(), hypothesis="Initial reference", change="none"))
                    self.store.manifest["baseline"] = baseline
                    self.store.save()
                preflight = self._preflight(baseline)
                if not preflight["valid"]:
                    raise ValueError("Initial module failed preflight: " + str(preflight["error"]))
                if self.defer_baseline:
                    self.store.annotate(baseline, status="baseline")
                    self.store.manifest["best"] = baseline
                    self.store.save()
                    feedback = {"reference_candidate": baseline, "reference_evaluated": False,
                                "task": task, "demonstrations": self.demonstrations.list() if self.demonstrations else [],
                                "message": "Start exploration now. Choose demonstrations and scenes to inspect or evaluate a reference/modified candidate on selected episodes and policy_seeds. No initial full-suite rollout is required; full paired evaluation is only needed for promotion."}
                else:
                    report = self.evaluator.evaluate(baseline)
                    if not report["metrics"]["complete"]:
                        raise InfrastructureError("Initial evaluation incomplete; cannot begin search")
                    self._protect_successes(report)
                    self.store.annotate(baseline, status="baseline", evaluation=report["path"])
                    self.store.manifest["best"] = baseline
                    self.store.save()
                    feedback = report
                    # Ground the opening diagnosis in actual failure images, not only success counts.
                    first_failure = next((r for r in report["records"] if not r["success"] and r.get("history")), None)
                    if first_failure:
                        import numpy as np
                        for image_path in (first_failure.get("initial_frame"), first_failure["history"][-1].get("post_front")):
                            if image_path and Path(image_path).resolve().is_relative_to(self.store.root):
                                self.pending_images.append(np.load(image_path, allow_pickle=False))
            if not self.workspace.files():
                _, _, initial = self.store.candidate(self.store.manifest["best"])
                self.workspace.checkout(read_package(initial)[0])
            while not progress.get("finished", False) and progress["turns"] < self.limits["model_calls"]:
                self.budget.check()
                if self.strategy == "simple":
                    index = progress["simple_index"]
                    if index >= min(self.max_generations, 4):
                        progress["finished"] = True
                        break
                    key = str(index)
                    candidate_id = progress["simple_candidates"].get(key)
                    if candidate_id is None:
                        code = (Path(__file__).resolve().parents[1] / "modules/native_tracker.py").read_text()
                        chunk = (4, 8, 12, 24)[index]
                        candidate_id = self.store.add_candidate(
                            code.replace("step_budget=16", f"step_budget={chunk}"), self.store.manifest["best"],
                            f"Native decision duration {chunk} improves success", f"Set duration to {chunk}")
                        progress["simple_candidates"][key] = candidate_id
                        self.store.save()
                    meta, _, _ = self.store.candidate(candidate_id)
                    if meta["status"] == "proposed":
                        self._preflight(candidate_id)
                        meta, _, _ = self.store.candidate(candidate_id)
                    if meta["status"] == "verified":
                        feedback = self._compare(candidate_id)
                    progress["simple_index"] += 1
                    progress["feedback"] = feedback
                    self.store.save()
                    continue
                progress["turns"] += 1
                progress["feedback"] = feedback
                self.store.save()  # Charge the turn before a request, including interrupted requests.
                try:
                    response = self._query(feedback)
                except RecoverableInfrastructureError as exc:
                    cause = exc.__cause__
                    if str(getattr(cause, "code", None) or getattr(cause, "status_code", None)) == "429":
                        feedback = self._wait_for_quota(progress, feedback, exc)
                    else:
                        feedback = self._recover_infrastructure(progress, "search", exc)
                    continue
                progress.setdefault("infrastructure_failures", {})["search"] = 0
                calls = response.tool_calls
                if not calls:
                    feedback = {"error": 'Return a JSON object {"tool_calls":[...]} using the documented tools'}
                    continue
                feedback = self._run_calls(progress, calls)
                progress["feedback"] = feedback
                self.store.save()
            if progress.get("search_status"):
                reason = progress["search_status"]
            elif self.strategy != "simple":
                reason = "budget_exhausted:model_calls" if progress["turns"] >= self.limits["model_calls"] else reason
        except BudgetExceeded as exc:
            reason = "budget_exhausted:" + str(exc)
        except InfrastructureError as exc:
            reason = "infrastructure_error:" + str(exc)
        except KeyboardInterrupt:
            reason = "interrupted"
        except BaseException:
            self.store.manifest["status"] = "error"
            raise
        finally:
            try:
                if self.store.manifest["status"] != "error":
                    self.store.manifest["status"] = reason
                progress["feedback"] = feedback
                self.budget.flush()
            except BaseException:
                self.store.close()
                raise
            finally:
                if self.store.manifest["status"] == "error":
                    self.store.close()
        try:
            best = self.store.manifest["best"]
            summary = {"schema_version": 2, "task": task, "dataset": self.env.dataset,
                       "status": reason, "run_dir": str(self.store.root), "best_candidate": best,
                       "usage": self.store.manifest["usage"], "protocol": self.protocol,
                       "published_skills": self.store.manifest.get("published_skills", []),
                       "skill_completion_pending": self.store.manifest.get("pending_skill"),
                       "protected_pairs": self.store.manifest.get("protected_pairs", []),
                       "candidate_evaluations": progress.get("candidate_evaluations", 0), "comparisons": progress.get("comparisons", 0),
                       "offline_scores": progress.get("offline_scores", 0)}
            if best:
                meta, _, path = self.store.candidate(best)
                self.module_path = str(path)
                report = json.loads(Path(meta["evaluation"]).read_text()) if meta.get("evaluation") else None
                complete = bool(report and report["metrics"]["complete"] and report["protocol"] == self.protocol)
                summary.update(best_module=str(path), best_code_hash=meta["code_hash"],
                               best_score=100 * report["metrics"]["success_rate"] if complete else None,
                               evaluation=meta.get("evaluation"), publication=self.store.publish(),
                               reference_evaluated=complete)
            else:
                summary.update(best_score=None, publication=None)
            atomic_json(self.store.root / "summary.json", summary)
            return summary
        finally:
            self.store.close()

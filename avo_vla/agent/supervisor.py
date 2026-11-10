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

"""Task-independent promotion and explicit snapshots; never mutate shared Git state."""
from pathlib import Path
from avo_vla.evolution.evaluation import compare

class AVOSupervisor:
    def __init__(self, modules_dir="avo_vla/modules", max_stagnant_iterations=3):
        self.history = []
        self.best_score = -1.0
        self.snapshots = {}
        self.stagnant_count = 0
        self.max_stagnant = max_stagnant_iterations

    @staticmethod
    def observe_search(progress, tool, feedback):
        """Persistent, task-independent stalls; UUIDs never disguise repeated failures."""
        if isinstance(feedback, dict) and feedback.get("error_scope") == "infrastructure":
            return "Infrastructure failure is not a rejected hypothesis. Preserve candidate code, inspect the recorded service/transport error and retry when available."
        tool = tool if isinstance(tool, str) else "invalid_tool"
        failed = isinstance(feedback, dict) and (bool(feedback.get("error")) or feedback.get("valid") is False)
        progress["consecutive_errors"] = progress.get("consecutive_errors", 0) + 1 if failed else 0
        if tool in {"evaluate_candidate", "compare_candidate", "run_diagnostic", "score_offline"}:
            progress["turns_without_experiment"] = 0
        else:
            progress["turns_without_experiment"] = progress.get("turns_without_experiment", 0) + 1
        if tool == "compare_candidate":
            progress["rejected_comparisons"] = progress.get("rejected_comparisons", 0) + 1 if not feedback.get("accepted") else 0
        if progress["consecutive_errors"] >= 3:
            progress["consecutive_errors"] = 0
            return "Repeated implementation errors: read the runtime interface, isolate the failing function in a package diagnostic, and repair it before spending simulation steps."
        if progress.get("rejected_comparisons", 0) >= 3:
            progress["rejected_comparisons"] = 0
            return "Several comparisons found no improvement. Revisit demonstration and failure evidence, record rejected hypotheses, and test a different explanation."
        if progress["turns_without_experiment"] >= 15:
            progress["turns_without_experiment"] = 0
            return "No diagnostic or rollout in the last 15 tool calls. Use the evidence to test one falsifiable hypothesis within the remaining budget."
        return None

    @staticmethod
    def compare(parent, candidate):
        return compare(parent, candidate)

    def save_snapshot(self, module_path, snapshot_id="last_commit"):
        self.snapshots[snapshot_id] = Path(module_path).read_text()

    def restore_snapshot(self, module_path, snapshot_id="last_commit"):
        if snapshot_id not in self.snapshots:
            return False
        Path(module_path).write_text(self.snapshots[snapshot_id])
        return True

    def rollback(self, module_path=None):
        return bool(module_path) and self.restore_snapshot(module_path)

    def record_iteration(self, version_id, score, description="", module_path=None):
        improved = score > self.best_score
        if improved:
            self.best_score = score
            self.stagnant_count = 0
            if module_path:
                self.save_snapshot(module_path)
        else:
            self.stagnant_count += 1
        self.history.append({"version": version_id, "score": score, "description": description, "is_best": improved})
        return improved

    def should_intervene(self):
        return self.stagnant_count >= self.max_stagnant

    def trigger_intervention(self, module_path=None):
        if module_path:
            self.rollback(module_path)
        self.stagnant_count = 0
        return "Review the experiment ledger. Choose a falsifiable hypothesis and the smallest diagnostic test; do not repeat a rejected change without new evidence."

    def trigger_regression_intervention(self, target_scene, broken_scenes, module_path=None):
        return f"Candidate gained episode {target_scene} and regressed on {broken_scenes}. Compare version-bound traces before revising."

    def trigger_stagnation_intervention(self, task_name, scene_id, attempts, last_fail_reason, module_path=None):
        return f"Repeated outcome after {attempts} attempts: {last_fail_reason}. Test input compatibility, observation sufficiency, transition correctness, or execution separately."

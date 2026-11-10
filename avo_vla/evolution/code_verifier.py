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

"""Conservative AST gates plus bounded contract execution.

This is a correctness preflight, not a security sandbox or proof of termination.
Unknown dynamic state graphs are validated by bounded contract execution.
"""
import ast
import json
import os
import re
import subprocess
import sys

ALLOWED_IMPORTS = {
    "typing", "dataclasses", "collections", "math", "re", "enum", "numpy",
    "json", "statistics", "itertools", "functools", "operator", "copy",
    "avo_vla.modules.base_tracker", "avo_vla.modules.state_machine",
    "avo_vla.knowledge.task_decomposer", "avo_vla.knowledge.task_ontologies",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "globals", "locals", "vars", "setattr", "delattr"}
COORDINATE_FIELDS = {"formatted_coord", "at_coord", "coord", "button_coord", "spatial_focus"}

class CodeVerifier:
    @staticmethod
    def validate_syntax(code_str, capabilities=None, package_files=None, filename="tracker.py"):
        try:
            tree = ast.parse(code_str)
            compile(tree, "<candidate>", "exec")
        except (SyntaxError, ValueError) as exc:
            return False, str(exc)
        from avo_vla.harness.policy_adapter import TEXT_COORDINATE
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
                if isinstance(node, ast.ImportFrom) and node.level:
                    if not package_files or any(a.name == "*" for a in node.names):
                        return False, "Relative imports require an explicit candidate package"
                    from pathlib import PurePosixPath
                    parts = list(PurePosixPath(filename).parent.parts)
                    if node.level - 1 > len(parts):
                        return False, "Relative import escapes candidate package"
                    base = parts[:len(parts) - node.level + 1]
                    module = "/".join([*base, *(node.module or "").split(".")]).strip("/")
                    targets = [module] if node.module else ["/".join([*base, a.name]) for a in node.names]
                    if any(t + ".py" not in package_files and t + "/__init__.py" not in package_files for t in targets):
                        return False, "Relative import references a missing package module"
                elif any(name not in ALLOWED_IMPORTS for name in names):
                    return False, f"Import outside candidate capability allowlist: {names}"
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else ""
                if name in FORBIDDEN_CALLS:
                    return False, f"Forbidden dynamic execution/I/O: {name}"
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("load", "save", "savez", "fromfile", "tofile", "memmap", "ctypeslib"):
                    return False, "Candidate file I/O is not permitted"
                if name in ("StageSpec", "ExecutionAction"):
                    choices = {"advance_on": {"VLM_YES", "STEP_BUDGET", "WAIT_UNTIL", "STAGE_DONE"},
                               "loop_over": {None, "targets", "repetitions"},
                               "condition": {None, "has_initial_button", "has_second_button", "has_swap",
                                             "has_terminal_button", "multiple_targets", "not_last_target"}}
                    for kw in node.keywords:
                        if name == "StageSpec" and kw.arg in choices and isinstance(kw.value, ast.Constant) and kw.value.value not in choices[kw.arg]:
                            return False, f"Unknown state-machine {kw.arg}: {kw.value.value!r}"
                        if kw.arg in ("step_budget", "retry_budget", "max_wait_steps") and isinstance(kw.value, ast.Constant):
                            value = kw.value.value
                            if type(value) is not int or value < 0 or (kw.arg != "step_budget" and value == 0):
                                return False, f"Invalid constant {kw.arg}"
            if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in ("__init__",):
                return False, "Dunder introspection is not allowed"
            if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True and not any(isinstance(n, (ast.Break, ast.Return, ast.Raise)) for n in ast.walk(node)):
                return False, "Obvious unbounded loop without an exit"
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range":
                if all(isinstance(a, ast.Constant) and type(a.value) is int for a in node.iter.args):
                    try:
                        if len(range(*(a.value for a in node.iter.args))) > 10000:
                            return False, "Static loop bound exceeds 10000"
                    except (ValueError, TypeError, OverflowError):
                        return False, "Invalid range"
            # Obvious dead code, without pretending to solve dynamic reachability.
            for field in ("body", "orelse", "finalbody"):
                body = getattr(node, field, None)
                if isinstance(body, list):
                    for i, statement in enumerate(body[:-1]):
                        if isinstance(statement, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                            return False, f"Unreachable statement after line {statement.lineno}"
            # Internal coordinates and strings are legal. Reject literal coordinates only
            # at the Policy-facing constructor; dynamic values are checked by the adapter.
            if capabilities and not capabilities.get("supports_text_coordinates", False):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "ExecutionAction":
                    for kw in node.keywords:
                        if kw.arg in {"subgoal_prompt", "policy_prompt"} and isinstance(kw.value, ast.Constant):
                            if isinstance(kw.value.value, str) and TEXT_COORDINATE.search(kw.value.value):
                                return False, "Text coordinates sent to Policy are unsupported"
        # The installed linter provides real lexical-scope checks (including nested functions).
        try:
            check = subprocess.run([sys.executable, "-m", "ruff", "check", "--isolated",
                "--select", "F821,F822,F823", "--output-format", "json", "--stdin-filename",
                "candidate.py", "-"], input=code_str, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"Static checker unavailable: {exc}"
        if check.returncode != 0:
            return False, "Static name analysis failed: " + (check.stdout or check.stderr)[:3000]
        return True, None

    @staticmethod
    def verify_package(entry, capabilities=None, timeout=15, task_goals=None, diagnostic=None):
        from avo_vla.evolution.packages import read_package
        files, main, root = read_package(entry)
        for name, code in files.items():
            if name.endswith(".py"):
                valid, error = CodeVerifier.validate_syntax(code, capabilities, files, name)
                if not valid:
                    return False, f"{name}: {error}"
        if diagnostic and (diagnostic not in files or not diagnostic.startswith("tests/") or not diagnostic.endswith(".py")):
            return False, "Diagnostics must name a tests/*.py package file"
        payload = {"entry": str(root / main), "capabilities": capabilities,
                   "task_goals": task_goals, "diagnostic": diagnostic}
        return CodeVerifier._execute(payload, timeout)

    @staticmethod
    def _execute(payload, timeout):
        try:
            completed = subprocess.run([sys.executable, "-m", "avo_vla.evolution.code_verifier", "--worker"],
                input=json.dumps(payload), capture_output=True, text=True, timeout=timeout,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            marker = "CONTRACT_RESULT="
            if marker not in completed.stdout:
                return False, "Contract worker failed: " + completed.stderr[-1500:]
            result = json.loads(completed.stdout.rsplit(marker, 1)[1])
            return result["valid"], result.get("error") or result.get("details")
        except subprocess.TimeoutExpired:
            return False, "Contract execution exceeded timeout (possible nonterminating state/loop)"
        except (ValueError, OSError) as exc:
            return False, str(exc)

    @staticmethod
    def verify_contract(code_str, capabilities=None, timeout=15, task_goals=None):
        ok, error = CodeVerifier.validate_syntax(code_str, capabilities)
        if not ok:
            return ok, error
        return CodeVerifier._execute({"code": code_str, "capabilities": capabilities, "task_goals": task_goals}, timeout)

def _worker(payload):
    import inspect
    import types
    import numpy as np
    from avo_vla.modules.base_tracker import ExecutionAction
    from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
    from avo_vla.harness.contracts import runtime_observation
    adapter = PolicyAdapter(PolicyCapabilities(**payload["capabilities"])) if payload.get("capabilities") else None
    if payload.get("entry"):
        from avo_vla.evolution.packages import load_module, read_package
        from avo_vla.evolution.candidate_worker import restrict_io
        import avo_vla.modules.state_machine
        restrict_io(read_package(payload["entry"])[2])
        if payload.get("diagnostic"):
            files, main, root = read_package(payload["entry"])
            namespace = load_module(root / payload["diagnostic"])
            tests = [f for n, f in vars(namespace).items() if n.startswith("test_") and callable(f)]
            if not tests:
                raise ValueError("Diagnostic must contain at least one test_* function")
            for test in tests:
                test()
            return {"tests_passed": len(tests)}
        namespace = load_module(payload["entry"])
    else:
        namespace = types.ModuleType("candidate")
        sys.modules["candidate"] = namespace
        exec(compile(payload["code"], "<candidate>", "exec"), namespace.__dict__)
    cls = getattr(namespace, "WorkingMemoryTracker", None)
    if not inspect.isclass(cls):
        raise ValueError("Define WorkingMemoryTracker")
    if "step" in cls.__dict__ and "get_action" not in cls.__dict__:
        raise ValueError("Runner calls get_action(), not step()")

    class Vision:
        def inspect(self, image, query): return "Insufficient evidence"
        def locate(self, image, query): return {"detected": False}
        def locate_all(self, image, queries): return {q: {"detected": False} for q in queries}
        def track_swap(self, before, after, initial, **kw): return initial
        def verify(self, *args, **kw): return {"judgment": "UNKNOWN", "action_completed": False}
        # FM tools (arm I6-fm): nothing detected, every point stays at the origin unseen.
        def detect(self, image, text, threshold=None): return []
        def track(self, frames, points, stride=None):
            shape = (len(frames), len(points))
            return {"rc": np.zeros(shape + (2,), dtype=np.float32), "visible": np.zeros(shape, dtype=bool)}
        # e5 TPerc tools: an empty scene and a demo video with no motion.
        def get_scene_graph(self, image, depth, K, T_w2c, queries, threshold=None):
            return {"objects": [], "relations": [], "free_place_xyz": None}
        def analyze_demo_video(self, demo_rgb, init_rgb=None, init_depth=None, K=None, T_w2c=None):
            return {"events": [], "waypoints": [], "n_frames": len(demo_rgb) if demo_rgb is not None else 0}

    def call(method, *args, **kwargs):
        params = inspect.signature(method).parameters
        if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        return method(*args, **kwargs)

    goals = payload.get("task_goals") or ["complete the instructed manipulation"]
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    obs = {"front_image": img, "wrist_image": img, "first_frame": img, "robot_state": np.zeros(8)}
    for goal in goals:
        for verdict in ("NO", "UNKNOWN", "YES"):
            tracker = cls()
            call(tracker.set_task, goal, initial_obs=obs, vision_tool=Vision())
            initial = tracker.get_context_summary()
            if not isinstance(initial, str):
                raise ValueError("get_context_summary must return str")
            for index in range(12):
                action = tracker.get_action()
                if not isinstance(action, ExecutionAction):
                    raise ValueError("get_action must return ExecutionAction (dict/None is invalid)")
                action.validate()
                if adapter:
                    adapter.prepare(goal, obs, action)
                if action.abort_reason or action.stop_override:
                    break
                # Exercise negative/unknown outcomes before any success; then a positive path.
                outcome = runtime_observation({**obs, "executed_steps": action.step_budget,
                    "total_steps": (index + 1) * action.step_budget, "success_flag": "ongoing",
                    "stop_flag": False, "visual_verification": {"judgment": verdict,
                    "action_completed": verdict == "YES", "confidence": 0.9}})
                call(tracker.update_step, index + 1, action.subgoal_prompt, outcome,
                     current_obs=outcome, vision_tool=Vision())
            call(tracker.set_task, goal, initial_obs=obs, vision_tool=Vision())
            if tracker.get_context_summary() != initial:
                raise ValueError("set_task does not reset tracker state")
            tracker.get_action().validate()

if __name__ == "__main__":
    try:
        details = _worker(json.load(sys.stdin))
        result = {"valid": True, "details": details}
    except Exception as exc:
        result = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
    print("CONTRACT_RESULT=" + json.dumps(result))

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

"""Arm I6 synthesis script: bundled helper, fixed wrappers and the writing request."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import synthesize_trackers as st  # noqa: E402
from avo_vla.evolution.code_verifier import CodeVerifier  # noqa: E402
from avo_vla.evolution.packages import load_module, write_package  # noqa: E402
from avo_vla.modules.reference_grounded import tcp_height  # noqa: E402

CONFIG = ROOT / "avo_vla/config/policy_symbolic_grounded.json"
PROGRAM = '''from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

from .kinematics import eef_position


class WorkingMemoryTracker(BaseMemoryTracker):
    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        self.keys = []
        self.z = float(eef_position((initial_obs or {}).get("robot_state", [0.0] * 8))[2])

    def get_action(self):
        return ExecutionAction(subgoal_prompt="press the button at <10, 20>", step_budget=16, language_mode="symbolic")

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        self.keys = sorted(outcome)

    def get_context_summary(self):
        return ",".join(self.keys)
'''
DIGEST = [{"episode": "episode_0", "difficulty": "easy", "fail_recover_mode": None, "demo_video_steps": 0,
           "execution_steps": 10, "completed": True,
           "segments": [{"grounded": "press the button at <70, 80>", "start": 0, "end": 9, "xyz_start": [0, 0, 0.1],
                         "xyz_end": [0, 0, 0.02], "min_z": 0.02, "gripper_start": 0.08, "gripper_end": 0.08}]}]


def test_extract_code_takes_the_longest_python_block():
    assert st.extract_code("x\n```python\na = 1\n```\n```python\nb = 2\nc = 3\n```") == "b = 2\nc = 3\n"
    assert st.extract_code("no code") is None


def test_kinematics_helper_matches_the_reference_forward_kinematics():
    namespace = {}
    exec(st.kinematics_source("BinFill"), namespace)
    stick = {}
    exec(st.kinematics_source("RouteStick"), stick)
    for joints in np.random.default_rng(0).uniform(-1.5, 1.5, size=(5, 7)):
        state = np.concatenate([joints, [0.02]])
        assert abs(namespace["eef_position"](state)[2] - tcp_height(joints)) < 1e-9
        assert abs(stick["eef_position"](state)[2] - (tcp_height(joints) - st.STICK_Z_OFFSET)) < 1e-9
        assert namespace["gripper_opening"](state) == 0.04


def test_fallback_and_open_loop_packages_pass_the_preflight(tmp_path):
    caps = st.capabilities(CONFIG)
    fallback = write_package(tmp_path / "fallback", {"tracker.py": st.FALLBACK})
    assert CodeVerifier.verify_package(fallback, caps) == (True, None)
    closed = write_package(tmp_path / "closed", st.package_files("BinFill", PROGRAM, "closed"))
    assert CodeVerifier.verify_package(closed, caps)[0]
    opened = write_package(tmp_path / "open", st.package_files("BinFill", PROGRAM, "open"))
    assert CodeVerifier.verify_package(opened, caps)[0]


def test_open_loop_wrapper_passes_only_elapsed_steps(tmp_path):
    entry = write_package(tmp_path / "open", st.package_files("BinFill", PROGRAM, "open"))
    tracker = load_module(entry).WorkingMemoryTracker()
    img = np.zeros((256, 256, 3), np.uint8)
    tracker.set_task("goal", {"front_image": img, "robot_state": np.zeros(8)})
    tracker.update_step(1, "s", {"front_image": img, "robot_state": np.zeros(8), "chunk_frames": [img],
                                 "executed_steps": 16, "total_steps": 16})
    assert tracker.get_context_summary() == "executed_steps,total_steps"


def test_point_errors_flag_points_off_the_image():
    episodes = [{"episode": 3, "records": [{"t": 0, "prediction": "press the button at <10, 20>"},
                                           {"t": 16, "prediction": "press the button at <300, 20>"},
                                           {"t": 32, "prediction": "press the button at <1.5, 2>"},
                                           {"t": 48, "prediction": None}]}]
    assert len(st.point_errors(episodes)) == 2


def test_request_is_fully_formatted_for_both_variants():
    for variant in ("closed", "open"):
        text = st.build_request("BinFill", DIGEST, ["put one red cube into the bin"], variant)
        assert "press the button at <70, 80>" in text and "put one red cube into the bin" in text
        assert "Return the complete " + st.filename(variant) in text
        assert "{outcome}" not in text and "{kinematics}" not in text and "TOOL_Z_OFFSET = 0.0" in text
    assert "only executed_steps and total_steps" in st.build_request("BinFill", DIGEST, ["g"], "open")
    assert "TOOL_Z_OFFSET = 0.0466" in st.build_request("RouteStick", DIGEST, ["g"], "closed")


def test_request_for_subgoals_without_points():
    assert st.NO_POINT[0] in st.REQUEST
    digest = [dict(DIGEST[0], segments=[dict(DIGEST[0]["segments"][0], grounded="move forward")])]
    for variant in ("closed", "open"):
        text = st.build_request("PatternLock", digest, ["g"], variant)
        assert 'which carry no points on this task (for example "move forward")' in text
        assert "with points as integer" not in text
    assert "with points as integer" in st.build_request("BinFill", DIGEST, ["g"], "closed")


def test_every_module_the_request_allows_imports_inside_the_sandbox(tmp_path):
    # In a venv the stdlib is under sys.base_prefix; the sandbox refused `import statistics` (I6-ol VideoUnmaskSwap).
    import re
    import subprocess
    allowed = re.search(r"Rules: import only (.*?) and \.kinematics\.", st.REQUEST).group(1).split(", ")
    modules = [m for m in allowed if not m.startswith("avo_vla")]
    assert "statistics" in modules
    code = (f"from avo_vla.evolution.candidate_worker import restrict_io\nrestrict_io({str(tmp_path)!r})\n"
            f"import {', '.join(modules)}\ntry:\n    open({str(ROOT / 'README.md')!r})\n"
            "except PermissionError:\n    print('denied')\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "denied", out.stderr[-1000:]

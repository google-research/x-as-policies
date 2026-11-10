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

"""e5-T synthesis (scripts/synthesize_trackers.py --t_cell, the benchmark evaluation protocol e5 entry 2026-10-02 16:18): the cell
blocks on the F2a-norm request, the TReh rehearsal wrapper, report and flow, the CLI refusals, and the review flags."""
import ast
import inspect
import json
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import review_trackers as rt  # noqa: E402
import synthesize_trackers as st  # noqa: E402
from test_e5_structures import DIGEST, FM_SERVER, e2a_request  # noqa: E402
from avo_vla.evolution.candidate_worker import FM_TOOLS, PERC3D_TOOLS  # noqa: E402
from avo_vla.evolution.code_verifier import CodeVerifier  # noqa: E402
from avo_vla.evolution.packages import load_module, write_package  # noqa: E402
from avo_vla.harness.runner import AVOHarnessRunner  # noqa: E402

CONFIGS = ROOT / "avo_vla/config"
E2A = CONFIGS / "policy_symbolic_grounded_e2a.json"
CELLS = ("macro", "perc", "wd")


def n_request(**kw):
    return e2a_request(e4="N", **kw)


# --- requests ----------------------------------------------------------------------------------------------------

def test_reh_and_no_cell_requests_are_the_f2a_norm_request():
    base = n_request()
    assert n_request(t_cell="reh") == base and n_request(t_cell=None) == base and st.t_block("reh") == ""


@pytest.mark.parametrize("cell", CELLS)
def test_cell_request_is_the_f2a_norm_request_plus_the_block_after_the_n_block(cell):
    base, text = n_request(), n_request(t_cell=cell)
    block = st.t_block(cell, FM_SERVER)
    assert text.count(st.e4_blocks("N") + "\n\n" + block) == 1
    undone = text.replace("\n\n" + block, "", 1)
    if cell == "perc":
        for old, new in st.T_PERC_EDITS:
            assert undone.count(new) == 1 and base.count(old) == 1
            undone = undone.replace(new, old)
    if cell == "macro":
        macro, e2a = st.macro_base_tracker().strip(), st.BASE_TRACKER_E2A.read_text().strip()
        assert undone.count(macro) == 1 and base.count(e2a) == 1
        undone = undone.replace(macro, e2a)
    assert undone == base


@pytest.mark.parametrize("cell", CELLS)
def test_cell_blocks_are_fully_formatted(cell):
    block = st.t_block(cell, FM_SERVER)
    assert not re.search(r"\{[a-z_0-9]+\}", block) and "{{" not in block and "}}" not in block
    assert block.endswith("does not run the watchdog." if cell == "wd" else "Both raise ValueError on invalid input."
                          if cell == "perc" else "it advances the recorded demonstration by step_budget steps.")


def test_cell_block_numbers_come_from_the_runtime_modules():
    from avo_vla.tools import loop_watchdog as W
    from avo_vla.tools import perc3d as R
    from avo_vla.tools import primitives as P
    macro, perc, wd = (st.t_block(c, FM_SERVER) for c in CELLS)
    assert f"closes the gripper for {P.PICK_CLOSE_STEPS} steps, and lifts to height z + {P.PICK_LIFT:g}" in macro
    assert f"[{P.GRASP_MIN:g}, {P.GRASP_MAX:g}] m" in macro and f"from 1 to {st.MAX_PRIMITIVE_BUDGET}" in macro
    assert f"up to {FM_SERVER['max_detections']} candidates" in perc and f"up to {R.ERODE_ITERATIONS} steps" in perc
    assert f"with IoU above {R.DUPLICATE_IOU:g}" in perc and f"at most {R.MAX_GAP} other pairs" in perc
    assert R.MIN_PAIRS == 1 and "(a single moving pair is a run too)" in perc
    assert f"the last {W.WINDOW - 1} executed actions" in wd and f'"{W.STAGNANT}"' in wd and f'"{W.OSCILLATING}"' in wd


def test_copied_constants_match_their_modules():
    from avo_vla.tools import env_tools
    from avo_vla.tools.perc3d import color_name
    assert (st.UNSTICK_NEAR_TABLE, st.UNSTICK_LIFT, st.UNSTICK_LIFT_BUDGET) == (
        env_tools.UNSTICK_NEAR_TABLE, env_tools.UNSTICK_LIFT, env_tools.UNSTICK_LIFT_BUDGET)
    server = (ROOT / "scripts/serve_fm_tools.py").read_text()
    assert int(re.search(r"^MAX_PHRASES = (\d+)$", server, re.M).group(1)) == st.PERC_MAX_QUERIES
    assert int(re.search(r"^MAX_FRAMES = (\d+)$", server, re.M).group(1)) == st.PERC_MAX_FRAMES
    grid = range(0, 256, 15)
    assert {color_name((r, g, b)) for r in grid for g in grid for b in grid} == set(st.PERC_COLORS)
    assert len(set(st.PERC_COLORS)) == len(st.PERC_COLORS)
    # The watchdog's replacement chunk is the adapter's chunk_size.
    assert st.capabilities(CONFIGS / "policy_symbolic_grounded_e5wd.json")["chunk_size"] == st.CHUNK_STEPS


def test_perc_edits_match_the_preflight_stub():
    stub = inspect.getsource(sys.modules[CodeVerifier.__module__])
    assert '{"objects": [], "relations": [], "free_place_xyz": None}' in stub
    assert '{"events": [], "waypoints": []' in stub


def test_macro_base_tracker_drops_intercept_and_keeps_the_e5_fields():
    text = st.macro_base_tracker()
    compile(text, "base_tracker.py", "exec")
    assert "intercept" not in text and "stop_when" in text and "target_end" in text
    assert st.base_tracker_text(True, False, True) == text
    e4 = st.base_tracker_text(True, True)
    assert e4 == st.BASE_TRACKER_E4.read_text() and "intercept" in e4 and "stop_when" not in e4


@pytest.mark.parametrize("kw", [{"e4": ""}, {"e4": "AN"}, {"e4": "N", "structure": "tr"}, {"e4": "N", "guard": True}])
def test_cells_refuse_other_factors(kw):
    with pytest.raises(AssertionError):
        e2a_request(t_cell="wd", **kw)


def test_cells_refuse_a_request_without_primitives():
    with pytest.raises(AssertionError):
        st.build_request("BinFill", DIGEST, ["g"], "fm-probe", FM_SERVER, e4="N", t_cell="wd")


def test_cell_hashes_differ():
    assert len({st.t_sha256(c) for c in st.T_CELLS}) == 4 and st.t_sha256("reh") == st.t_sha256("reh")
    assert st.primitives_sha256(False, True) != st.primitives_sha256() != st.primitives_sha256(True)


# --- tracker_accepts ---------------------------------------------------------------------------------------------

HEAD = "from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction\n\n"
REST = '''
    def get_action(self):
        return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="symbolic")

    def get_context_summary(self):
        return "s"
'''
SET = "    def set_task(self, task_goal, initial_obs=None, vision_tool=None):\n        self.phase = 'reach'\n"
UPDATE = "    def update_step(self, step_idx, subgoal, outcome, notes='', current_obs=None, vision_tool=None):\n        pass\n"


def tracker(set_task=SET, update=UPDATE, before="", after="", bases="BaseMemoryTracker"):
    return HEAD + before + f"class WorkingMemoryTracker({bases}):\n" + set_task + update + REST + after


READABLE = {
    "standard": tracker(),
    "narrow": tracker("    def set_task(self, task_goal, initial_obs=None):\n        pass\n",
                      "    def update_step(self, step_idx, subgoal, outcome):\n        pass\n"),
    "kwargs": tracker("    def set_task(self, task_goal, **kw):\n        pass\n",
                      "    def update_step(self, *a, **kw):\n        pass\n"),
    "posonly_vararg_kwonly": tracker("    def set_task(self, task_goal, /, *rest, initial_obs=None):\n        pass\n",
                                     "    def update_step(self, step_idx, subgoal, outcome, *, current_obs=None):\n        pass\n"),
    "inherited": tracker("", before="class Base(BaseMemoryTracker):\n" + SET + "\n\n", bases="Base"),
}


@pytest.mark.parametrize("name", sorted(READABLE))
def test_tracker_accepts_matches_the_runner_signature_filter(tmp_path, name):
    code = READABLE[name]
    entry = write_package(tmp_path / name, {"tracker.py": code})
    t = load_module(str(entry)).WorkingMemoryTracker()
    expected = {}
    for method in ("set_task", "update_step"):
        params = inspect.signature(getattr(t, method)).parameters
        expected[method] = None if any(p.kind == p.VAR_KEYWORD for p in params.values()) else list(params)
    assert st.tracker_accepts(code) == expected


AMBIGUOUS = {
    "decorated": tracker("    @deco\n" + SET, before="def deco(f):\n    return f\n\n\n"),
    "rebound_class": tracker(after="\n\nWorkingMemoryTracker = WorkingMemoryTracker\n"),
    "method_assigned": tracker(after="\n\nWorkingMemoryTracker.set_task = WorkingMemoryTracker.update_step\n"),
    "name_in_class_body": tracker(SET + "    set_task = set_task\n"),
    "missing": tracker(update=""),
    "attribute_base": tracker("", bases="base_tracker.BaseMemoryTracker"),
    "class_keyword": tracker(bases="BaseMemoryTracker, metaclass=type"),
    "syntax_error": tracker() + "\ndef (\n",
}


@pytest.mark.parametrize("name", sorted(AMBIGUOUS))
def test_tracker_accepts_gives_up_when_unsure(name):
    assert st.tracker_accepts(AMBIGUOUS[name]) is None


# --- rehearsal wrapper -------------------------------------------------------------------------------------------

PHASED = HEAD + '''class WorkingMemoryTracker(BaseMemoryTracker):
    def set_task(self, task_goal, initial_obs=None):
        self.phase = "reach"
        self.n = 0

    def get_action(self):
        return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="symbolic")

    def update_step(self, step_idx, subgoal, outcome):
        self.n += 1
        if self.n > 1:
            self.phase = "lift"

    def get_context_summary(self):
        return f"n={self.n}"
'''
UNPHASED = PHASED.replace('        self.phase = "reach"\n', "").replace('            self.phase = "lift"\n', "            pass\n")
STATES = [np.array([0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.8, 0.01]), np.array([0.1, -0.1, 0.0, -2.0, 0.0, 1.9, 0.8, 0.03])]


def caps():
    return st.capabilities(E2A)


def kinematics():
    namespace = {}
    exec(compile(st.kinematics_source("BinFill"), "kinematics.py", "exec"), namespace)
    return namespace


def episode(t, n=3):
    """Drives a tracker like AVOHarnessRunner.run_episode: summaries before get_action and after update_step,
    no update after the last action."""
    call = AVOHarnessRunner._call
    call(t.set_task, "put one red cube into the bin", initial_obs={"robot_state": STATES[0]}, vision_tool=None)
    history = []
    for i in range(n):
        before = call(t.get_context_summary)
        action = call(t.get_action)
        history.append({"action": asdict(action), "execution": {}, "state_before": before})
        if i < n - 1:
            outcome = {"chunk_states": STATES, "robot_state": STATES[-1]}
            call(t.update_step, i, action.subgoal_prompt, outcome, current_obs=outcome, vision_tool=None)
            history[-1]["state_after"] = call(t.get_context_summary)
    return {"status": "failure", "termination_reason": "environment_terminal", "history": history,
            "task_goal": "put one red cube into the bin", "total_steps": 16 * n, "success": False}


def test_rehearsal_wrapper_passes_the_preflight_and_filters_keywords_like_the_runner(tmp_path):
    entry, variant = st.rehearsal_package(tmp_path, "BinFill", PHASED, caps())
    assert variant == {"phase": True, "chunk": True} and entry.parent.name == "pkg0"
    assert CodeVerifier.verify_package(entry, caps()) == (True, None)
    assert (entry.parent / "rehearsed.py").read_text() == PHASED and "<<" not in entry.read_text()
    record = episode(load_module(str(entry)).WorkingMemoryTracker())
    after = json.loads(record["history"][0]["state_after"])
    k = kinematics()
    z = [float(k["eef_position"](s)[2]) for s in STATES]
    g = [float(k["gripper_opening"](s)) for s in STATES]
    assert after == {"summary": "n=1", "has_phase": True, "phase": "'reach'",
                     "chunk": [round(min(z), 4), round(max(z), 4), round(min(g), 4), round(max(g), 4)]}
    report = st.rehearsal_report(record, variant)
    assert "- Actions per phase (self.phase when get_action was called), in order of first appearance: 'reach' 2, 'lift' 1." in report
    assert "- Phase sequence (runs of consecutive actions): 'reach' x2 -> 'lift' x1." in report
    assert f"- Over the executed steps (the last action's steps not included): tool center point z from {min(z):.3f} to {max(z):.3f} m" in report
    assert "- Result: failure: the benchmark ended the episode as a failure." in report


def test_rehearsal_wrapper_without_self_phase(tmp_path):
    entry, variant = st.rehearsal_package(tmp_path, "BinFill", UNPHASED, caps())
    assert variant == {"phase": True, "chunk": True}
    report = st.rehearsal_report(episode(load_module(str(entry)).WorkingMemoryTracker()), variant)
    assert "- Phases: the program has no self.phase." in report


def test_rehearsal_wrapper_without_readable_signatures_adds_no_step_methods(tmp_path):
    code = PHASED.replace("class WorkingMemoryTracker", "def keep(f):\n    return f\n\n\nclass WorkingMemoryTracker")
    code = code.replace("    def set_task(", "    @keep\n    def set_task(")
    assert st.tracker_accepts(code) is None
    entry, variant = st.rehearsal_package(tmp_path, "BinFill", code, caps())
    assert variant == {"phase": True, "chunk": False} and "def update_step" not in entry.read_text()
    record = episode(load_module(str(entry)).WorkingMemoryTracker())
    assert "chunk" not in json.loads(record["history"][0]["state_after"])
    assert "could not be read in this rehearsal." in st.rehearsal_report(record, variant).splitlines()[-1]


SELF_SUMMARY = HEAD + '''class WorkingMemoryTracker(BaseMemoryTracker):
    def set_task(self, task_goal, initial_obs=None):
        self.phase = "reach"
        self.n = 0
        self.seen = [self.get_context_summary()]

    def get_action(self):
        return ExecutionAction(subgoal_prompt=None, step_budget=16, language_mode="symbolic",
                               notes=self.get_context_summary() + " | " + " ".join(self.seen))

    def update_step(self, step_idx, subgoal, outcome):
        self.n += 1
        self.seen.append(self.get_context_summary())

    def get_context_summary(self):
        return f"n={self.n}"
'''
GET_ACTION_ONLY = PHASED.replace('language_mode="symbolic")', 'language_mode="symbolic", notes=self.get_context_summary())')
GET_ACTION_ONLY = GET_ACTION_ONLY.replace("class WorkingMemoryTracker", "def keep(f):\n    return f\n\n\nclass WorkingMemoryTracker")
GET_ACTION_ONLY = GET_ACTION_ONLY.replace("    def set_task(", "    @keep\n    def set_task(")


@pytest.mark.parametrize("code, chunk", [(SELF_SUMMARY, True), (GET_ACTION_ONLY, False)])
def test_rehearsal_wrapper_leaves_the_programs_own_summary_calls_unchanged(tmp_path, code, chunk):
    entry, variant = st.rehearsal_package(tmp_path / "wrapped", "BinFill", code, caps())
    assert variant == {"phase": True, "chunk": chunk}
    plain = write_package(tmp_path / "plain", st.package_files("BinFill", code, "fm-probe"))
    wrapped, unwrapped = (episode(load_module(str(e)).WorkingMemoryTracker()) for e in (entry, plain))
    assert [h["action"] for h in wrapped["history"]] == [h["action"] for h in unwrapped["history"]]
    assert wrapped["history"][1]["action"]["notes"].startswith("n=1")
    assert json.loads(wrapped["history"][1]["state_before"])["summary"] == "n=1"
    if chunk:
        assert wrapped["history"][2]["action"]["notes"] == "n=2 | n=0 n=1 n=2"


def test_rehearsal_package_falls_back_to_the_program_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(CodeVerifier, "verify_package", staticmethod(lambda entry, caps, **kw: (False, "no")))
    entry, variant = st.rehearsal_package(tmp_path, "BinFill", PHASED, caps())
    assert variant == {"phase": False, "chunk": False} and entry.parent.name == "pkg_unwrapped"
    assert entry.read_text() == PHASED


# --- rehearsal report --------------------------------------------------------------------------------------------

def summary(phase, chunk=None):
    return json.dumps({"summary": "s", "has_phase": phase is not None, "phase": repr(phase), "chunk": chunk})


def step(phase, control="policy", execution=None, chunk=(0.02, 0.2, 0.0, 0.08), after=True):
    h = {"action": {"control": control}, "execution": execution or {}, "state_before": summary(phase)}
    if after:
        h["state_after"] = summary(phase, list(chunk))
    return h


def test_report_counts_phases_long_stays_motions_and_ranges():
    history = [step("reach"), step("reach", "move", {"primitive": "move", "primitive_status": "reached"}, (0.1, 0.3, 0.07, 0.08))]
    history += [step("grasp") for _ in range(21)] + [step("lift", after=False)]
    record = {"status": "failure", "termination_reason": "environment_step_budget_exhausted", "history": history,
              "task_goal": "g", "total_steps": 1300}
    lines = st.rehearsal_report(record, {"phase": True, "chunk": True}).splitlines()
    assert lines == [
        "- Task goal of this episode: g", "- Result: failure: the 1300-step limit was reached.",
        "- Steps executed: 1300 of 1300, in 24 actions.", "- Actions by control: policy 23, move 1.",
        "- Scripted motion outcomes: move reached 1.", "- No runtime guard runs in this evaluation, so no motion was rejected.",
        "- Actions per phase (self.phase when get_action was called), in order of first appearance: 'reach' 2, 'grasp' 21, 'lift' 1.",
        "- Phase sequence (runs of consecutive actions): 'reach' x2 -> 'grasp' x21 -> 'lift' x1.",
        "- Stays of more than 20 consecutive actions in one phase: 'grasp' for 21 actions from action 3.",
        "- Over the executed steps (the last action's steps not included): tool center point z from 0.020 to 0.300 m; "
        "gripper opening from 0.000 to 0.080 m."]


def test_report_truncates_long_phase_sequences_and_reads_results():
    history = [step("a" if i % 2 else "b") for i in range(st.MAX_RUNS + 5)]
    report = st.rehearsal_report({"status": "success", "history": history, "total_steps": 5, "task_goal": "g"},
                                 {"phase": True, "chunk": True})
    assert "-> ... (5 more runs)." in report and "- Result: success: the benchmark reported success." in report
    assert "one phase: none." in report
    error = st.rehearsal_report({"status": "candidate_error", "termination_reason": "ValueError: x", "history": []},
                                {"phase": True, "chunk": True})
    assert "- Result: the program raised ValueError: x." in error and "- Actions by control: none." in error
    assert "- Phases: self.phase could not be read in this rehearsal." in error
    abort = st.rehearsal_report({"status": "failure", "termination_reason": "gave up", "history": [step("x")]},
                                {"phase": False, "chunk": False})
    assert "the program returned abort_reason 'gave up'" in abort and "self.phase could not be read" in abort
    assert "could not be read in this rehearsal." in abort.splitlines()[-1]


def test_rehearsal_message_formats():
    message = st.REHEARSAL.format(episode=st.REHEARSAL_EPISODE, report="- line")
    assert "training episode 0 of this task" in message and "\n- line\n" in message
    assert message.endswith("The checks run again on the returned file.")


# --- synthesis flow with a fake model ----------------------------------------------------------------------------

class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls, self.models = list(replies), [], self

    def generate_content(self, model, contents, config):
        self.calls.append(list(contents))
        text = self.replies.pop(0)
        return SimpleNamespace(text=text, candidates=[SimpleNamespace(content=("model", text))], usage_metadata=None)


def reply(name):
    return f"Here it is.\n```python\n# {name}\n```"


REHEARSED = {"status": "failure", "termination_reason": "environment_step_budget_exhausted", "history": [],
             "task_goal": "g", "total_steps": 1300, "success": False}


def synthesize(tmp_path, monkeypatch, replies, t_cell="reh", repairs=1):
    monkeypatch.setattr(st, "train_goals", lambda task, h5: ["put one red cube into the bin"])
    monkeypatch.setattr(st, "check_kinematics", lambda task, episodes, h5: (0.0, 0.0))
    monkeypatch.setattr(st, "first_frame", lambda task, episode, h5: np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(st, "probe", lambda client, args, contents, config, frames, vision: (
        contents, {"status": "ok", "phrases": ["cube"], "rounds": [], "n_candidates": [0]}))

    def checks(entry, task, caps, goals, replay_ids, h5_dir, vision, graph, structure):
        code = Path(entry).read_text()
        return (None, {"replayed": code.strip()}) if code.startswith("# GOOD") else ("Preflight: bad", None)
    monkeypatch.setattr(st, "run_checks", checks)
    rehearsed = []

    def package(root, task, code, caps):
        rehearsed.append(code)
        return root / "pkg0" / "tracker.py", {"phase": True, "chunk": True}
    monkeypatch.setattr(st, "rehearsal_package", package)
    monkeypatch.setattr(st, "run_rehearsal", lambda args, task, entry, root: (REHEARSED, 2, [{"attempt": 1}]))
    args = SimpleNamespace(variant="fm-probe", primitives=True, guard=False, e4="N", structure=None, t_cell=t_cell,
                           h5_dir="h5", out_dir=str(tmp_path / "out"), pre_out_dir=str(tmp_path / "pre"), model="m",
                           repairs=repairs)
    vision = SimpleNamespace(config=FM_SERVER, reset_stats=lambda: None, stats=lambda: {"calls": {}})
    client = FakeClient(replies)
    info = st.synthesize(client, args, "BinFill", DIGEST, {}, None, vision)
    return info, client, rehearsed


def program(tmp_path, which):
    return (tmp_path / which / "BinFill" / "tracker.py").read_text()


def test_reh_revised_program_replaces_the_first_and_the_first_is_kept_as_pre(tmp_path, monkeypatch):
    info, client, rehearsed = synthesize(tmp_path, monkeypatch, [reply("GOOD1"), reply("GOOD2")])
    assert program(tmp_path, "out") == "# GOOD2\n" and program(tmp_path, "pre") == "# GOOD1\n" and rehearsed == ["# GOOD1\n"]
    assert info["status"] == "ok" and [r["round"] for r in info["rounds"]] == [0, 1]
    assert info["offline_replay_summary"] == {"replayed": "# GOOD2"}
    r = info["rehearsal"]
    assert r["status"] == "revised" and r["attempts"] == 2 and r["infra_errors"] == [{"attempt": 1}]
    assert r["episode"] == 0 and r["episode_in_digest"] is True and r["dir"].startswith("rehearsal/") and r["rounds"] == 1
    assert r["termination"] == {"status": "failure", "termination_reason": "environment_step_budget_exhausted",
                                "total_steps": 1300, "success": False}
    message = st.REHEARSAL.format(episode=0, report=st.rehearsal_report(REHEARSED, {"phase": True, "chunk": True}))
    asked = client.calls[1]
    assert asked[-2] == ("model", reply("GOOD1")) and asked[-1].parts[0].text == message
    pre = json.loads((tmp_path / "pre/BinFill/synthesis.json").read_text())
    assert pre["status"] == "ok" and "rehearsal" not in pre and [x["round"] for x in pre["rounds"]] == [0]
    assert r["pre_package_hash"] == pre["package_hash"] != info["package_hash"]
    transcript = json.loads((tmp_path / "out/BinFill/transcript.json").read_text())
    assert transcript["rehearsal_message"] == message and len(transcript["rounds"]) == 2
    assert "rehearsal_message" not in json.loads((tmp_path / "pre/BinFill/transcript.json").read_text())


def test_reh_unchanged_program(tmp_path, monkeypatch):
    info, _, _ = synthesize(tmp_path, monkeypatch, [reply("GOOD1"), reply("GOOD1")])
    assert info["rehearsal"]["status"] == "unchanged" and info["package_hash"] == info["rehearsal"]["pre_package_hash"]


def test_reh_failed_self_debug_reverts_to_the_first_program(tmp_path, monkeypatch):
    info, client, _ = synthesize(tmp_path, monkeypatch, [reply("GOOD1"), reply("BAD"), reply("BAD")])
    assert program(tmp_path, "out") == "# GOOD1\n" and info["rehearsal"]["status"] == "rehearsal_reverted"
    assert [r["round"] for r in info["rounds"]] == [0, 1, 2] and info["status"] == "ok"
    assert info["offline_replay_summary"] == {"replayed": "# GOOD1"}
    assert info["package_hash"] == info["rehearsal"]["pre_package_hash"] and not client.replies


def test_reh_is_not_run_after_a_failed_first_synthesis(tmp_path, monkeypatch):
    info, _, rehearsed = synthesize(tmp_path, monkeypatch, [reply("BAD"), reply("BAD")])
    assert info["status"] == "synthesis_failed" and info["rehearsal"] == {"status": "not_run"} and rehearsed == []
    assert program(tmp_path, "out") == st.FALLBACK == program(tmp_path, "pre")


def test_without_reh_the_outputs_keep_their_form(tmp_path, monkeypatch):
    info, _, rehearsed = synthesize(tmp_path, monkeypatch, [reply("BAD"), reply("GOOD1")], t_cell=None)
    assert list(info) == ["probe", "status", "rounds", "package_hash", "kinematics_max_error", "request_sha256",
                          "train_goals", "replay_episodes", "offline_replay_summary"]
    assert info["status"] == "ok" and rehearsed == [] and not (tmp_path / "pre").exists()
    assert list(json.loads((tmp_path / "out/BinFill/transcript.json").read_text())) == ["request", "rounds", "probe"]
    assert sorted(p.name for p in (tmp_path / "out/BinFill").iterdir()) == [
        "bundle.json", "camera.py", "kinematics.py", "tracker.py", "transcript.json"]


# --- CLI ---------------------------------------------------------------------------------------------------------

def cli(tmp_path, *flags):
    digest = tmp_path / "digest.json"
    digest.write_text(json.dumps({"BinFill": DIGEST}))
    return subprocess.run([sys.executable, str(ROOT / "scripts/synthesize_trackers.py"), "--digest", str(digest),
                           "--out_dir", str(tmp_path / "out"), "--variant", "fm-probe", "--fm_url", "http://localhost:1",
                           *flags], capture_output=True, text=True)


REH = ["--t_cell", "reh", "--pre_out_dir", "PRE", "--policy_port", "1", "--checkpoint", "ckpt"]


@pytest.mark.parametrize("flags,message", [
    (["--primitives", "--t_cell", "macro"], "--t_cell goes with --primitives --fsm_norm"),
    (["--primitives", "--fsm_norm", "--recipes", "--t_cell", "wd"], "--t_cell goes with --primitives --fsm_norm"),
    (["--primitives", "--fsm_norm", "--structure", "tr", "--t_cell", "wd"], "does not go with the e4"),
    (["--primitives", "--fsm_norm", "--t_cell", "reh"], "--t_cell reh needs --pre_out_dir"),
    (["--primitives", "--fsm_norm", "--t_cell", "reh", "--pre_out_dir", "x", "--policy_port", "1"], "--t_cell reh needs"),
    (["--primitives", "--fsm_norm", "--t_cell", "wd", "--pre_out_dir", "x"], "--t_cell reh needs"),
    (["--primitives", "--fsm_norm", "--t_cell", "wd", "--checkpoint", "x"], "--t_cell reh needs"),
    (["--primitives", "--fsm_norm", *REH[:3], "OUT", *REH[4:]], "--pre_out_dir must differ"),
    (["--primitives", "--fsm_norm", "--t_cell", "wd", "--adapter_config", str(E2A)], "--t_cell wd needs an adapter config"),
    (["--primitives", "--fsm_norm", "--adapter_config", str(CONFIGS / "policy_symbolic_grounded_e5wd.json")],
     "--t_cell wd needs an adapter config"),
    (["--primitives", "--fsm_norm", "--t_cell", "macro", "--adapter_config", str(E2A)], "--t_cell macro needs an adapter"),
    (["--primitives", "--fsm_norm", "--t_cell", "perc", "--adapter_config", str(CONFIGS / "policy_symbolic_grounded_e5macro.json")],
     "--t_cell macro needs an adapter"),
])
def test_cli_refuses_bad_t_cell_flags(tmp_path, flags, message):
    flags = [str(tmp_path / "out") if f == "OUT" else str(tmp_path / "pre") if f == "PRE" else f for f in flags]
    out = cli(tmp_path, *flags)
    assert out.returncode == 2 and message in out.stderr, out.stderr[-500:]


# --- review ------------------------------------------------------------------------------------------------------

PICK = {"control": "pick", "step_budget": 120, "language_mode": None, "stop_override": False, "abort_reason": None,
        "spatial_focus": None, "policy_prompt": None, "history_stride": 1}


def test_review_counts_macros_as_motions_only_with_the_flag():
    assert "control='pick'" in rt.off_contract(PICK, primitives=True, task="BinFill")
    assert rt.off_contract(PICK, primitives=True, task="BinFill", macros=True) == []
    assert rt.off_contract({**PICK, "control": "push"}, primitives=True, task="BinFill", macros=True) == []
    assert rt.off_contract(PICK, primitives=True, task="PatternLock", macros=True) == ["control='pick' on a stick task"]


def test_review_allows_the_perception_tools_when_listed():
    source = HEAD + "def f(vision_tool):\n    return vision_tool.get_scene_graph(1, 2, 3, 4, 'x')\n"
    assert rt.static_findings(source, allowed=FM_TOOLS) == [f"line {len(HEAD.splitlines()) + 2}: vision_tool.get_scene_graph"]
    assert rt.static_findings(source, allowed=FM_TOOLS | PERC3D_TOOLS) == []


@pytest.mark.parametrize("argv,message", [(["x", "--macros"], "--macros go with --primitives"),
                                          (["x", "--fm_tools", "detect,track,get_scene_graph"], "needs --fm_url"),
                                          (["x", "--fm_url", "http://x", "--fm_tools", "detect,segment"], "non-empty subset")])
def test_review_cli_refusals(capsys, argv, message):
    with pytest.raises(SystemExit):
        rt.main(argv)
    assert message in capsys.readouterr().err


def test_rehearsal_sources_parse():
    ast.parse(st.REHEARSAL_WRAPPER.replace("<<PHASE>>", "True").replace("<<ACCEPTS>>", "None").replace("<<STEP_METHODS>>", ""))

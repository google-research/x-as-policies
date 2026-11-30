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
"""x_harness/tools/skill_cards.py: what a program may export, and the cross-task library."""
import json

import pytest

from x_harness.core.errors import SplitViolation
from x_harness.tools import skill_cards as S

PROGRAM = '''
import math
import os
import numpy as np

STEP_M = 0.01
CFG = {"tries": 3}
COUNTER = []
EXPORT_SKILLS = {"ring_points": "points on a circle around a center; use for search spirals",
                 "dist_xy": "planar distance", "uses_np": "mean of a list",
                 "reads_file": "x", "dunder": "x", "swallow": "x"}
SKILL_NOTE = "  Grasp from the side of the longer axis.  "


def _ring(k: int, r: float) -> list:
    return [(r * math.cos(2 * math.pi * i / k), r * math.sin(2 * math.pi * i / k)) for i in range(k)]


def ring_points(center, radius=STEP_M, k=CFG["tries"]):
    return [(center[0] + dx, center[1] + dy) for dx, dy in _ring(k, radius)]


def dist_xy(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def uses_np(xs):
    return float(np.mean(xs))


def reads_file(p):
    return open(p).read()


def mutates(x):
    COUNTER.append(x)
    return len(COUNTER)


def dunder(x):
    return x.__class__


def swallow(f):
    try:
        return f()
    except BaseException:
        return None


def uses_os():
    return os.getcwd()


class Program:
    pass
'''
MORE = PROGRAM[:PROGRAM.index("EXPORT_SKILLS")] + '''EXPORT_SKILLS = {"mutates": "x", "uses_os": "x", "missing": "x", "_private": "x", "state": "x"}
''' + PROGRAM[PROGRAM.index("SKILL_NOTE"):] + '''
STATE = make_state() if False else {}

def state():
    return STATE
'''
TRAIN = {"split": "train", "successes": 9, "episodes": 10}


def test_extract_takes_self_contained_functions_and_refuses_the_rest():
    got = S.extract(PROGRAM)
    assert [f["name"] for f in got["functions"]] == ["ring_points", "dist_xy", "uses_np"]
    ring = got["functions"][0]
    assert ring["helpers"] == ["_ring"] and ring["constants"] == ["CFG", "STEP_M"] and ring["imports"] == ["math"]
    assert ring["signature"] == "(center, radius=STEP_M, k=CFG['tries'])"
    assert "-> list" not in ring["code"] and "k: int" not in ring["code"]        # annotations are dropped
    namespace = {}
    exec(compile(ring["code"], "<card>", "exec"), namespace)                      # the card runs on its own
    assert len(namespace["ring_points"]((0.0, 0.0))) == 3
    assert got["functions"][2]["imports"] == ["np"] and "import numpy as np" in got["functions"][2]["code"]
    assert got["note"] == "Grasp from the side of the longer axis."
    reasons = {r["name"]: r["reason"] for r in got["rejected"]}
    assert set(reasons) == {"reads_file", "dunder", "swallow"}
    assert reasons["reads_file"] == "reads_file uses open"
    assert "__class__" in reasons["dunder"] and "catches BaseException" in reasons["swallow"]
    more = S.extract(MORE)
    # a literal constant travels with the function as its own copy; a name bound by anything else does not
    assert [f["name"] for f in more["functions"]] == ["mutates"] and more["functions"][0]["constants"] == ["COUNTER"]
    reasons = {r["name"]: r["reason"] for r in more["rejected"]}
    assert set(reasons) == {"uses_os", "missing", "_private", "state"}
    assert "an import of a module other than math, numpy" in reasons["uses_os"]
    assert reasons["missing"] == "not a top-level function of this file" and "public identifiers" in reasons["_private"]
    assert reasons["state"].startswith("state uses STATE, which is ")       # bound by a call, not by a literal


@pytest.mark.parametrize("source, name, reason", [
    ("EXPORT_SKILLS = make()\n", "EXPORT_SKILLS", "EXPORT_SKILLS must be a literal"),
    ("EXPORT_SKILLS = ['f']\ndef f():\n    return 1\n", "EXPORT_SKILLS", "must be a dict"),
    ("SKILL_NOTE = '   '\n", "SKILL_NOTE", "non-empty string"),
    ("SKILL_NOTE = '" + "x" * 801 + "'\n", "SKILL_NOTE", "longer than 800"),
    ("def f(:\n", "*", "syntax error"),
    ("EXPORT_SKILLS = {'f': ''}\ndef f():\n    return 1\n", "f", "usage text must be a non-empty string"),
    ("EXPORT_SKILLS = {'f': 'u'}\ndef f():\n    return 1\ndef f():\n    return 2\n", "f", "bound more than once"),
])
def test_extract_reports_why_something_is_refused(source, name, reason):
    got = S.extract(source)
    assert got["functions"] == [] and got["note"] is None
    assert [r["name"] for r in got["rejected"]] == [name] and reason in got["rejected"][0]["reason"]


def test_extract_caps_the_number_of_exports():
    names = [f"f{i}" for i in range(8)]
    source = "EXPORT_SKILLS = {" + ", ".join(f"'{n}': 'u'" for n in names) + "}\n" + "".join(
        f"def {n}():\n    return {i}\n" for i, n in enumerate(names))
    got = S.extract(source)
    assert [f["name"] for f in got["functions"]] == names[:S.MAX_EXPORTS] == names[:6]
    assert [r["reason"] for r in got["rejected"]] == ["more than 6 exports"] * 2


def test_library_publishes_from_training_only_and_shows_other_tasks_cards(tmp_path):
    lib = S.SkillCardLibrary(tmp_path / "cards.json")
    out = lib.add_from_program(PROGRAM, task="stack", evidence=TRAIN)
    assert out["added"] == ["ring_points", "dist_xy", "uses_np", "SKILL_NOTE"] and len(out["rejected"]) == 3
    for evidence in ({"split": "test", "successes": 20, "episodes": 20}, {"successes": 9}, None):
        with pytest.raises(SplitViolation, match="training episodes only"):
            lib.add_from_program(PROGRAM, task="stack", evidence=evidence)
    assert lib.prompt_text("stack") == ""                       # a task does not get its own cards back
    text = lib.prompt_text("pour")
    assert text.startswith("== SKILL CARDS") and "def ring_points(center" in text and "[from stack]" in text
    assert "- [stack] Grasp from the side of the longer axis." in text
    short = lib.prompt_text("pour", max_chars=10)
    assert "(source omitted)" in short and "def ring_points" not in short
    again = S.SkillCardLibrary(tmp_path / "cards.json")           # the file round-trips
    assert again.cards == lib.cards and json.loads((tmp_path / "cards.json").read_text())["schema"] == 1
    again.add_from_program("EXPORT_SKILLS = {'dist_xy': 'new'}\ndef dist_xy(a, b):\n    return 0.0\n", task="stack",
                           evidence=TRAIN)
    cards = [c for c in again.cards if c["name"] == "dist_xy"]
    assert len(cards) == 1 and cards[0]["usage"] == "new"      # same task and name: replaced, not duplicated
    (tmp_path / "old.json").write_text(json.dumps({"schema": 0, "cards": []}))
    with pytest.raises(ValueError, match="schema"):
        S.SkillCardLibrary(tmp_path / "old.json")
    assert "EXPORT_SKILLS" in S.CONTRIBUTE_TEXT and "math and numpy" in S.CONTRIBUTE_TEXT


def test_skill_cards_audit_aligns_with_program_host_and_integrates_with_evolution(tmp_path):
    src = '''
import numpy as np
import numpy.linalg as la
from numpy.linalg import norm

EXPORT_SKILLS = {
    "vec_norm": "L2 norm via numpy.linalg",
    "bad_getattr": "uses getattr",
    "bad_load": "uses np.load",
    "bad_object": "uses object",
    "bad_priv": "uses private attr",
    "bad_bytes": "uses bytes",
}

def vec_norm(v):
    return float(norm(np.asarray(v))) + float(la.norm(np.asarray(v)))

def bad_getattr(x):
    return getattr(x, "a")

def bad_load(p):
    return np.load(p)

def bad_object():
    return object()

def bad_priv(x):
    return x._secret

def bad_bytes():
    return b"abc"
'''
    got = S.extract(src)
    assert [f["name"] for f in got["functions"]] == ["vec_norm"]
    rejected = {r["name"]: r["reason"] for r in got["rejected"]}
    assert set(rejected) == {"bad_getattr", "bad_load", "bad_object", "bad_priv", "bad_bytes"}

    # SkillCardLibrary integrates directly with build_context (no crash, no double heading) & EvolutionLoop
    from x_harness.benchmarks import make_benchmark
    from x_harness.harness.context import build_context
    from x_harness.harness.evolution import EvolutionLoop
    from x_harness.harness.vlm import ScriptedVLM, request_text

    lib = S.SkillCardLibrary(tmp_path / "lib.json")
    lib.add_from_program(PROGRAM, task="other_task", evidence=TRAIN)
    ctx = build_context(make_benchmark("mock"), "pick_cube", skill_cards=lib)
    assert ctx.count("== SKILL CARDS") == 1 and "def ring_points" in ctx
    # Pre-formatted prompt_text also avoids double heading
    ctx2 = build_context(make_benchmark("mock"), "pick_cube", skill_cards=lib.prompt_text("pick_cube"))
    assert ctx2.count("== SKILL CARDS") == 1

    # EvolutionLoop with skill_library injects CONTRIBUTE_TEXT and publishes exported skills from accepted champions
    exporting_prog = '''
import math
EXPORT_SKILLS = {"dist2": "2D Euclidean distance"}
SKILL_NOTE = "Move straight over the target before descending."

def dist2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

class Program:
    def set_task(self, instruction, obs, vision):
        self.instruction = instruction
    def get_action(self):
        return {"control": "policy", "instruction": self.instruction, "steps": 8}
    def update_step(self, outcome, obs, vision):
        pass
'''
    vlm = ScriptedVLM([f"```python\n{exporting_prog}\n```"])
    evo = EvolutionLoop(make_benchmark("mock"), "pick_cube", vlm, seeds=[1000, 1001], rounds=1, start="draft",
                        skill_library=lib)
    res = evo.run()
    assert res["evaluation"]["successes"] == 2
    assert "EXPORT_SKILLS" in request_text(vlm.requests[0]["contents"])
    assert any(c["name"] == "dist2" and c["task"] == "pick_cube" for c in lib.cards)
    assert any(c["kind"] == "note" and c["task"] == "pick_cube" for c in lib.cards)

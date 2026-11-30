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
"""The program host: what the audit refuses, the guarded builtins, deadlines, and how failures are reported."""
import threading
import time

import pytest

from x_harness.core.errors import InfrastructureError, ProgramError
from x_harness.program.contract import CONTRACT_TEXT, METHODS, check_action_shape
from x_harness.program.host import AuditError, AuditLimits, ProgramHost, audit_source

GOOD = '''
import math
import numpy as np


class Program:
    def set_task(self, instruction, obs, vision):
        self.n = 0
        self.goal = np.asarray(obs["goal"], dtype=float)

    def get_action(self):
        self.n += 1
        return {"control": "move", "xyz": [float(v) for v in self.goal], "note": f"step {self.n}"}

    def update_step(self, outcome, obs, vision):
        self.last = outcome
'''

# The example program printed in the paper (supplementary, "Example Policy Code"), with the removed lines filled
# by placeholders so that it is a complete module.
PAPER_EXAMPLE = '''
class Program:
  def set_task(self, instruction, obs, vision):
    front_cam = obs["cameras"]["front"]
    sg = vision.get_scene_graph(
        front_cam["rgb"], front_cam["depth"],
        front_cam["K"], front_cam["T_w2c"],
        ["box", "wooden box", "peg", "cylinder",
         "block"], threshold=0.15)
    grasp_end, pick_r, pick_c = "left", 0, 0
    insert_side, box_r, box_c = "right", 0, 0
    self.subgoal_pick = f"pick up the peg by \\
grasping the {grasp_end} end at <{pick_r}, {pick_c}>"
    self.subgoal_insert = f"insert the peg from \\
the {insert_side} side at <{box_r}, {box_c}>"
    self.phase = "PICK"
    self.pick_actions = 0
    self.held_confirmed = False

  def get_action(self):
    if self.phase == "PICK":
      self.pick_actions += 1
      return {"control": "policy", "steps": 110,
              "instruction": self.subgoal_pick}
    elif self.phase == "INSERT":
      return {"control": "policy", "steps": 180,
              "instruction": self.subgoal_insert}

  def update_step(self, outcome, obs, vision):
    tcp = obs.get("tcp", {})
    opening = tcp.get("gripper_opening_m", 0.08)
    if tcp.get("holding", False) or \\
       (0.005 <= opening <= 0.05):
      self.held_confirmed = True
    if self.phase == "PICK":
      if self.held_confirmed:
        self.phase = "INSERT"
      elif self.pick_actions < 2:
        pass
      else:
        self.phase = "INSERT"
'''


def program(body, head=""):
    """A complete program whose get_action runs `body`."""
    lines = "\n".join("        " + line for line in body.strip().splitlines())
    return (f"{head}\nclass Program:\n    def set_task(self, instruction, obs, vision):\n        self.obs = obs\n\n"
            f"    def get_action(self):\n{lines}\n\n    def update_step(self, outcome, obs, vision):\n        pass\n")


def test_a_good_program_loads_and_runs():
    assert audit_source(GOOD) == []
    host = ProgramHost(GOOD)
    host.new()
    host.call("set_task", "go", {"goal": [0.1, 0.2, 0.3]}, None)
    action = host.call("get_action")
    assert action == {"control": "move", "xyz": [0.1, 0.2, 0.3], "note": "step 1"}
    host.call("update_step", {"control": "move", "status": "ok"}, {}, None)
    assert host.instances == 1 and len(host.sha256) == 64
    assert set(host.latency()) == {"load", "set_task", "get_action", "update_step"}


@pytest.mark.parametrize("head, body, needle", [
    ("import os", "return {}", "import of 'os'"),
    ("import subprocess", "return {}", "import of 'subprocess'"),
    ("from numpy import load", "return {}", "import of 'numpy.load'"),
    ("from . import x", "return {}", "relative import"),
    ("", "return open('/etc/passwd').read()", "name 'open'"),
    ("", "return eval('1')", "name 'eval'"),
    ("", "return getattr(self, 'x')", "name 'getattr'"),
    ("", "return ().__class__", "dunder attribute"),
    ("", "return __builtins__", "name '__builtins__'"),
    ("", "return self.obs._hidden", "private attribute"),
    ("import numpy as np", "return np.load('x.npy')", "attribute .load"),
    ("", "try:\n    return {}\nexcept:\n    return {}", "bare except"),
    ("", "try:\n    return {}\nexcept BaseException:\n    return {}", "except BaseException"),
    ("", "try:\n    return {}\nexcept (ValueError, KeyboardInterrupt):\n    return {}", "except KeyboardInterrupt"),
    ("", "return b'abc'", "bytes literal"),
])
def test_the_audit_refuses(head, body, needle):
    problems = audit_source(program(body, head))
    assert any(needle in p for p in problems), problems
    with pytest.raises(AuditError):
        ProgramHost(program(body, head))


def test_the_audit_refuses_async_and_bad_shapes():
    assert any("async" in p for p in audit_source(GOOD + "\nasync def f():\n    pass\n"))
    assert audit_source("x = 1") == ["the source must define exactly one top-level class Program"]
    assert any("syntax error" in p for p in audit_source("class Program:\n  def"))
    assert audit_source(None) == ["source must be text"]
    missing = audit_source("class Program:\n    def get_action(self):\n        return {}\n")
    assert "Program.set_task is missing" in missing and "Program.update_step is missing" in missing
    wrong = audit_source(GOOD.replace("def get_action(self):", "def get_action(self, extra):"))
    assert wrong == ["Program.get_action must take exactly 1 positional parameters (self included)"]
    needs_args = GOOD.replace("class Program:", "class Program:\n    def __init__(self, a):\n        pass\n")
    assert "Program() must be constructible without arguments" in audit_source(needs_args)


def test_json_is_computation_and_self_private_is_allowed():
    src = program("self._count = 1\nreturn json.loads(json.dumps({'control': 'hold', 'steps': self._count}))",
                  "import json")
    assert audit_source(src) == []
    host = ProgramHost(src)
    assert host.call("get_action") == {"control": "hold", "steps": 1}


def test_size_limits():
    limits = AuditLimits(source_max=10_000, num_const_max=5, table_max=3, str_max=10, str_total_max=40)
    table = program("return {'control': 'move', 'xyz': [0.1, 0.2, 0.3, 0.4]}")
    assert any("literal table" in p for p in audit_source(table, limits=limits))
    assert any("string literal of" in p for p in audit_source(program("return 'a much longer string'"), limits=limits))
    many = program("a = 1\nb = 2\nc = 3\nd = 4\ne = 5\nf = 6\nreturn {}")
    assert any("numeric literals" in p for p in audit_source(many, limits=limits))
    assert audit_source("x" * 20, limits=AuditLimits(source_max=10)) == ["source has 20 characters (limit 10)"]
    assert audit_source(table) == []                      # the default limits do not count literals


def test_guarded_builtins_at_run_time():
    # Names the audit cannot see as banned are still not there when the program runs.
    host = ProgramHost(program("return {'control': chr(104) + 'old', 'steps': len(str(print('x')))}"))
    assert host.call("get_action") == {"control": "hold", "steps": 4}          # print is a no-op that returns None
    lazy = program("import math\nimport colorsys\nreturn {}")
    host = ProgramHost(lazy, allowed_imports=("math", "colorsys"))
    assert host.call("get_action") == {}
    host = ProgramHost(program("import math\nreturn {}"))
    host.allowed_imports = ()                                                  # the run-time guard, on its own
    with pytest.raises(ProgramError, match="ImportError"):
        host.call("get_action")


def test_a_failure_names_the_programs_line():
    src = program("values = [1, 2]\nreturn values[5]")
    host = ProgramHost(src, name="candidate.py")
    line = src.splitlines().index("        return values[5]") + 1
    with pytest.raises(ProgramError) as info:
        host.call("get_action")
    assert f"get_action: IndexError: list index out of range (candidate.py line {line})" == str(info.value)


def test_infrastructure_errors_pass_through():
    class Vision:
        def detect(self, image, text):
            raise InfrastructureError("perception server is down")

    src = GOOD.replace("self.n = 0", "self.n = 0\n        vision.detect(None, 'cube')")
    host = ProgramHost(src)
    with pytest.raises(InfrastructureError, match="perception server is down"):
        host.call("set_task", "go", {"goal": [0, 0, 0]}, Vision())


SLOW = program("while True:\n    pass")


def test_deadline_on_the_main_thread():
    host = ProgramHost(SLOW, deadlines={"get_action": 0.2})
    t0 = time.perf_counter()
    with pytest.raises(ProgramError, match="get_action: no return within 0.2 s"):
        host.call("get_action")
    assert time.perf_counter() - t0 < 5.0
    assert host.stuck is None                               # the call was interrupted, the host can go on
    with pytest.raises(ProgramError, match="no return within"):
        host.call("get_action")


def test_nested_deadline_on_main_thread_preserves_enclosing_deadline():
    from x_harness.program.host import call_guarded

    class NestedVision:
        def detect(self, image, text):
            return call_guarded("inner_hook", lambda: [{"label": "ok"}], 5.0)

    src = ("class Program:\n"
           "    def set_task(self, instruction, obs, vision):\n"
           "        vision.detect(None, 'ok')\n"
           "        while True:\n"
           "            pass\n"
           "    def get_action(self):\n"
           "        return {'control': 'done'}\n"
           "    def update_step(self, outcome, obs, vision):\n"
           "        pass\n")
    host = ProgramHost(src, deadlines={"set_task": 0.25})
    t0 = time.perf_counter()
    with pytest.raises(ProgramError, match="set_task: no return within 0.25 s"):
        host.call("set_task", "go", {}, NestedVision())
    assert time.perf_counter() - t0 < 2.0


def test_deadline_in_a_worker_thread_marks_the_host_stuck():
    src = program("import time\ntime.sleep(1.0)\nreturn {}")
    host = ProgramHost(src, deadlines={"get_action": 0.1}, allowed_imports=("time",))
    host.new()
    seen = {}

    def run():
        for key in ("first", "second"):
            try:
                host.call("get_action")
            except ProgramError as exc:
                seen[key] = str(exc)
    worker = threading.Thread(target=run)
    worker.start()
    worker.join(10)
    assert "no return within 0.1 s" in seen["first"]
    assert "refused, an earlier call (get_action) never returned" in seen["second"]


def test_episode_budget_and_reset():
    host = ProgramHost(GOOD, episode_budget_s=0.0)
    host.new()                                               # the first call is always allowed
    with pytest.raises(ProgramError, match="budget"):
        host.call("get_action")
    host.reset_stats()
    assert host.latency() == {}


def test_new_gives_a_fresh_instance():
    host = ProgramHost(GOOD)
    first = host.new()
    host.call("set_task", "go", {"goal": [0, 0, 0]}, None)
    host.call("get_action")
    second = host.new()
    assert first is not second and not hasattr(second, "n") and host.instances == 2


def test_from_file(tmp_path):
    path = tmp_path / "prog.py"
    path.write_text(GOOD)
    host = ProgramHost.from_file(path)
    assert host.name == "prog.py" and host.source == GOOD


def test_the_papers_printed_example_passes_the_audit_and_runs():
    assert audit_source(PAPER_EXAMPLE) == []

    class Vision:
        def get_scene_graph(self, rgb, depth, K, T_w2c, queries, threshold=0.1):
            return {"objects": []}

    cam = {"rgb": None, "depth": None, "K": None, "T_w2c": None}
    host = ProgramHost(PAPER_EXAMPLE)
    host.call("set_task", "insert the peg", {"cameras": {"front": cam}}, Vision())
    first = host.call("get_action")
    assert first["control"] == "policy" and first["steps"] == 110 and "pick up the peg" in first["instruction"]
    host.call("update_step", {"control": "policy", "status": "ok"}, {"tcp": {"holding": True}}, Vision())
    second = host.call("get_action")
    assert second["steps"] == 180 and "insert the peg" in second["instruction"]


def test_contract_text_and_action_shape():
    assert METHODS == {"set_task": 4, "get_action": 1, "update_step": 4}
    for name in METHODS:
        assert name in CONTRACT_TEXT
    assert check_action_shape({"control": "hold", "steps": 1})["control"] == "hold"
    for bad in (None, [], {"control": 3}, {"control": ""}, {"control": "hold", "note": 5}):
        with pytest.raises(ProgramError):
            check_action_shape(bad)

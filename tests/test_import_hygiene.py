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
"""What the package may import, checked on the source of every tracked Python file.

- Nothing imports the removed `avo_vla` package or the unreleased `e8agent` helpers.
- `XPolicyLab` (an external simulator-side package) is imported nowhere at module level.
"""
import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNED = ("avo_vla", "e8agent")
GUARDED = ("XPolicyLab",)

def tracked_python():
    """The Python files of the repository: git's list when this is a checkout, else every file below the root."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        files = [p for p in out.split() if (ROOT / p).is_file()]
    except (OSError, subprocess.CalledProcessError):
        files = []
    if not files:
        files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*.py")
                 if not any(part.startswith(".") or part in ("build", "dist") for part in p.relative_to(ROOT).parts)]
    return sorted(files)


def imports(path):
    """[(module, at module level?)] of a file."""
    tree = ast.parse((ROOT / path).read_text())
    top = {id(n) for n in tree.body}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(a.name, id(node) in top) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.append((node.module, id(node) in top))
    return found


def checked_files():
    return tracked_python()


def test_nothing_imports_the_removed_packages():
    bad = [(p, m) for p in checked_files() for m, _ in imports(p) if m.split(".")[0] in BANNED]
    assert not bad, bad
    assert len(checked_files()) > 40


def test_external_simulator_packages_are_never_imported_at_module_level():
    bad = [(p, m) for p in checked_files() for m, top in imports(p) if m.split(".")[0] in GUARDED and top]
    assert not bad, bad


LIGHT_MODULES = ["x_harness", "x_harness.__main__", "x_harness.cli", "x_harness.benchmarks.sim", "x_harness.benchmarks._template",
                 "x_harness.benchmarks.real_yam.wire", "x_harness.benchmarks.real_yam.env",
                 "x_harness.benchmarks.real_yam.runtime", "x_harness.benchmarks.real_yam.run",
                 "x_harness.benchmarks.real_yam.vision", "x_harness.tools.metric_depth", "x_harness.tools.tool_bank",
                 "x_harness.tools.geometry.active_geometry", "x_harness.tools.geometry.inhand_geometry",
                 "x_harness.tools.geometry.micro_search", "x_harness.tools.geometry.obb", "x_harness.core.collections",
                 "x_harness.core.stats",
                 "x_harness.policies.transports", "x_harness.harness.vlm", "x_harness.harness.replay",
                 "x_harness.harness.monitor", "x_harness.harness.mcp", "x_harness.harness.sft",
                 "x_harness.benchmarks.simpler.vla_server", "x_harness.benchmarks.vlabench.vla_server"]
LIGHT_MODULES += [f"x_harness.benchmarks.{name}.{part}" for name in
                  ("mock", "libero", "maniskill", "robocasa", "robomme", "robotwin", "simpler", "vlabench", "robodojo",
                   "real_yam") for part in ("tasks", "contract")]
LIGHT_MODULES += [f"x_harness.benchmarks.{name}.{part}" for name in
                  ("libero", "maniskill", "robocasa", "robomme", "robotwin", "simpler", "vlabench")
                  for part in ("perception", "facts")]
PROBE = """
import importlib, json, sys
before = set(sys.modules)
for name in json.loads(sys.argv[1]):
    importlib.import_module(name)
import x_harness
x_harness.make_benchmark("mock").make_episode("pick_cube", 1000).observe()
third = sorted({m.split(".")[0] for m, mod in sys.modules.items()
                if m not in before and not m.startswith("__editable__")
                and "site-packages" in (getattr(mod, "__file__", None) or "")})
print(json.dumps(third))
"""


def test_the_core_imports_with_numpy_alone_and_reads_no_environment_variable():
    """Everything but the simulator env modules and the perception models imports, in a process whose
    environment holds nothing of ours, without pulling in any third-party package but numpy."""
    import json
    import os
    import sys
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-B", "-c", PROBE, json.dumps(LIGHT_MODULES)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == ["numpy"]


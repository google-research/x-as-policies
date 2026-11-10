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

"""Contract review of synthesized tracker packages (I6 / I6-ol / I6-fm), before any val or test rollout.

Checks only what the runner contract fixes, never replay accuracy: every action keeps step_budget 16
and the default control fields, no call to vision_tool, and each tracker call stays well under a
second. Timing comes from an in-process replay of the task's recorded train episodes.

--fm_url (I6-fm, rule registered in the benchmark evaluation protocol before its rollouts): vision_tool.detect and
vision_tool.track are allowed and served by that FM server; the replay passes the camera fields; the
time spent inside those calls is excluded from the per-call limit and reported separately.
--fm_tools track (I6-track) allows only vision_tool.track.
--primitives (E2a, rule registered in the benchmark evaluation protocol before its rollouts): an action may also be a
move / press motion. The static check then leaves control and step_budget to the replay, where every
policy action must keep step_budget 16 and the defaults above, and every motion may set only control,
target, gripper, yaw, step_budget (1-300) and language_mode (None or "symbolic"). No motion on the stick tasks.
--graph (e4 B, with --primitives): the package is program.py behind the fixed graph interpreter; the static
graph check of program.py (avo_vla/evolution/graph_check.py) must also pass.
--structure coro|tr|bt|pddl|rekep (e5-X, with --primitives): the package is program.py behind that fixed
interpreter; the static structure check (avo_vla/evolution/structure_check.py) must also pass, and the bundled
tracker.py (and bt.py) must be byte-identical to avo_vla/representations/.
e5-T (the benchmark evaluation protocol e5 entry; reviewed as E2a): --macros (TMacro, with --primitives) counts pick / place /
push as motions too; TPerc passes --fm_tools detect,track,get_scene_graph,analyze_demo_video. A TReh
package's rehearsal/ directory is not part of the package and is not reviewed.

Usage: python scripts/review_trackers.py runs/w1/i6/I6_gemini-3-flash-preview [--episodes 0,1] [--tasks A,B]
"""
import argparse
import ast
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from avo_vla.evolution import offline_scorer  # noqa: E402
from avo_vla.evolution.candidate_worker import FM_TOOLS, PERC3D_TOOLS  # noqa: E402
from avo_vla.evolution.packages import load_module  # noqa: E402
from demo_digest import H5_DIR  # noqa: E402

NON_DEFAULT = ("stop_override", "abort_reason", "control", "spatial_focus", "policy_prompt", "history_stride")
DEFAULTS = {"step_budget": 16, "language_mode": "symbolic", "stop_override": False, "abort_reason": None,
            "control": "policy", "spatial_focus": None, "policy_prompt": None, "history_stride": 1}
MOTIONS = ("move", "press")
MACROS = ("pick", "place", "push")
STICK_TASKS = ("PatternLock", "RouteStick")


def off_contract(action, primitives=False, task=None, macros=False):
    """The contract fields of one recorded action that break the rule, as sorted 'field=value' strings."""
    if primitives and action["control"] in MOTIONS + (MACROS if macros else ()):
        free = {"control", "step_budget", "language_mode"}
        off = [f"{k}={action[k]!r}" for k, v in DEFAULTS.items() if k not in free and action[k] != v]
        if action["language_mode"] not in (None, "symbolic"):
            off.append(f"language_mode={action['language_mode']!r}")
        if task in STICK_TASKS:
            off.append(f"control={action['control']!r} on a stick task")
        return off
    return [f"{k}={action[k]!r}" for k, v in DEFAULTS.items() if action[k] != v]


def module_constants(tree):
    """Names bound exactly once in the file, by a module-level `NAME = <constant>` (e.g. CHUNK = 16)."""
    bound = collections.Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load))
    bound.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
    bound.update((a.asname or a.name).split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names)
    return {t.id: s.value.value for s in tree.body if isinstance(s, ast.Assign) and isinstance(s.value, ast.Constant)
            for t in s.targets if isinstance(t, ast.Name) and bound[t.id] == 1}


def static_findings(source, allowed=(), primitives=False):
    """allowed: vision_tool attributes the arm may use (FM_TOOLS under --fm_url). primitives (E2a): control
    and step_budget are checked on the replayed actions only."""
    findings = []
    tree = ast.parse(source)
    consts = module_constants(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "ExecutionAction":
            for kw in node.keywords:
                known = isinstance(kw.value, ast.Constant) or (isinstance(kw.value, ast.Name) and kw.value.id in consts)
                value = (kw.value.value if isinstance(kw.value, ast.Constant) else consts.get(kw.value.id)) if known else None
                spelled_default = known and value == DEFAULTS.get(kw.arg, ...)
                if primitives and kw.arg in ("control", "step_budget"):
                    continue
                if kw.arg in NON_DEFAULT and not spelled_default:
                    findings.append(f"line {node.lineno}: ExecutionAction({kw.arg}=...)")
                if kw.arg == "step_budget" and not (known and value == 16):
                    findings.append(f"line {node.lineno}: step_budget={ast.unparse(kw.value)}")
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "vision_tool"
                and node.attr not in allowed):
            findings.append(f"line {node.lineno}: vision_tool.{node.attr}")
    return findings


class TimedVision:
    """Forwards the FM tools to the server and keeps the time spent in them; other tools do not exist."""

    def __init__(self, vision, tools=FM_TOOLS):
        self.vision, self.tools, self.spent, self.calls = vision, frozenset(tools), 0.0, []

    def __getattr__(self, name):
        if name not in self.tools:
            raise AttributeError(name)
        method = getattr(self.vision, name)

        def call(*args, **kwargs):
            start = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                self.spent += elapsed
                self.calls.append((elapsed, name))
        return call


class Timed:
    """Wraps a tracker, timing each call (net of time inside FM tools) and recording every action's
    contract fields."""

    def __init__(self, tracker, vision=None):
        self.tracker, self.vision, self.times, self.actions = tracker, vision, [], []

    def _time(self, name, *args, **kwargs):
        spent = self.vision.spent if self.vision else 0.0
        start = time.perf_counter()
        result = offline_scorer._call(getattr(self.tracker, name), *args, **kwargs)
        inside = (self.vision.spent - spent) if self.vision else 0.0
        self.times.append((time.perf_counter() - start - inside, name))
        return result

    def set_task(self, *args, **kwargs):
        return self._time("set_task", *args, **kwargs)

    def get_action(self):
        action = self._time("get_action")
        self.actions.append({f: getattr(action, f, None) for f in ("step_budget", "language_mode", *NON_DEFAULT)})
        return action

    def update_step(self, *args, **kwargs):
        return self._time("update_step", *args, **kwargs)


def structure_review(sources, structure):
    """--structure: findings of the structure check of program.py and of the bundled interpreter files."""
    sys.path.insert(0, str(ROOT / "avo_vla/evolution"))
    from structure_check import structure_findings
    fixed = {"tracker.py": f"{structure}_tracker.py", **({"bt.py": "bt.py"} if structure == "bt" else {})}
    out = [f"{name} differs from avo_vla/representations/{text}" for name, text in fixed.items()
           if sources.get(name) != (ROOT / "avo_vla/representations" / text).read_text()]
    return out + [f"program.py structure: {f}" for f in structure_findings(sources["program.py"], structure)]


def review(package, task, episodes, h5_dir=H5_DIR, fm=None, fm_tools=FM_TOOLS, primitives=False, graph=False, structure=None,
           macros=False):
    import h5py
    entry = package / "tracker.py"
    sources = {p.name: p.read_text() for p in package.glob("*.py") if p.name not in ("kinematics.py", "camera.py")}
    allowed = frozenset(fm_tools) if fm else ()
    report = {"task": task, "static": [f"{name} {f}" for name, s in sources.items() for f in static_findings(s, allowed, primitives)]}
    if graph:
        sys.path.insert(0, str(ROOT / "avo_vla/evolution"))
        from graph_check import graph_findings
        # A synthesis_failed package holds only the fallback tracker.py; nothing to check.
        report["graph"] = "checked" if "program.py" in sources else "no program.py (fallback)"
        report["static"] += [f"program.py graph: {f}" for f in graph_findings(sources.get("program.py", ""))] if "program.py" in sources else []
    if structure:
        report["structure"] = "checked" if "program.py" in sources else "no program.py (fallback)"
        report["static"] += structure_review(sources, structure) if "program.py" in sources else []
    cls = load_module(str(entry)).WorkingMemoryTracker
    times, actions, errors, fm_calls, fm_per_episode = [], [], [], [], []
    with h5py.File(Path(h5_dir) / f"record_dataset_{task}.h5", "r") as h5:
        for episode in episodes:
            vision = TimedVision(fm, allowed) if fm else None
            timed = Timed(cls(), vision)
            try:
                offline_scorer.replay(timed, offline_scorer.load_episode(h5, episode, camera=bool(fm)), task,
                                      vision_tool=vision)
            except Exception as exc:
                errors.append(f"episode {episode}: {type(exc).__name__}: {exc}"[:300])
            times += timed.times
            actions += timed.actions
            if vision:
                fm_calls += vision.calls
                fm_per_episode.append(round(vision.spent, 3))
    off = sorted({f for a in actions for f in off_contract(a, primitives, task, macros)})
    slowest = max(times, default=(0.0, None))
    report.update(calls=len(times), actions=len(actions), non_default_actions=off, errors=errors,
                  max_call_sec=round(slowest[0], 4), slowest_method=slowest[1],
                  mean_call_sec=round(sum(t for t, _ in times) / max(1, len(times)), 5))
    if primitives:
        report["controls"] = collections.Counter(a["control"] for a in actions)
    if fm:
        # Reported, not a rule: the runner's 150 s hook deadline bounds these calls.
        report["fm"] = {"calls": collections.Counter(n for _, n in fm_calls),
                        "max_call_sec": round(max((t for t, _ in fm_calls), default=0.0), 3),
                        "seconds_per_episode": fm_per_episode}
    report["ok"] = not (report["static"] or off or errors) and slowest[0] < 0.5
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("--tasks")
    p.add_argument("--episodes", default="0,1", help="train episode ids to replay for timing")
    p.add_argument("--h5_dir", default=H5_DIR)
    p.add_argument("--fm_url", help="I6-fm: allow vision_tool.detect/track, served by this FM server")
    p.add_argument("--fm_tools", default="detect,track", help="with --fm_url: the allowed vision_tool methods (I6-track: track)")
    p.add_argument("--primitives", action="store_true", help="E2a: allow move / press motions (rule in the module docstring)")
    p.add_argument("--graph", action="store_true", help="e4 B: also run the static graph check of program.py")
    p.add_argument("--structure", choices=("coro", "tr", "bt", "pddl", "rekep"),
                   help="e5-X: also run the static structure check of program.py and compare the bundled interpreter")
    p.add_argument("--macros", action="store_true", help="e5 TMacro: with --primitives, also allow pick / place / push")
    args = p.parse_args(argv)
    if (args.graph or args.structure or args.macros) and not args.primitives:
        p.error("--graph, --structure and --macros go with --primitives")
    if args.graph and args.structure:
        p.error("--graph and --structure do not go together")
    fm_tools = frozenset(t for t in args.fm_tools.split(",") if t)
    if not fm_tools or not fm_tools <= FM_TOOLS | PERC3D_TOOLS or (fm_tools != FM_TOOLS and not args.fm_url):
        p.error("--fm_tools is a non-empty subset of " + ",".join(sorted(FM_TOOLS | PERC3D_TOOLS)) + " and needs --fm_url")
    fm = None
    if args.fm_url:
        from avo_vla.tools.fm_tools import FMVision
        fm = FMVision(args.fm_url, timeout=600, tools=fm_tools)
    out = Path(args.out_dir)
    tasks = args.tasks.split(",") if args.tasks else sorted(d.name for d in out.iterdir() if (d / "tracker.py").exists())
    episodes = [int(e) for e in args.episodes.split(",")]
    reports = [review(out / t, t, episodes, args.h5_dir, fm, fm_tools, args.primitives, args.graph, args.structure,
                      args.macros) for t in tasks]
    (out / "contract_review.json").write_text(json.dumps(reports, indent=1))
    for r in reports:
        print(("OK  " if r["ok"] else "FLAG"), r["task"], f"max {r['max_call_sec']}s ({r['slowest_method']})",
              f"mean {r['mean_call_sec']}s", r.get("controls", ""), r.get("fm", ""), r["static"] or "", r["non_default_actions"] or "", r["errors"] or "")


if __name__ == "__main__":
    main()

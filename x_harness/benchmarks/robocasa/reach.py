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

"""E8 RoboCasa365 reach measure (design section 5; D4 fixed base): privileged scene geometry, never shown to programs.

A layout is reachable when the xy distance from the arm's shoulder (robot0_link0) to every task object and task
fixture is at most REACH_M. Objects: the env's obj_body_id entries except distractors, at their body position.
Fixtures: the task's fixture_refs plus Fixture-valued env attributes (counters excluded), each at its nearest
handle / knob / button body or geom (TurnOffStove's stove: the knob of the episode's burner), else the centre of its
first interior region's floor, else its root body. Distances are rounded to mm before comparing, as in the screen
that produced runs/e8_rc_test/reach_full.json (tracks/rc/test_track.py reach).
"""
import numpy as np

REACH_M = 0.855  # Panda reach from robot0_link0
KEYWORDS = ("handle", "knob", "button")


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def task_objects(raw):
    return {n: bid for n, bid in raw.obj_body_id.items() if not n.startswith(("distr", "stove_distr"))}


def task_fixtures(raw):
    """The task's fixtures: its fixture_refs plus Fixture-valued env attributes (some tasks, e.g. the sink tasks,
    keep self.sink without registering a ref); counters excluded."""
    from robocasa.models.fixtures.fixture import Fixture
    out = {}
    items = [(n, r[0] if isinstance(r, tuple) else r) for n, r in raw.fixture_refs.items()]
    items += [(n, v) for n, v in vars(raw).items() if isinstance(v, Fixture)]
    for name, fx in items:
        if type(fx).__name__ == "Counter" or any(fx is f for f in out.values()):
            continue
        out[name] = fx
    return out


def fixture_points(ep, name, fx):
    """{"cls", "centre", "interior", "parts"} of a fixture in the action frame (parts: handle / knob / button)."""
    m, d, raw = ep.sim.model, ep.sim.data, ep.raw
    prefix = fx.naming_prefix
    keys = KEYWORDS
    if ep.task == "TurnOffStove" and type(fx).__name__ == "Stove":
        keys = (f"knob_{raw.knob}",)
    parts = {}
    for b in range(m.nbody):
        n = m.body_id2name(b) or ""
        if n.startswith(prefix) and any(k in n for k in keys):
            parts[n] = ep.to_action(d.body_xpos[b])
    for g in range(m.ngeom):
        n = m.geom_id2name(g) or ""
        if n.startswith(prefix) and any(k in n for k in keys) and "visual" not in n:
            parts[n] = ep.to_action(d.geom_xpos[g])
    try:
        root = m.body_name2id(fx.root_body)
        centre = ep.to_action(d.body_xpos[root])
    except Exception:  # noqa: BLE001
        centre = ep.to_action(fx.pos)
    interior = None  # centre of the floor of the first interior region (p0 corner, px / py along its edges)
    try:
        sites = fx.get_int_sites(relative=False)
        if sites:
            _, px, py, _ = (np.asarray(p, dtype=np.float64) for p in next(iter(sites.values())))
            interior = ep.to_action((px + py) / 2.0)
    except Exception:  # noqa: BLE001
        interior = None
    return {"cls": type(fx).__name__, "centre": centre, "interior": interior, "parts": parts}


def shoulder(ep):
    return ep.to_action(ep.sim.data.body_xpos[ep.sim.model.body_name2id("robot0_link0")])


def measure(ep):
    """{"shoulder", "max_dist", "far", "targets"} of the episode's current layout (call right after reset)."""
    sh = shoulder(ep)
    d = ep.sim.data
    xy = lambda p: float(np.linalg.norm(np.asarray(p)[:2] - sh[:2]))  # noqa: E731
    targets = {}
    for n, b in task_objects(ep.raw).items():
        p = ep.to_action(d.body_xpos[b])
        targets[n] = {"kind": "object", "dist": round(xy(p), 3), "xyz": _r(p, 3)}
    for n, fx in task_fixtures(ep.raw).items():
        f = fixture_points(ep, n, fx)
        cands = {"centre": xy(f["centre"])}
        if f["interior"] is not None:
            cands["interior"] = xy(f["interior"])
        part_name = None
        if f["parts"]:
            part_name = min(f["parts"], key=lambda k: xy(f["parts"][k]))
            cands["part"] = xy(f["parts"][part_name])
        use = "part" if "part" in cands else ("interior" if "interior" in cands else "centre")
        targets[n] = {"kind": f["cls"], "dist": round(cands[use], 3), "via": use, "part": part_name,
                      "centre_dist": round(cands["centre"], 3),
                      "interior_dist": round(cands["interior"], 3) if "interior" in cands else None}
    far = max(targets, key=lambda k: targets[k]["dist"]) if targets else None
    return {"shoulder": _r(sh, 3), "max_dist": targets[far]["dist"] if far else None, "far": far, "targets": targets}

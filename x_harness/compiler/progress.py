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

"""RG-Progress (Upgrade 1): the lexicographic dev-progress tuple of one version, from its dev episodes (x2 dev worker
records) and its oracle reruns, used by x2evolve.py only when compare() would reject a candidate whose dev successes
are exactly the current version's (same layouts solved, none lost). Dev seeds only; the program never sees any of it.

  1 successes          binary dev successes (the official success check)
  2 oracle_successes   oracle-rerun successes on the failed dev layouts (the same layouts for both versions)
  3 native             mean over the dev episodes of the simulator's own progress: ms max normalized dense reward over
                       the episode's actions (0..1); lb max share of BDDL goal predicates holding at once (0..1);
                       rc, rt none (0)
  4 gt_progress        mean over the dev episodes of the ground-truth timeline's object progress (0..3):
                       min(1, max lift / 0.05 m) + min(1, max displacement / 0.10 m)
                       + min(1, max reduction, start to end, of the distance between a moved unit and another unit
                         / 0.10 m)  (box centres; jointed fixture parts are units, so an opening counts as displacement)
  5 n_ok               dev episodes with status ok (no program error, crash or timeout)
  6 valid_moves        1 - unreachable / (reached + unreachable + truncated) over the non-policy actions
  7 grasp_lift         dev episodes where the interface verified a grasp and the TCP then rose 0.03 m (rt, lb report
                       grasp_verified; elsewhere 0)
  8 fsm_stages         mean distinct action notes per episode (the program's own phase labels), at most 16
Means are rounded (3, 4, 6: 2 decimals; 8: 1) so that noise below that does not decide. Standard library only.
"""
import math

LIFT_M, DISP_M, APPROACH_M, MOVED_M, GRASP_LIFT_M = 0.05, 0.10, 0.10, 0.01, 0.03
FIELDS = ("successes", "oracle_successes", "native", "gt_progress", "n_ok", "valid_moves", "grasp_lift", "fsm_stages")


def _center(o):
    if "lo" in o:
        return [(a + b) / 2 for a, b in zip(o["lo"], o["hi"])]
    return list(o["xyz"])


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def gt_progress(d):
    gt = (d or {}).get("gt") or {}
    rows = gt.get("timeline") or []
    if len(rows) < 2:
        return 0.0
    start = {n: _center(o) for n, o in rows[0]["objects"].items()}
    lift = disp = approach = 0.0
    moved = set()
    for row in rows[1:]:
        for n, o in row["objects"].items():
            if n not in start:
                continue
            c = _center(o)
            lift = max(lift, c[2] - start[n][2])
            dd = _dist(c, start[n])
            disp = max(disp, dd)
            if dd >= MOVED_M:
                moved.add(n)
    end = {n: _center(o) for n, o in rows[-1]["objects"].items() if n in start}
    for a in moved:
        for b in end:
            if b != a and a in end:
                approach = max(approach, _dist(start[a], start[b]) - _dist(end[a], end[b]))
    return min(1.0, lift / LIFT_M) + min(1.0, disp / DISP_M) + min(1.0, max(0.0, approach) / APPROACH_M)


def native(d, track):
    rows = (((d or {}).get("gt") or {}).get("timeline")) or []
    best = 0.0
    for row in rows:
        n = row.get("native")
        if not n or "error" in n:
            continue
        if track == "ms" and n.get("reward") is not None:
            best = max(best, float(n["reward"]))
        elif track.startswith("lb") and n.get("goals"):
            best = max(best, len(n["satisfied"]) / n["goals"])
    return best


def _tcp_z(rep):
    if rep.get("tcp_xyz"):
        return rep["tcp_xyz"][2]
    tcp, arm = rep.get("tcp"), rep.get("arm")
    if isinstance(tcp, dict):
        side = tcp.get(arm) if arm in tcp else next(iter(tcp.values()), None)
        if isinstance(side, dict) and side.get("xyz"):
            return side["xyz"][2]
    return None


def grasp_lift(d):
    reps = [t.get("report") or {} for t in (d or {}).get("trace") or []]
    for i, rep in enumerate(reps):
        if rep.get("grasp_verified") is True:
            z0 = _tcp_z(rep)
            if z0 is None:
                continue
            if any((_tcp_z(r) or -1e9) >= z0 + GRASP_LIFT_M for r in reps[i + 1:]):
                return 1
    return 0


def moves(d):
    reached = failed = 0
    for t in (d or {}).get("trace") or []:
        if (t.get("action") or {}).get("control") == "policy":
            continue
        s = (t.get("report") or {}).get("status")
        if s in ("reached", "unreachable", "truncated"):
            reached += 1
            failed += s == "unreachable"
    return reached, failed


def stages(d):
    notes = {str((t.get("action") or {}).get("note") or "").strip().lower()[:32]
             for t in (d or {}).get("trace") or []}
    notes.discard("")
    return min(16, len(notes))


def tuple_of(report, episodes, oracle, track):
    """(tuple, detail dict). report: the dev report; episodes: {seed: dev episode}; oracle: {seed: oracle episode} of
    the failed dev layouts."""
    seeds = [r["episode_id"] for r in report["records"]]
    eps = [episodes.get(s) for s in seeds]
    n = max(1, len(seeds))
    succ = int(report["metrics"]["successes"])
    osucc = sum(1 for e in oracle.values() if e and e.get("status") == "ok" and e.get("success"))
    nat = round(sum(native(e, track) for e in eps) / n, 2)
    gtp = round(sum(gt_progress(e) for e in eps) / n, 2)
    n_ok = sum(1 for e in eps if e and e.get("status") == "ok")
    mv = [moves(e) for e in eps]
    total, failed = sum(m[0] for m in mv), sum(m[1] for m in mv)
    valid = round(1.0 - failed / max(1, total), 2)
    gl = sum(grasp_lift(e) for e in eps)
    fsm = round(sum(stages(e) for e in eps) / n, 1)
    t = (succ, osucc, nat, gtp, n_ok, valid, gl, fsm)
    return t, dict(zip(FIELDS, t), oracle_seeds=sorted(oracle))

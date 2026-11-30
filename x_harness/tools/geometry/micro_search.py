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

"""Repair of a move that did not arrive: other wrist orientations, a lateral contact spiral, and a step budget.

Pure Python. The closed loops are generators over a robot handle ctx (x_harness/tools/geometry/__init__.py).

  classify_outcome(cmd, achieved, status, stall, axis)   arrived / lateral_miss / blocked_early / overshoot / unreachable
  StepCost, BudgetArbiter       what a move costs in environment steps, and how much a phase may still spend
  probe_offsets(sigma_m, axis)  the lateral offsets of the contact spiral, nearest first
  CommitGate, release_ok        when a measured state is good enough to commit a grasp or a release
  ik_cone_candidates, RegionCache, ik_cone_reach(ctx, ...)   reach a fingertip point by trying wrist orientations in
                                a cone around the nominal one; the angles that worked are cached per region
  micro_search(ctx, target_xyz, axis, ...)                  move along axis and repair the arrival by its kind
"""
import math
import random

DONE_STATUS = ("done", "reached", "ok")
UNREACHABLE_STATUS = ("unreachable", "invalid", "refused")
ORIENT_VARIANTS = ({"pitch_deg": 15.0}, {"pitch_deg": -15.0}, {"yaw_deg": 20.0}, {"yaw_deg": -20.0},
                   {"pitch_deg": 30.0}, {"pitch_deg": -30.0})


# ---- vectors ----
def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _mul(a, s):
    return [x * s for x in a]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    if n < 1e-12:
        raise ValueError("zero vector")
    return [x / n for x in a]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _basis(axis):
    a = _unit(axis)
    e1 = _unit(_cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else _cross(a, [1.0, 0.0, 0.0]))
    return a, e1, _cross(a, e1)


# ---- outcomes ----
def outcome_status(outcome):
    s = str((outcome or {}).get("status") or "done").lower()
    return "unreachable" if s in UNREACHABLE_STATUS else "done" if s in DONE_STATUS else s


def classify_outcome(cmd, achieved, status="done", stall=False, axis=None, tol_m=0.002):
    """Kind of a move's result from its commanded and achieved positions. axis: the approach direction (unit, toward
    the target; e.g. [0, 0, -1] for a descent). blocked_early: stopped short along the approach (a surface, an object
    top, a jammed insertion); lateral_miss: off to the side of the approach line; overshoot: past the target."""
    if outcome_status({"status": status}) == "unreachable":
        return {"kind": "unreachable", "residual_m": None, "along_m": None, "lateral_m": None}
    r = _sub(cmd, achieved)
    res = _norm(r)
    along = _dot(r, _unit(axis)) if axis is not None else 0.0
    lateral = _norm(_sub(r, _mul(_unit(axis), along))) if axis is not None else res
    if res <= tol_m:
        kind = "arrived"
    elif axis is not None and along > tol_m and (stall or along >= lateral):
        kind = "blocked_early"
    elif axis is not None and along < -tol_m and -along >= lateral:
        kind = "overshoot"
    else:
        kind = "lateral_miss"
    return {"kind": kind, "residual_m": res, "along_m": along, "lateral_m": lateral, "stall": bool(stall)}


# ---- budget ----
class StepCost:
    """EMA of env steps per move (seeded with prior_steps until moves are observed)."""

    def __init__(self, prior_steps=20.0, alpha=0.3):
        self.v, self.alpha, self.n = float(prior_steps), alpha, 0

    def observe(self, outcome):
        s = (outcome or {}).get("executed_steps")
        if isinstance(s, (int, float)) and s >= 0:
            self.v = float(s) if self.n == 0 else (1 - self.alpha) * self.v + self.alpha * float(s)
            self.n += 1

    def estimate(self, moves=1):
        return self.v * moves


class BudgetArbiter:
    """phases: ordered [(name, min_steps)], min_steps the least a phase needs to have a chance. A phase may spend only
    what leaves the later phases their minimum (times reserve), so one stuck phase cannot starve the rest."""

    def __init__(self, phases, reserve=1.2):
        self.phases, self.reserve = [(str(n), float(s)) for n, s in phases], float(reserve)
        self.names = [n for n, _ in self.phases]

    def later_need(self, phase):
        i = self.names.index(phase)
        return self.reserve * sum(s for _, s in self.phases[i + 1:])

    def allowance(self, phase, remaining):
        return None if remaining is None else float(remaining) - self.later_need(phase)

    def may_spend(self, phase, cost, remaining):
        a = self.allowance(phase, remaining)
        return a is None or cost <= a

    def worth_starting(self, phase, remaining):
        """Starting a phase that cannot get its own minimum wastes the steps a later re-check could use."""
        a = self.allowance(phase, remaining)
        return a is None or a >= dict(self.phases)[phase]

    @staticmethod
    def after_done(remaining, verified, verify_cost):
        """What to do with the slack after the last phase: re-verify (and repair) an unverified goal while the steps
        allow it, else hold."""
        if verified or remaining is None or remaining < verify_cost:
            return "hold"
        return "verify"


# ---- probes ----
def probe_offsets(sigma_m, axis, step_m=0.002, max_sigma=2.0):
    """Lateral offsets (perpendicular to axis) of a bounded spiral, nearest first (the order a Gaussian prior on the
    target error implies): the center, then rings step_m apart out to max_sigma * sigma_m, each with points at most
    step_m apart. step_m should not exceed about twice the insertion clearance, or a target can sit between probes."""
    _, e1, e2 = _basis(axis)
    out = [[0.0, 0.0, 0.0]]
    k = 1
    while k * step_m <= max_sigma * float(sigma_m) + 1e-12:
        r = k * step_m
        n = max(6, int(math.ceil(2 * math.pi * r / step_m)))
        for j in range(n):
            th = 2 * math.pi * j / n + (math.pi / n if k % 2 == 0 else 0.0)
            out.append(_add(_mul(e1, r * math.cos(th)), _mul(e2, r * math.sin(th))))
        k += 1
    return out


# ---- commit gates ----
class CommitGate:
    """Named preconditions of an irreversible action (a commit button, a release over the goal, a lid closure)."""

    def __init__(self, action):
        self.action, self.checks = str(action), []

    def require(self, name, ok, detail=None):
        self.checks.append((str(name), bool(ok), detail))
        return self

    def ok(self):
        return all(c[1] for c in self.checks)

    def reasons(self):
        return [f"{n}: {d}" if d is not None else n for n, ok, d in self.checks if not ok]


def release_ok(cls, max_block_m=0.008):
    """Release only where the placement arrived (or stopped within max_block_m short of the commanded seat)."""
    if cls["kind"] == "arrived":
        return True
    return cls["kind"] == "blocked_early" and cls["along_m"] is not None and cls["along_m"] <= max_block_m


# ---- the orientation cone ----
CONE_DEG = (15.0, 30.0, 45.0)
YAW_FLIPS_DEG = (0.0, 45.0, -45.0, 90.0, -90.0)
ANGLE_KEYS = ("pitch_deg", "roll_deg", "yaw_deg")


def _rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "x":
        return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    if axis == "y":
        return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _mv(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def euler_R(angles):
    a = angles or {}
    return _mm(_mm(_rot("z", float(a.get("yaw_deg", 0.0))), _rot("y", float(a.get("pitch_deg", 0.0)))),
               _rot("x", float(a.get("roll_deg", 0.0))))


def _full(angles):
    return {k: float((angles or {}).get(k, 0.0) or 0.0) for k in ANGLE_KEYS}


def _akey(angles):
    a = _full(angles)
    return (round(a["pitch_deg"], 6), round(a["roll_deg"], 6), round(a["yaw_deg"] % 360.0, 6) % 360.0)


def _tip_xyz(p_tip, angles, d, rot):
    if not any(d):
        return [float(x) for x in p_tip]
    return _sub([float(x) for x in p_tip], _mv((rot or euler_R)(angles), d))


def ik_cone_candidates(p_tip, nominal_angles=None, d_tip_in_ee=(0.0, 0.0, 0.0), cone_deg=CONE_DEG,
                       yaw_flips_deg=YAW_FLIPS_DEG, axisymmetric=True, max_candidates=32, rot=None):
    nom, d = _full(nominal_angles), [float(x) for x in d_tip_in_ee]
    tilts = [(0.0, None, 0.0)] + [(float(c), k, s * float(c)) for c in cone_deg for k in ("pitch_deg", "roll_deg")
                                  for s in (1.0, -1.0)]
    yaws = [float(y) for y in yaw_flips_deg] if axisymmetric else [0.0]
    yaws = [0.0] + [y for y in yaws if y != 0.0]
    gen = []
    for y in yaws:  # yaw 0 first: among equal costs tilts come before yaw flips
        for tilt, k, off in tilts:
            a = dict(nom)
            if k is not None:
                a[k] += off
            a["yaw_deg"] += y
            gen.append((tilt + abs(y) / 3.0, a))
    gen.sort(key=lambda t: t[0])  # stable: generation order breaks ties
    out, seen = [], set()
    for _, a in gen:
        if _akey(a) in seen:
            continue
        seen.add(_akey(a))
        out.append((_tip_xyz(p_tip, a, d, rot), a))
        if len(out) >= int(max_candidates):
            break
    return out


class RegionCache:
    """Per-episode cache of the angle deltas that reached, keyed by (arm, fingertip voxel)."""

    def __init__(self, voxel_m=0.05):
        self.voxel_m, self.d = float(voxel_m), {}

    def key(self, p, arm=None):
        return (arm,) + tuple(int(math.floor(float(x) / self.voxel_m)) for x in p[:3])

    def get(self, p, arm=None):
        v = self.d.get(self.key(p, arm))
        return dict(v) if v is not None else None

    def put(self, p, delta, arm=None):
        self.d[self.key(p, arm)] = _full(delta)


def _refused(out):
    return outcome_status(out) == "unreachable" or bool((out or {}).get("refused"))


def ik_cone_reach(ctx, fingertip_xyz, arm=None, angles=None, d_tip_in_ee=(0.0, 0.0, 0.0), cone_deg=CONE_DEG,
                  yaw_flips_deg=YAW_FLIPS_DEG, axisymmetric=True, allow_arm_switch=True, midline_band_m=0.14,
                  max_tries=12, cache=None, note="", rot=None):
    """Moves the end effector so that the fingertip reaches fingertip_xyz, trying the caller's own angles first and
    then ik_cone_candidates around them, on the other arm too when the point is near the midline of a two-arm
    robot. No command is sent twice. Returns {"ok", "arm", "xyz", "angles", "delta", "tries", "cached", "switched",
    "outcome", "log"}; the angle offsets that reached are cached per region on the handle (ctx._reach_cache)."""
    p = [float(x) for x in fingertip_xyz]
    d = [float(x) for x in d_tip_in_ee]
    arms = list(getattr(ctx, "arms", None) or [])
    if arm is None:
        pick = getattr(ctx, "default_arm", None)
        arm = pick(p) if callable(pick) else (arms[0] if arms else None)
    if cache is None:
        cache = getattr(ctx, "_reach_cache", None)
        if cache is None:
            cache = RegionCache()
            try:
                ctx._reach_cache = cache
            except AttributeError:
                pass
    sent, log = set(), []
    tries, switched = 0, False

    def nominal_of(a):
        if angles is not None:
            return _full(angles)
        st = getattr(ctx, "ee_state", None)
        try:
            s = st(a) if callable(st) else {}
        except Exception:  # noqa: BLE001 - no state: the reference pose
            s = {}
        return _full({k: s.get(k) for k in ANGLE_KEYS if isinstance(s.get(k), (int, float))})

    def plan(a):
        nom = nominal_of(a)
        out = []
        delta = cache.get(p, a)
        if delta is not None:
            ang = {k: nom[k] + delta[k] for k in ANGLE_KEYS}
            out.append((_tip_xyz(p, ang, d, rot), ang, True))
        cands = ik_cone_candidates(p, nom, d, cone_deg, yaw_flips_deg, axisymmetric, rot=rot)
        out.append((cands[0][0], dict(angles) if angles is not None else {}, False))  # the caller's own command
        out += [(x, ang, False) for x, ang in cands[1:]]
        return nom, out

    order = [arm]
    if allow_arm_switch and len(arms) == 2 and abs(p[0]) <= float(midline_band_m):
        order.append(next(a for a in arms if a != arm))
    last = None
    for k, a in enumerate(order):
        switched = k > 0
        nom, cands = plan(a)
        n_arm = 0
        for xyz, ang, cached in cands:
            full_ang = _full(ang) if ang else nom
            key = (a, tuple(round(x, 6) for x in xyz), _akey(full_ang))
            if key in sent:
                continue
            if n_arm >= int(max_tries):
                break
            sent.add(key)
            n_arm += 1
            tries += 1
            kw = dict(ang)
            if note:
                kw["note"] = note
            last = yield from ctx.move_ee(list(xyz), arm=a, **kw)
            status = "refused" if _refused(last) else outcome_status(last)
            log.append([a, [round(x, 4) for x in xyz], {kk: round(v, 2) for kk, v in full_ang.items()}, status])
            if status != "refused":
                delta = {kk: full_ang[kk] - nom[kk] for kk in ANGLE_KEYS}
                cache.put(p, delta, a)
                return {"ok": True, "arm": a, "xyz": list(xyz), "angles": full_ang, "delta": delta, "tries": tries,
                        "cached": cached, "switched": switched, "outcome": last, "log": log[-24:]}
    return {"ok": False, "arm": None, "xyz": None, "angles": None, "delta": None, "tries": tries, "cached": False,
            "switched": switched, "outcome": last, "log": log[-24:]}


# ---- the closed loop ----
def micro_search(ctx, target_xyz, axis, arm=None, sigma_m=0.003, step_m=0.002, retract_m=0.004, tol_m=0.002,
                 extra=None, arbiter=None, phase=None, cost=None, max_probes=24, ff_iters=3, accept=None,
                 d_tip_in_ee=(0.0, 0.0, 0.0), cone_deg=CONE_DEG, yaw_flips_deg=YAW_FLIPS_DEG, axisymmetric=True,
                 rot=None):
    """Moves toward target_xyz along axis and repairs a failed arrival by the outcome's kind:
      unreachable    try ik_cone_candidates around extra's angles (target_xyz is the fingertip point: with a nonzero
                     d_tip_in_ee the commanded EE point moves so the fingertip stays), then give up; "variant" is the
                     candidate's nonzero angle offsets ({"pitch_deg": 15.0}), and the later moves keep its angles;
                     with a nonzero d_tip_in_ee give the wrist angles in extra (missing ones count as 0)
      lateral_miss   re-aim by the lateral residual (feed-forward), up to ff_iters times
      blocked_early  retract, then probe the lateral spiral probe_offsets(sigma_m, step_m) and push again
    Every move is charged to cost (StepCost) and checked against arbiter.may_spend(phase, ...): when the next probe
    would eat the later phases' reserve the search yields with reason "budget". accept(cls) decides success (default:
    arrived). Returns {"ok", "kind", "reason", "probes", "moves", "xyz", "offset", "variant", "trace"}."""
    extra, cost = dict(extra or {}), cost or StepCost()
    axis = _unit(axis)
    p_tip = [float(x) for x in target_xyz]
    target_xyz = _tip_xyz(p_tip, _full(extra), [float(x) for x in d_tip_in_ee], rot)
    accept = accept or (lambda c: c["kind"] == "arrived")
    trace, moves = [], 0

    def budget_ok(n_moves):
        if arbiter is None or phase is None:
            return True
        return arbiter.may_spend(phase, cost.estimate(n_moves), ctx.remaining_steps())

    def move(xyz, kw):
        nonlocal moves
        out = yield from ctx.move_ee(list(xyz), arm=arm, **kw)
        moves += 1
        cost.observe(out)
        return out

    def result(ok, kind, reason, probes, xyz, offset, variant):
        return {"ok": ok, "kind": kind, "reason": reason, "probes": probes, "moves": moves, "xyz": xyz,
                "offset": offset, "variant": variant, "trace": trace[-40:]}

    if not budget_ok(1):
        return result(False, None, "budget", 0, None, None, None)
    out = yield from move(target_xyz, extra)
    cls = classify_outcome(target_xyz, ctx.ee_pos(arm), out.get("status"), out.get("contact_stall"), axis, tol_m)
    trace.append(["first", cls["kind"], cls["residual_m"]])
    variant, probes = None, 0
    # unreachable: the orientation cone around the same fingertip point
    if cls["kind"] == "unreachable":
        nom = _full(extra)
        for xyz, ang in ik_cone_candidates(p_tip, nom, d_tip_in_ee, cone_deg, yaw_flips_deg, axisymmetric,
                                           rot=rot)[1:]:
            if probes >= max_probes or not budget_ok(1):
                return result(False, "unreachable", "budget" if probes < max_probes else "probes", probes, None, None, None)
            kw = dict(extra, **ang)
            v = {k: ang[k] - nom[k] for k in ANGLE_KEYS if abs(ang[k] - nom[k]) > 1e-9}
            probes += 1
            out = yield from move(xyz, kw)
            cls = classify_outcome(xyz, ctx.ee_pos(arm), out.get("status"), out.get("contact_stall"), axis, tol_m)
            trace.append(["orient", v, cls["kind"]])
            if cls["kind"] != "unreachable":
                variant, extra, target_xyz = v, kw, list(xyz)
                break
        else:
            return result(False, "unreachable", "no reachable orientation", probes, None, None, None)
    if accept(cls):
        return result(True, cls["kind"], None, probes, ctx.ee_pos(arm), [0.0, 0.0, 0.0], variant)
    # lateral miss: feed the lateral residual forward
    cmd = list(target_xyz)
    for _ in range(ff_iters):
        if cls["kind"] != "lateral_miss":
            break
        if probes >= max_probes or not budget_ok(1):
            return result(False, cls["kind"], "budget" if probes < max_probes else "probes", probes, ctx.ee_pos(arm), None, variant)
        r = _sub(target_xyz, ctx.ee_pos(arm))
        lat = _sub(r, _mul(axis, _dot(r, axis)))
        cmd = _add(cmd, lat)
        probes += 1
        out = yield from move(cmd, extra)
        cls = classify_outcome(target_xyz, ctx.ee_pos(arm), out.get("status"), out.get("contact_stall"), axis, tol_m)
        trace.append(["feedforward", cls["kind"], cls["residual_m"]])
        if accept(cls):
            return result(True, cls["kind"], None, probes, ctx.ee_pos(arm), _sub(cmd, target_xyz), variant)
    if cls["kind"] != "blocked_early":
        return result(False, cls["kind"], "unrepaired " + cls["kind"], probes, ctx.ee_pos(arm), None, variant)
    # blocked: retract and spiral; each probe is a hover move above the offset point and a push to it
    for off in probe_offsets(sigma_m, axis, step_m)[1:]:
        if probes >= max_probes:
            return result(False, "blocked_early", "probes", probes, ctx.ee_pos(arm), None, variant)
        if not budget_ok(2):
            return result(False, "blocked_early", "budget", probes, ctx.ee_pos(arm), None, variant)
        probes += 1
        goal = _add(cmd, off)
        short = max(0.0, _dot(_sub(goal, ctx.ee_pos(arm)), axis))
        hover = _sub(goal, _mul(axis, short + retract_m))
        yield from move(hover, extra)
        out = yield from move(goal, extra)
        cls = classify_outcome(goal, ctx.ee_pos(arm), out.get("status"), out.get("contact_stall"), axis, tol_m)
        trace.append(["probe", [round(x, 4) for x in off], cls["kind"], cls["along_m"]])
        if accept(cls):
            return result(True, cls["kind"], None, probes, ctx.ee_pos(arm), off, variant)
    return result(False, "blocked_early", "spiral exhausted", probes, ctx.ee_pos(arm), None, variant)


# ---- selftest: a synthetic contact world ----
class FakeWorld:
    """A point end effector over a flat surface (z = 0) with a hole of radius clearance_m at hole_xy (hidden from the
    search) down to z = -depth_m; positions further than reach_m from the base are unreachable unless the wrist pitch
    differs from 0 by >= need_pitch_deg; each move costs 10 + 400 * distance steps."""

    def __init__(self, hole_xy, clearance_m=0.0015, depth_m=0.02, reach_m=None, need_pitch_deg=10.0, remaining=600,
                 drift_xy=(0.0, 0.0)):
        self.hole, self.clear, self.depth = hole_xy, clearance_m, depth_m
        self.reach, self.need_pitch, self.rem, self.drift = reach_m, need_pitch_deg, remaining, drift_xy
        self.p, self.moves = [0.0, 0.0, 0.05], 0

    # the robot handle interface
    def ee_pos(self, arm=None):
        return list(self.p)

    def remaining_steps(self):
        return self.rem

    def move_ee(self, xyz, arm=None, **kw):
        out = yield {"control": "move", "xyz": list(xyz), **kw}
        return out

    def execute(self, a):
        self.moves += 1
        xyz = list(a["xyz"])
        if self.reach is not None and math.hypot(xyz[0], xyz[1]) > self.reach and abs(a.get("pitch_deg", 0.0)) < self.need_pitch:
            self.rem -= 5
            return {"status": "unreachable", "executed_steps": 5, "contact_stall": False}
        goal = [xyz[0] + self.drift[0], xyz[1] + self.drift[1], xyz[2]]
        in_hole = math.hypot(goal[0] - self.hole[0], goal[1] - self.hole[1]) <= self.clear
        floor = -self.depth if in_hole else 0.0
        stall = goal[2] < floor - 1e-9
        end = [goal[0], goal[1], max(goal[2], floor)]
        steps = int(10 + 400 * _norm(_sub(end, self.p)))
        self.p, self.rem = end, self.rem - steps
        return {"status": "done", "executed_steps": steps, "contact_stall": stall}


def drive(gen, world):
    """Runs a closed-loop helper against FakeWorld: every yielded action is executed and its outcome sent back."""
    try:
        a = next(gen)
        while True:
            a = gen.send(world.execute(a))
    except StopIteration as stop:
        return stop.value


def selftest():
    n = bad = 0

    def check(name, cond):
        nonlocal n, bad
        n += 1
        if not cond:
            bad += 1
            print("FAIL", name)

    down = [0.0, 0.0, -1.0]
    c = classify_outcome([0, 0, -0.02], [0, 0, 0.0], "done", True, down)
    check("classify blocked", c["kind"] == "blocked_early" and abs(c["along_m"] - 0.02) < 1e-12)
    check("classify arrived", classify_outcome([0, 0, 0], [0.001, 0, 0], "done", False, down)["kind"] == "arrived")
    check("classify lateral", classify_outcome([0, 0, 0], [0.01, 0, 0], "done", False, down)["kind"] == "lateral_miss")
    check("classify overshoot", classify_outcome([0, 0, 0], [0, 0, -0.01], "done", False, down)["kind"] == "overshoot")
    check("classify unreachable", classify_outcome([0, 0, 0], [0, 0, 0], "unreachable", False, down)["kind"] == "unreachable")
    offs = probe_offsets(0.003, down)
    check("probe order", len(offs) == 1 + 7 + 13 + 19 and offs[0] == [0.0, 0.0, 0.0] and
          all(_norm(offs[i]) <= _norm(offs[i + 1]) + 1e-12 for i in range(len(offs) - 1)) and
          all(abs(o[2]) < 1e-12 for o in offs))
    ar = BudgetArbiter([("grasp", 60), ("insert", 80), ("turn", 30)])
    check("arbiter reserve", ar.allowance("grasp", 300) == 300 - 1.2 * 110 and ar.may_spend("turn", 100, 100) and
          not ar.may_spend("grasp", 200, 300) and not ar.worth_starting("insert", 100) and ar.worth_starting("insert", 200))
    check("after done", BudgetArbiter.after_done(200, False, 60) == "verify" and BudgetArbiter.after_done(200, True, 60) == "hold"
          and BudgetArbiter.after_done(30, False, 60) == "hold")
    g = CommitGate("press commit").require("holding", False, "gripper shut").require("arrived", True)
    check("commit gate", not g.ok() and g.reasons() == ["holding: gripper shut"])
    check("release gate", not release_ok(c) and release_ok(classify_outcome([0, 0, -0.02], [0, 0, -0.015], "done", True, down)))
    # hole 3.5 mm off the estimate, clearance 1.5 mm: the plain descent jams, the spiral finds it
    w = FakeWorld((0.0035, 0.0))
    r = drive(micro_search(w, [0.0, 0.0, -0.02], down, sigma_m=0.003), w)
    check("spiral finds hole", r["ok"] and r["kind"] == "arrived" and abs(w.p[2] + 0.02) < 1e-9 and r["probes"] <= 20)
    # unreachable at the default wrist pitch, reachable at +15
    w = FakeWorld((0.5, 0.0), reach_m=0.3, clearance_m=0.002)
    r = drive(micro_search(w, [0.5, 0.0, -0.02], down, extra={"pitch_deg": 0.0}), w)
    check("orientation variant", r["ok"] and r["variant"] == {"pitch_deg": 15.0})
    # a constant 6 mm lateral drift: feed-forward re-aim converges
    w = FakeWorld((0.0, 0.0), clearance_m=0.01, drift_xy=(0.006, 0.0))
    r = drive(micro_search(w, [0.0, 0.0, 0.01], down), w)
    check("feedforward", r["ok"] and r["probes"] == 1 and abs(r["offset"][0] + 0.006) < 1e-9)
    # budget: with 120 steps left and the next phase needing 100, the search yields instead of eating the reserve
    w = FakeWorld((0.009, 0.0), remaining=200)
    arb = BudgetArbiter([("insert", 40), ("next", 100)])
    r = drive(micro_search(w, [0.0, 0.0, -0.02], down, arbiter=arb, phase="insert"), w)
    check("budget yield", not r["ok"] and r["reason"] == "budget" and w.rem >= 1.2 * 100 - 30)
    # (a) every cone candidate keeps the fingertip point
    d_tip = [0.02, -0.01, -0.12]
    nom = {"pitch_deg": 10.0, "roll_deg": -5.0, "yaw_deg": 30.0}
    cands = ik_cone_candidates([0.4, -0.1, 0.2], nom, d_tip)
    check("cone: fingertip invariant", len(cands) == 32 and all(
        _norm(_sub(_add(x, _mv(euler_R(a), d_tip)), [0.4, -0.1, 0.2])) < 1e-9 for x, a in cands))
    check("cone: nominal first, tilts by ring, no duplicates", cands[0][1] == _full(nom) and
          cands[1][1] == dict(_full(nom), pitch_deg=25.0) and len({_akey(a) for _, a in cands}) == len(cands))
    check("cone: not axisymmetric keeps yaw", all(a["yaw_deg"] == 30.0 for _, a in
                                                   ik_cone_candidates([0, 0, 0], nom, axisymmetric=False)))
    check("cone: custom rot", all(_norm(_sub(_add(x, d_tip), [0, 0, 0])) < 1e-12 for x, _ in ik_cone_candidates(
        [0, 0, 0], None, d_tip, rot=lambda a: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])))

    class FakeReach:
        """Refuses unless ok(arm, xyz, angles); records every command."""

        def __init__(self, ok, arms=("arm",)):
            self.ok, self.arms, self.sent = ok, arms, []

        def ee_state(self, arm=None):
            return {"x": 0.0, "y": 0.0, "z": 0.3, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}

        def move_ee(self, xyz, arm=None, **kw):
            out = yield {"control": "move", "xyz": list(xyz), "arm": arm, **kw}
            return out

        def execute(self, a):
            ang = _full(a)
            self.sent.append((a["arm"], tuple(round(x, 6) for x in a["xyz"]), _akey(ang)))
            if self.ok(a["arm"], a["xyz"], ang):
                return {"status": "done", "executed_steps": 12}
            return {"status": "unreachable", "refused": True, "executed_steps": 0}

    # (b) reachable only with the wrist rolled <= -25 deg: a fixed-orientation retry never gets there
    tilt_ok = lambda arm, xyz, a: a["roll_deg"] <= -25.0  # noqa: E731
    w = FakeReach(tilt_ok)
    fixed = [drive(w.move_ee([0.5, 0.0, 0.1], arm="arm"), w)["status"] for _ in range(3)]
    w = FakeReach(tilt_ok)
    r = drive(ik_cone_reach(w, [0.5, 0.0, 0.1], cache=RegionCache()), w)
    want = 1 + next(i for i, (_, a) in enumerate(ik_cone_candidates([0.5, 0.0, 0.1])) if a["roll_deg"] <= -25.0)
    check("reach: cone succeeds where the fixed retry fails", fixed == ["unreachable"] * 3 and r["ok"] and
          r["angles"]["roll_deg"] == -30.0 and r["tries"] == len(w.sent) == want <= 12)
    # (c) the region cache: the next contact in the same voxel succeeds first try; another voxel does not use it
    rc = RegionCache()
    w = FakeReach(tilt_ok)
    drive(ik_cone_reach(w, [0.51, 0.01, 0.11], cache=rc), w)
    r2 = drive(ik_cone_reach(w, [0.52, 0.02, 0.12], cache=rc), w)
    r3 = drive(ik_cone_reach(w, [0.71, 0.01, 0.11], cache=rc), w)
    check("reach: cache hit first try", r2["ok"] and r2["tries"] == 1 and r2["cached"] and
          rc.get([0.52, 0.02, 0.12], "arm")["roll_deg"] == -30.0)
    check("reach: other voxel misses", r3["ok"] and r3["tries"] > 1 and not r3["cached"])
    # (d) midline arm fallback: the left arm refuses everything, the right reaches; only inside the midline band
    right_ok = lambda arm, xyz, a: arm == "right"  # noqa: E731
    w = FakeReach(right_ok, arms=("left", "right"))
    r = drive(ik_cone_reach(w, [0.05, 0.1, 0.2], arm="left", cache=RegionCache()), w)
    check("reach: midline arm switch", r["ok"] and r["arm"] == "right" and r["switched"] and r["tries"] == 13 and
          [s[0] for s in w.sent] == ["left"] * 12 + ["right"])
    w = FakeReach(right_ok, arms=("left", "right"))
    r = drive(ik_cone_reach(w, [0.30, 0.1, 0.2], arm="left", cache=RegionCache()), w)
    check("reach: no switch outside the band", not r["ok"] and r["tries"] == 12 and
          all(s[0] == "left" for s in w.sent))
    # (e) no command is sent twice, even with a cached zero delta and a large try cap
    w = FakeReach(lambda arm, xyz, a: False, arms=("left", "right"))
    rc = RegionCache()
    rc.put([0.0, 0.0, 0.2], {}, "left")
    r = drive(ik_cone_reach(w, [0.0, 0.0, 0.2], arm="left", cache=rc, max_tries=100), w)
    check("reach: never repeats a command", not r["ok"] and len(w.sent) == len(set(w.sent)) == 64 and
          len(r["log"]) == 24)
    # (f) defaults only: ctx with arms and ee_state; the cache lands on the ctx
    w = FakeReach(lambda arm, xyz, a: a["pitch_deg"] >= 15.0)
    r = drive(ik_cone_reach(w, [0.3, 0.0, 0.1]), w)
    check("reach: defaults", r["ok"] and r["tries"] == 2 and isinstance(w._reach_cache, RegionCache) and
          r["log"][0][3] == "refused")
    # micro_search with a fingertip offset: the cone keeps the fingertip, the commanded EE point moves
    w = FakeWorld((0.5, 0.0), reach_m=0.3, clearance_m=0.002)
    r = drive(micro_search(w, [0.5, 0.0, -0.02], down, extra={"pitch_deg": 0.0}, d_tip_in_ee=[0.0, 0.0, -0.05]), w)
    check("micro_search fingertip offset", r["ok"] and r["variant"] == {"pitch_deg": 15.0} and
          abs(w.p[0] - (0.5 - math.sin(math.radians(15.0)) * -0.05)) < 1e-9)
    # Monte Carlo over random hole offsets (sigma 3 mm, clearance 1.5 mm): the single descent vs micro_search
    rng = random.Random(3)
    naive = ms = 0
    steps = []
    for _ in range(300):
        hole = (rng.gauss(0, 0.003), rng.gauss(0, 0.003))
        w = FakeWorld(hole, remaining=10 ** 6)
        naive += math.hypot(*hole) <= w.clear
        r = drive(micro_search(w, [0.0, 0.0, -0.02], down, sigma_m=0.003), w)
        ms += r["ok"]
        steps.append(10 ** 6 - w.rem)
    steps.sort()
    check("monte carlo gain", ms > 2 * naive)
    print(f"monte carlo: single descent {naive}/300, micro_search {ms}/300, steps p50 {steps[150]} p90 {steps[270]}")
    print(f"{n} checks, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(selftest())

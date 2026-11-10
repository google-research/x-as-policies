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

"""Development-only proprioceptive physical-progress tie-breaker for offline candidate ranking.

Computes capped manipulation event credits (hold, lift, horizontal transport, controlled release)
from robot proprioception to break exact success-rate ties on sparse-reward tasks.
"""
import os
import random
import re
import sys

from x_harness.compiler import rules as v7_2_rules

LIFT_M = 0.03
MOVE_M = 0.05
CAP = 8.0  # credits; Dev failure episodes reach a median of 0-6.25 credits per task, successes 0-10 (audit doc)
U11_ND = 2
PROMOTE_MARGIN = 0.05
PAIRED_ALPHA = 0.10
GATE_MIN_SUCC = 5
GATE_MIN_AUC = 0.6
# Gripper models: state is normalized to [0, 1] (1 = fully open). RD reports a normalized state (empty close = 0.0,
# in-hand objects 0.01..0.9); RC reports the opening in metres (fully open ~0.08, empty close ~0.0015).
RD_GRIPPER = {"scale": 1.0, "empty_max": 0.008, "settle": 0.02, "policy_open_max": 0.6}
RC_GRIPPER = {"scale": 0.08, "empty_max": 0.05, "settle": 0.05, "policy_open_max": None}
RD_GRIPPER_STRICT = dict(RD_GRIPPER, policy_open_max=None)
RC_SEEDS = range(1000, 1040)
RD_UNIT = re.compile(r"^c/[^/]+$|^r0\d+/act/full_online_dev$")
RC_UNIT = re.compile(r"^c/[^/]+$")


class Refused(Exception):
    pass


# ---- samples: (step, {arm: (xyz or None, state, target, verified)}); target is the commanded jaw position on the
# state's [0, 1] scale (None when unknown), verified the benchmark's own grasp check (None when not reported) ----
def rd_samples(trk):
    """trk rows from v7_3_dev_audit.track_row: [step, lx, ly, lz, rx, ry, rz, lg, rg, lcmd, rcmd, tool]. A row's state is
    read at the turn's start, so it reflects the commands of earlier turns: the effective command carries the last
    explicit one through holds and becomes unknown after a policy chunk (the policy drives the gripper itself)."""
    out, eff = [], {"left": None, "right": None}
    for row in trk:
        arms = {}
        for k, arm in enumerate(("left", "right")):
            xyz = tuple(row[1 + 3 * k: 4 + 3 * k])
            arms[arm] = (None if None in xyz else xyz, row[7 + k], eff[arm], None)
        out.append((row[0], arms))
        tool = row[11] if len(row) > 11 else "?"
        for k, arm in enumerate(("left", "right")):
            cmd = row[9 + k]
            if cmd is not None:
                eff[arm] = float(cmd)
            elif tool == "p":
                eff[arm] = None
    return out


def rc_samples(trk):
    """trk rows from v7_3_dev_audit.rc_track_row: [step, x, y, z, opening_m, grasp_verified, control, gripper_command],
    each read at its action's end (gripper_command -1 closes fully, +1 opens fully)."""
    out = []
    for row in trk:
        xyz = tuple(row[1:4])
        s = None if row[4] is None else row[4] / RC_GRIPPER["scale"]
        gc = row[7] if len(row) > 7 else None
        target = (0.0 if gc < 0 else 1.0) if isinstance(gc, (int, float)) else None
        out.append((row[0], {"arm": (None if None in xyz else xyz, s, target, row[5])}))
    return out


def holding(state, target, verified, g, prev_state=None):
    """The jaws hold something when they settled short of a commanded closure: a free close reaches its target (a
    partial "fist" close included), and a closure still in motion has not settled. With no known command (the policy
    drives the gripper) a partial closure is ambiguous, so it does not count."""
    if verified is not None:
        return bool(verified)
    if state is None or state <= g["empty_max"]:
        return False
    settled = prev_state is not None and abs(state - prev_state) <= g["settle"]
    if target is None:
        # RD does not log the policy's gripper command: a settled partial closure counts unless policy_open_max is None
        return g.get("policy_open_max") is not None and state < g["policy_open_max"] and settled
    return target < 0.5 and state > target + g["empty_max"] and settled


def hold_runs(samples, arm, g):
    """Maximal runs of holding samples of one arm: [{n, lift, move, place, end}], end in open/empty/end."""
    runs, cur, prev = [], None, None
    for _, arms in samples:
        xyz, s, target, ver = arms.get(arm, (None, None, None, None))
        hold = xyz is not None and holding(s, target, ver, g, prev)
        prev = s
        if hold:
            if cur is None:
                cur = {"p0": xyz, "last": xyz, "n": 0, "lift": 0.0, "move": 0.0}
            cur["n"] += 1
            cur["last"] = xyz
            cur["lift"] = max(cur["lift"], xyz[2] - cur["p0"][2])
            cur["move"] = max(cur["move"], ((xyz[0] - cur["p0"][0]) ** 2 + (xyz[1] - cur["p0"][1]) ** 2) ** 0.5)
            continue
        if cur is not None:
            closing = target is None or target < 0.5
            empty = s is not None and closing and s <= (target or 0.0) + g["empty_max"]
            cur["end"] = "empty" if empty else "open"
            runs.append(cur)
            cur = None
    if cur is not None:
        cur["end"] = "end"
        runs.append(cur)
    for r in runs:
        d = ((r["last"][0] - r["p0"][0]) ** 2 + (r["last"][1] - r["p0"][1]) ** 2) ** 0.5
        r["place"] = r["end"] == "open" and d >= MOVE_M
    return runs


def run_credit(r):
    return 0.25 * (r["n"] >= 2) + 0.25 * (r["lift"] >= LIFT_M) + 0.25 * (r["move"] >= MOVE_M) + 0.25 * r["place"]


def episode_progress(samples, g, cap=CAP):
    arms = sorted({a for _, x in samples for a in x})
    credit = sum(run_credit(r) for a in arms for r in hold_runs(samples, a, g))
    return min(credit, cap) / cap


def record_progress(rec, policy_holds=True):
    """Progress of one v7_3_dev_audit record (needs its trk). policy_holds=False (strict) ignores partial closures
    under the policy, whose gripper command RD does not log."""
    if rec.get("trk") is None:
        return None
    if rec["b"] == "rd":
        return episode_progress(rd_samples(rec["trk"]), RD_GRIPPER if policy_holds else RD_GRIPPER_STRICT)
    return episode_progress(rc_samples(rec["trk"]), RC_GRIPPER)


def check_dev_records(recs):
    for r in recs:
        if r.get("b") == "rd":
            ok = r.get("seed") not in (None, 0) and RD_UNIT.match(str(r.get("u")))
        elif r.get("b") == "rc":
            ok = r.get("seed") in RC_SEEDS and RC_UNIT.match(str(r.get("u")))
        else:
            ok = False
        if not ok:
            raise Refused(f"not a Dev record: {r.get('b')} {r.get('u')} seed {r.get('seed')}")
    return recs


def pair_key(rec):
    return ("layout", rec.get("layout")) if rec["b"] == "rd" else ("seed", rec.get("seed"))


def paired_sign(cand_recs, inc_recs, policy_holds=True):
    """Paired evidence on the shared Dev episodes (same layout / seed): (wins, losses, one-sided sign-test p)."""
    cp = {pair_key(r): record_progress(r, policy_holds) for r in check_dev_records(cand_recs)}
    ip = {pair_key(r): record_progress(r, policy_holds) for r in check_dev_records(inc_recs)}
    w = l_ = 0
    for k in set(cp) & set(ip):
        if cp[k] is not None and ip[k] is not None:
            w, l_ = w + (cp[k] > ip[k]), l_ + (cp[k] < ip[k])
    n = w + l_
    p = sum(_comb(n, i) for i in range(w, n + 1)) / 2.0 ** n if n else 1.0
    return w, l_, p


def _comb(n, k):
    r = 1
    for i in range(min(k, n - k)):
        r = r * (n - i) // (i + 1)
    return r


def u11(recs, dev_n=None, policy_holds=True):
    """A candidate's U11 over its Dev episode records; None when any is missing or lacks a track."""
    check_dev_records(recs)
    if not recs or (dev_n is not None and len(recs) != int(dev_n)):
        return None
    ps = [record_progress(r, policy_holds) for r in recs]
    return None if None in ps else round(sum(ps) / len(ps), U11_ND)


def episode_won(rec):
    """The benchmark's own success flag only: RC failure scores saturate at 1.0 (978 Dev failures include e.g. 284 of
    HeatKebabSandwich's 304 at 1.0), so a full score is not a success."""
    return bool(rec.get("ok"))


def auc(pos, neg):
    """P(a successful episode out-progresses a failed one), ties counting half."""
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def u11_enabled(pooled_recs, policy_holds=True):
    """Task-level validity gate from the task's pooled Dev episodes (every candidate): with >= GATE_MIN_SUCC successful
    episodes, U11 is used only where successful episodes out-progress failed ones (AUC >= GATE_MIN_AUC); with fewer it
    cannot be validated and is used, flagged "unvalidated". Returns (enabled, status, auc)."""
    check_dev_records(pooled_recs)
    pos, neg = [], []
    for r in pooled_recs:
        p = record_progress(r, policy_holds)
        if p is not None:
            (pos if episode_won(r) else neg).append(p)
    if len(pos) < GATE_MIN_SUCC:
        return True, "unvalidated", None
    a = auc(pos, neg)
    if a is None:
        return True, "unvalidated", None
    return a >= GATE_MIN_AUC, "validated" if a >= GATE_MIN_AUC else "invalid", round(a, 2)


# ---- keys: U11 only ever breaks an exact tie of every v7.2 term ----
def s2_key_u11(full_row, off_row, u):
    return v7_2_rules.s2_key(full_row, off_row) + (-1.0 if u is None else float(u),)


def s2_promote_u11(cand_full, cand_off, inc_full, inc_off, dev_n, cand_u, inc_u, margin=PROMOTE_MARGIN, paired=None,
                   alpha=PAIRED_ALPHA):
    """v7_2_rules.s2_promote, except that on an exact tie of every v7.2 term the candidate is promoted when its U11
    exceeds the incumbent's by margin and, when paired = paired_sign(...) is given, the paired sign test agrees."""
    if not (v7_2_rules.complete(cand_full, dev_n) and v7_2_rules.complete(cand_off, dev_n)):
        return False
    kc, ki = v7_2_rules.s2_key(cand_full, cand_off), v7_2_rules.s2_key(inc_full, inc_off)
    if kc != ki:
        return kc > ki
    if cand_u is None or inc_u is None or float(cand_u) < float(inc_u) + margin - 1e-9:
        return False
    return paired is None or paired[2] <= alpha


def u11_prefers(cand_recs, inc_recs, gate_status, dev_n=None, margin=PROMOTE_MARGIN, alpha=PAIRED_ALPHA):
    """The whole tie-break, for an exact tie of every v7.2 term: does U11 prefer the candidate's Dev episodes to the
    incumbent's? gate_status from u11_enabled on the task's pooled Dev episodes: "invalid" never breaks a tie;
    "validated" decides with the default hold definition; "unvalidated" (too few successes to check the default's
    policy-closure holds) needs the default and the strict definition to agree. Each deciding definition needs the
    margin and the paired sign test. Returns (prefer, reason)."""
    if gate_status == "invalid":
        return False, "gate invalid"
    for ph in ((True,) if gate_status == "validated" else (True, False)):
        name = "default" if ph else "strict"
        cu, iu = u11(cand_recs, dev_n, ph), u11(inc_recs, dev_n, ph)
        if cu is None or iu is None or cu < iu + margin - 1e-9:
            return False, f"margin ({name})"
        if paired_sign(cand_recs, inc_recs, ph)[2] > alpha:
            return False, f"paired sign test ({name})"
    return True, gate_status


def fast_rank_key_u11(br):
    """br is a v7.2 branch record plus "u11" (from the Dev episodes behind its key, or None)."""
    k = v7_2_rules.fast_rank_key(br)
    u = br.get("u11")
    return k[:-1] + (-1.0 if u is None else float(u), k[-1])


# ---- selftest ----
def _rd_row(step, r_xyz, rg, rcmd=None, tool="m"):
    return [step, -0.3, -0.35, 0.92] + list(r_xyz) + [1.0, rg, None, rcmd, tool]


def selftest():
    n = bad = 0

    def check(name, cond):
        nonlocal n, bad
        n += 1
        if not cond:
            bad += 1
            print("FAIL", name)

    g = RD_GRIPPER

    def holds(rows):
        prev, out = None, []
        for _, arms in rd_samples(rows):
            xyz, s_, tg, ver = arms["right"]
            out.append(holding(s_, tg, ver, g, prev))
            prev = s_
        return out
    # a full pick-lift-carry-place cycle of the right arm: 1 credit. The hold starts once the closure settles (0.5 is
    # still closing; the first 0.12 has moved from 0.5, the second has settled)
    pick = [_rd_row(0, (.3, -.2, 1.0), 1.0, 0.0), _rd_row(10, (.3, -.2, .90), 0.5, None, "h"),
            _rd_row(20, (.3, -.2, .90), 0.12, None, "m"), _rd_row(30, (.3, -.2, .90), 0.12, None, "m"),
            _rd_row(40, (.3, -.2, .96), 0.12, None, "m"), _rd_row(50, (.2, -.1, .96), 0.12, 1.0),
            _rd_row(60, (.2, -.1, .96), 1.0)]
    check("rd settle", holds(pick) == [False, False, False, True, True, True, False])
    s = rd_samples(pick)
    runs = hold_runs(s, "right", g)
    check("rd one run", len(runs) == 1 and runs[0]["end"] == "open" and runs[0]["place"])
    check("rd credit 1", abs(run_credit(runs[0]) - 1.0) < 1e-9)
    check("rd progress", abs(episode_progress(s, g) - 1 / CAP) < 1e-9)
    # empty close: the jaws shut fully, so nothing is held
    empty = [_rd_row(0, (.3, -.2, 1.0), 1.0, 0.0), _rd_row(10, (.3, -.2, 1.05), 0.0), _rd_row(20, (.3, -.1, 1.05), 0.0),
             _rd_row(30, (.3, -.1, 1.05), 0.0)]
    check("rd empty close", episode_progress(rd_samples(empty), g) == 0.0)
    # a slip to empty jaws mid-carry: hold+lift+transport but no place
    slip = pick[:5] + [_rd_row(50, (.2, -.1, .96), 0.12), _rd_row(60, (.2, -.1, .96), 0.0)]
    r = hold_runs(rd_samples(slip), "right", g)
    check("rd slip", len(r) == 1 and r[0]["end"] == "empty" and not r[0]["place"] and abs(run_credit(r[0]) - .75) < 1e-9)
    # a wide grasp (cloth, 0.8) settled under a closed command holds; after a policy chunk the command is unknown and a
    # partial closure no longer counts
    wide = [_rd_row(0, (.3, -.2, 1.0), 1.0, 0.0), _rd_row(10, (.3, -.2, 1.0), 0.8, None, "h"),
            _rd_row(20, (.3, -.2, 1.05), 0.8, None, "p"), _rd_row(30, (.3, -.2, 1.1), 0.8, None, "p")]
    check("rd wide closed", holds(wide) == [False, False, True, False])
    # a partial "fist" close reaches its own target freely: not a hold; jaws settled above it are
    fist = [_rd_row(0, (.3, -.2, 1.0), 1.0, 0.06), _rd_row(10, (.3, -.2, .9), 0.06, None, "h"),
            _rd_row(20, (.2, -.1, .9), 0.06, None, "h"), _rd_row(30, (.2, -.1, .9), 0.2, None, "h"),
            _rd_row(40, (.2, -.1, .9), 0.2, None, "h")]
    check("rd fist", holds(fist) == [False, False, False, False, True])
    # under the policy (no logged command) a settled partial closure counts by default, never in strict mode
    pol = [_rd_row(0, (.3, -.2, .9), 1.0, None, "p"), _rd_row(10, (.3, -.2, .9), 0.2, None, "p"),
           _rd_row(20, (.3, -.2, .9), 0.2, None, "p"), _rd_row(30, (.3, -.2, .96), 0.2, None, "p"),
           _rd_row(40, (.2, -.1, .96), 0.2, None, "p"), _rd_row(50, (.2, -.1, .96), 1.0, None, "p")]
    prec = {"b": "rd", "u": "c/x", "seed": 100, "trk": pol}
    check("policy holds", abs(record_progress(prec) - 1 / CAP) < 1e-9 and record_progress(prec, policy_holds=False) == 0.0)
    # the cap bounds farming: ten cycles score the same as CAP cycles
    farm = []
    for k in range(10):
        farm += [[10 * k * len(pick) + j * 10] + r[1:] for j, r in enumerate(pick)]
    check("cap", episode_progress(rd_samples(farm), g) == 1.0)
    # RC: verified grasp, carry, release
    rc = [[0, .4, -.1, 1.03, .0012, False, "pick", -1.0], [10, .4, -.1, 1.03, .077, None, "gripper", 1.0],
          [20, .36, -.2, 1.07, .027, True, "pick", -1.0], [30, .36, -.2, 1.12, .027, None, "move", -1.0],
          [40, .2, -.2, 1.12, .027, None, "move", -1.0], [50, .2, -.2, 1.12, .079, None, "gripper", 1.0]]
    check("rc progress", abs(episode_progress(rc_samples(rc), RC_GRIPPER) - 1 / CAP) < 1e-9)
    check("rc empty pick", episode_progress(rc_samples(rc[:2]), RC_GRIPPER) == 0.0)
    # Dev-only records
    for rec, want in (({"b": "rd", "u": "c/r01", "seed": 100}, True), ({"b": "rd", "u": "r01/act/full_online_dev", "seed": 100}, True),
                      ({"b": "rd", "u": "c/r01", "seed": 0}, False), ({"b": "rd", "u": "sel/test", "seed": 100}, False),
                      ({"b": "rd", "u": "r01/act/full_online_test", "seed": 100}, False),
                      ({"b": "rc", "u": "c/r2", "seed": 1039}, True), ({"b": "rc", "u": "c/r2", "seed": 1040}, False),
                      ({"b": "rc", "u": "c/r2", "seed": 0}, False), ({"b": "xx", "u": "c/r2", "seed": 1000}, False)):
        try:
            got = bool(check_dev_records([rec]))
        except Refused:
            got = False
        check(f"dev guard {rec}", got == want)
    recs = [{"b": "rd", "u": "c/r01", "seed": 100, "trk": pick}, {"b": "rd", "u": "c/r01", "seed": 100, "trk": empty}]
    check("u11 mean", u11(recs) == round(0.5 / CAP, U11_ND))
    check("u11 incomplete", u11(recs, dev_n=3) is None and u11(recs[:1] + [{"b": "rd", "u": "c/r01", "seed": 100}]) is None)
    # paired sign test over shared layouts: 5/5 wins pass alpha 0.10 (p = 1/32), 2/2 do not (p = 1/4)
    cand = [{"b": "rd", "u": "c/a", "seed": 100, "layout": k, "trk": pick} for k in range(5)]
    inc = [{"b": "rd", "u": "c/b", "seed": 100, "layout": k, "trk": empty} for k in range(5)]
    ps5, ps2 = paired_sign(cand, inc), paired_sign(cand[:2], inc[:2])
    check("paired 5/5", ps5[:2] == (5, 0) and abs(ps5[2] - 1 / 32) < 1e-12)
    check("paired 2/2", ps2[:2] == (2, 0) and abs(ps2[2] - 0.25) < 1e-12)
    # task gate: successes that out-progress failures validate U11; the reverse disables it; few successes leave it
    # enabled but unvalidated
    good = [dict(c, ok=True, score=1.0) for c in cand] + [dict(i, ok=False, score=0.0) for i in inc]
    bad_ = [dict(c, ok=False, score=0.0) for c in cand] + [dict(i, ok=True, score=1.0) for i in inc]
    check("gate validated", u11_enabled(good) == (True, "validated", 1.0))
    check("gate invalid", u11_enabled(bad_) == (False, "invalid", 0.0))
    check("gate unvalidated", u11_enabled(good[:4] + inc) == (True, "unvalidated", None))
    sat = [dict(i, ok=False, score=1.0) for i in inc]  # an RC failure at a saturated score is not a success
    check("saturated failure", not episode_won(sat[0]) and u11_enabled(good[:4] + sat) == (True, "unvalidated", None))
    tie = {"successes": 0, "mean_score": 0.0, "n": 20}
    check("promote paired gate", s2_promote_u11(tie, tie, tie, tie, 20, 0.2, 0.0, paired=ps5) and
          not s2_promote_u11(tie, tie, tie, tie, 20, 0.2, 0.0, paired=ps2) and
          not s2_promote_u11(tie, tie, tie, tie, 20, 0.04, 0.0, paired=ps5))
    check("promote at margin", s2_promote_u11(tie, tie, tie, tie, 20, 0.15, 0.10))
    # u11_prefers: scripted holds count in both definitions; policy-closure holds only in the default, so an
    # unvalidated task does not take them on trust; an invalid gate never breaks a tie
    polc = [{"b": "rd", "u": "c/a", "seed": 100, "layout": k, "trk": pol} for k in range(5)]
    check("prefers validated", u11_prefers(cand, inc, "validated") == (True, "validated") and
          u11_prefers(polc, inc, "validated")[0])
    check("prefers unvalidated", u11_prefers(cand, inc, "unvalidated") == (True, "unvalidated") and
          u11_prefers(polc, inc, "unvalidated") == (False, "margin (strict)"))
    check("prefers invalid", u11_prefers(cand, inc, "invalid") == (False, "gate invalid") and
          u11_prefers(cand[:2], inc[:2], "validated") == (False, "paired sign test (default)"))
    # strict subordination: over random row pairs, U11 never reverses an order the v7.2 key decides, and decides only
    # exact ties (with the margin for promotion)
    rng = random.Random(7)
    sub_ok = prom_ok = rank_ok = True
    for _ in range(4000):
        def row():
            return {"successes": rng.randint(0, 2), "mean_score": rng.choice([0.0, 0.15, 0.5, 1.0]), "n": 20}
        cf, co, inf, io = row(), row(), row(), row()
        cu, iu = rng.choice([None, 0.0, 0.1, 0.3]), rng.choice([None, 0.0, 0.1, 0.3])
        base_c, base_i = v7_2_rules.s2_key(cf, co), v7_2_rules.s2_key(inf, io)
        kc, ki = s2_key_u11(cf, co, cu), s2_key_u11(inf, io, iu)
        if base_c != base_i and (kc > ki) != (base_c > base_i):
            sub_ok = False
        p = s2_promote_u11(cf, co, inf, io, 20, cu, iu)
        if base_c != base_i and p != v7_2_rules.s2_promote(cf, co, inf, io, 20):
            prom_ok = False
        if base_c == base_i and p != (cu is not None and iu is not None and cu >= iu + PROMOTE_MARGIN):
            prom_ok = False
        brs = [{"b": b, "off_fast": {"successes": rng.randint(0, 1), "score": rng.choice([0.0, 0.5])},
                "full_fast": rng.choice([None, {"successes": rng.randint(0, 1), "score": rng.choice([0.0, 0.5])}]),
                "u11": rng.choice([None, 0.0, 0.2])} for b in range(3)]
        w0 = max(brs, key=v7_2_rules.fast_rank_key)
        w1 = max(brs, key=fast_rank_key_u11)
        if v7_2_rules.fast_rank_key(w1)[:-1] != v7_2_rules.fast_rank_key(w0)[:-1]:
            rank_ok = False
    check("s2_key_u11 subordinate", sub_ok)
    check("s2_promote_u11 subordinate", prom_ok)
    check("fast_rank_key_u11 subordinate", rank_ok)
    check("incomplete never promotes", not s2_promote_u11({"successes": 9, "mean_score": 1, "n": 19}, {"successes": 9, "mean_score": 1, "n": 20},
                                                          {"successes": 0, "mean_score": 0, "n": 20}, {"successes": 0, "mean_score": 0, "n": 20}, 20, 1, 0))
    print(f"{n} checks, {bad} failed")
    return 1 if bad else 0


# ---- validation on extracted Dev records (local jsonl from v7_3_dev_audit extract) ----
def report(paths, policy_holds=True):
    import json
    from collections import defaultdict
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            recs += [json.loads(line) for line in f if line.startswith("{")]
    recs = [r for r in recs if not r.get("fkind") and r.get("score") is not None]
    check_dev_records(recs)
    by_task = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_task[(r["b"], r["t"])][(r["st"], r["lane"], r["u"])].append(r)

    won = episode_won

    def med(xs):
        xs = sorted(x for x in xs if x is not None)
        return round(xs[len(xs) // 2], 3) if xs else None

    def tau(xs, ys):
        """Kendall tau-b."""
        c = d = tx = ty = 0
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                a, b2 = (xs[i] > xs[j]) - (xs[i] < xs[j]), (ys[i] > ys[j]) - (ys[i] < ys[j])
                if a and b2:
                    c, d = c + (a == b2), d + (a != b2)
                else:
                    tx, ty = tx + (a == 0 and b2 != 0), ty + (b2 == 0 and a != 0)
        den = ((c + d + tx) * (c + d + ty)) ** 0.5
        return round((c - d) / den, 2) if den else None
    print("task | cands | tied pairs | separated by margin | + paired sign gate | u11_prefers (default gate) | "
          "ep progress p50 succ/fail | episode AUC | gate | cand tau(U11 on failures, successes)")
    for (b, t), cands in sorted(by_task.items()):
        rows = []
        for key, eps in cands.items():
            sc = [float(e["score"]) for e in eps]
            fails = [e for e in eps if not won(e)]
            rows.append(((sum(map(won, eps)), round(sum(sc) / len(sc), 6)), u11(eps, policy_holds=policy_holds), u11(fails, policy_holds=policy_holds) if fails else None, eps))
        tied = sep = sep_p = rule = 0
        status = u11_enabled([e for eps in cands.values() for e in eps])[1]
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                if rows[i][0] == rows[j][0]:
                    tied += 1
                    rule += u11_prefers(rows[i][3], rows[j][3], status)[0] or u11_prefers(rows[j][3], rows[i][3], status)[0]
                    if rows[i][1] is None or rows[j][1] is None or abs(rows[i][1] - rows[j][1]) < PROMOTE_MARGIN - 1e-9:
                        continue
                    sep += 1
                    hi, lo = (rows[i], rows[j]) if rows[i][1] > rows[j][1] else (rows[j], rows[i])
                    sep_p += paired_sign(hi[3], lo[3], policy_holds)[2] <= PAIRED_ALPHA
        ps = defaultdict(list)
        for eps in cands.values():
            for e in eps:
                ps[won(e)].append(record_progress(e, policy_holds))
        gate = u11_enabled([e for eps in cands.values() for e in eps], policy_holds)
        cv = [(r[2], r[0][0]) for r in rows if r[2] is not None]
        tv = tau([x for x, _ in cv], [y for _, y in cv]) if len({y for _, y in cv}) > 1 else None
        print(f"{b}:{t} | {len(rows)} | {tied} | {sep} | {sep_p} | {rule} | {med(ps[True])}/{med(ps[False])} "
              f"(n={len(ps[True])}/{len(ps[False])}) | "
              f"{gate[2]} | {gate[1]} | {tv} (n={len(cv)})")
    return 0


def main(argv):
    if not argv or argv[0] == "selftest":
        return selftest()
    if argv[0] == "report":
        return report([a for a in argv[1:] if a != "--strict"], "--strict" not in argv[1:])
    raise SystemExit(f"usage: {sys.argv[0]} [selftest | report [--strict] <records.jsonl>...]")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

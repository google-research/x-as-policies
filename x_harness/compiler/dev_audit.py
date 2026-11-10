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

"""Development-split episode trajectory auditing and diagnostic summarization utilities.
"""
import json
import os
import re
import sys
from collections import Counter

RC_SEEDS = range(1000, 1040)
BAD_PART = re.compile(r"^(sel|unbl.*|_traces|sessions)$|test", re.I)
STAGE = re.compile(r"^\[v[\d_.]+ stage (?P<name>[^\]]*?) try (?P<i>\d+)/(?P<n>\d+)\]\s*(?P<label>.*)$")
RD_EP = re.compile(r"^c/[^/]+/dev20/layout-\d+/l3_inspect_transcript\.json$|"
                   r"^r0\d+/act/full_online_dev/dev/layout-\d+/l3_inspect_transcript\.json$")
RD_ROW = re.compile(r"^c/[^/]+/row(_dev20)?\.json$|^r0\d+/act/full_online_dev/row\.json$")
RC_EP = re.compile(r"^c/[^/]+/dev40/s(?P<seed>\d+)\.json$")
RC_ROW = re.compile(r"^c/[^/]+/row\.json$")


class Refused(Exception):
    pass


def dev_guard(bench, rel):
    """rel: a path relative to a lane dir. Returns rel if it is an allowed Dev record of bench, else raises Refused."""
    parts = rel.split("/")
    if any(BAD_PART.search(p) for p in parts) or ".." in parts or rel.startswith("/"):
        raise Refused(rel)
    if bench == "rd":
        if RD_EP.match(rel) or RD_ROW.match(rel):
            return rel
    elif bench == "rc":
        m = RC_EP.match(rel)
        if (m and int(m["seed"]) in RC_SEEDS) or RC_ROW.match(rel):
            return rel
    raise Refused(rel)


def read(lane, bench, rel):
    with open(os.path.join(lane, dev_guard(bench, rel)), encoding="utf-8") as f:
        return json.load(f)


def stage_of(note):
    m = STAGE.match(str(note or "").strip())
    return (m["name"], int(m["i"]), int(m["n"]), m["label"][:60]) if m else None


def stages_add(stages, st, step):
    """stages: [[name, first_step, last_step, max_try, n_actions]] in order of first appearance."""
    if st is None:
        return
    for s in stages:
        if s[0] == st[0]:
            s[2], s[3], s[4] = step, max(s[3], st[1]), s[4] + 1
            return
    stages.append([st[0], step, step, st[1], 1])


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 4) if xs else None


# ---- RoboDojo ----
def rd_episode(ep):
    """Features of one RD l3_inspect transcript. Program decisions come from the top-level transcript (one x3_decision
    per program action, each carrying the previous action's outcome); env-step spend, gripper states and flange heights
    come from the per-chunk turns."""
    turns = [t for t in ep.get("turns") or [] if isinstance(t, dict)]
    # official_success is also truthy on infrastructure failures (which have no row score): use row scores for success
    f = {"ok": (ep.get("official_success") or [False])[0] is True and not ep.get("failure_kind"), "turns": len(turns),
         "llm": ep.get("llm_calls"), "term": ep.get("termination_reason"), "fkind": ep.get("failure_kind"),
         "err": (str(ep.get("error_message"))[:160] if ep.get("error_message") else None)}
    outc, ctl, details, bad_stage = Counter(), Counter(), Counter(), Counter()
    stages, arr_mm, arr_deg, big, timeline = [], [], [], [], []
    stalls = 0
    cur = None
    for d in ep.get("transcript") or []:
        if not isinstance(d, dict):
            continue
        po = d.get("previous_outcome") or {}
        if po:
            outc[f"{po.get('control')}:{po.get('status')}"] += 1
            if po.get("status") not in ("done", None):
                bad_stage[f"{cur[0] if cur else None}:{po.get('control')}:{po.get('status')}"] += 1
            if po.get("detail"):
                details[str(po["detail"])[:80]] += 1
            stall = po.get("contact_stall") is True
            stalls += stall
            worst = 0.0
            for arm, e in (po.get("arrival_error") or {}).items():
                if isinstance(e, dict) and e.get("position_m") is not None:
                    mm = 1000.0 * float(e["position_m"])
                    arr_mm.append(mm)
                    arr_deg.append(float(e.get("angle_deg") or 0.0))
                    worst = max(worst, mm)
            if (worst > 2.0 or stall or po.get("status") not in ("done", None)) and len(big) < 40:
                big.append([d.get("env_step"), cur[0] if cur else None, cur[3] if cur else None, po.get("control"),
                            po.get("status"), round(worst, 1), stall, po.get("executed_steps"), po.get("requested_steps")])
        a = d.get("action") or {}
        ctl[str(a.get("control"))] += 1
        st = stage_of(a.get("note"))
        stages_add(stages, st, d.get("env_step"))
        cur = st or cur
        if cur and d.get("env_step") is not None:
            timeline.append((d["env_step"], cur[0]))

    def stage_at(step):
        name = None
        for s0, nm in timeline:
            if step is None or s0 > step:
                break
            name = nm
        return name
    spend, spend_stage, grips, zmin, last_cmd, trk = Counter(), Counter(), [], {}, {}, []
    end = mid = stop_early = 0
    for i, t in enumerate(turns):
        obs, dec, ex = t.get("observation") or {}, t.get("decision") or {}, t.get("execution") or {}
        tool = str(dec.get("tool"))
        trk.append(track_row(obs, dec))
        a0, a1 = ex.get("env_step_start"), ex.get("env_step_end")
        if a0 is not None and a1 is not None:
            spend[tool] += a1 - a0
            spend_stage[str(stage_at(a0))] += a1 - a0
        end = a1 if a1 is not None else end
        mid = bool(ex.get("episode_end_mid_chunk"))
        stop_early += bool(ex.get("stopped_early")) and not mid
        nstate = ((turns[i + 1].get("observation") or {}).get("state") or {}) if i + 1 < len(turns) else {}
        for arm, a in (dec.get("arms") or {}).items():
            g = (a.get("named") or {}).get(f"{arm}_gripper")
            if g is not None and (arm not in last_cmd or (g < 0.5) != (last_cmd[arm] < 0.5)):
                after = nstate.get(f"{arm}_gripper")
                grips.append([arm, obs.get("env_step"), round(float(g), 3), None if after is None else round(float(after), 4),
                              stage_at(obs.get("env_step"))])
            if g is not None:
                last_cmd[arm] = g
            tp = a.get("target_pose")
            if tp:
                zmin[arm] = round(min(zmin.get(arm, 9.0), tp[2]), 4)
    final = (turns[-1].get("observation") or {}).get("state") or {} if turns else {}
    f.update(end=end, mid=mid, stop_early=stop_early, spend=dict(spend), spend_stage=dict(spend_stage), ctl=dict(ctl),
             outc=dict(outc), bad_stage=dict(bad_stage.most_common(8)), details=dict(details.most_common(8)),
             stalls=stalls, stages=stages,
             last_stage=stages[-1][0] if stages else None, last_label=cur[3] if cur else None,
             arr_mm={"n": len(arr_mm), "p50": pct(arr_mm, .5), "p90": pct(arr_mm, .9), "max": pct(arr_mm, 1.0)},
             arr_deg={"p90": pct(arr_deg, .9), "max": pct(arr_deg, 1.0)}, big=big, grips=grips[-24:],
             grip_final={k: round(float(v), 4) for k, v in final.items() if k.endswith("_gripper")}, zmin=zmin,
             trk=trk)
    return f


def _r(v, nd):
    return None if v is None else round(float(v), nd)


TOOL_CODE = {"move_eef": "m", "run_policy_chunk": "p", "x3_hold": "h"}


def track_row(obs, dec):
    """One proprioceptive sample per turn, taken at the turn's start, plus the gripper command the turn then issues
    (None when it issues none) and its tool (m move, p policy chunk, h hold, ? other):
    [env_step, lx, ly, lz, rx, ry, rz, l_grip, r_grip, l_cmd, r_cmd, tool]."""
    fl, state, arms = obs.get("flange") or {}, obs.get("state") or {}, dec.get("arms") or {}
    row = [obs.get("env_step")]
    for arm in ("left", "right"):
        p = fl.get(f"{arm}_ee_pose") or [None] * 3
        row += [_r(x, 4) for x in p[:3]]
    row += [_r(state.get(f"{arm}_gripper"), 4) for arm in ("left", "right")]
    row += [_r(((arms.get(arm) or {}).get("named") or {}).get(f"{arm}_gripper"), 3) for arm in ("left", "right")]
    return row + [TOOL_CODE.get(str(dec.get("tool")), "?")]


def rd_extract(root, study, suite, tasks, out=sys.stdout):
    for t in tasks:
        tdir = os.path.join(root, "runs", study, suite, t)
        for o in sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []:
            for lane_name in sorted(os.listdir(os.path.join(tdir, o))):
                lane = os.path.join(tdir, o, lane_name)
                if not os.path.isdir(lane) or BAD_PART.search(lane_name):
                    continue
                units = [("c/" + c, "c/%s/dev20" % c) for c in sorted(os.listdir(os.path.join(lane, "c")))
                         if os.path.isdir(os.path.join(lane, "c")) and not BAD_PART.search(c)] if \
                    os.path.isdir(os.path.join(lane, "c")) else []
                units += [(r + "/act/full_online_dev", r + "/act/full_online_dev/dev") for r in sorted(os.listdir(lane))
                          if re.fullmatch(r"r0\d+", r) and os.path.isdir(os.path.join(lane, r, "act/full_online_dev/dev"))]
                for unit, epdir in units:
                    row = None
                    for rn in ("row_dev20.json", "row.json"):
                        if os.path.isfile(os.path.join(lane, unit, rn)):
                            row = read(lane, "rd", f"{unit}/{rn}")
                            break
                    score = dict(zip((row or {}).get("layouts") or [], (row or {}).get("scores") or []))
                    if not os.path.isdir(os.path.join(lane, epdir)):
                        continue
                    for ld in sorted(os.listdir(os.path.join(lane, epdir))):
                        m = re.fullmatch(r"layout-(\d+)", ld)
                        rel = f"{epdir}/{ld}/l3_inspect_transcript.json"
                        if not m or not os.path.isfile(os.path.join(lane, rel)):
                            continue
                        ep = read(lane, "rd", rel)
                        sm = re.search(r"-s(\d+)-", str(ep.get("run_id") or ""))
                        if not sm or int(sm.group(1)) == 0:
                            continue  # not a Dev seed: dropped unread beyond its id
                        rec = {"b": "rd", "st": study, "t": t, "lane": lane_name, "u": unit, "layout": int(m.group(1)),
                               "seed": int(sm.group(1)), "score": score.get(int(m.group(1)))}
                        rec.update(rd_episode(ep))
                        out.write(json.dumps(rec, separators=(",", ":")) + "\n")


# ---- RoboCasa ----
def gt_parts(ep):
    rows = ((ep or {}).get("gt") or {}).get("timeline") or []
    if len(rows) < 2:
        return None

    def ctr(o):
        return [(a + b) / 2 for a, b in zip(o["lo"], o["hi"])] if "lo" in o else list(o["xyz"])
    start = {n: ctr(o) for n, o in rows[0]["objects"].items()}
    lift, disp, moved = 0.0, 0.0, Counter()
    for row in rows[1:]:
        for n, o in row["objects"].items():
            if n in start:
                c = ctr(o)
                lift = max(lift, c[2] - start[n][2])
                d = sum((x - y) ** 2 for x, y in zip(c, start[n])) ** 0.5
                disp = max(disp, d)
                if d >= 0.01:
                    moved[n] = max(moved[n], round(d, 3))
    return {"lift": round(lift, 3), "disp": round(disp, 3), "moved": dict(moved.most_common(6)), "n_rows": len(rows)}


def rc_episode(ep):
    s = ep.get("summary") or {}
    f = {"ok": ep.get("status") == "ok" and s.get("success") is True, "status": ep.get("status"),
         "where": ep.get("where"), "steps": s.get("steps"), "budget": s.get("budget"), "sstep": s.get("success_step"),
         "nact": s.get("n_actions"), "reach": s.get("reach_max_m"), "err": (str(ep.get("error"))[:160] if ep.get("error") else None)}
    ctl, rstat, stages, pol, gv, opening = Counter(), Counter(), [], [], Counter(), []
    by_stage, gv_stage, trk = Counter(), Counter(), []
    stalls = 0
    cur = None
    for row in ep.get("trace") or []:
        if not isinstance(row, dict):
            continue
        a, r = row.get("action") or {}, row.get("report") or {}
        c = str(a.get("control"))
        trk.append(rc_track_row(row.get("start_step"), c, r))
        st = stage_of(a.get("note"))
        stages_add(stages, st, row.get("start_step"))
        cur = st or cur
        sname = cur[0] if cur else None
        ctl[c] += 1
        rstat[f"{c}:{r.get('status')}"] += 1
        stalls += r.get("contact_stall") is True
        if r.get("status") not in ("reached", "ok", "done", None) or r.get("contact_stall") is True:
            by_stage[f"{sname}:{c}:{r.get('status')}{':stall' if r.get('contact_stall') is True else ''}"] += 1
        if "grasp_verified" in r:
            gv[str(r.get("grasp_verified"))] += 1
            gv_stage[f"{sname}:{c}:{r.get('grasp_verified')}"] += 1
        if r.get("gripper_opening_m") is not None and c in ("pick", "gripper", "hold", "place"):
            opening.append([c, round(float(r["gripper_opening_m"]), 4), r.get("grasp_verified"), sname])
        if c == "policy":
            segs = r.get("segments") or []
            pol.append([row.get("start_step"), r.get("status"), sum(int(g.get("steps") or 0) for g in segs if isinstance(g, dict)),
                        len(segs)])
    # env steps per (stage, control): from each action's start step to the next one's (the last runs to summary.steps)
    rows = [w for w in ep.get("trace") or [] if isinstance(w, dict) and w.get("start_step") is not None]
    spend, cur = Counter(), None
    for i, w in enumerate(rows):
        st = stage_of((w.get("action") or {}).get("note"))
        cur = st or cur
        nxt = rows[i + 1]["start_step"] if i + 1 < len(rows) else (s.get("steps") or w["start_step"])
        spend[f"{cur[0] if cur else None}:{(w.get('action') or {}).get('control')}"] += max(0, int(nxt) - int(w["start_step"]))
    xh = ep.get("xh") or {}
    f.update(by_stage=dict(by_stage.most_common(10)), gv_stage=dict(gv_stage.most_common(8)),
             spend=dict(spend.most_common(12)))
    f.update(ctl=dict(ctl), rstat=dict(rstat), stalls=stalls, gv=dict(gv), grips=opening[-20:], stages=stages,
             last_stage=stages[-1][0] if stages else None, policy=pol[-12:],
             xh={k: xh.get(k) for k in ("v4_wrist_calls", "v4_wrist_found", "v4_wrist_aligned", "v4_spiral_calls",
                                         "v4_track_calls", "v4_intercept_calls", "vlm_asks", "fix_detect_unmatched",
                                         "extensions", "bridges") if k in xh},
             gt=gt_parts(ep), trk=trk)
    return f


def rc_track_row(step, control, r):
    """One proprioceptive sample per trace action, taken at the action's end: [start_step, x, y, z, opening_m,
    grasp_verified, control, gripper_command]."""
    p = r.get("tcp_xyz")
    if isinstance(p, dict):
        p = next(iter(p.values()), None)
    p = list(p[:3]) if isinstance(p, (list, tuple)) and len(p) >= 3 else [None] * 3
    gc = r.get("gripper_command")
    return [step] + [_r(x, 4) for x in p] + [_r(r.get("gripper_opening_m"), 4), r.get("grasp_verified"), control,
                                             _r(gc, 3) if isinstance(gc, (int, float)) else gc]


def rc_extract(root, study, suite, tasks, out=sys.stdout):
    for t in tasks:
        tdir = os.path.join(root, "runs", study, suite, t)
        for o in sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []:
            for lane_name in sorted(os.listdir(os.path.join(tdir, o))):
                lane = os.path.join(tdir, o, lane_name)
                cdir = os.path.join(lane, "c")
                if not os.path.isdir(cdir) or BAD_PART.search(lane_name):
                    continue
                for c in sorted(os.listdir(cdir)):
                    if BAD_PART.search(c) or not os.path.isdir(os.path.join(cdir, c, "dev40")):
                        continue
                    row = read(lane, "rc", f"c/{c}/row.json") if os.path.isfile(os.path.join(cdir, c, "row.json")) else {}
                    score = dict(zip(row.get("seeds") or [], row.get("scores") or []))
                    for seed in RC_SEEDS:
                        rel = f"c/{c}/dev40/s{seed}.json"
                        if not os.path.isfile(os.path.join(lane, rel)):
                            continue
                        rec = {"b": "rc", "st": study, "t": t, "lane": lane_name, "u": "c/" + c, "seed": seed,
                               "score": score.get(seed)}
                        rec.update(rc_episode(read(lane, "rc", rel)))
                        out.write(json.dumps(rec, separators=(",", ":")) + "\n")


# ---- Upgrade 3: the Dev failure-mode block of the optimizer request ----
DIAG_MODES = ("empty_close", "unreachable", "stall", "idle_end", "truncated")
DIAG_BENCH_MODES = {"rc": DIAG_MODES, "rd": DIAG_MODES}
DIAG_RUNS = ("offline", "acting")
IDLE_CONTROLS = ("hold", "done")
RD_ARMS = ("left", "right")
RD_CLOSE_BELOW = 0.5      # an RD gripper command below this closes (1.0 fully open)
RD_EMPTY_MAX = 0.008      # v7_3_progress_tiebreak.RD_GRIPPER["empty_max"]: a closed RD gripper at or below holds nothing
DIAG_HEAD = ("DEV FAILURE MODES of the incumbent, counted from its failed development episodes ({runs}). Per mode: the "
             "failed episodes that show it in each run, then its events; each mode that occurred names the v7.3 call "
             "that addresses it:")
DIAG_RUN = {"offline": "offline run: {f} of {n} failed", "acting": "interactive acting run: {f} of {n} failed"}
DIAG_COUNT = {"offline": "offline {e}/{f} ({v} {unit})", "acting": "interactive {e}/{f} ({v} {unit})"}
DIAG_LINE = "- {label}: {counts} -> {advice}"
DIAG_TEXT = {
    "empty_close": ("grasps that closed empty or were reported unverified", "grasps",
                    "after each grasp measure the hold with yield from ctx.measure_inhand(...) and pass the result to "
                    "ctx.commit_gate([...], label=...) before the next stage builds on it"),
    "unreachable": ("motions refused as unreachable", "refusals",
                    "reach contact points with out = yield from ctx.ik_cone_reach(fingertip_xyz, ...), which tries "
                    "tilted wrist orientations around the point, and check out[\"ok\"] instead of resending the pose"),
    "stall": ("contact stalls", "stalls",
              "approach contacts with yield from geo.micro_search(ctx, target_xyz, axis, ...) (with a fingertip "
              "offset: d_tip_in_ee=... and rot=...), which re-aims a lateral miss and retracts and probes a small "
              "spiral when blocked early"),
    "idle_end": ("failed episodes whose last action was a hold or a done step", "episodes",
                 "end each stage on a check with return (yield from ctx.finish_or_yield(ok=..., reason=..., "
                 "summary=...)), so an unverified stage hands over at once instead of holding the episode out"),
    "truncated": ("failed episodes whose last action ran out of steps", "episodes",
                  "check every stage's result and finish early with ctx.finish_or_yield(ok=False, reason=...) when a "
                  "check fails, instead of spending the remaining steps"),
}
DIAG_ROI = ("- no visual grounding: Full Online development {s}/{n} with 0 ctx.perceive_roi model asks in the "
            "interactive acting run -> when symbols, text, digits, colors, slot occupancy or orientation decide the "
            "target, ground it in stage 0 with r = ctx.perceive_roi(roi, prompt, choices=[...]) before any action that "
            "disturbs the scene")
DIAG_NONE = "- none of the tracked failure modes occurred in the failed episodes"
DIAG_TEMPLATES = (DIAG_HEAD, *DIAG_RUN.values(), *DIAG_COUNT.values(), DIAG_LINE,
                  *(x for t in DIAG_TEXT.values() for x in t), DIAG_ROI, DIAG_NONE)


def _dig(x, *keys):
    for k in keys:
        x = x.get(k) if isinstance(x, dict) else None
    return x


def rc_fail_modes(ep):
    """Event counts of one RC episode record ({status, trace: [{action, report}]}), DIAG_MODES order: empty_close the
    reports with grasp_verified False, unreachable the rows refused or reported "unreachable", stall the reports with
    contact_stall True, idle_end 1 when the last action's control is hold or done, truncated 1 when the last report's
    status is "truncated"."""
    c = dict.fromkeys(DIAG_MODES, 0)
    last = None
    for row in _dig(ep, "trace") or []:
        if not isinstance(row, dict):
            continue
        r = row.get("report")
        r = r if isinstance(r, dict) else {}
        c["empty_close"] += int(r.get("grasp_verified") is False)
        c["unreachable"] += int(bool(row.get("refused")) or r.get("status") == "unreachable")
        c["stall"] += int(r.get("contact_stall") is True)
        last = (_dig(row, "action", "control"), r.get("status"))
    if last is not None:
        c["idle_end"], c["truncated"] = int(last[0] in IDLE_CONTROLS), int(last[1] == "truncated")
    return c


def rd_fail_modes(ep):
    """Event counts of one RD l3_inspect transcript ({transcript: [x3_decision {action, previous_outcome}], turns:
    [{observation, decision}]}), DIAG_MODES order: empty_close the gripper close commands (a turn's
    decision.arms.<arm>.named.<arm>_gripper below RD_CLOSE_BELOW, the arm's first command or one after an open command)
    after which the next turn's observed <arm>_gripper state is at most RD_EMPTY_MAX (v7_3_progress_tiebreak's RD
    empty_max), unreachable the outcomes with status "unreachable", stall the outcomes with contact_stall True, idle_end
    1 when the last decision's action control is hold or done, truncated 1 without an idle end when the last turn's
    execution.episode_end_mid_chunk is True (the step limit cut its action) or termination_reason is "max_steps"."""
    c = dict.fromkeys(DIAG_MODES, 0)
    last = None
    for d in _dig(ep, "transcript") or []:
        if not isinstance(d, dict) or d.get("kind") != "x3_decision":
            continue
        po = d.get("previous_outcome")
        po = po if isinstance(po, dict) else {}
        c["unreachable"] += int(po.get("status") == "unreachable")
        c["stall"] += int(po.get("contact_stall") is True)
        if _dig(d, "action", "control") is not None:
            last = _dig(d, "action", "control")
    c["idle_end"] = int(last in IDLE_CONTROLS)
    turns = [t for t in _dig(ep, "turns") or [] if isinstance(t, dict)]
    last_cmd = {}
    for i, t in enumerate(turns):
        for arm in RD_ARMS:
            g = _dig(t, "decision", "arms", arm, "named", f"{arm}_gripper")
            if not isinstance(g, (int, float)) or isinstance(g, bool):
                continue
            if float(g) < RD_CLOSE_BELOW and (arm not in last_cmd or last_cmd[arm] >= RD_CLOSE_BELOW) and \
                    i + 1 < len(turns):
                after = _dig(turns[i + 1], "observation", "state", f"{arm}_gripper")
                c["empty_close"] += int(isinstance(after, (int, float)) and not isinstance(after, bool) and
                                        float(after) <= RD_EMPTY_MAX)
            last_cmd[arm] = float(g)
    mid = bool(turns) and _dig(turns[-1], "execution", "episode_end_mid_chunk") is True
    c["truncated"] = int((mid or _dig(ep, "termination_reason") == "max_steps") and not c["idle_end"])
    return c


def roi_asks_of(bench, ep):
    """The v7.3 hook's roi_asks count of one Full Online episode record (RC online.v7_3, RD policy_config's xh_v7_3);
    0 when absent."""
    x = _dig(ep, "online", "v7_3", "counts", "roi_asks") if bench == "rc" else \
        _dig(ep, "policy_config", "policy_config", "xh_v7_3", "counts", "roi_asks")
    return x if type(x) is int and x >= 0 else 0


def fail_modes(bench, runs, full, roi_asks):
    """runs {run: (n, {lid: episode})} for run in DIAG_RUNS: the run's size and its failed episodes (the caller's pick:
    failed, not missing, not infrastructure); full [successes, n] of the incumbent's Full Online Dev row; roi_asks the
    acting run's summed roi_asks_of. -> {bench, runs {run: {n, rows [[lid, *counts]] by lid}}, full, roi_asks}."""
    fm = rc_fail_modes if bench == "rc" else rd_fail_modes
    out = {}
    for run in DIAG_RUNS:
        n, eps = runs[run]
        rows = []
        for lid in sorted(eps, key=int):
            c = fm(eps[lid])
            rows.append([int(lid)] + [c[m] for m in DIAG_MODES])
        out[run] = {"n": int(n), "rows": rows}
    return {"bench": bench, "runs": out, "full": [int(full[0]), int(full[1])], "roi_asks": int(roi_asks)}


def diag_text(rec):
    """The DEV FAILURE MODES block of a fail_modes record."""
    runs = rec["runs"]
    head = DIAG_HEAD.format(runs="; ".join(DIAG_RUN[r].format(f=len(runs[r]["rows"]), n=runs[r]["n"])
                                           for r in DIAG_RUNS))
    lines = [head]
    for m in DIAG_BENCH_MODES[rec["bench"]]:
        i = 1 + DIAG_MODES.index(m)
        label, unit, advice = DIAG_TEXT[m]
        per = [(r, sum(1 for x in runs[r]["rows"] if x[i]), len(runs[r]["rows"]), sum(x[i] for x in runs[r]["rows"]))
               for r in DIAG_RUNS]
        if any(e for _, e, _, _ in per):
            counts = ", ".join(DIAG_COUNT[r].format(e=e, f=f, v=v, unit=unit) for r, e, f, v in per)
            lines.append(DIAG_LINE.format(label=label, counts=counts, advice=advice))
    s, n = rec["full"]
    if s * 4 <= n and rec["roi_asks"] == 0:
        lines.append(DIAG_ROI.format(s=s, n=n))
    if len(lines) == 1:
        lines.append(DIAG_NONE)
    return "\n".join(lines)


def diag_selftest():
    """(checks, failures) of the Upgrade 3 functions."""
    n, bad = 0, []

    def ck(name, cond):
        nonlocal n
        n += 1
        if not cond:
            bad.append(name)
            print("FAIL diag", name)
    rc_ep = {"status": "ok", "trace": [
        {"action": {"control": "pick"}, "report": {"status": "reached", "grasp_verified": False}},
        {"action": {"control": "move"}, "report": {"status": "unreachable"}},
        {"action": {"control": "move"}, "refused": True, "report": {}},
        {"action": {"control": "push"}, "report": {"status": "reached", "contact_stall": True}},
        {"action": {"control": "hold"}, "report": {"status": "truncated"}}]}
    ck("rc counts", rc_fail_modes(rc_ep) == {"empty_close": 1, "unreachable": 2, "stall": 1, "idle_end": 1,
                                             "truncated": 1})
    ck("rc empty", rc_fail_modes({}) == dict.fromkeys(DIAG_MODES, 0) and rc_fail_modes(None) == dict.fromkeys(DIAG_MODES, 0))
    ck("rc policy end", rc_fail_modes({"trace": [{"action": {"control": "policy"}, "report": {"status": "truncated"}}]})
       == dict(dict.fromkeys(DIAG_MODES, 0), truncated=1))
    def turn(state=None, end=None, **cmd):
        t = {"observation": {"state": state or {}},
             "decision": {"arms": {a: {"named": {f"{a}_gripper": g}} for a, g in cmd.items()}}}
        return dict(t, execution={"episode_end_mid_chunk": end}) if end is not None else t
    rd_ep = {"transcript": [
        {"kind": "x3_decision", "action": {"control": "move"}},
        {"kind": "x3_decision", "previous_outcome": {"status": "unreachable"}, "action": {"control": "move"}},
        {"kind": "x3_decision", "previous_outcome": {"status": "done", "contact_stall": True},
         "action": {"control": "hold"}},
        {"kind": "other", "action": {"control": "policy"}, "previous_outcome": {"status": "unreachable"}}],
        "turns": [turn({"right_gripper": 1.0}, right=1.0),
                  turn({"right_gripper": 1.0}, right=0.0),                    # close -> 0.0 next: empty
                  turn({"right_gripper": 0.0}, right=0.0, left=0.2),          # right still closed; left close -> 0.3
                  turn({"right_gripper": 0.0, "left_gripper": 0.3}, right=1.0),
                  turn({"right_gripper": 1.0}, right=0.1),                    # close -> 0.005 next: empty
                  turn({"right_gripper": 0.005}, end=True, right=True, left=1.0),   # bool ignored
                  "not a turn"],
        "termination_reason": "max_steps"}
    ck("rd counts", rd_fail_modes(rd_ep) == {"empty_close": 2, "unreachable": 1, "stall": 1, "idle_end": 1,
                                             "truncated": 0})
    ck("rd no hold end", rd_fail_modes({"transcript": [{"kind": "x3_decision", "action": {"control": "policy"}}]})
       ["idle_end"] == 0)
    ck("rd close on the last turn, a bool state, a first close", [rd_fail_modes({"turns": ts})["empty_close"] for ts in (
        [turn(left=0.0)], [turn(left=0.0), {"observation": {"state": {"left_gripper": False}}}],
        [turn(left=0.4), turn({"left_gripper": 0.008})])] == [0, 0, 1])
    mv = [{"kind": "x3_decision", "action": {"control": "move"}}]
    hold = [{"kind": "x3_decision", "action": {"control": "done"}}]
    ck("rd truncated", [rd_fail_modes(e)["truncated"] for e in (
        {"transcript": mv, "turns": [turn(end=True)]}, {"transcript": mv, "termination_reason": "max_steps"},
        {"transcript": hold, "turns": [turn(end=True)]}, {"transcript": mv, "turns": [turn(end="true")]},
        {"transcript": mv, "turns": [turn(end=True), turn(end=False)]}, {"transcript": mv})] == [1, 1, 0, 0, 0, 0])
    ck("roi rc", roi_asks_of("rc", {"online": {"v7_3": {"counts": {"roi_asks": 2}}}}) == 2 and
       roi_asks_of("rc", {"online": None}) == 0 and roi_asks_of("rc", {"online": {"v7_3": {"counts": {"roi_asks": -1}}}}) == 0)
    ck("roi rd", roi_asks_of("rd", {"policy_config": {"policy_config": {"xh_v7_3": {"counts": {"roi_asks": 3}}}}}) == 3
       and roi_asks_of("rd", {}) == 0 and roi_asks_of("rd", {"policy_config": {"policy_config": {"xh_v7_3": {
           "counts": {"roi_asks": True}}}}}) == 0)
    rec = fail_modes("rc", {"offline": (40, {1003: rc_ep, 1001: {"trace": []}}), "acting": (24, {})}, (2, 40), 0)
    ck("record", rec == {"bench": "rc", "runs": {"offline": {"n": 40, "rows": [[1001, 0, 0, 0, 0, 0],
                                                                               [1003, 1, 2, 1, 1, 1]]},
                                                 "acting": {"n": 24, "rows": []}}, "full": [2, 40], "roi_asks": 0})
    t = diag_text(rec)
    ck("text head", t.startswith(DIAG_HEAD.format(runs="offline run: 2 of 40 failed; interactive acting run: 0 of 24 "
                                                       "failed")))
    ck("text modes", "- motions refused as unreachable: offline 1/2 (2 refusals), interactive 0/0 (0 refusals) -> "
       in t and "ctx.measure_inhand" in t and "geo.micro_search" in t and t.count("ctx.finish_or_yield") == 2)
    ck("text roi", "Full Online development 2/40 with 0 ctx.perceive_roi" in t and DIAG_NONE not in t)
    t2 = diag_text(dict(rec, full=[11, 40]))
    ck("text roi off", "perceive_roi" not in t2 and diag_text(dict(rec, roi_asks=1)).count("perceive_roi") == 0)
    rd_rec = fail_modes("rd", {"offline": (20, {3: rd_ep}), "acting": (8, {5: {"transcript": []}})}, (6, 20), 0)
    t3 = diag_text(rd_rec)
    ck("rd modes", "- grasps that closed empty or were reported unverified: offline 1/1 (2 grasps), interactive 0/1 (0 "
       "grasps) -> after each grasp measure the hold with yield from ctx.measure_inhand(" in t3 and
       "ran out of steps" not in t3 and "contact stalls: offline 1/1 (1 stalls), interactive 0/1 (0 stalls)" in t3 and
       "perceive_roi" not in t3)
    t4 = diag_text(fail_modes("rd", {"offline": (20, {4: {"transcript": mv, "turns": [turn(end=True)]}}),
                                     "acting": (8, {})}, (9, 20), 0))
    ck("rd truncated line", "- failed episodes whose last action ran out of steps: offline 1/1 (1 episodes)" in t4)
    none = fail_modes("rd", {"offline": (20, {}), "acting": (8, {})}, (9, 20), 0)
    ck("none", diag_text(none).endswith("\n" + DIAG_NONE))
    ck("deterministic", diag_text(rec) == diag_text(json.loads(json.dumps(rec))))
    return n, bad


def selftest():
    n = bad = 0
    ok_rd = ["c/r00/dev20/layout-3/l3_inspect_transcript.json", "c/r01_b0_ab/row_dev20.json", "c/base_v7/row.json",
             "r01/act/full_online_dev/row.json", "r01/act/full_online_dev/dev/layout-0/l3_inspect_transcript.json"]
    ok_rc = ["c/r2_886074fd9b6f/dev40/s1000.json", "c/r2_886074fd9b6f/dev40/s1039.json", "c/r1_x/row.json"]
    no_rd = ["sel/test/online/layout-0/l3_inspect_transcript.json", "c/r00/full_online_test/x.json", "test_done.json",
             "summary.json", "r01/cand_b0/full_online_dev/row_fast8.json", "c/r00/new_dev20/k0/_traces/a/layout-2/x.json",
             "c/r00/dev20/../../sel/x.json", "/abs/c/r00/row.json", "r01/act/full_online_test/dev/layout-0/l3_inspect_transcript.json",
             "c/unblind/row.json", "c/r00/test20/layout-0/l3_inspect_transcript.json"]
    no_rc = ["c/r2/dev40/s999.json", "c/r2/dev40/s1040.json", "c/r2/dev40/s0.json", "sel/test/online/parts/k0/s3.json",
             "r2/acting/eps/s1000.json", "c/r2/eps/s1000.json", "final/smoke/eps/s1000.json", "c/r2/dev40/report.json"]
    for b, xs, want in (("rd", ok_rd, True), ("rc", ok_rc, True), ("rd", no_rd, False), ("rc", no_rc, False)):
        for x in xs:
            n += 1
            try:
                got = dev_guard(b, x) == x
            except Refused:
                got = False
            if got != want:
                bad += 1
                print(f"FAIL dev_guard {b} {x}: {'allowed' if got else 'refused'}")
    assert stage_of("[v7 stage grasp_key try 1/2] hover_calibrate_both") == ("grasp_key", 1, 2, "hover_calibrate_both")
    assert stage_of("[v7_2 stage a b try 2/3] x")[:3] == ("a b", 2, 3) and stage_of("plain note") is None
    note = "[v7 stage s{} try 1/1] l{}".format
    ep = {"official_success": [False], "transcript": [
        {"env_step": 0, "action": {"control": "move", "note": note(1, 1)}},
        {"env_step": 30, "previous_outcome": {"control": "move", "status": "done", "executed_steps": 30,
                                              "arrival_error": {"right": {"position_m": 0.004, "angle_deg": 1.0}},
                                              "contact_stall": True}, "action": {"control": "move", "note": note(2, 2)}}],
        "turns": [
            {"observation": {"env_step": 0, "state": {"right_gripper": 1.0}},
             "decision": {"tool": "move_eef", "arms": {"right": {"named": {"right_gripper": 0.0}, "target_pose": [0, 0, .9]}}},
             "execution": {"env_step_start": 0, "env_step_end": 30}},
            {"observation": {"env_step": 30, "state": {"right_gripper": 0.03}},
             "decision": {"tool": "run_policy_chunk"},
             "execution": {"env_step_start": 30, "env_step_end": 36, "stopped_early": True, "episode_end_mid_chunk": True}}]}
    f = rd_episode(ep)
    assert f["stalls"] == 1 and f["big"][0][1:3] == ["s1", "l1"] and f["big"][0][5] == 4.0, f["big"]
    assert f["spend"] == {"move_eef": 30, "run_policy_chunk": 6} and f["mid"] and f["stop_early"] == 0, f
    assert f["grips"] == [["right", 0, 0.0, 0.03, "s1"]] and f["last_stage"] == "s2" and f["zmin"] == {"right": .9}, f
    assert f["spend_stage"] == {"s1": 30, "s2": 6} and not f["ok"], f
    assert f["trk"] == [[0, None, None, None, None, None, None, None, 1.0, None, 0.0, "m"],
                        [30, None, None, None, None, None, None, None, 0.03, None, None, "p"]], f["trk"]
    assert track_row({"env_step": 5, "flange": {"left_ee_pose": [.1, .2, .3, 0, 0, 0, 1]}, "state": {"left_gripper": .5}},
                     {"tool": "x3_hold", "arms": {"left": {"named": {"left_gripper": 1.0}}}}) == \
        [5, .1, .2, .3, None, None, None, .5, None, 1.0, None, "h"]
    rc = rc_episode({"status": "ok", "summary": {"success": False, "steps": 10, "budget": 20}, "trace": [
        {"start_step": 0, "action": {"control": "pick", "note": note(1, 1)},
         "report": {"status": "reached", "grasp_verified": False, "gripper_opening_m": 0.0, "tcp_xyz": [1, 2, 3]}},
        {"start_step": 5, "action": {"control": "policy"}, "report": {"status": "truncated", "segments": [{"steps": 5}]}}],
        "gt": {"timeline": [{"objects": {"a": {"lo": [0, 0, 0], "hi": [0, 0, 0]}}},
                            {"objects": {"a": {"lo": [0, 0, .1], "hi": [0, 0, .1]}}}]}})
    assert rc["gv"] == {"False": 1} and rc["policy"] == [[5, "truncated", 5, 1]] and rc["gt"]["lift"] == 0.1, rc
    assert rc["spend"] == {"s1:pick": 5, "s1:policy": 5} and rc["gv_stage"] == {"s1:pick:False": 1}, rc
    assert rc["by_stage"] == {"s1:policy:truncated": 1} and rc["grips"][0][3] == "s1", rc
    assert rc["trk"] == [[0, 1.0, 2.0, 3.0, 0.0, False, "pick", None],
                         [5, None, None, None, None, None, "policy", None]], rc["trk"]
    n += 9
    dn, dbad = diag_selftest()
    n, bad = n + dn, bad + len(dbad)
    print(f"{n} checks, {bad} failed")
    return 1 if bad else 0


def main(argv):
    if not argv or argv[0] == "selftest":
        return selftest()
    cmd, bench, root, study, suite, tasks = argv[:6]
    assert cmd == "extract" and bench in ("rd", "rc"), argv
    (rd_extract if bench == "rd" else rc_extract)(os.path.expanduser(root), study, suite, tasks.split(","))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

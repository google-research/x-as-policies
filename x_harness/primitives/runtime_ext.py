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

"""Embodied ROI visual queries (`perceive_roi`), precondition `commit_gate`, and `finish_or_yield` supervisor handoff.
"""
import json
import math
import os
import types

EXT_VERSION = "v7_3_runtime_ext 1"
HOLD_CHUNK = 250
MAX_QUESTION = 400
MIN_CROP_PX = 16
COMPOSITE_H = 256
SEP_PX = 4
FAIL_ANSWERS = ("budget_exhausted", "unavailable", "offline")
CROP_NOTE = "The right half is a zoomed crop of the boxed region on the left."
SUPERVISED = {"on": False}
COMMIT_LOG = []
_STATE = {"outcome": None}
ROI_COUNTS = {"asks": 0, "offline": 0, "cached": 0}
_mods = {"inhand": None, "micro": None}


def roi_counts(reset=False):
    out = dict(ROI_COUNTS)
    if reset:
        for k in ROI_COUNTS:
            ROI_COUNTS[k] = 0
    return out


# ---- U12c: finish or yield ----
def set_supervised(on):
    SUPERVISED["on"] = bool(on)


def take_outcome():
    out, _STATE["outcome"] = _STATE["outcome"], None
    return out


def peek_outcome():
    return _STATE["outcome"]


def _json_safe(x, depth=0):
    if depth > 6:
        return repr(x)[:200]
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else repr(x)
    if isinstance(x, dict):
        return {str(k): _json_safe(v, depth + 1) for k, v in list(x.items())[:50]}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v, depth + 1) for v in list(x)[:100]]
    if hasattr(x, "tolist"):
        return _json_safe(x.tolist(), depth + 1)
    return repr(x)[:200]


def _summary(summary):
    s = _json_safe(summary)
    try:
        text = json.dumps(s)
    except (TypeError, ValueError):
        text = repr(s)
    return s if len(text) <= 1000 else text[:1000] + "..."


def _supervised(ctx):
    v = getattr(ctx, "_v73_supervised", None)
    if v is not None:
        return bool(v)
    return bool(SUPERVISED["on"]) or os.environ.get("XH_V73_SUPERVISED") == "1"


def _hold(ctx, n, note):
    try:
        g = ctx.hold(n, note=note)
    except TypeError:  # a Ctx without v7.2's note keyword
        g = ctx.hold(n)
    return (yield from g)


def finish_or_yield(ctx, ok, reason="", summary=None):
    st = getattr(ctx, "_stage", None)
    out = {"ok": bool(ok), "reason": str(reason or "")[:300], "summary": _summary(summary),
           "stage": st.get("label") if isinstance(st, dict) else None, "remaining_steps": ctx.remaining_steps()}
    if _supervised(ctx):
        out.update(claimed_done=bool(ok), yielded=True)
        ctx._v73_outcome = _STATE["outcome"] = out
        return out
    out.update(claimed_done=False, yielded=False)
    ctx._v73_outcome = _STATE["outcome"] = out
    note = "[v7_3 finish ok]" if ok else "[v7_3 finish abort]"
    rem = ctx.remaining_steps()
    if rem is None:
        yield from _hold(ctx, HOLD_CHUNK, note)
        return out
    for _ in range(int(rem) // HOLD_CHUNK + 2):  # bounded even if remaining_steps stops falling
        rem = ctx.remaining_steps()
        if rem is None or rem <= 0:
            break
        yield from _hold(ctx, int(min(HOLD_CHUNK, rem)), note)
    return out


def report_line(outcome):
    o = outcome or {}
    summ = json.dumps(o.get("summary")) if not isinstance(o.get("summary"), str) else o["summary"]
    if not o.get("ok"):
        return f"[evolved_abort: stage={o.get('stage')}, reason={o.get('reason')}, summary={summ}]"
    return (f"[evolved_claimed_done: stage={o.get('stage')}, summary={summ} — visually verify the goal in 1 turn; if "
            "complete, hold the remaining steps without disturbing the scene; if incomplete, repair only the missing "
            "subgoal]")


def legacy_done_note(note):
    return str(note or "").strip().lower().startswith("done")


# ---- commit gates ----
def _gate(checks):
    for i, c in enumerate(checks):
        if isinstance(c, dict):
            if not c.get("ok"):
                return False, f"check {i}: {c.get('reason') or c.get('status') or 'not ok'}"[:200]
        elif not c:
            return False, f"check {i}: {c!r}"[:200]
    return True, None


def commit_ok(*checks):
    ok, why = _gate(checks)
    COMMIT_LOG.append({"ok": ok, "why": why})
    del COMMIT_LOG[:-20]
    return ok


def commit_gate(ctx, checks, label=None):
    ok, why = _gate(list(checks))
    st = getattr(ctx, "_stage", None)
    rec = {"ok": ok, "why": why, "label": label, "stage": st.get("label") if isinstance(st, dict) else None}
    log = getattr(ctx, "_v73_commit_log", None)
    if log is None:
        log = ctx._v73_commit_log = []
    log.append(rec)
    COMMIT_LOG.append(rec)
    del COMMIT_LOG[:-20]
    return ok


# ---- U12b: ROI perception ----
def _offline():
    return os.environ.get("XH_V6_OFFLINE") == "1" or os.environ.get("XH_V6_TIER") == "offline"


def _num3(v):
    try:
        p = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    return p if len(p) == 3 and all(math.isfinite(x) for x in p) else None


def _roi(roi):
    """("3d", corners) or ("2d", (box, camera)); ValueError when malformed."""
    if isinstance(roi, dict) and "box" in roi:
        b = roi["box"]
        try:
            b = [float(x) for x in b]
        except (TypeError, ValueError):
            b = []
        if len(b) != 4 or not (b[2] > b[0] and b[3] > b[1]) or not roi.get("camera"):
            raise ValueError("perceive_roi: a 2D ROI is {'box': [u0, v0, u1, v1] (u1 > u0, v1 > v0), 'camera': name}")
        return "2d", (b, str(roi["camera"]))
    if isinstance(roi, dict) and "lo" in roi and "hi" in roi:
        lo, hi = _num3(roi["lo"]), _num3(roi["hi"])
    elif isinstance(roi, dict) and "center" in roi and "size" in roi:
        c, s = _num3(roi["center"]), _num3(roi["size"])
        lo = hi = None
        if c is not None and s is not None:
            lo, hi = [c[i] - abs(s[i]) / 2 for i in range(3)], [c[i] + abs(s[i]) / 2 for i in range(3)]
    elif isinstance(roi, dict) and "xyz" in roi and roi.get("ok", True):
        c = _num3(roi["xyz"])
        if c is None:
            raise ValueError("perceive_roi: an obb_3d ROI needs a finite xyz")
        a = list(roi.get("major_axis_xy") or (1.0, 0.0))[:2]
        b = list(roi.get("minor_axis_xy") or (-a[1], a[0]))[:2]
        L, W, H = (float(roi.get(k) or 0.0) for k in ("length_m", "width_m", "height_m"))
        corners = [[c[0] + sa * a[0] * L / 2 + sb * b[0] * W / 2, c[1] + sa * a[1] * L / 2 + sb * b[1] * W / 2,
                    c[2] + sh * H / 2] for sa in (-1, 1) for sb in (-1, 1) for sh in (-1, 1)]
        return "3d", corners
    else:
        lo = hi = _num3(roi)
    if lo is None or hi is None:
        raise ValueError("perceive_roi: roi is a 3D point, {center, size}, {lo, hi}, an obb_3d result or a 2D box")
    return "3d", [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def _pad(corners, pad):
    lo = [min(c[i] for c in corners) - pad for i in range(3)]
    hi = [max(c[i] for c in corners) + pad for i in range(3)]
    return [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], lo, hi


def _hw(img):
    if hasattr(img, "shape"):
        return int(img.shape[0]), int(img.shape[1])
    return len(img), len(img[0])


def _depth_at(ctx, cam, u, v, win=2):
    try:
        d = ctx.depth(cam)
    except Exception:  # noqa: BLE001 - no depth
        return None
    if d is None:
        return None
    mm = getattr(getattr(d, "dtype", None), "kind", None) in ("i", "u")
    h, w = _hw(d)
    vals = []
    for vv in range(max(0, v - win), min(h, v + win + 1)):
        for uu in range(max(0, u - win), min(w, u + win + 1)):
            x = d[vv][uu]
            x = float(x) / 1000.0 if mm or isinstance(x, int) else float(x)
            if x > 0 and math.isfinite(x):
                vals.append(x)
    return sorted(vals)[len(vals) // 2] if vals else None


def _wrist_names(ctx):
    names = set()
    wc = getattr(ctx, "wrist_camera", None)
    for a in getattr(ctx, "arms", ()) or ():
        try:
            names.add(wc(a))
        except Exception:  # noqa: BLE001 - no wrist camera for that arm
            pass
    return names


def _view(ctx, cam, corners, lo, hi):
    """{cam, box, area, z, agree} of the padded ROI in one camera, or None when it does not project fully."""
    inh = _mods["inhand"]
    try:
        c = inh.camera_from_ctx(ctx, cam)
        h, w = _hw(ctx.image(cam))
    except Exception:  # noqa: BLE001 - a camera without geometry or image
        return None
    pr = [inh.project(c, p) for p in corners]
    if any(p is None for p in pr):
        return None
    us, vs = [p[0] for p in pr], [p[1] for p in pr]
    if min(us) < 0 or min(vs) < 0 or max(us) > w - 1 or max(vs) > h - 1:
        return None
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    pc = inh.project(c, center)
    if pc is None:
        return None
    meas = _depth_at(ctx, cam, int(round(pc[0])), int(round(pc[1])))
    tol = 0.5 * math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3))) + 0.02
    agree = 1 if meas is None else (2 if abs(meas - pc[2]) <= tol else 0)
    return {"cam": cam, "box": [min(us), min(vs), max(us), max(vs)], "area": (max(us) - min(us)) * (max(vs) - min(vs)),
            "z": pc[2], "agree": agree, "hw": (h, w)}


def _auto(ctx, corners, lo, hi):
    views = [v for v in (_view(ctx, cam, corners, lo, hi) for cam in ctx.cameras()) if v is not None]
    if not views:
        return None
    views.sort(key=lambda v: (-v["agree"], -v["area"]))
    top = views[0]
    near = [v for v in views if v["agree"] == top["agree"] and v["area"] >= 0.9 * top["area"]]
    wrists = _wrist_names(ctx)
    wr = [v for v in near if "wrist" in v["cam"] or v["cam"] in wrists]
    return min(wr, key=lambda v: v["z"]) if wr else top


def _box_px(box, hw):
    h, w = hw
    u0, v0, u1, v1 = box
    if max(box) <= 1.0:  # normalized
        u0, v0, u1, v1 = u0 * w, v0 * h, u1 * w, v1 * h
    u0, v0, u1, v1 = int(math.floor(u0)), int(math.floor(v0)), int(math.ceil(u1)), int(math.ceil(v1))
    for lo_i, hi_i, n in ((0, 2, w), (1, 3, h)):
        b = [u0, v0, u1, v1]
        if b[hi_i] - b[lo_i] < MIN_CROP_PX:
            mid = (b[lo_i] + b[hi_i]) // 2
            b[lo_i], b[hi_i] = mid - MIN_CROP_PX // 2, mid + MIN_CROP_PX // 2
        if b[lo_i] < 0:
            b[lo_i], b[hi_i] = 0, b[hi_i] - b[lo_i]
        if b[hi_i] > n:
            b[lo_i], b[hi_i] = max(0, b[lo_i] - (b[hi_i] - n)), n
        u0, v0, u1, v1 = b
    return [u0, v0, u1, v1]


def _rows(img):
    return img.tolist() if hasattr(img, "tolist") else img


def _px(p):
    return list(p) if isinstance(p, (list, tuple)) else [p, p, p]


def _resize(rows, h, w):
    H, W = len(rows), len(rows[0])
    ri = [min(H - 1, int(r * H / h)) for r in range(h)]
    ci = [min(W - 1, int(c * W / w)) for c in range(w)]
    return [[_px(rows[r][c]) for c in ci] for r in ri]


def _composite(img, box):
    rows = _rows(img)
    H, W = len(rows), len(rows[0])
    u0, v0, u1, v1 = box
    crop = [row[u0:u1] for row in rows[v0:v1]]
    hc = max(MIN_CROP_PX, min(COMPOSITE_H, H))
    wo = max(MIN_CROP_PX, int(round(W * hc / H)))
    over = _resize(rows, hc, wo)
    s = hc / H
    bu0, bv0 = int(u0 * s), int(v0 * s)
    bu1, bv1 = min(wo - 1, int(math.ceil(u1 * s))), min(hc - 1, int(math.ceil(v1 * s)))
    red = [255, 0, 0]
    for t in range(2):
        for u in range(bu0, bu1 + 1):
            for v in (min(hc - 1, bv0 + t), max(0, bv1 - t)):
                over[v][u] = list(red)
        for v in range(bv0, bv1 + 1):
            for u in (min(wo - 1, bu0 + t), max(0, bu1 - t)):
                over[v][u] = list(red)
    wc = max(MIN_CROP_PX, min(2 * hc, int(round((u1 - u0) * hc / max(1, v1 - v0)))))
    zoom = _resize(crop, hc, wc)
    comp = [over[r] + [[255, 255, 255]] * SEP_PX + zoom[r] for r in range(hc)]
    if hasattr(img, "dtype"):
        import numpy as np
        return np.asarray(comp, dtype=np.uint8), np.asarray(crop, dtype=img.dtype)
    return comp, crop


def _question(prompt, choices):
    tail = (" Answer with exactly one of: " + ", ".join(choices) + "." if choices else "") + " " + CROP_NOTE
    room = MAX_QUESTION - len(tail)
    return str(prompt).strip()[:max(1, room)] + tail


def _parse(answer, choices):
    a = str(answer or "").strip().strip(".").lower()
    for c in choices:
        if a == c.lower():
            return c
    hits = [c for c in choices if c.lower() in a]
    return hits[0] if len(hits) == 1 else None


def perceive_roi(ctx, roi_or_point3d, prompt, choices=None, camera="auto", pad_m=0.06):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("perceive_roi: prompt is a non-empty string")
    if choices is not None:
        choices = list(choices)
        if not 1 <= len(choices) <= 16 or not all(isinstance(c, str) and 0 < len(c) <= 200 for c in choices):
            raise ValueError("perceive_roi: choices is None or 1..16 strings of 1..200 chars")
    kind, val = _roi(roi_or_point3d)
    pad = float(pad_m)
    out = {"ok": False, "reason": None, "value": None, "raw": None, "source": "vlm_roi", "camera": None,
           "box_px": None, "crop": None, "cached": False}
    try:
        if kind == "2d":
            box, cam = val
            cam = cam if camera == "auto" else camera
            hw = _hw(ctx.image(cam))
            box_px = _box_px(box, hw)
            rkey = ("2d", cam) + tuple(int(round(x / 4.0)) for x in box_px)
        else:
            if _mods["inhand"] is None:
                return dict(out, reason="no_geometry: install with inhand")
            corners, lo, hi = _pad(val, pad)
            if camera == "auto":
                v = _auto(ctx, corners, lo, hi)
            else:
                v = _view(ctx, camera, corners, lo, hi)
            if v is None:
                return dict(out, reason="roi_not_in_view", camera=None if camera == "auto" else camera)
            cam, box_px = v["cam"], _box_px(v["box"], v["hw"])
            rkey = ("3d", camera, pad) + tuple(round(x, 2) for x in lo + hi)
        out.update(camera=cam, box_px=box_px)
        st = getattr(ctx, "_stage", None)
        key = (st.get("label") if isinstance(st, dict) else None, rkey, prompt, tuple(choices or ()), camera)
        cache = getattr(ctx, "_v73_roi_cache", None)
        if cache is None:
            cache = ctx._v73_roi_cache = {}
        if key in cache:
            ROI_COUNTS["cached"] += 1
            return dict(cache[key], cached=True)
        img = ctx.image(cam)
        vision = getattr(ctx, "vision", None)
        ask = getattr(vision, "ask_vlm", None)
        if _offline() or not callable(ask):
            ROI_COUNTS["offline"] += 1
            rows = _rows(img)
            u0, v0, u1, v1 = box_px
            crop = [row[u0:u1] for row in rows[v0:v1]]
            if hasattr(img, "dtype"):
                import numpy as np
                crop = np.asarray(crop, dtype=img.dtype)
            return dict(out, reason="offline_mode", crop=crop)
        comp, crop = _composite(img, box_px)
        ROI_COUNTS["asks"] += 1
        got = ask(comp, _question(prompt, choices), choices)
        ans = (got or {}).get("answer") if isinstance(got, dict) else got
        res = dict(out, raw=ans, crop=crop)
        if str(ans or "").strip().lower() in FAIL_ANSWERS:
            res["reason"] = str(ans).strip().lower()
        elif choices:
            ch = got.get("choice") if isinstance(got, dict) else None
            ch = ch if ch in choices else _parse(ans, choices)
            res.update(ok=ch is not None, value=ch, reason=None if ch is not None else "no_choice")
        else:
            res.update(ok=bool(str(ans or "").strip()), value=ans, reason=None if str(ans or "").strip() else "empty")
        if res["ok"] or res["reason"] == "budget_exhausted":
            cache[key] = res
        return res
    except Exception as e:  # noqa: BLE001 - a miss, never an exception past the argument checks
        return dict(out, reason=f"error: {type(e).__name__}: {str(e)[:200]}")


# ---- U12d and in-hand bindings ----
def ik_cone_reach(ctx, fingertip_xyz, **kw):
    if kw.get("rot") is None and _mods["inhand"] is not None:
        kw["rot"] = _mods["inhand"].ee_rotation_fn(ctx)
    return (yield from _mods["micro"].ik_cone_reach(ctx, fingertip_xyz, **kw))


def measure_inhand(ctx, **kw):
    return (yield from _mods["inhand"].measure_inhand(ctx, **kw))


def _api():
    return types.SimpleNamespace(EXT_VERSION=EXT_VERSION, SUPERVISED=SUPERVISED, COMMIT_LOG=COMMIT_LOG,
                                 ROI_COUNTS=ROI_COUNTS, roi_counts=roi_counts,
                                 set_supervised=set_supervised, take_outcome=take_outcome, peek_outcome=peek_outcome,
                                 report_line=report_line, legacy_done_note=legacy_done_note, commit_ok=commit_ok,
                                 finish_or_yield=finish_or_yield, perceive_roi=perceive_roi)


def install(geo, rt, v72=None, inhand=None, micro=None):
    if not getattr(rt, "V72_EXT", None):
        if v72 is None:
            raise RuntimeError("v7_3_runtime_ext: install v7_2_runtime_ext first (or pass v72)")
        v72.install(geo, rt)
    if inhand is not None:
        _mods["inhand"] = inhand
        geo.inhand, geo.measure_inhand = inhand, measure_inhand
    if micro is not None:
        _mods["micro"] = micro
        geo.micro, geo.micro_search = micro, micro.micro_search
        geo.ik_cone_reach = geo.reach_contact = ik_cone_reach
    for fn in (perceive_roi, finish_or_yield, commit_ok, set_supervised, take_outcome, peek_outcome, report_line,
               legacy_done_note):
        setattr(geo, fn.__name__, fn)
    api = _api()
    geo.V73_API, geo.V73_EXT = api, EXT_VERSION
    if getattr(rt, "V73_EXT", None):
        rt.V73 = api
        return
    Ctx = rt.Ctx

    def _perceive_roi(self, roi_or_point3d, prompt, choices=None, camera="auto", pad_m=0.06):
        return perceive_roi(self, roi_or_point3d, prompt, choices, camera, pad_m)

    def _finish_or_yield(self, ok, reason="", summary=None):
        return (yield from finish_or_yield(self, ok, reason, summary))

    def _commit_gate(self, checks, label=None):
        return commit_gate(self, checks, label)

    def _ik_cone_reach(self, fingertip_xyz, **kw):
        return (yield from ik_cone_reach(self, fingertip_xyz, **kw))

    def _measure_inhand(self, **kw):
        return (yield from measure_inhand(self, **kw))

    _perceive_roi.__doc__ = perceive_roi.__doc__ = "U12b: ask the VLM about a 3D or 2D region (see v7_3_runtime_ext)."
    _finish_or_yield.__doc__ = "U12c: record the outcome; yield to the supervisor or hold out the episode."
    _commit_gate.__doc__ = "False (logged) when a perception or grasp check failed: do not commit."
    _ik_cone_reach.__doc__ = "U12d: reach a fingertip point through the orientation cone (v7_3_micro_search)."
    _measure_inhand.__doc__ = "Measure the grasped object's pose in the gripper (v7_3_inhand_geometry)."
    Ctx.perceive_roi, Ctx.finish_or_yield, Ctx.commit_gate = _perceive_roi, _finish_or_yield, _commit_gate
    Ctx.ik_cone_reach, Ctx.measure_inhand = _ik_cone_reach, _measure_inhand
    rt.V73, rt.V73_EXT = api, EXT_VERSION


# ---- selftest (stdlib; mock ctx) ----
def selftest():
    import importlib.util
    import socket
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    n, bad = [0], []

    def check(name, cond):
        n[0] += 1
        if not cond:
            bad.append(name)
            print("FAIL", name)

    def load(name):
        spec = importlib.util.spec_from_file_location(name + "_for_ext_test", os.path.join(here, name + ".py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    inh, mic = load("inhand_geometry"), load("micro_search")

    class Ctx:
        kind, arms = "mock", ("left", "right")

        def __init__(self):
            self._stage, self.steps, self.sent = None, 600, []

        def remaining_steps(self):
            return self.steps

        def hold(self, steps, note=""):
            out = yield {"control": "hold", "steps": steps, "note": note}
            return out

        def stage(self, label):
            self._stage = {"label": label, "try": 1, "tries": 1}

    geo, rt = types.ModuleType("geo_stub"), types.ModuleType("rt_stub")
    rt.Ctx, rt.SkillProgram = Ctx, type("SkillProgram", (), {})
    v72 = types.SimpleNamespace(calls=[])
    v72.install = lambda g, r: (v72.calls.append(1), setattr(r, "V72_EXT", "v7_2_runtime_ext 1"))
    try:
        install(types.ModuleType("g"), types.ModuleType("r"))
        check("install refuses without v7.2", False)
    except RuntimeError:
        check("install refuses without v7.2", True)
    install(geo, rt, v72=v72, inhand=inh, micro=mic)
    install(geo, rt, v72=v72, inhand=inh, micro=mic)
    check("install: v7.2 once, idempotent", v72.calls == [1] and rt.V73_EXT == geo.V73_EXT == EXT_VERSION and
          rt.V73.set_supervised is set_supervised and Ctx.perceive_roi.__name__ == "_perceive_roi")
    check("install: geo additions", geo.micro_search is mic.micro_search and geo.reach_contact is geo.ik_cone_reach and
          geo.inhand is inh and geo.measure_inhand is measure_inhand and geo.commit_ok is commit_ok and
          all(callable(getattr(Ctx, k)) for k in ("finish_or_yield", "commit_gate", "ik_cone_reach", "measure_inhand")))

    class Scene(Ctx):
        """Two cameras over a 64x48 image: a far overview and a close wrist camera, both looking at the origin."""

        def __init__(self, depth=None, cams=("overview", "left_wrist")):
            super().__init__()
            self.depths, self.cams = depth or {}, cams
            self.vision = types.SimpleNamespace(asks=[])
            self.vision.ask_vlm = lambda img, q, ch=None: (self.vision.asks.append((img, q, ch)) or
                                                          {"answer": self.answer, "choice": self.choice})
            self.answer, self.choice = "red", "red"
            self.st = {"x": 0.0, "y": 0.0, "z": 0.3, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}

        def cameras(self):
            return list(self.cams)

        def wrist_camera(self, arm=None):
            return f"{arm}_wrist"

        def camera(self, name):
            eye = {"overview": [0.0, -1.2, 1.0], "left_wrist": [0.0, -0.25, 0.3], "side": [0.6, 0.0, 0.2]}[name]
            K = [[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]]
            return {"K": K, "T_w2c": inh.T_inv(inh.look_at(eye, [0.0, 0.0, 0.0])), "convention": "opencv"}

        def image(self, name):
            return [[[(u * 4) % 256, (v * 5) % 256, 7] for u in range(64)] for v in range(48)]

        def depth(self, name):
            d = self.depths.get(name)
            return None if d is None else [[d] * 64 for _ in range(48)]

        def ee_state(self, arm=None):
            return dict(self.st)

        def move_ee(self, xyz, arm=None, **kw):
            self.sent.append((arm, list(xyz), kw))
            out = yield {"control": "move", "xyz": list(xyz), "arm": arm, **kw}
            return out

    def drive(gen, outcome=None):
        acts = []
        try:
            a = next(gen)
            while True:
                acts.append(a)
                c = ctx_ref[0]
                if a.get("control") == "hold" and c is not None and c.steps is not None:
                    c.steps -= a["steps"]
                a = gen.send(outcome or {"status": "done"})
        except StopIteration as stop:
            return stop.value, acts

    ctx_ref = [None]
    env0 = {k: os.environ.pop(k, None) for k in ("XH_V6_OFFLINE", "XH_V6_TIER", "XH_V73_SUPERVISED")}
    real_socket = socket.socket

    def no_socket(*a, **k):
        raise AssertionError("perceive_roi opened a socket")
    socket.socket = no_socket
    try:
        # online: the wrist camera (closer, larger) wins; one composite call; then the cache
        roi_counts(reset=True)
        s = Scene()
        r = s.perceive_roi([0.0, 0.0, 0.0], "What color is the cap?", ["red", "blue"])
        img, q, ch = s.vision.asks[0]
        h0 = len(img)
        check("roi: online answer", r["ok"] and r["value"] == "red" and r["camera"] == "left_wrist" and
              r["source"] == "vlm_roi" and not r["cached"] and len(s.vision.asks) == 1 and ch == ["red", "blue"])
        bw = r["box_px"][2] - r["box_px"][0]
        bh = r["box_px"][3] - r["box_px"][1]
        check("roi: composite = overview | crop at one height", h0 == 48 and all(len(row) == len(img[0]) for row in img)
              and len(img[0]) == 64 + SEP_PX + max(16, min(96, round(bw * 48 / bh))) and img[0][64] == [255, 255, 255])
        check("roi: question", q.startswith("What color is the cap?") and q.endswith(CROP_NOTE) and "red, blue" in q
              and len(q) <= MAX_QUESTION)
        r2 = s.perceive_roi([0.001, 0.0, 0.0], "What color is the cap?", ["red", "blue"])
        check("roi: cache hit", r2["cached"] and r2["value"] == "red" and len(s.vision.asks) == 1)
        check("roi: counters (ask, cache hit)", roi_counts() == {"asks": 1, "offline": 0, "cached": 1} and
              roi_counts(reset=True)["asks"] == 1 and ROI_COUNTS == {"asks": 0, "offline": 0, "cached": 0})
        s.stage("other")
        s.perceive_roi([0.0, 0.0, 0.0], "What color is the cap?", ["red", "blue"])
        check("roi: a new stage asks again", len(s.vision.asks) == 2)
        s.answer, s.choice = "It looks Blue.", None
        r = s.perceive_roi([0.0, 0.0, 0.0], "Which?", ["red", "blue"])
        check("roi: parsed choice", r["ok"] and r["value"] == "blue" and r["raw"] == "It looks Blue.")
        s.answer = "budget_exhausted"
        r = s.perceive_roi([0.0, 0.0, 0.05], "Which?", ["red", "blue"])
        r2 = s.perceive_roi([0.0, 0.0, 0.05], "Which?", ["red", "blue"])
        check("roi: budget exhausted (cached)", not r["ok"] and r["reason"] == "budget_exhausted" and r2["cached"])
        s.answer = "unavailable"
        n0 = len(s.vision.asks)
        r = s.perceive_roi([0.0, 0.0, 0.08], "Which?", ["red", "blue"])
        s.perceive_roi([0.0, 0.0, 0.08], "Which?", ["red", "blue"])
        check("roi: unavailable (not cached)", not r["ok"] and r["reason"] == "unavailable" and
              len(s.vision.asks) == n0 + 2)
        s.answer, s.choice = "a small hole", None
        r = s.perceive_roi({"center": [0, 0, 0], "size": [0.02, 0.02, 0.02]}, "Describe the top.")
        check("roi: free answer", r["ok"] and r["value"] == "a small hole")
        # occlusion: the wrist camera's depth disagrees, the overview agrees -> overview
        s = Scene(depth={"left_wrist": 0.05, "overview": math.dist([0.0, -1.2, 1.0], [0, 0, 0])})
        r = s.perceive_roi([0.0, 0.0, 0.0], "Which?", ["red", "blue"])
        check("roi: occluded wrist loses", r["camera"] == "overview")
        # explicit camera, out of view, 2D boxes, obb_3d dicts
        s = Scene()
        check("roi: explicit camera", s.perceive_roi([0, 0, 0], "Which?", ["a"], camera="overview")["camera"] ==
              "overview")
        check("roi: not in view", s.perceive_roi([3.0, 0.0, 0.0], "Which?", ["a"], camera="left_wrist")["reason"] ==
              "roi_not_in_view")
        r = s.perceive_roi({"box": [0.25, 0.25, 0.5, 0.5], "camera": "overview"}, "Which?", ["red"])
        check("roi: normalized 2D box", r["ok"] and r["box_px"] == [16, 10, 32, 26] and r["camera"] == "overview")
        r = s.perceive_roi({"box": [10, 10, 12, 12], "camera": "overview"}, "Which?", ["red"])
        check("roi: tiny 2D box grows to 16 px", r["box_px"][2] - r["box_px"][0] == 16 and
              r["box_px"][3] - r["box_px"][1] == 16)
        obb = {"ok": True, "xyz": [0, 0, 0], "major_axis_xy": [1, 0], "minor_axis_xy": [0, 1], "length_m": 0.1,
               "width_m": 0.04, "height_m": 0.03}
        check("roi: obb_3d dict", s.perceive_roi(obb, "Which?", ["red"])["ok"])
        bad_args = 0
        for args in (([0, 0], "q"), ([0, 0, 0], ""), ([0, 0, 0], "q", []), ({"box": [3, 3, 1, 1], "camera": "c"}, "q"),
                     ([0, 0, 0], "q", ["x" * 201])):
            try:
                s.perceive_roi(*args)
            except ValueError:
                bad_args += 1
        check("roi: argument checks raise", bad_args == 5)
        r = Scene(cams=("broken",)).perceive_roi([0, 0, 0], "q")
        check("roi: other failures are a miss", not r["ok"] and r["reason"] == "roi_not_in_view")
        # offline: no call, no socket; counted as offline, never as an ask
        roi_counts(reset=True)
        for env in ({"XH_V6_OFFLINE": "1"}, {"XH_V6_TIER": "offline"}, {}):
            os.environ.update(env)
            s = Scene()
            if not env:
                s.vision = types.SimpleNamespace()
            r = s.perceive_roi([0.0, 0.0, 0.0], "Which?", ["red", "blue"])
            check(f"roi: offline {env or 'no ask_vlm'}", not r["ok"] and r["reason"] == "offline_mode" and
                  r["camera"] == "left_wrist" and len(r["crop"]) == r["box_px"][3] - r["box_px"][1] and
                  not getattr(s.vision, "asks", []))
            for k in env:
                os.environ.pop(k)
        check("roi: offline counters", roi_counts(reset=True) == {"asks": 0, "offline": 3, "cached": 0})
    finally:
        socket.socket = real_socket
    # U12c: finish_or_yield
    s = Scene()
    ctx_ref[0] = s
    s.stage("place")
    set_supervised(True)
    out, acts = drive(s.finish_or_yield(ok=True, reason="placed", summary={"n": 1, "arr": [1.5, float("nan")]}))
    check("finish: supervised returns at once", acts == [] and out["claimed_done"] and out["yielded"] and
          out["stage"] == "place" and out["summary"] == {"n": 1, "arr": [1.5, "nan"]} and peek_outcome() is out and
          s._v73_outcome is out)
    check("finish: report lines", report_line(out).startswith("[evolved_claimed_done: stage=place") and
          "repair only the missing subgoal]" in report_line(out) and
          report_line(dict(out, ok=False)).startswith("[evolved_abort: stage=place, reason=placed"))
    check("finish: take_outcome clears", take_outcome() is out and peek_outcome() is None)
    set_supervised(False)
    out, acts = drive(s.finish_or_yield(ok=False, reason="x" * 400, summary="y" * 5000))
    check("finish: unsupervised holds out the episode", [a["steps"] for a in acts] == [250, 250, 100] and
          all(a["note"] == "[v7_3 finish abort]" for a in acts) and s.steps == 0 and not out["yielded"] and
          len(out["reason"]) == 300 and len(out["summary"]) <= 1003)
    s.steps, s._v73_supervised = 300, True
    out, acts = drive(s.finish_or_yield(ok=True))
    check("finish: ctx flag overrides the module flag", acts == [] and out["yielded"])
    s._v73_supervised = None
    os.environ["XH_V73_SUPERVISED"] = "1"
    out, acts = drive(s.finish_or_yield(ok=True))
    os.environ.pop("XH_V73_SUPERVISED")
    check("finish: env flag", acts == [] and out["yielded"])
    s.steps = None
    out, acts = drive(s.finish_or_yield(ok=True))
    check("finish: unknown remaining holds one chunk", [a["steps"] for a in acts] == [250] and
          acts[0]["note"] == "[v7_3 finish ok]")
    check("legacy done note", legacy_done_note(" Done: placed") and legacy_done_note("DONE") and
          not legacy_done_note("not done") and not legacy_done_note(None))
    # commit gates
    check("commit_ok", commit_ok({"ok": True}, True) and not commit_ok({"ok": True}, {"ok": False, "reason": "empty"})
          and COMMIT_LOG[-1]["why"] == "check 1: empty" and not commit_ok(None))
    s = Scene()
    check("ctx.commit_gate", not s.commit_gate([{"ok": False, "status": "unreachable"}], label="press") and
          s._v73_commit_log[-1]["why"] == "check 0: unreachable" and s.commit_gate([{"ok": True}]))
    # U12d through the ctx: the euler fallback rotation, the cache on the ctx
    s = Scene()
    reach = lambda c, xyz, a: a["pitch_deg"] >= 15.0  # noqa: E731
    gen = s.ik_cone_reach([0.3, 0.0, 0.1], arm="left")
    try:
        a = next(gen)
        while True:
            a = gen.send({"status": "done"} if reach(None, a["xyz"], mic._full(a)) else {"status": "unreachable"})
    except StopIteration as stop:
        r = stop.value
    check("ctx.ik_cone_reach", r["ok"] and r["tries"] == 2 and isinstance(s._v73_reach_cache, mic.RegionCache))
    out, acts = drive(s.measure_inhand())
    check("ctx.measure_inhand: a miss without depth", not out["ok"] and out["reason"].startswith("no_depth"))
    for k, v in env0.items():
        if v is not None:
            os.environ[k] = v
    sys.stdout.flush()
    print(f"{n[0]} checks, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(selftest())

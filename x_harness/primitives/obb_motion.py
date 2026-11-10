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

"""Oriented 3D bounding-box estimation (`obb_3d`), multi-view triangulation, and guarded dual-arm motion.

Provides task-neutral geometric & embodiment-aware motion primitives (`choose_arm`,
`guarded_move_chain`, `guarded_grasp`, `triangulate_3d`, `obb_3d`) installed onto `geo` and `Ctx`.
"""
import math

import numpy as np

EXT_VERSION = "v7_2_runtime_ext 1"
REFUSED = ("unreachable", "invalid")            # a refused move's outcome status (RoboDojo X3; RoboCasa e8 uses the first)
BASES_XY = {"rd": {"left": (-0.30, -0.45), "right": (0.30, -0.45)}}   # v6_robot_primitives ARM_BASE_X / ARM_BASE_Y
RETRACT_X = 0.30                                # a retracted arm's |x| on its own side (v6 RETRACT_X)
MIDLINE_BAND_M = 0.14                           # |x| of the central workspace both arms reach (v6 CENTER_BAND_X)
LOW_Z_WEIGHT = 1.25                             # choose_arm: weight of the lowest (contact) waypoint's reach
TIE_M = 0.01                                    # choose_arm: costs closer than this are a tie
JAW_KEYS = ("gripper_opening_m", "gripper")     # the jaw reading in ee_state (RoboCasa meters; RoboDojo 0 closed..1 open)
HOLD = {"gripper_opening_m": (0.004, 0.070), "gripper": (0.008, 0.88)}     # v6 HOLD_MIN / HOLD_MAX per reading
GRIPPER = {"rd": (1.0, 0.0), "rc": (1.0, -1.0)}  # (open, closed) commands
ANGLE_KEYS = ("pitch_deg", "yaw_deg", "roll_deg")
SPAN_Q = (0.02, 0.98)       # extent quantiles of a cloud of at least SPAN_MIN points (else min..max)
SPAN_MIN = 40
TOP_Q = 0.98                # z_band_m as one number: the band below this height quantile of the cloud
OUTLIER_K = 3.0             # a depth outlier: farther than OUTLIER_K scaled MADs from the median camera depth

_geo = None
_rt = None


def _xyz(v):
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"a waypoint is three finite numbers, got {v!r}"[:200])
    return [float(a[0]), float(a[1]), float(a[2])]


def _waypoint(w):
    """(xyz, angles) of xyz or {"xyz", "pitch_deg"?, "yaw_deg"?, "roll_deg"?}."""
    if isinstance(w, dict):
        bad = [k for k in w if k != "xyz" and k not in ANGLE_KEYS]
        if bad:
            raise ValueError(f"waypoint keys are xyz and {', '.join(ANGLE_KEYS)}, got {bad}")
        return _xyz(w["xyz"]), {k: float(w[k]) for k in ANGLE_KEYS if w.get(k) is not None}
    return _xyz(w), {}


def _refused(out):
    if not isinstance(out, dict):
        return None
    if out.get("status") in REFUSED:
        return out["status"]
    return "refused" if out.get("refused") else None


def _base_xy(ctx, arm):
    b = BASES_XY.get(getattr(ctx, "kind", None), {}).get(arm)
    return b if b is not None else tuple(ctx.ee_pos(arm)[:2])


def choose_arm(ctx, waypoints_xyz, contact=None, low_z_weight=LOW_Z_WEIGHT):
    """The arm for a chain of waypoints. One arm: that arm. Two: the arm whose worst horizontal reach from its base over
    all waypoints is smallest, the contact waypoint (default: the lowest) weighted low_z_weight; a tie (within TIE_M)
    goes to the arm whose end effector is nearer the first waypoint."""
    pts = [_waypoint(w)[0] for w in waypoints_xyz]
    if not pts:
        raise ValueError("choose_arm: no waypoints")
    ci = int(min(range(len(pts)), key=lambda i: pts[i][2])) if contact is None else int(contact)
    arms = tuple(ctx.arms)
    if len(arms) == 1:
        return {"arm": arms[0], "costs": {arms[0]: None}, "contact": ci, "reason": "single arm"}
    costs = {}
    for a in arms:
        bx, by = _base_xy(ctx, a)
        costs[a] = round(max(math.hypot(p[0] - bx, p[1] - by) * (low_z_weight if i == ci else 1.0)
                             for i, p in enumerate(pts)), 4)
    best = min(costs.values())
    tied = [a for a in arms if costs[a] - best <= TIE_M]
    if len(tied) == 1:
        return {"arm": tied[0], "costs": costs, "contact": ci, "reason": "smallest worst-case reach"}
    near = min(tied, key=lambda a: float(np.linalg.norm(np.asarray(ctx.ee_pos(a)) - np.asarray(pts[0]))))
    return {"arm": near, "costs": costs, "contact": ci, "reason": "reach tie: nearer end effector"}


def _relief(ctx, arm, angles):
    """The wrist-relieved angles of a refused waypoint: pitch 0 (the top-down reference), its yaw override dropped (the
    wrist keeps its yaw), its roll kept; None when that repeats the refused command."""
    rel = {"pitch_deg": 0.0}
    if "roll_deg" in angles:
        rel["roll_deg"] = angles["roll_deg"]
    if "yaw_deg" in angles:
        return rel
    pitch = angles.get("pitch_deg")
    if pitch is None:                               # the refused move kept the wrist's current pitch
        pitch = ctx.ee_state(arm).get("pitch_deg")
    return None if pitch is None or abs(float(pitch)) < 1.0 else rel


def _retract(ctx, arm, dz):
    p = ctx.ee_pos(arm)
    b = BASES_XY.get(getattr(ctx, "kind", None), {}).get(arm)
    x = math.copysign(RETRACT_X, b[0]) if b is not None else p[0]
    return (yield from ctx.move_ee([x, p[1], p[2] + dz], arm=arm, note="[v7_2 retract refused arm]"))


def guarded_move_chain(ctx, waypoints, arm=None, allow_arm_switch=True, max_switches=1, relieve_wrist=True,
                       retract_dz=0.08, midline_band_m=MIDLINE_BAND_M):
    """Moves through waypoints (xyz or {"xyz", angles}) with ctx.move_ee. arm None: choose_arm over all of them. A
    refused waypoint (outcome status "unreachable" / "invalid") is retried once with the wrist relieved (pitch 0, yaw
    override dropped); if still refused and the waypoint is in the central band (|x| <= midline_band_m) of a two-arm
    embodiment, the refused arm retracts (to its own side, retract_dz up) and the other arm runs the chain from its first
    waypoint (at most max_switches times). Returns {"ok", "arm", "reached" (waypoints done by the final arm), "n",
    "switched", "relieved", "log"}."""
    wps = [_waypoint(w) for w in waypoints]
    if not wps:
        raise ValueError("guarded_move_chain: no waypoints")
    arm = arm or choose_arm(ctx, [w[0] for w in wps])["arm"]
    if arm not in ctx.arms:
        raise ValueError(f"arm must be one of {tuple(ctx.arms)}, got {arm!r}")
    log, tried, switched, relieved, i = [], [arm], 0, 0, 0

    def result(ok):
        return {"ok": ok, "arm": arm, "reached": i, "n": len(wps), "switched": switched, "relieved": relieved,
                "log": log[-24:]}

    while i < len(wps):
        xyz, ang = wps[i]
        out = yield from ctx.move_ee(xyz, arm=arm, **ang)
        why = _refused(out)
        if why is None:
            log.append({"i": i, "arm": arm, "status": "moved"})
            i += 1
            continue
        log.append({"i": i, "arm": arm, "status": why})
        rel = _relief(ctx, arm, ang) if relieve_wrist else None
        if rel is not None:
            relieved += 1
            out = yield from ctx.move_ee(xyz, arm=arm, note="[v7_2 wrist relief]", **rel)
            why = _refused(out)
            log.append({"i": i, "arm": arm, "status": "relieved" if why is None else f"relief {why}"})
            if why is None:
                i += 1
                continue
        others = [a for a in ctx.arms if a not in tried]
        if allow_arm_switch and others and switched < int(max_switches) and abs(xyz[0]) <= midline_band_m:
            yield from _retract(ctx, arm, float(retract_dz))
            log.append({"i": i, "arm": arm, "status": "retracted", "switch_to": others[0]})
            arm = others[0]
            tried.append(arm)
            switched += 1
            i = 0
            continue
        return result(False)
    return result(True)


def triangulate_3d(ctx, uv_by_cam, max_rms_m=0.01, depth_win=2):
    """The 3D point of pixel detections uv_by_cam = {camera name: (u, v) or None} in two or more calibrated cameras:
    geo.triangulate_views over ctx.camera(name) (K, T_w2c pinhole rays), plus "cams" (the names used) and
    "depth_residual_m" {name: projected depth - the camera's measured depth} where that depth is valid."""
    names = [n for n, uv in dict(uv_by_cam).items() if uv is not None]
    cams = [ctx.camera(n) for n in names]
    uvs = [[float(uv_by_cam[n][0]), float(uv_by_cam[n][1])] for n in names]
    out = dict(_geo.triangulate_views(cams, uvs, max_rms_m))
    out["cams"] = names
    res = {}
    if out.get("xyz") is not None:
        for n, cam, uv in zip(names, cams, uvs):
            try:
                z = _geo._depth_at(ctx.depth(n), uv, depth_win)
            except Exception:   # noqa: BLE001 - no depth for this camera
                z = None
            if z is not None:
                res[n] = round(float(_geo.project(cam, out["xyz"])[2] - z), 5)
    out["depth_residual_m"] = res
    return out


def _jaw(ctx, arm):
    st = ctx.ee_state(arm)
    for k in JAW_KEYS:
        v = st.get(k) if isinstance(st, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v), k
    return None, None


def _gripper(ctx, arm, opened):
    kind = getattr(ctx, "kind", None)
    if kind not in GRIPPER:
        raise _rt.SkillError(f"guarded_grasp: no gripper command for embodiment {kind!r}")
    v = GRIPPER[kind][0 if opened else 1]
    note = "[v7_2 grasp open]" if opened else "[v7_2 grasp close]"
    if kind == "rd":
        return (yield from ctx.act({"control": "move", "targets": {f"{arm}_gripper": v}, "note": note}))
    return (yield from ctx.act({"control": "gripper", "value": v, "note": note}))


def guarded_grasp(ctx, target_xyz, arm=None, hover_dz=0.08, lift_dz=0.08, dz=0.01, recenter_m=0.006, max_retries=2,
                  angles=None, hold_min=None, hold_max=None, settle_steps=0, min_z=None):
    """Open, hover hover_dz above target_xyz, descend (guarded_move_chain: wrist relief and, on two arms, an arm switch
    on the first try), close, read the jaw. Held: HOLD_MIN <= jaw <= HOLD_MAX (the window of the reading ee_state has:
    gripper_opening_m or gripper; hold_min / hold_max override). Empty (jaw below the window): re-open, step dz lower
    (not below min_z) and re-center the xy by recenter_m (a new direction each retry); too wide: re-center only. Up to
    max_retries retries, then lift lift_dz. Returns {"ok" (held, and still held after the lift when the jaw reads),
    "status" ("held" | "empty" | "wide" | "unverified" (no jaw reading) | "unreachable"), "arm", "jaw", "jaw_key",
    "attempts", "xyz", "lifted"}."""
    x, y, z = _xyz(target_xyz)
    ang = {k: float(v) for k, v in dict(angles or {}).items() if v is not None}
    if any(k not in ANGLE_KEYS for k in ang):
        raise ValueError(f"angles are {', '.join(ANGLE_KEYS)}")
    if not (isinstance(max_retries, int) and 0 <= max_retries <= 4):
        raise ValueError("max_retries must be an int in [0, 4]")
    arm = arm or choose_arm(ctx, [[x, y, z + hover_dz], [x, y, z]])["arm"]
    attempts, status, jaw, key = [], "unverified", None, None
    for k in range(max_retries + 1):
        yield from _gripper(ctx, arm, True)
        chain = [dict(ang, xyz=[x, y, z + hover_dz]), dict(ang, xyz=[x, y, z])]
        r = yield from guarded_move_chain(ctx, chain, arm=arm, allow_arm_switch=k == 0)
        arm = r["arm"]
        if not r["ok"]:
            attempts.append({"try": k + 1, "xyz": [round(v, 4) for v in (x, y, z)], "status": "unreachable"})
            return {"ok": False, "status": "unreachable", "arm": arm, "jaw": None, "jaw_key": None,
                    "attempts": attempts, "xyz": [x, y, z], "lifted": False, "chain": r["log"][-6:]}
        yield from _gripper(ctx, arm, False)
        if settle_steps:
            yield from ctx.hold(int(settle_steps))
        jaw, key = _jaw(ctx, arm)
        lo, hi = HOLD.get(key, (None, None))
        lo = lo if hold_min is None else float(hold_min)
        hi = hi if hold_max is None else float(hold_max)
        status = "unverified" if jaw is None else "held" if lo <= jaw <= hi else "empty" if jaw < lo else "wide"
        attempts.append({"try": k + 1, "xyz": [round(v, 4) for v in (x, y, z)], "status": status,
                         "jaw": None if jaw is None else round(jaw, 4)})
        if status in ("held", "unverified") or k == max_retries:
            break
        if status == "empty":
            z = z - float(dz) if min_z is None else max(float(min_z), z - float(dz))
        a = math.pi / 2.0 * k
        x, y = x + float(recenter_m) * math.cos(a), y + float(recenter_m) * math.sin(a)
    out = yield from ctx.move_ee([x, y, z + lift_dz], arm=arm, note="[v7_2 grasp lift]")
    after, _ = _jaw(ctx, arm)
    still = status == "held" and (after is None or lo <= after <= hi)
    return {"ok": bool(still), "status": status, "arm": arm, "jaw": jaw, "jaw_key": key, "attempts": attempts,
            "xyz": [x, y, z], "lifted": _refused(out) is None,
            "jaw_after_lift": None if after is None else round(after, 4)}


# ---- U9: the oriented 3D extent of one object ----
def _fail(reason, cam, n_pts=0, source=None, **extra):
    return dict({"ok": False, "reason": reason, "cam": cam, "n_pts": int(n_pts), "source": source}, **extra)


def _as_mask(m):
    """A 2D bool array of a bool or numeric mask (numeric: > 0), else None."""
    try:
        a = np.asarray(m)
    except Exception:   # noqa: BLE001 - not an array
        return None
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim != 2 or a.size == 0:
        return None
    if a.dtype == bool:
        return a
    try:
        return np.nan_to_num(a.astype(float), nan=0.0) > 0
    except (TypeError, ValueError):
        return None


def _score(d):
    for k in ("score", "confidence", "logit"):
        v = d.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v)
    return 0.0


def _erode(m, n):
    """n passes of a 3x3 binary erosion (pixels outside the image count as background)."""
    for _ in range(int(n)):
        p = np.pad(m, 1, constant_values=False)
        out = p[1:-1, 1:-1].copy()
        for dr in (0, 1, 2):
            for dc in (0, 1, 2):
                out &= p[dr:dr + m.shape[0], dc:dc + m.shape[1]]
        m = out
    return m


def _span(x):
    if x.size >= SPAN_MIN:
        lo, hi = np.quantile(x, SPAN_Q)
        return float(hi - lo)
    return float(x.max() - x.min())


def _target_mask(ctx, target, cam, hw):
    """(mask, source, detection info, failure reason)."""
    if isinstance(target, str):
        phrase = " ".join(target.split())
        if not phrase:
            return None, "phrase", None, "empty_phrase"
        fn = getattr(ctx.vision, "detect_masks", None) if getattr(ctx, "vision", None) is not None else None
        if not callable(fn):
            return None, "phrase", None, "no_vision"
        try:
            dets = fn(ctx.image(cam), [phrase])
        except Exception as error:   # noqa: BLE001 - a vision error is a miss with its reason
            return None, "phrase", None, f"vision error {type(error).__name__}: {error}"[:200]
        best = None
        for d in dets if isinstance(dets, (list, tuple)) else []:
            m = _as_mask(d.get("mask")) if isinstance(d, dict) and d.get("mask") is not None else None
            if m is None or m.shape != hw or not m.any():
                continue
            if best is None or _score(d) > best[0]:
                best = (_score(d), m, d)
        if best is None:
            return None, "phrase", None, "not_detected"
        det = {"phrase": phrase, "score": round(best[0], 4), "label": best[2].get("label"),
               "n_detections": len(dets)}
        return best[1], "phrase", det, None
    if isinstance(target, dict):
        if target.get("mask") is None:
            return None, "detection", None, "no_mask" if target.get("box") is not None else "bad_target"
        m, source = _as_mask(target["mask"]), "detection"
    else:
        m, source = _as_mask(target), "mask"
    if m is None:
        return None, source, None, "bad_target"
    if m.shape != hw:
        return None, source, None, f"mask shape {tuple(m.shape)} is not the depth's {tuple(hw)}"
    return m, source, None, None


def obb_3d(ctx, target, cam=None, min_pts=16, trim_q=0.05, erode_px=1, z_band_m=None):
    """The oriented 3D extent of one object seen in camera cam (default "head" when the robot has it, else its first
    camera): target is a 2D mask (bool, or numeric > 0) of the camera's image size, a detection dict with a "mask"
    (one with only a "box" is refused: reason "no_mask"), or a noun phrase (vision.detect_masks on the camera's image,
    the highest-scoring detection with a mask). The mask is eroded erode_px pixels (kept whole when fewer than min_pts
    pixels would remain), its pixels with valid depth are back-projected to world points through ctx.camera(cam),
    z_band_m keeps a height band (a pair (z_lo, z_hi) of world heights in meters, or one number b: the points within b
    below the cloud's top), and depth outliers (mask pixels bleeding onto the background or an occluder: farther than
    3 scaled MADs from the median camera depth) are dropped, at most the trim_q share on each side and only when
    min_pts points remain (an object's own depth spread is kept: a quantile cut would clip its near and far corners
    and turn the yaw). A miss is ok False with a reason ("not_detected", "no_mask", "no_depth", "too_few_points", ...),
    never an exception. Found: {"ok": True, "cam", "n_pts", "source" (mask | detection | phrase), "xyz" (the points'
    median, m, world), "major_axis_xy" (unit, the horizontal principal axis), "minor_axis_xy", "yaw_rad" / "yaw_deg"
    (the major axis's angle from world +x, in (-90, 90] degrees), "length_m" / "width_m" (the horizontal extents along
    the two axes), "height_m" (the vertical extent), "extent_lwh", "elongation" (length / width), "normal_xyz" (the
    unit normal of the cloud's best-fit plane, z >= 0), "tilt_deg" (its angle from vertical), "align_yaw_deg" (=
    yaw_deg: along the long axis), "grasp_yaw_deg" (yaw_deg - 90 wrapped into [-90, 90): across the long axis),
    "eroded", "trimmed", "detection"}. Yaws are world angles about +z; how a gripper's yaw_deg maps onto them depends
    on the embodiment, so check it once on the robot (e.g. with the wrist camera) before relying on it."""
    if not (isinstance(min_pts, int) and min_pts >= 3):
        raise ValueError("obb_3d: min_pts must be an int >= 3")
    if not (0.0 <= float(trim_q) < 0.5):
        raise ValueError("obb_3d: trim_q must be in [0, 0.5)")
    if not (isinstance(erode_px, int) and 0 <= erode_px <= 10):
        raise ValueError("obb_3d: erode_px must be an int in [0, 10]")
    names = list(ctx.cameras() or [])
    cam = cam if cam is not None else ("head" if "head" in names else (names[0] if names else None))
    if cam is None:
        return _fail("no_camera", cam)
    try:
        depth = ctx.depth(cam)
        info = ctx.camera(cam)
    except Exception as error:   # noqa: BLE001 - an unknown camera is a miss with its reason
        return _fail(f"camera error {type(error).__name__}: {error}"[:200], cam)
    if depth is None:
        return _fail("no_depth", cam)
    d = np.asarray(depth, dtype=float)
    if d.ndim == 3:
        d = d[..., 0]
    if d.ndim != 2:
        return _fail("no_depth", cam)
    mask, source, det, why = _target_mask(ctx, target, cam, d.shape)
    if why is not None:
        return _fail(why, cam, source=source)
    valid = mask & np.isfinite(d) & (d > 0)
    eroded = _erode(mask, erode_px) & valid if erode_px else valid
    use = eroded if int(eroded.sum()) >= min_pts else valid
    rows, cols = np.nonzero(use)
    if rows.size < min_pts:
        return _fail("too_few_points", cam, rows.size, source, detection=det)
    z_cam = d[rows, cols]
    K, T = (_geo or ctx.geo)._as_cam(info)
    R, t = T[:3, :3], T[:3, 3]
    rays = np.linalg.solve(K, np.stack([cols.astype(float), rows.astype(float), np.ones(rows.size)]))
    pts = (R.T @ (rays * z_cam - t[:, None])).T
    if z_band_m is not None:
        if isinstance(z_band_m, (int, float)) and not isinstance(z_band_m, bool):
            top = float(np.quantile(pts[:, 2], TOP_Q))
            keep = pts[:, 2] >= top - float(z_band_m)
        else:
            lo, hi = (float(v) for v in z_band_m)
            keep = (pts[:, 2] >= lo) & (pts[:, 2] <= hi)
        pts, z_cam = pts[keep], z_cam[keep]
    trimmed = False
    if trim_q > 0 and pts.shape[0] >= min_pts:
        med = float(np.median(z_cam))
        mad = OUTLIER_K * 1.4826 * float(np.median(np.abs(z_cam - med)))
        q_lo, q_hi = np.quantile(z_cam, [trim_q, 1.0 - trim_q])
        keep = (z_cam >= min(med - mad, q_lo)) & (z_cam <= max(med + mad, q_hi))
        if min_pts <= int(keep.sum()) < keep.size:
            pts, trimmed = pts[keep], True
    n = int(pts.shape[0])
    if n < min_pts:
        return _fail("too_few_points", cam, n, source, detection=det)
    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    w, v = np.linalg.eigh(np.cov(xy.T) if n > 1 else np.eye(2))
    ux, uy = v[:, int(np.argmax(w))]
    yaw = math.atan2(uy, ux)
    if yaw <= -math.pi / 2:
        yaw += math.pi
    elif yaw > math.pi / 2:
        yaw -= math.pi
    ux, uy = math.cos(yaw), math.sin(yaw)
    length, width = _span(xy @ np.array([ux, uy])), _span(xy @ np.array([-uy, ux]))
    height = _span(pts[:, 2])
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    nrm = vt[-1] / (np.linalg.norm(vt[-1]) or 1.0)
    if nrm[2] < 0:
        nrm = -nrm
    yaw_deg = math.degrees(yaw)
    tilt = math.degrees(math.acos(min(1.0, max(-1.0, float(nrm[2])))))
    r4 = lambda x: round(float(x), 4)  # noqa: E731
    return {"ok": True, "reason": None, "cam": cam, "n_pts": n, "source": source,
            "xyz": [r4(x) for x in np.median(pts, axis=0)], "major_axis_xy": [r4(ux), r4(uy)],
            "minor_axis_xy": [r4(-uy), r4(ux)], "yaw_rad": r4(yaw), "yaw_deg": round(yaw_deg, 2),
            "length_m": r4(length), "width_m": r4(width), "height_m": r4(height),
            "extent_lwh": [r4(length), r4(width), r4(height)], "elongation": round(length / max(width, 1e-4), 3),
            "normal_xyz": [r4(x) for x in nrm], "tilt_deg": round(tilt, 2), "align_yaw_deg": round(yaw_deg, 2),
            "grasp_yaw_deg": round(((yaw_deg + 180.0) % 180.0) - 90.0, 2),
            "eroded": bool(use is eroded and erode_px), "trimmed": trimmed, "detection": det}


def _ctx_obb_3d(self, target, cam=None, min_pts=16, trim_q=0.05, erode_px=1, z_band_m=None):
    """geo.obb_3d(ctx, target, ...) of this ctx (see shared_skills.geo.obb_3d)."""
    return obb_3d(self, target, cam=cam, min_pts=min_pts, trim_q=trim_q, erode_px=erode_px, z_band_m=z_band_m)


# ---- U5: the ctx / SkillProgram API alignments ----
def _noted(ctx, note, gen):
    """Runs the action generator gen with ctx's actions noted `note` (after the stage tag), restoring the old note."""
    prev = getattr(ctx, "_v72_note", "")
    ctx._v72_note = str(note or "")[:120]
    try:
        return (yield from gen)
    finally:
        ctx._v72_note = prev


class _ProgramCtx:
    """SkillProgram.ctx / ._ctx: the running main's ctx (plan.ctx), None before there is one. A program that assigns the
    attribute itself keeps its own value (a non-data descriptor), so older programs run unchanged."""

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        plan = obj.__dict__.get("plan")
        return getattr(plan, "ctx", None)


def install(geo, rt):
    """Adds choose_arm, guarded_move_chain, triangulate_3d, guarded_grasp and obb_3d to geo, and the U5 alignments and
    obb_3d to rt's Ctx classes and SkillProgram. Idempotent per rt."""
    global _geo, _rt
    _geo, _rt = geo, rt
    for fn in (choose_arm, guarded_move_chain, triangulate_3d, guarded_grasp, obb_3d):
        setattr(geo, fn.__name__, fn)
    geo.V72_EXT = EXT_VERSION
    if getattr(rt, "V72_EXT", None):
        return
    Ctx = rt.Ctx
    orig_tag, orig_hold, orig_vla = Ctx._note_tag, Ctx.hold, Ctx.call_vla

    def _note_tag(self):
        tag = orig_tag(self)
        note = getattr(self, "_v72_note", "")
        return (tag + " " + note).strip() if note else tag

    def hold(self, steps, note=""):
        return (yield from _noted(self, note, orig_hold(self, steps)))

    def call_vla(self, steps, instruction=None, note=""):
        return (yield from _noted(self, note, orig_vla(self, steps, instruction)))

    hold.__doc__ = "Holds steps env steps; note joins the action's note."
    call_vla.__doc__ = "Runs the benchmark's policy for steps env steps; note joins the action's note."
    Ctx._note_tag, Ctx.hold, Ctx.call_vla = _note_tag, hold, call_vla
    Ctx.obb_3d = _ctx_obb_3d
    for name in ("RDCtx", "RCCtx", "MockCtx"):
        cls = getattr(rt, name, None)
        if cls is None or "move_ee" not in cls.__dict__:
            continue

        def move_ee(self, xyz, arm=None, note="", _orig=cls.__dict__["move_ee"], **extra):
            return (yield from _noted(self, note, _orig(self, xyz, arm, **extra)))

        move_ee.__doc__ = "Moves the end effector to xyz (angles as keywords); note joins the action's note."
        cls.move_ee = move_ee
    rt.SkillProgram.ctx = _ProgramCtx()
    rt.SkillProgram._ctx = _ProgramCtx()
    rt.V72_EXT = EXT_VERSION


def selftest():
    import types
    from x_harness.primitives import active_geometry, agent_runtime
    g = types.ModuleType('g_probe')
    g.__dict__.update(active_geometry.__dict__)
    r = types.ModuleType('r_probe')
    r.__dict__.update(agent_runtime.__dict__)
    class _Ctx(agent_runtime.Ctx):
        pass
    r.Ctx = _Ctx
    install(g, r)
    assert hasattr(g, 'obb_3d') and hasattr(_Ctx, 'obb_3d')
    return 0

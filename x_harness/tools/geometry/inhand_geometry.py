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

"""What the gripper holds: the points that moved with it, the pose of the held object, handover and intercept geometry.

Pure Python (lists and tuples; numpy is not needed), so every function also runs inside policy code.

  carried_points(depth_b, cam_b, depth_a, cam_a, T_w_ee_b, T_w_ee_a)   the pixels that moved rigidly with the gripper
                                                                      between two depth images
  inhand_pose(points_ee)            the long axis, tip and frame of the held object in the end-effector frame
  grasp_verdict(jaw, ...)           holding / empty / unsettled from the jaw opening
  handover_plan / handover_residual the receiving gripper's pose for a measured in-hand pose, and its check
  fit_velocity / intercept / retime a moving object's track, where to meet it, and when to descend
  measure_inhand(ctx, ...)          closed loop over a robot handle ctx (x_harness/tools/geometry/__init__.py):
                                    lift a little, compare the two depth images, return the held object's pose

Cameras are dicts {"K", "T_w2c", "convention"} as in active_geometry. The end-effector rotation of a handle is
R = Rz(yaw) Ry(pitch) Rx(roll) from its ee_state angles (degrees) unless the handle says otherwise: a handle with
ee_frame = "top_down" measures the angles from a gripper that points down (R = Rz(yaw) Rx(180) Ry(pitch) Rx(roll)),
and a handle with a method ee_rotation(state) -> 3x3 supplies the rotation itself.
"""
import math

_FLIP = ((1.0, 0.0, 0.0, 0.0), (0.0, -1.0, 0.0, 0.0), (0.0, 0.0, -1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


# ---- vectors and rigid transforms ----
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


def angle_deg(a, b, unsigned_axis=False):
    """Angle between two directions; unsigned_axis treats a and -a as the same axis."""
    c = _dot(_unit(a), _unit(b))
    c = abs(c) if unsigned_axis else c
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def T_from_Rt(R, t):
    return [[R[0][0], R[0][1], R[0][2], t[0]], [R[1][0], R[1][1], R[1][2], t[1]],
            [R[2][0], R[2][1], R[2][2], t[2]], [0.0, 0.0, 0.0, 1.0]]


def T_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def T_inv(T):
    R = [[T[j][i] for j in range(3)] for i in range(3)]
    t = [-sum(R[i][k] * T[k][3] for k in range(3)) for i in range(3)]
    return T_from_Rt(R, t)


def T_apply(T, p):
    return [T[i][0] * p[0] + T[i][1] * p[1] + T[i][2] * p[2] + T[i][3] for i in range(3)]


def T_rot(T, v):
    return [T[i][0] * v[0] + T[i][1] * v[1] + T[i][2] * v[2] for i in range(3)]


def T_pos(T):
    return [T[0][3], T[1][3], T[2][3]]


def T_col(T, j):
    return [T[0][j], T[1][j], T[2][j]]


def R_axis_angle(axis, deg):
    x, y, z = _unit(axis)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    C = 1 - c
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]


def R_from_quat(q, order="wxyz"):
    if order == "wxyz":
        w, x, y, z = q
    elif order == "xyzw":
        x, y, z, w = q
    else:
        raise ValueError(f"unknown quaternion order {order!r}")
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def pose7_to_T(pose, order="wxyz"):
    return T_from_Rt(R_from_quat(pose[3:7], order), pose[:3])


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """4x4 camera-to-parent pose (opencv axes: z forward, y down) at eye looking at target."""
    z = _unit(_sub(target, eye))
    x = _unit(_cross(z, list(up)))
    y = _cross(z, x)
    return T_from_Rt([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]], eye)


def T_residual(A, B):
    """(translation m, rotation deg) between two poses."""
    D = T_mul(T_inv(A), B)
    tr = max(-1.0, min(1.0, (D[0][0] + D[1][1] + D[2][2] - 1) / 2))
    return _norm(T_pos(D)), math.degrees(math.acos(tr))


# ---- cameras (same conventions as active_geometry) ----
def _cam(cam):
    K = [[float(x) for x in row] for row in cam["K"]]
    T = [[float(x) for x in row] for row in cam["T_w2c"]]
    conv = cam.get("convention", "opencv")
    if conv == "opengl":
        T = T_mul([list(r) for r in _FLIP], T)
    elif conv != "opencv":
        raise ValueError(f"unknown camera convention {conv!r}")
    return K, T


def _project(c, p):
    K, T = c
    x, y, z = T_apply(T, p)
    if z <= 1e-12:
        return None
    return K[0][0] * x / z + K[0][1] * y / z + K[0][2], K[1][1] * y / z + K[1][2], z


def _backproject(c, u, v, d):
    K, T = c
    y = (v - K[1][2]) / K[1][1]
    x = (u - K[0][2] - K[0][1] * y) / K[0][0]
    return _cam_to_world(T, [x * d, y * d, d])


def _cam_to_world(T, p):
    """inv(T_w2c) applied to a camera-frame point."""
    q = [p[i] - T[i][3] for i in range(3)]
    return [T[0][j] * q[0] + T[1][j] * q[1] + T[2][j] * q[2] for j in range(3)]


def project(cam, xyz):
    """(u, v, z) of a world point, or None behind the camera (as active_geometry.project)."""
    return _project(_cam(cam), xyz)


def backproject(cam, uv, depth):
    """World point at opencv depth along pixel uv (as active_geometry.backproject)."""
    return _backproject(_cam(cam), float(uv[0]), float(uv[1]), float(depth))


def _depth_residual(c, depth, xyz):
    pr = _project(c, xyz)
    if pr is None:
        return None
    u, v, z = pr
    iu, iv = int(round(u)), int(round(v))
    if not (0 <= iv < len(depth) and 0 <= iu < len(depth[0])):
        return None
    d = depth[iv][iu]
    if not (d > 0) or d != d or d == float("inf"):
        return None
    return abs(d - z)


# ---- what moved with the gripper ----
def in_box(p, lo, hi):
    return all(lo[i] <= p[i] <= hi[i] for i in range(3))


def carried_points(depth_b, cam_b, depth_a, cam_a, T_w_ee_b, T_w_ee_a, tol_m=0.002, stride=1, min_motion_m=None,
                   exclude_boxes_ee=(), max_range_m=0.25):
    """Points seen before (depth_b, cam_b) a known gripper motion that reappear after it (depth_a, cam_a) exactly where
    the motion carries them and not where they were: the grasped object (and the fingers, removed with
    exclude_boxes_ee, boxes (lo, hi) in the gripper frame for the jaws at their current opening). Works for a wrist
    camera (cam_a = cam_b moved with the gripper) and a fixed camera alike. The motion must displace every candidate
    point by >= min_motion_m (default 3 tol_m) and should change the background's depth (a lift along a wrist
    camera's view does; a pure sideways slide over a flat table does not): a pixel that "stayed put" also explains, or
    whose stayed-put prediction cannot be tested (out of view, no depth), is counted ambiguous, never carried.
    Returns {"points_ee" (gripper frame, after the motion), "n_valid", "n_carried", "n_ambiguous", "n_excluded"}."""
    cb, ca = _cam(cam_b), _cam(cam_a)
    D = T_mul(T_w_ee_a, T_inv(T_w_ee_b))
    to_ee = T_inv(T_w_ee_a)
    min_motion = 3 * tol_m if min_motion_m is None else min_motion_m
    pts, n_valid, n_amb, n_excl = [], 0, 0, 0
    for v in range(0, len(depth_b), stride):
        row = depth_b[v]
        for u in range(0, len(row), stride):
            d = row[u]
            if not (d > 0) or d == float("inf"):
                continue
            n_valid += 1
            p = _backproject(cb, u, v, d)
            q = T_apply(D, p)
            if _norm(_sub(q, p)) < min_motion:
                n_amb += 1
                continue
            rc = _depth_residual(ca, depth_a, q)
            if rc is None or rc > tol_m:
                continue
            rs = _depth_residual(ca, depth_a, p)
            if rs is None or rs <= tol_m:  # "it stayed put" fits too, or cannot be tested (out of view, no depth)
                n_amb += 1
                continue
            pe = T_apply(to_ee, q)
            if _norm(pe) > max_range_m:
                continue
            if any(in_box(pe, lo, hi) for lo, hi in exclude_boxes_ee):
                n_excl += 1
                continue
            pts.append(pe)
    return {"points_ee": pts, "n_valid": n_valid, "n_carried": len(pts), "n_ambiguous": n_amb, "n_excluded": n_excl}


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def trim_outliers(points, k=4.0, floor_m=0.005):
    """Drops points farther than k median-absolute-deviations (at least floor_m) from the coordinate-wise median."""
    if len(points) < 5:
        return list(points)
    med = [_median([p[i] for p in points]) for i in range(3)]
    dist = [_norm(_sub(p, med)) for p in points]
    cut = max(floor_m, _median(dist) + k * _median([abs(d - _median(dist)) for d in dist]))
    return [p for p, d in zip(points, dist) if d <= cut]


def _power(C, start, iters=200):
    v = _unit(start)
    for _ in range(iters):
        w = [sum(C[i][j] * v[j] for j in range(3)) for i in range(3)]
        if _norm(w) < 1e-18:
            break
        v = _unit(w)
    lam = _dot(v, [sum(C[i][j] * v[j] for j in range(3)) for i in range(3)])
    return v, lam


def principal_axes(points):
    """(centroid, [e1, e2, e3], [l1, l2, l3]): eigenvectors of the covariance, largest variance first."""
    n = len(points)
    c = [sum(p[i] for p in points) / n for i in range(3)]
    C = [[sum((p[i] - c[i]) * (p[j] - c[j]) for p in points) / n for j in range(3)] for i in range(3)]
    e1, l1 = _power(C, max(C, key=_norm) if max(_norm(r) for r in C) > 0 else [1.0, 0.0, 0.0])
    C2 = [[C[i][j] - l1 * e1[i] * e1[j] for j in range(3)] for i in range(3)]
    start = _cross(e1, [1.0, 0.0, 0.0]) if abs(e1[0]) < 0.9 else _cross(e1, [0.0, 1.0, 0.0])
    e2, l2 = _power(C2, start)
    e2 = _unit(_sub(e2, _mul(e1, _dot(e2, e1))))
    e3 = _cross(e1, e2)
    l3 = _dot(e3, [sum(C[i][j] * e3[j] for j in range(3)) for i in range(3)])
    return c, [e1, e2, e3], [l1, max(l2, 0.0), max(l3, 0.0)]


def _quantile(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def inhand_pose(points_ee, grasp_center_ee=(0.0, 0.0, 0.0), min_points=20, tip_quantile=0.99, width_ref=(0.0, 0.0, 1.0)):
    """Grasped-object geometry in the gripper frame from carried points: axis (the principal direction, pointing from
    the grasp center toward the far end), center (on the axis line: the mid-range of the cross-section in the
    principal frame, not the mean, because one view sees only the near faces and their mean sits off the centerline),
    tip (the far end on that line), width axis (second principal direction, sign toward width_ref), length
    (2%..tip_quantile extent along the axis) and elongation sqrt(l1 / l2) (below ~2 the axis is not well defined)."""
    pts = trim_outliers(points_ee)
    if len(pts) < min_points:
        return {"ok": False, "reason": f"{len(pts)} carried points < {min_points}", "n": len(pts)}
    c, (e1, e2, e3), (l1, l2, _) = principal_axes(pts)
    g = list(grasp_center_ee)
    s = [_dot(_sub(p, g), e1) for p in pts]
    if abs(_quantile(s, tip_quantile)) < abs(_quantile(s, 1 - tip_quantile)):
        e1, s = _mul(e1, -1.0), [-x for x in s]
    if _dot(e2, list(width_ref)) < 0:
        e2 = _mul(e2, -1.0)
    for e in (e2, e3):
        r = [_dot(_sub(p, c), e) for p in pts]
        c = _add(c, _mul(e, 0.5 * (_quantile(r, 0.02) + _quantile(r, 0.98))))
    s_tip, s_back = _quantile(s, tip_quantile), _quantile(s, 0.02)
    sc = _dot(_sub(c, g), e1)
    tip = _add(c, _mul(e1, s_tip - sc))
    return {"ok": True, "n": len(pts), "center": c, "axis": e1, "width_axis": e2, "tip": tip,
            "length_m": s_tip - s_back, "elongation": math.sqrt(l1 / l2) if l2 > 1e-18 else float("inf"),
            "T_ee_obj": object_frame(tip, e1, e2)}


def object_frame(origin, x_axis, z_hint):
    """4x4 object frame: origin, x along x_axis, z the part of z_hint orthogonal to x, y = z x x."""
    x = _unit(x_axis)
    z = _unit(_sub(z_hint, _mul(x, _dot(z_hint, x))))
    y = _cross(z, x)
    return T_from_Rt([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]], origin)


def grasp_verdict(jaw, commanded=0.0, empty_band=0.005, settled=True, n_carried=None, min_carried=15):
    """held | empty | unknown. jaw: the normalized jaw reading (or opening); a close that ends within empty_band of the
    commanded closure met no object. A jaw stopped short is held only once settled and, when a carried-point count is
    available, only if the object moved with the gripper (a jaw resting on the table or on a neighbor also stops)."""
    if jaw <= commanded + empty_band:
        return "empty"
    if not settled:
        return "unknown"
    if n_carried is not None and n_carried < min_carried:
        return "unknown"
    return "held"


# ---- handover ----
def grasp_on_axis(s_m, roll_deg=0.0):
    """Receiver grasp in the object frame: s_m along the object axis from the object origin (the tip: s < 0 is toward
    the source gripper), gripper axes = object axes rotated roll_deg about the object axis (roll 0: approach along
    +z_obj = the width axis, jaws across y_obj = the thickness)."""
    return T_from_Rt(R_axis_angle([1.0, 0.0, 0.0], roll_deg), [s_m, 0.0, 0.0])


def handover_plan(T_w_src, T_src_obj, T_obj_grasp, standoff_m=0.04, approach_ee=(0.0, 0.0, 1.0)):
    """Receiver pose T_w_dst = T_w_src T_src_obj T_obj_grasp from the measured in-hand pose T_src_obj (inhand_pose's
    T_ee_obj), and a pre-pose standoff_m back along the receiver's approach axis (approach_ee in its own frame)."""
    T_w_obj = T_mul(T_w_src, T_src_obj)
    T_w_dst = T_mul(T_w_obj, T_obj_grasp)
    a = _unit(T_rot(T_w_dst, list(approach_ee)))
    pre = [row[:] for row in T_w_dst]
    for i in range(3):
        pre[i][3] -= standoff_m * a[i]
    return {"T_w_obj": T_w_obj, "T_w_dst": T_w_dst, "T_w_pre": pre, "approach": a}


def handover_residual(T_obj_grasp, T_dst_obj_measured, tol_m=0.003, tol_deg=8.0, axis_only=True):
    """After the handover the receiver re-measures the object (inhand_pose in its own frame); compares with the planned
    T_dst_obj = inv(T_obj_grasp). axis_only compares the axis direction only (symmetric shafts)."""
    planned = T_inv(T_obj_grasp)
    if axis_only:
        # the measured origin is the tip; compare the tip position and the axis direction
        dt = _norm(_sub(T_pos(planned), T_pos(T_dst_obj_measured)))
        da = angle_deg(T_col(planned, 0), T_col(T_dst_obj_measured, 0), unsigned_axis=True)
    else:
        dt, da = T_residual(planned, T_dst_obj_measured)
    return {"ok": dt <= tol_m and da <= tol_deg, "trans_m": dt, "rot_deg": da}


# ---- moving objects ----
def fit_velocity(samples):
    """Least-squares constant-velocity track over samples [(t, xyz)] (>= 3; t in env steps). Returns {"t0" (mean t),
    "p0" (position at t0), "v" (per step), "rms_m", "v_se" (standard error of each velocity component, m/step)}."""
    if len(samples) < 3:
        raise ValueError("need >= 3 samples: two give no error estimate and amplify noise by 1/dt")
    ts = [float(t) for t, _ in samples]
    t0 = sum(ts) / len(ts)
    stt = sum((t - t0) ** 2 for t in ts)
    if stt <= 0:
        raise ValueError("samples share one time")
    p0, v = [], []
    for i in range(3):
        xs = [float(p[i]) for _, p in samples]
        m = sum(xs) / len(xs)
        v.append(sum((t - t0) * (x - m) for t, x in zip(ts, xs)) / stt)
        p0.append(m)
    res = [_norm(_sub(p, _add(p0, _mul(v, t - t0)))) for t, p in zip(ts, [s[1] for s in samples])]
    rms = math.sqrt(sum(r * r for r in res) / max(1, len(res) - 2))
    return {"t0": t0, "p0": p0, "v": v, "rms_m": rms, "v_se": rms / math.sqrt(stt)}


def track_at(track, t):
    return _add(track["p0"], _mul(track["v"], float(t) - track["t0"]))


def fit_move_time(pairs, prior=(12.0, 150.0)):
    """steps = a + b * distance_m, least squares over observed (distance_m, executed_steps) moves; the prior until two
    distinct distances are seen."""
    pairs = [(float(d), float(s)) for d, s in pairs if s is not None]
    if len(pairs) < 2 or max(d for d, _ in pairs) - min(d for d, _ in pairs) < 1e-3:
        a, b = prior
    else:
        md = sum(d for d, _ in pairs) / len(pairs)
        ms = sum(s for _, s in pairs) / len(pairs)
        b = sum((d - md) * (s - ms) for d, s in pairs) / sum((d - md) ** 2 for d, _ in pairs)
        a = ms - b * md
    return lambda dist: max(1.0, a + b * dist)


def intercept(track, ee_xyz, t_now, move_time, hover_m=0.05, descend_steps=None, approach=(0.0, 0.0, -1.0),
              offset=(0.0, 0.0, 0.0), slack_steps=5.0, max_iter=50):
    """Coarse plan: the earliest time t_hit at which the gripper can be at the object (track_at(track, t_hit) +
    offset) having first reached a hover point hover_m back along approach and then descended to it: the fixed point
    of t = t_now + move_time(|hover(t) - ee|) + descend + slack. Converges when the object is slower than the gripper
    (move_time slope * |v| < 1). Use: move to "hover" while tracking continues; at the hover refit the track over all
    samples and retime() the descent (the extrapolation horizon shrinks to the descent); hold until its t_descend;
    move to its "grasp"; verify the arrival (micro_search.classify_outcome); only then close the jaws, as its own
    step."""
    a = _unit(list(approach))
    desc = move_time(hover_m) if descend_steps is None else float(descend_steps)
    t, ok, it = float(t_now) + desc, False, 0
    for it in range(1, max_iter + 1):
        grasp = _add(track_at(track, t), list(offset))
        hover = _sub(grasp, _mul(a, hover_m))
        t_new = float(t_now) + move_time(_norm(_sub(hover, ee_xyz))) + desc + slack_steps
        if abs(t_new - t) < 0.25:
            t, ok = t_new, True
            break
        t = t_new
    grasp = _add(track_at(track, t), list(offset))
    hover = _sub(grasp, _mul(a, hover_m))
    se = track["rms_m"] + _norm([track["v_se"]] * 3) * abs(t - track["t0"])
    return {"ok": ok, "iters": it, "t_hit": t, "t_descend": t - desc, "grasp": grasp, "hover": hover,
            "pos_se_m": se}


def retime(track, grasp_xyz, hover_xyz, t_now, move_time, offset=(0.0, 0.0, 0.0), close_steps=0.0, max_iter=50):
    """At the hover, with the track refit over all samples: when the object passes the planned grasp point (closest
    approach), the corrected grasp point there and when to start the descent from hover_xyz (its duration from
    move_time; calibrate it on this leg's own past executed_steps, which vary far less than moves in general). If that
    start is already past (the coarse plan was late), catch up instead: the earliest t with
    t = t_now + move_time(|track(t) - hover|), descending at once (late=True, catch_up_m = how far downstream).
    comove_to: where to move while the jaws close over close_steps, so the gripper keeps pace with the object."""
    v, off = track["v"], list(offset)
    vv = _dot(v, v)
    pt = lambda t: _add(track_at(track, t), off)  # noqa: E731
    desc = lambda t: move_time(_norm(_sub(pt(t), hover_xyz)))  # noqa: E731
    t_hit = float(t_now) if vv < 1e-12 else track["t0"] + _dot(_sub(_sub(grasp_xyz, off), track["p0"]), v) / vv
    late, ok = t_hit - desc(t_hit) < float(t_now), True
    if late:
        t, ok = max(t_hit, float(t_now)), False
        for _ in range(max_iter):
            t_new = float(t_now) + desc(t)
            if abs(t_new - t) < 0.25:
                t, ok = t_new, True
                break
            t = t_new
        t_hit = t
    grasp = pt(t_hit)
    return {"ok": ok, "late": late, "t_hit": t_hit, "t_descend": t_hit - desc(t_hit), "grasp": grasp,
            "comove_to": pt(t_hit + float(close_steps)), "catch_up_m": _norm(_sub(grasp, grasp_xyz)) if late else 0.0,
            "pos_se_m": track["rms_m"] / math.sqrt(3.0) + _norm([track["v_se"]] * 3) * abs(t_hit - track["t0"])}


# ---- robot handle adapters ----
def _lists(a):
    return a.tolist() if hasattr(a, "tolist") else a


def camera_from_ctx(ctx, name):
    c = ctx.camera(name)
    K = [[float(x) for x in row] for row in _lists(c["K"])]
    T = [[float(x) for x in row] for row in _lists(c["T_w2c"])]
    if len(T) == 3:
        T = T + [[0.0, 0.0, 0.0, 1.0]]
    return {"K": K, "T_w2c": T, "convention": c.get("convention", "opencv")}


def depth_m(ctx, name):
    fn = getattr(ctx, "depth", None)
    try:
        d = fn(name) if callable(fn) else None
    except Exception:  # noqa: BLE001 - no depth for this camera
        d = None
    if d is None:
        return None
    kind = getattr(getattr(d, "dtype", None), "kind", None)
    rows = _lists(d)
    if not rows or not hasattr(rows[0], "__len__"):
        return None
    mm = kind in ("i", "u") or (kind is None and all(isinstance(x, int) for x in rows[0]))
    nan = float("nan")

    def m(x):
        x = float(x) / 1000.0 if mm else float(x)
        return x if x > 0 and x != float("inf") else nan
    return [[m(x) for x in row] for row in rows]


def _rz_ry_rx(yaw, pitch, roll):
    return _matmul3(_matmul3(R_axis_angle([0, 0, 1], yaw), R_axis_angle([0, 1, 0], pitch)), R_axis_angle([1, 0, 0], roll))


def _matmul3(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def ee_rotation_source(ctx):
    """How a handle's end-effector rotation is read: "custom" (its own ee_rotation method), "top_down" or
    "euler_zyx" (see the module text)."""
    if callable(getattr(ctx, "ee_rotation", None)):
        return "custom"
    return "top_down" if getattr(ctx, "ee_frame", None) == "top_down" else "euler_zyx"


def ee_rotation_fn(ctx):
    src = ee_rotation_source(ctx)

    def ang(a, k):
        return float((a or {}).get(k, 0.0) or 0.0)
    if src == "custom":
        return lambda a: [[float(x) for x in row] for row in _lists(ctx.ee_rotation(a))]
    if src == "top_down":
        return lambda a: _matmul3(_matmul3(R_axis_angle([0, 0, 1], ang(a, "yaw_deg")), R_axis_angle([1, 0, 0], 180.0)),
                                  _matmul3(R_axis_angle([0, 1, 0], ang(a, "pitch_deg")),
                                           R_axis_angle([1, 0, 0], ang(a, "roll_deg"))))
    return lambda a: _rz_ry_rx(ang(a, "yaw_deg"), ang(a, "pitch_deg"), ang(a, "roll_deg"))


def ee_T(ctx, arm=None):
    st = ctx.ee_state(arm)
    p = [float(st[k]) for k in ("x", "y", "z")] if "x" in st else [float(x) for x in st["xyz"]]
    return T_from_Rt(ee_rotation_fn(ctx)(st), p)


def _pick_cam(ctx, arm, cam):
    if cam is not None:
        return cam
    names = []
    wc = getattr(ctx, "wrist_camera", None)
    if callable(wc):
        names.append(wc(arm))
    cams = getattr(ctx, "cameras", None)
    names += [c for c in (cams() if callable(cams) else []) if c not in names]
    for n in names:
        if depth_m(ctx, n) is not None:
            return n
    return None


def measure_inhand(ctx, arm=None, cam=None, wiggle_m=0.02, tol_m=0.002, stride=2, exclude_boxes_ee=(), min_points=20,
                   grasp_center_ee=(0.0, 0.0, 0.0), note="measure_inhand"):
    """Lifts the gripper by wiggle_m, finds the depth pixels that moved with it and fits the held object.
    Returns {"ok", "reason", "pose" (T_ee_obj), "tip_ee", "axis_ee", "length_m", "elongation", "n_carried",
    "n_valid", "moved_m", "cam", "arm"}; a miss is ok False with a reason, never an exception."""
    out = {"ok": False, "reason": None, "pose": None, "tip_ee": None, "axis_ee": None, "length_m": None,
           "elongation": None, "n_carried": 0, "n_valid": 0, "moved_m": 0.0, "cam": None, "arm": None}
    try:
        if arm is None:
            arms = list(getattr(ctx, "arms", None) or [None])
            arm = arms[0]
        out["arm"] = arm
        cam = _pick_cam(ctx, arm, cam)
        out["cam"] = cam
        if cam is None:
            return dict(out, reason="no_depth: no camera with depth")
        d_b, c_b, T_b = depth_m(ctx, cam), camera_from_ctx(ctx, cam), ee_T(ctx, arm)
        if d_b is None:
            return dict(out, reason=f"no_depth: {cam}")
        p = T_pos(T_b)
        kw = {"note": note} if note else {}
        mv = yield from ctx.move_ee([p[0], p[1], p[2] + float(wiggle_m)], arm=arm, **kw)
        st = str((mv or {}).get("status") or "done").lower()
        if st in ("unreachable", "invalid", "refused") or (mv or {}).get("refused"):
            return dict(out, reason=f"move_refused: {st}")
        d_a, c_a, T_a = depth_m(ctx, cam), camera_from_ctx(ctx, cam), ee_T(ctx, arm)
        if d_a is None:
            return dict(out, reason=f"no_depth after the move: {cam}")
        moved = _norm(_sub(T_pos(T_a), p))
        out["moved_m"] = moved
        if moved < 3 * float(tol_m):
            return dict(out, reason=f"moved {moved:.4f} m < {3 * float(tol_m):.4f} m")
        cp = carried_points(d_b, c_b, d_a, c_a, T_b, T_a, tol_m=tol_m, stride=stride, exclude_boxes_ee=exclude_boxes_ee)
        out.update(n_carried=cp["n_carried"], n_valid=cp["n_valid"])
        ih = inhand_pose(cp["points_ee"], grasp_center_ee=grasp_center_ee, min_points=min_points)
        if not ih["ok"]:
            return dict(out, reason=ih["reason"])
        return dict(out, ok=True, pose=ih["T_ee_obj"], tip_ee=ih["tip"], axis_ee=ih["axis"], length_m=ih["length_m"],
                    elongation=ih["elongation"])
    except Exception as e:  # noqa: BLE001 - a miss, never an exception in the program
        return dict(out, reason=f"error: {type(e).__name__}: {str(e)[:200]}")


# ---- selftest ----
def _box_surface(lo, hi, step):
    """Surface samples of an axis-aligned box (local frame)."""
    out = []
    n = [max(1, int(math.ceil((hi[i] - lo[i]) / step))) for i in range(3)]
    for ax in range(3):
        b, c = [i for i in range(3) if i != ax]
        for side in (lo[ax], hi[ax]):
            for i in range(n[b] + 1):
                for j in range(n[c] + 1):
                    p = [0.0, 0.0, 0.0]
                    p[ax] = side
                    p[b] = lo[b] + (hi[b] - lo[b]) * i / n[b]
                    p[c] = lo[c] + (hi[c] - lo[c]) * j / n[c]
                    out.append(p)
    return out


def _render(cam, pts, W, H):
    c = _cam(cam)
    z = [[0.0] * W for _ in range(H)]
    for p in pts:
        pr = _project(c, p)
        if pr is None:
            continue
        iu, iv = int(round(pr[0])), int(round(pr[1]))
        if 0 <= iu < W and 0 <= iv < H and (z[iv][iu] == 0.0 or pr[2] < z[iv][iu]):
            z[iv][iu] = pr[2]
    return z


def _scene(T_w_ee, T_ee_key, key_local, finger_local, table):
    return table + [T_apply(T_w_ee, T_apply(T_ee_key, p)) for p in key_local] + [T_apply(T_w_ee, p) for p in finger_local]


def selftest():
    import random
    n = bad = 0

    def check(name, cond, info=""):
        nonlocal n, bad
        n += 1
        if not cond:
            bad += 1
            print("FAIL", name, info)

    # transforms and cameras
    R = R_axis_angle([0.3, -0.2, 0.9], 37.0)
    T = T_from_Rt(R, [0.1, -0.2, 0.3])
    check("T_inv", T_residual(T_mul(T, T_inv(T)), T_from_Rt(R_axis_angle([0, 0, 1], 0), [0, 0, 0]))[0] < 1e-12)
    check("quat identity", R_from_quat([1, 0, 0, 0]) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]] and
          abs(R_from_quat([0, 0, 0, 1], "xyzw")[2][2] - 1) < 1e-12)
    qz = [math.cos(math.radians(45)), 0, 0, math.sin(math.radians(45))]
    check("quat 90 about z", abs(T_apply(pose7_to_T([0, 0, 0] + qz), [1, 0, 0])[1] - 1) < 1e-12)
    K = [[100.0, 0.0, 64.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]]
    cam = {"K": K, "T_w2c": T_inv(look_at([0.2, -0.3, 0.4], [0.0, 0.0, 0.05])), "convention": "opencv"}
    p = [0.03, 0.02, 0.07]
    u, v, d = project(cam, p)
    check("project/backproject", _norm(_sub(backproject(cam, (u, v), d), p)) < 1e-12)
    cam_gl = dict(cam, T_w2c=T_mul([list(r) for r in _FLIP], cam["T_w2c"]), convention="opengl")
    check("opengl convention", _norm(_sub(project(cam_gl, p), [u, v, d])) < 1e-9)
    try:
        import importlib.util
        import os
        import sys
        if importlib.util.find_spec("numpy") is None:
            raise ImportError("numpy")
        from x_harness.tools.geometry import active_geometry as geo
        gu, gv, gz = geo.project(cam, p)
        check("matches active_geometry", abs(gu - u) + abs(gv - v) + abs(gz - d) < 1e-9 and
              _norm(_sub(list(geo.backproject(cam, (u, v), d)), p)) < 1e-9)
    except ImportError:
        print("skip: numpy or active_geometry not importable")

    # a key pivoted 10 deg about the jaw axis and shifted 2-3 mm in the hand (what a fixed handover pose ignores)
    key_local = _box_surface([-0.050, -0.001, -0.004], [0.0, 0.001, 0.004], 0.0004)  # tip at the origin, axis +x
    fingers = (([-0.006, 0.001, -0.030], [0.006, 0.009, 0.004]), ([-0.006, -0.009, -0.030], [0.006, -0.001, 0.004]))
    finger_local = [q for lo, hi in fingers for q in _box_surface(lo, hi, 0.001)]
    grasp_on_key = [-0.045, 0.0, 0.0]
    R_key = R_axis_angle([0, 1, 0], 10.0)
    t_key = _sub([-0.002, 0.0, 0.003], T_rot(T_from_Rt(R_key, [0, 0, 0]), grasp_on_key))
    T_ee_key = T_from_Rt(R_key, t_key)
    tip_true, axis_true = T_pos(T_ee_key), T_col(T_ee_key, 0)
    table = [[x * 0.002, y * 0.002, 0.0] for x in range(-80, 140) for y in range(-110, 120)]
    table += [T_apply(T_from_Rt(R_axis_angle([0, 0, 1], 20), [0.09, 0.07, 0.0]), q)
              for q in _box_surface([0.0, 0.0, 0.0], [0.04, 0.03, 0.025], 0.0015)]
    R_down = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    T_b = T_from_Rt(R_down, [0.0, 0.0, 0.06])
    T_a = T_mul(T_from_Rt(R_axis_angle([0, 0, 1], 4.0), [0.005, 0.003, 0.0]), T_from_Rt(R_down, [0.0, 0.0, 0.10]))
    excl = [(_sub(lo, [0.002] * 3), _add(hi, [0.002] * 3)) for lo, hi in fingers]
    naive_tip = [0.0, 0.0, 0.0]
    naive_tip = _sub(naive_tip, grasp_on_key)  # nominal: key grasped at the commanded point, nominal orientation
    W, H = 128, 96
    results = {}
    for name, T_ee_cam, fixed_T_w_cam, Kc in (
            ("wrist", look_at([0.0, 0.05, -0.06], [0.03, 0.0, 0.0], up=(0.0, 0.0, -1.0)), None, K),
            ("fixed", None, look_at([0.28, -0.25, 0.32], [0.02, 0.0, 0.07]),
             [[240.0, 0.0, 64.0], [0.0, 240.0, 48.0], [0.0, 0.0, 1.0]])):
        cams = []
        for T_w_ee in (T_b, T_a):
            T_w_cam = fixed_T_w_cam if fixed_T_w_cam is not None else T_mul(T_w_ee, T_ee_cam)
            cams.append({"K": Kc, "T_w2c": T_inv(T_w_cam)})
        db = _render(cams[0], _scene(T_b, T_ee_key, key_local, finger_local, table), W, H)
        da = _render(cams[1], _scene(T_a, T_ee_key, key_local, finger_local, table), W, H)
        cp = carried_points(db, cams[0], da, cams[1], T_b, T_a, exclude_boxes_ee=excl)
        ih = inhand_pose(cp["points_ee"], width_ref=[0.0, 0.0, 1.0])
        results[name] = ih
        if not ih["ok"]:
            check(f"{name}: in-hand pose", False, ih.get("reason"))
            continue
        tip_err = _norm(_sub(ih["tip"], tip_true))
        ax_err = angle_deg(ih["axis"], axis_true)
        print(f"{name}: carried {cp['n_carried']} of {cp['n_valid']} (ambiguous {cp['n_ambiguous']}, fingers "
              f"{cp['n_excluded']}); tip error {tip_err * 1000:.2f} mm, axis error {ax_err:.2f} deg; nominal-pose tip "
              f"error {_norm(_sub(naive_tip, tip_true)) * 1000:.2f} mm")
        check(f"{name}: no background", all(abs(q[1]) < 0.003 for q in cp["points_ee"]) and cp["n_carried"] > 50,
              max(abs(q[1]) for q in cp["points_ee"]))
        check(f"{name}: tip within 1.5 mm", tip_err < 0.0015, tip_err)
        check(f"{name}: axis within 2 deg", ax_err < 2.0, ax_err)
        check(f"{name}: verdict held", grasp_verdict(0.03, n_carried=cp["n_carried"]) == "held")
    # an empty hand: only the (excluded) fingers move with the gripper
    db = _render(cams[0], table + [T_apply(T_b, q) for q in finger_local], W, H)
    da = _render(cams[1], table + [T_apply(T_a, q) for q in finger_local], W, H)
    cp = carried_points(db, cams[0], da, cams[1], T_b, T_a, exclude_boxes_ee=excl)
    check("empty hand", cp["n_carried"] < 15 and not inhand_pose(cp["points_ee"])["ok"] and
          grasp_verdict(0.03, n_carried=cp["n_carried"]) == "unknown", cp["n_carried"])
    check("verdict empty", grasp_verdict(0.0) == "empty" and grasp_verdict(0.2, settled=False) == "unknown")
    # a pure sideways slide over the flat table is reported ambiguous for a wrist camera, never as carried table
    T_slide = T_from_Rt(R_down, [0.02, 0.0, 0.06])
    T_ee_cam = look_at([0.0, 0.0, -0.10], [0.0, 0.0, 0.0], up=(1.0, 0.0, 0.0))
    cs = [{"K": K, "T_w2c": T_inv(T_mul(T_w, T_ee_cam))} for T_w in (T_b, T_slide)]
    flat = [[x * 0.001, y * 0.001, 0.0] for x in range(-120, 140) for y in range(-100, 100)]
    cp = carried_points(_render(cs[0], flat, W, H), cs[0], _render(cs[1], flat, W, H), cs[1], T_b, T_slide)
    check("slide: no false carried", cp["n_carried"] < 0.02 * cp["n_valid"], (cp["n_carried"], cp["n_valid"]))

    # handover from the measured pose vs the nominal one
    ih = results.get("wrist")
    if ih and ih["ok"]:
        T_w_src = T_a
        T_obj_grasp = grasp_on_axis(-0.012)
        real_point = T_apply(T_w_src, T_apply(T_ee_key, [-0.012, 0.0, 0.0]))
        plan = handover_plan(T_w_src, ih["T_ee_obj"], T_obj_grasp)
        T_nom = T_from_Rt([[1, 0, 0], [0, 1, 0], [0, 0, 1]], naive_tip)
        plan_nom = handover_plan(T_w_src, T_nom, T_obj_grasp)
        e_meas = _norm(_sub(T_pos(plan["T_w_dst"]), real_point))
        e_nom = _norm(_sub(T_pos(plan_nom["T_w_dst"]), real_point))
        print(f"handover: receiver grasp point error {e_meas * 1000:.2f} mm (measured pose) vs {e_nom * 1000:.2f} mm "
              f"(nominal pose)")
        check("handover measured < 1.5 mm", e_meas < 0.0015, e_meas)
        check("handover nominal > 3 mm", e_nom > 0.003, e_nom)
        check("pre-pose standoff", abs(_norm(_sub(T_pos(plan["T_w_pre"]), T_pos(plan["T_w_dst"]))) - 0.04) < 1e-12)
        T_w_key = T_mul(T_w_src, T_ee_key)
        meas = T_mul(T_inv(plan["T_w_dst"]), T_w_key)
        check("residual ok", handover_residual(T_obj_grasp, meas)["ok"])
        slip = T_mul(T_from_Rt(R_axis_angle([0, 0, 1], 0), [0.006, 0.0, 0.0]), meas)
        check("residual catches 6 mm slip", not handover_residual(T_obj_grasp, slip)["ok"])

    # conveyor intercept with move durations steps = 3.5 + 98 d (residual sd 7.8; the hover-to-grasp descent takes
    # 11 to 14 steps). Baseline: velocity from 2 samples 6 steps apart, a hover with a 20-step lead, a wait, then
    # one move to x_now + 16 v that also closes the jaws. This module: a 3-sample least-squares track, intercept(),
    # 2 more samples at the hover, retime(), a descent timed by the leg's own history
    rng = random.Random(7)
    real_mt = lambda d: max(3.0, 3.5 + 98.0 * d)  # noqa: E731
    desc_mt = fit_move_time([(dd, real_mt(dd) + rng.gauss(0, 1.2)) for dd in (0.04, 0.06, 0.05, 0.07, 0.055)])
    check("move time fit", abs(desc_mt(0.06) - real_mt(0.06)) < 2.0, desc_mt(0.06))
    hover_mt = fit_move_time([], prior=(3.5, 98.0))
    clamp = lambda x, lo, hi: min(hi, max(lo, x))  # noqa: E731
    summary = {}
    for sd in (0.001, 0.002, 0.004):
        ok_new = ok_old = late = 0
        for _ in range(300):
            v = [rng.uniform(0.0018, 0.0042), 0.0, 0.0]
            x0 = [rng.uniform(-0.12, -0.06), rng.uniform(0.0, 0.15), 0.78]
            obj = lambda t: _add(x0, _mul(v, t))  # noqa: E731
            observe = lambda t: (t, _add(obj(t), [rng.gauss(0, sd), rng.gauss(0, sd), 0.0]))  # noqa: E731
            ee = [0.30 + rng.gauss(0, 0.02), -0.35 + rng.gauss(0, 0.02), 0.92]
            s0, s1 = observe(0), observe(6)
            # the two-sample baseline
            vx = clamp((s1[1][0] - s0[1][0]) / 6.0, 0.0018, 0.0042)
            bx, by = s1[1][0], s1[1][1]
            hover = [clamp(bx + vx * 20.0, 0.02, 0.36), by, 0.835]
            t = 6 + max(3.0, real_mt(_norm(_sub(hover, ee))) + rng.gauss(0, 7.8))
            x_est = bx + vx * (t - 6)
            if hover[0] - x_est > 0.045:
                t += int(clamp((hover[0] - x_est - 0.035) / max(0.002, vx), 1, 18))
                x_est = bx + vx * (t - 6)
            grasp = [clamp(x_est + vx * 16.0, 0.02, 0.41), by, 0.78]
            t += max(3.0, real_mt(_norm(_sub(grasp, hover))) + rng.gauss(0, 1.2))
            e = _sub(obj(t), grasp)
            ok_old += abs(e[0]) <= 0.008 and abs(e[1]) <= 0.008
            # this module
            obs = [s0, s1, observe(12)]
            plan = intercept(fit_velocity(obs), ee, 12, hover_mt, hover_m=0.055, descend_steps=desc_mt(0.055))
            t = 12 + max(3.0, real_mt(_norm(_sub(plan["hover"], ee))) + rng.gauss(0, 7.8))
            obs += [observe(t), observe(t + 3)]
            t += 3
            rt = retime(fit_velocity(obs), plan["grasp"], plan["hover"], t, desc_mt)
            late += rt["late"]
            t = max(t, rt["t_descend"]) + real_mt(_norm(_sub(rt["grasp"], plan["hover"]))) + rng.gauss(0, 1.2)
            e = _sub(obj(t), rt["grasp"])
            ok_new += rt["ok"] and abs(e[0]) <= 0.008 and abs(e[1]) <= 0.008
        summary[sd] = (ok_new, ok_old, late)
        print(f"intercept, detection noise {sd * 1000:.0f} mm (300 synthetic conveyors, capture <= 8 mm): tracked "
              f"{ok_new}/300 (late at the hover {late}) vs two-sample baseline {ok_old}/300")
    ok_new, ok_old, _ = summary[0.002]
    check("intercept gain at 2 mm noise", ok_new >= 0.85 * 300 and ok_new > 1.5 * ok_old, (ok_new, ok_old))
    try:
        fit_velocity(obs[:2])
        check("fit_velocity rejects 2 samples", False)
    except ValueError:
        check("fit_velocity rejects 2 samples", True)

    # handle adapters over the same synthetic scene: a wrist camera rigid on the EE, measure_inhand's lift
    T_ee_cam = look_at([0.0, 0.05, -0.06], [0.03, 0.0, 0.0], up=(0.0, 0.0, -1.0))

    class FakeCtx:
        def __init__(self, frame, mm=False, key=True, depth=True, refuse=False, angles=None):
            self.ee_frame, self.mm, self.key, self.has_depth, self.refuse = frame, mm, key, depth, refuse
            self.arms = ("arm",)
            self.st = dict({"x": 0.0, "y": 0.0, "z": 0.06, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0},
                           **(angles or {}))

        def ee_state(self, arm=None):
            return dict(self.st)

        def wrist_camera(self, arm=None):
            return "hand"

        def cameras(self):
            return ["hand"]

        def camera(self, name):
            T = T_inv(T_mul(ee_T(self), T_ee_cam))
            return {"K": K, "T_w2c": T[:3] if self.ee_frame == "top_down" else T, "convention": "opencv"}

        def depth(self, name):
            if not self.has_depth:
                return None
            T_w = ee_T(self)
            pts = _scene(T_w, T_ee_key, key_local if self.key else [], finger_local, table)
            z = _render(camera_from_ctx(self, name), pts, W, H)
            return [[int(round(x * 1000)) for x in row] for row in z] if self.mm else z

        def move_ee(self, xyz, arm=None, **kw):
            out = yield {"control": "move", "xyz": list(xyz), **kw}
            return out

        def execute(self, a):
            if self.refuse:
                return {"status": "unreachable", "refused": True}
            self.st.update(x=a["xyz"][0], y=a["xyz"][1], z=a["xyz"][2])
            return {"status": "done"}

    def run(ctx, **kw):
        g = measure_inhand(ctx, exclude_boxes_ee=excl, stride=1, wiggle_m=0.04, **kw)
        try:
            a = next(g)
            while True:
                a = g.send(ctx.execute(a))
        except StopIteration as stop:
            return stop.value

    for label, ctx, tol in (("top_down, int16 mm depth, 3x4 T_w2c", FakeCtx("top_down", mm=True), 0.003),
                            ("euler_zyx, metres", FakeCtx("euler_zyx", angles={"roll_deg": 180.0}), 0.0015)):
        check(f"ee_T {label}", T_residual(ee_T(ctx), T_b)[0] < 1e-12 and T_residual(ee_T(ctx), T_b)[1] < 1e-6)
        r = run(ctx)
        e_tip = _norm(_sub(r["tip_ee"], tip_true)) if r["ok"] else None
        print(f"measure_inhand ({label}): ok {r['ok']}, carried {r['n_carried']}, tip error "
              f"{'-' if e_tip is None else f'{e_tip * 1000:.2f} mm'}")
        check(f"measure_inhand {label}", r["ok"] and e_tip < tol and angle_deg(r["axis_ee"], axis_true) < 3.0 and
              abs(r["moved_m"] - 0.04) < 1e-9 and r["cam"] == "hand", r.get("reason"))
    r = run(FakeCtx("top_down", key=False))
    check("measure_inhand empty hand: a miss", not r["ok"] and "carried points" in r["reason"], r["reason"])
    r = run(FakeCtx("top_down", depth=False))
    check("measure_inhand no depth", not r["ok"] and r["reason"].startswith("no_depth") and r["cam"] is None)
    r = run(FakeCtx("top_down", refuse=True))
    check("measure_inhand refused move", not r["ok"] and r["reason"].startswith("move_refused"))
    r = run(type("Broken", (), {"arms": ("arm",), "cameras": lambda self: ["c"], "depth": lambda self, n: [[1.0]],
                                "camera": lambda self, n: 1 / 0})())
    check("measure_inhand error is a miss", not r["ok"] and r["reason"].startswith("error: ZeroDivisionError"))
    dm = depth_m(type("D", (), {"depth": lambda self, n: [[0, 1234], [500, 0]]})(), "c")
    check("depth_m mm", dm[0][1] == 1.234 and dm[1][0] == 0.5 and dm[0][0] != dm[0][0] and dm[1][1] != dm[1][1])
    check("depth_m metres, absent", depth_m(type("D", (), {"depth": lambda self, n: [[0.5, -1.0]]})(), "c")[0][0] == 0.5
          and depth_m(type("D", (), {"depth": lambda self, n: None})(), "c") is None)
    down90 = ee_rotation_fn(type("C", (), {"ee_frame": "top_down"})())({"yaw_deg": 90.0})
    want = _matmul3(R_axis_angle([0, 0, 1], 90.0), R_axis_angle([1, 0, 0], 180.0))
    check("top_down rotation", max(abs(down90[i][j] - want[i][j]) for i in range(3) for j in range(3)) < 1e-12)
    own = type("C", (), {"ee_rotation": lambda self, state: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})()
    check("custom rotation", ee_rotation_source(own) == "custom" and
          ee_rotation_source(type("C", (), {})()) == "euler_zyx" and
          ee_rotation_fn(own)({"pitch_deg": 30.0}) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    print(f"{n} checks, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(selftest())

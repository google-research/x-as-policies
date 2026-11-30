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

"""Pinhole multi-view geometry and proprioceptive contact primitives. Pure numpy; nothing here knows a task, a
benchmark or a robot beyond what the caller passes in.

Camera model. A camera is a dict {"K": 3x3 intrinsics, "T_w2c": 4x4 world-to-camera, "convention": "opencv" |
"opengl"}. "opencv" (the default) means +x right, +y down, +z forward (the optical axis); "opengl" (MuJoCo's) means +x
right, +y up, looking along -z, and is converted on use. Pixels are (u, v) = (column, row), depth is the z of the point
in the opencv camera frame (meters).

Pure functions (deterministic):
  pixel_ray(cam, uv) -> (origin, unit direction) in world
  project(cam, xyz) -> (u, v, z);  backproject(cam, uv, depth) -> xyz
  triangulate_rays(cam1, uv1, cam2, uv2, depth1=None, depth2=None) -> {"xyz", "skew_m", "ok", ...}
  triangulate_views(cams, uvs) -> {"xyz", "rms_m", "ok", ...}       (least squares over N >= 2 rays)
  look_at(eye, target, up) -> 4x4 camera-to-world (opencv)          stereo_viewpoints(target, ...) -> two of them
  camera_pose_to_ee(T_w_cam, T_ee_cam) -> 4x4 end-effector pose for a camera pose (eye-in-hand)
  SpiralInsert: the compliant-insertion state machine (commanded vs achieved residual along the axis)
  arc_waypoints(handle_xyz, pivot_xyz, hinge_axis, sweep_deg, n) / ArcFollower: hinge trajectories with stall checks
  view_residual / solve_view(cam_of_x, x0, eye, target): the numeric inverse that places an eye-in-hand camera
  through the robot's own forward model.

Closed-loop helpers (generators over a robot handle ctx, see x_harness/tools/geometry/__init__.py):
  eye_in_hand_stereo(ctx, approx_xyz, locate, arm=None, baseline_m=0.06, standoff_m=0.18)
  look_closer(ctx, target_xyz, arm=None, standoff_m=0.16, locate=None)
  compliant_insert(ctx, target_xyz, axis_world, depth_m, arm=None, ...)
  articulated_arc(ctx, handle_xyz, pivot_xyz, hinge_axis, sweep_deg, arm=None, ...)
"""
import math

import numpy as np

_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
MIN_RAY_ANGLE_DEG = 1.0
MAX_SKEW_M = 0.01


# ---- cameras ----
def _as_cam(cam):
    K = np.asarray(cam["K"], dtype=float).reshape(3, 3)
    T = np.asarray(cam["T_w2c"], dtype=float).reshape(4, 4)
    conv = cam.get("convention", "opencv")
    if conv == "opengl":
        T = _FLIP @ T
    elif conv != "opencv":
        raise ValueError(f"unknown camera convention {conv!r}")
    return K, T


def camera_center(cam):
    _, T = _as_cam(cam)
    R, t = T[:3, :3], T[:3, 3]
    return -R.T @ t


def pixel_ray(cam, uv):
    """(origin, unit direction) in world of the ray through pixel uv."""
    K, T = _as_cam(cam)
    R, t = T[:3, :3], T[:3, 3]
    d_cam = np.linalg.solve(K, np.array([float(uv[0]), float(uv[1]), 1.0]))
    d = R.T @ d_cam
    return -R.T @ t, d / np.linalg.norm(d)


def project(cam, xyz):
    """(u, v, z): pixel and opencv depth of a world point (z <= 0 means behind the camera)."""
    K, T = _as_cam(cam)
    p = T[:3, :3] @ np.asarray(xyz, dtype=float) + T[:3, 3]
    if abs(p[2]) < 1e-12:
        return float("nan"), float("nan"), float(p[2])
    q = K @ (p / p[2])
    return float(q[0]), float(q[1]), float(p[2])


def backproject(cam, uv, depth):
    """World point at opencv depth `depth` along pixel uv."""
    K, T = _as_cam(cam)
    R, t = T[:3, :3], T[:3, 3]
    p_cam = float(depth) * np.linalg.solve(K, np.array([float(uv[0]), float(uv[1]), 1.0]))
    return R.T @ (p_cam - t)


def _depth_at(depth, uv, win=2):
    """Median of the valid depths in a (2 win + 1)^2 window around uv, or None."""
    if depth is None:
        return None
    d = np.asarray(depth, dtype=float)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return None
    patch = d[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1].ravel()
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else None


# ---- triangulation ----
def triangulate_rays(cam1, uv1, cam2, uv2, depth1=None, depth2=None, max_skew_m=MAX_SKEW_M,
                     min_angle_deg=MIN_RAY_ANGLE_DEG):
    """Least-squares midpoint of two calibrated rays. depth1/depth2 (a depth map or a number) are cross-checks only:
    their residuals are reported, never mixed into xyz. ok: the rays are not near-parallel, the point is in front of
    both cameras and the closest points are within max_skew_m."""
    o1, d1 = pixel_ray(cam1, uv1)
    o2, d2 = pixel_ray(cam2, uv2)
    b = float(d1 @ d2)
    w0 = o1 - o2
    d, e = float(d1 @ w0), float(d2 @ w0)
    denom = 1.0 - b * b
    angle = math.degrees(math.acos(max(-1.0, min(1.0, abs(b)))))
    out = {"angle_deg": angle}
    if denom < 1e-12:
        return dict(out, xyz=None, skew_m=None, ok=False, reason="parallel rays")
    s = (b * e - d) / denom
    t = (e - b * d) / denom
    p1, p2 = o1 + s * d1, o2 + t * d2
    xyz = 0.5 * (p1 + p2)
    skew = float(np.linalg.norm(p1 - p2))
    reasons = []
    if angle < min_angle_deg:
        reasons.append(f"rays {angle:.2f} deg apart (< {min_angle_deg})")
    if s <= 0 or t <= 0:
        reasons.append("behind a camera")
    if skew > max_skew_m:
        reasons.append(f"skew {skew:.4f} m (> {max_skew_m})")
    out.update(xyz=[float(x) for x in xyz], skew_m=skew, range1_m=float(s), range2_m=float(t), ok=not reasons,
               reason="; ".join(reasons) or None)
    for k, cam, uv, dep in (("depth1_residual_m", cam1, uv1, depth1), ("depth2_residual_m", cam2, uv2, depth2)):
        z_meas = dep if isinstance(dep, (int, float)) else _depth_at(dep, uv)
        if z_meas is not None:
            out[k] = float(project(cam, xyz)[2] - z_meas)
    return out


def triangulate_views(cams, uvs, max_rms_m=MAX_SKEW_M):
    """Least-squares point closest to N >= 2 rays: sum_i (I - d_i d_i^T)(x - o_i) = 0."""
    if len(cams) != len(uvs) or len(cams) < 2:
        return {"xyz": None, "ok": False, "reason": "need two or more views"}
    A, rhs, rays = np.zeros((3, 3)), np.zeros(3), []
    for cam, uv in zip(cams, uvs):
        o, d = pixel_ray(cam, uv)
        P = np.eye(3) - np.outer(d, d)
        A += P
        rhs += P @ o
        rays.append((o, d))
    cond = float(np.linalg.cond(A))
    if not np.isfinite(cond) or cond > 1e8:
        return {"xyz": None, "ok": False, "reason": "degenerate views", "cond": cond}
    x = np.linalg.solve(A, rhs)
    dist = [float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - o))) for o, d in rays]
    rms = float(math.sqrt(sum(v * v for v in dist) / len(dist)))
    front = all(float((x - o) @ d) > 0 for o, d in rays)
    ok = rms <= max_rms_m and front
    return {"xyz": [float(v) for v in x], "rms_m": rms, "ray_dist_m": dist, "cond": cond, "ok": ok,
            "reason": None if ok else ("behind a camera" if not front else f"rms {rms:.4f} m (> {max_rms_m})")}


# ---- viewpoints ----
def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """4x4 camera-to-world pose (opencv axes) at `eye` looking at `target`."""
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    z = _unit(target - eye)
    up = np.asarray(up, dtype=float)
    if abs(float(_unit(up) @ z)) > 0.999:
        up = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = _unit(np.cross(z, up))          # image right
    y = np.cross(z, x)                  # image down
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def cam_from_pose(K, T_w_cam):
    """Camera dict (opencv) of intrinsics K at a camera-to-world pose."""
    return {"K": np.asarray(K, dtype=float).tolist(), "T_w2c": np.linalg.inv(np.asarray(T_w_cam, dtype=float)).tolist(),
            "convention": "opencv"}


def stereo_viewpoints(target, view_dir, baseline_m=0.06, standoff_m=0.18, up=(0.0, 0.0, 1.0)):
    """Two camera-to-world poses at standoff_m from target along view_dir (from the target toward the cameras),
    baseline_m apart perpendicular to it, both looking at the target."""
    target = np.asarray(target, dtype=float)
    vd = _unit(view_dir)
    side = np.cross(vd, np.asarray(up, dtype=float))
    if np.linalg.norm(side) < 1e-6:
        side = np.cross(vd, np.array([1.0, 0.0, 0.0]))
    side = _unit(side)
    center = target + standoff_m * vd
    return [look_at(center + s * 0.5 * baseline_m * side, target, up) for s in (-1.0, 1.0)]


def camera_pose_to_ee(T_w_cam, T_ee_cam):
    """End-effector pose that puts an eye-in-hand camera (mounted at T_ee_cam) at T_w_cam."""
    return np.asarray(T_w_cam, dtype=float) @ np.linalg.inv(np.asarray(T_ee_cam, dtype=float))


# ---- compliant insertion ----
class SpiralInsert:
    """Pushes along axis_world from target_xyz; when the achieved axial progress stalls short of the commanded one
    (residual > stall_m), moves to the next lateral offset of a bounded spiral (rings of spiral_radii_m, ring_points
    per ring) and pushes again, until depth_m is reached ("done") or the offsets or max_cmds run out ("fail").
    next(achieved_xyz) -> {"phase", "cmd" (xyz or None), "progress_m", "offset_m", ...}; feed it the achieved
    end-effector position after each commanded motion."""

    def __init__(self, target_xyz, axis_world, depth_m, spiral_radii_m=(0.0, 0.002, 0.004, 0.006), ring_points=8,
                 step_m=0.004, stall_m=0.0015, depth_tol_m=0.001, retract_m=0.002, max_cmds=120):
        self.target = np.asarray(target_xyz, dtype=float)
        self.axis = _unit(axis_world)
        self.depth, self.step, self.stall, self.tol, self.retract = depth_m, step_m, stall_m, depth_tol_m, retract_m
        a = self.axis
        e1 = np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0.0, 0.0])
        e1 = _unit(e1)
        e2 = np.cross(a, e1)
        self.offsets = []
        for r in spiral_radii_m:
            if r <= 0:
                self.offsets.append(np.zeros(3))
                continue
            for k in range(ring_points):
                th = 2 * math.pi * k / ring_points
                self.offsets.append(r * (math.cos(th) * e1 + math.sin(th) * e2))
        self.i, self.cmds, self.max_cmds = 0, 0, max_cmds
        self.last_cmd_progress, self.best = None, -1e9
        self.phase = "push"

    def progress(self, xyz):
        return float((np.asarray(xyz, dtype=float) - self.target) @ self.axis)

    def _cmd(self, progress, phase):
        self.cmds += 1
        self.phase = phase
        self.last_cmd_progress = progress
        return self.target + self.offsets[self.i] + progress * self.axis

    def next(self, achieved_xyz):
        p = self.progress(achieved_xyz)
        self.best = max(self.best, p)
        info = {"progress_m": p, "offset_i": self.i, "offset_m": float(np.linalg.norm(self.offsets[self.i])),
                "cmds": self.cmds}
        if p >= self.depth - self.tol:
            self.phase = "done"
            return dict(info, phase="done", cmd=None)
        if self.cmds >= self.max_cmds:
            self.phase = "fail"
            return dict(info, phase="fail", cmd=None, reason="max_cmds")
        stalled = self.last_cmd_progress is not None and self.phase == "push" and \
            self.last_cmd_progress - p > self.stall
        if stalled:
            self.i += 1
            if self.i >= len(self.offsets):
                self.phase = "fail"
                return dict(info, phase="fail", cmd=None, reason="spiral exhausted")
            info.update(offset_i=self.i, offset_m=float(np.linalg.norm(self.offsets[self.i])))
            return dict(info, phase="search", cmd=self._cmd(max(0.0, p) - self.retract, "search").tolist())
        return dict(info, phase="push", cmd=self._cmd(min(self.depth, max(0.0, p) + self.step), "push").tolist())


# ---- articulated (hinge) motion ----
def _rotate(v, axis, ang):
    k = _unit(axis)
    v = np.asarray(v, dtype=float)
    return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * float(k @ v) * (1 - math.cos(ang))


def arc_waypoints(handle_xyz, pivot_xyz, hinge_axis, sweep_deg, n_waypoints=8):
    """Positions (n_waypoints, 3) of the handle rotated about the hinge line (pivot, hinge_axis) by sweep_deg in
    n_waypoints equal steps (right-hand rule about hinge_axis), and the unit tangents of the motion there."""
    h, c = np.asarray(handle_xyz, dtype=float), np.asarray(pivot_xyz, dtype=float)
    k = _unit(hinge_axis)
    r = h - c
    pts, tans = [], []
    for i in range(1, n_waypoints + 1):
        ang = math.radians(sweep_deg) * i / n_waypoints
        ri = _rotate(r, k, ang)
        pts.append(c + ri)
        t = np.cross(k, ri) * (1.0 if sweep_deg >= 0 else -1.0)
        tans.append(t / max(1e-12, np.linalg.norm(t)))
    return np.array(pts), np.array(tans)


class ArcFollower:
    """Follows arc_waypoints; next(achieved_xyz) -> {"phase": "move" | "done" | "stall", "cmd", "i", "residual_m"}.
    A waypoint whose achieved position stays further than stall_m from the command after its motion is a stall."""

    def __init__(self, waypoints, stall_m=0.02):
        self.w, self.stall, self.i = np.asarray(waypoints, dtype=float), stall_m, -1

    def next(self, achieved_xyz):
        a = np.asarray(achieved_xyz, dtype=float)
        res = None
        if self.i >= 0:
            res = float(np.linalg.norm(a - self.w[self.i]))
            if res > self.stall:
                return {"phase": "stall", "cmd": None, "i": self.i, "residual_m": res}
        self.i += 1
        if self.i >= len(self.w):
            return {"phase": "done", "cmd": None, "i": self.i - 1, "residual_m": res}
        return {"phase": "move", "cmd": self.w[self.i].tolist(), "i": self.i, "residual_m": res}


# ---- camera placement by numeric inverse (embodiment-agnostic) ----
def view_residual(cam, eye, target, axis_weight_m=0.1):
    """5 residuals of a camera against a desired view: camera center - eye (meters), and the target's normalized image
    offset from the principal point (x/z, y/z, unitless) times axis_weight_m. Zero when the camera sits at eye looking
    straight at target."""
    _, T = _as_cam(cam)
    c = -T[:3, :3].T @ T[:3, 3]
    p = T[:3, :3] @ np.asarray(target, dtype=float) + T[:3, 3]
    z = p[2] if p[2] > 1e-6 else 1e-6
    behind = 0.0 if p[2] > 1e-6 else 1.0
    return np.concatenate([c - np.asarray(eye, dtype=float),
                           axis_weight_m * np.array([p[0] / z + behind, p[1] / z + behind])])


def solve_view(cam_of_x, x0, eye, target, iters=40, h=1e-4, tol_m=1e-4, axis_weight_m=0.1):
    """Levenberg-Marquardt over a state vector x (any parameterization, e.g. end-effector xyz + angles) so that the
    camera cam_of_x(x) sits at eye looking at target. cam_of_x is the embodiment's forward model (a wrist camera for a
    hypothetical end-effector state); nothing here knows the arm. Returns {"x", "residual_m", "eye_err_m",
    "axis_err_deg", "ok", "iters"}."""
    x = np.asarray(x0, dtype=float).copy()
    r = view_residual(cam_of_x(x), eye, target, axis_weight_m)
    lam, it = 1e-3, 0
    for it in range(1, iters + 1):
        J = np.zeros((r.size, x.size))
        for j in range(x.size):
            dx = np.zeros_like(x)
            dx[j] = h
            J[:, j] = (view_residual(cam_of_x(x + dx), eye, target, axis_weight_m) - r) / h
        A, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(12):
            step = -np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-9 * np.eye(x.size)), g)
            r_new = view_residual(cam_of_x(x + step), eye, target, axis_weight_m)
            if float(r_new @ r_new) < float(r @ r):
                x, r, lam, improved = x + step, r_new, max(lam / 3.0, 1e-9), True
                break
            lam *= 4.0
        if not improved or float(np.linalg.norm(r)) < tol_m:
            break
    cam = cam_of_x(x)
    _, T = _as_cam(cam)
    c = -T[:3, :3].T @ T[:3, 3]
    z_axis = T[2, :3]
    want = np.asarray(target, dtype=float) - c
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(z_axis @ want) / max(1e-12, float(np.linalg.norm(want)))))))
    eye_err = float(np.linalg.norm(c - np.asarray(eye, dtype=float)))
    return {"x": [float(v) for v in x], "residual_m": float(np.linalg.norm(r)), "eye_err_m": eye_err,
            "axis_err_deg": ang, "ok": eye_err < 0.005 and ang < 2.0, "iters": it}


# ---- closed-loop helpers (generators over a robot handle ctx: see x_harness/tools/geometry/__init__.py) ----
# Each is a generator: `res = yield from compliant_insert(ctx, ...)`. ctx.move_ee / ctx.move_camera are generators;
# ctx.ee_pos, ctx.camera, ctx.image, ctx.depth, ctx.wrist_camera are plain reads of the latest observation.
def eye_in_hand_stereo(ctx, approx_xyz, locate, arm=None, baseline_m=0.06, standoff_m=0.18, view_dir=None,
                       camera=None):
    """Moves the wrist camera to two viewpoints baseline_m apart overlooking approx_xyz, calls locate(image, cam,
    depth) -> (u, v) or None in each, and triangulates. view_dir defaults to the current camera-to-target direction.
    Returns triangulate_rays' dict plus {"views": [...]}; ok False (with reason) when a view is unreachable or the
    target is not found."""
    camera = camera or ctx.wrist_camera(arm)
    approx = np.asarray(approx_xyz, dtype=float)
    if view_dir is None:
        view_dir = camera_center(ctx.camera(camera)) - approx
        if np.linalg.norm(view_dir) < 1e-6:
            view_dir = np.array([0.0, 0.0, 1.0])
    views = []
    for pose in stereo_viewpoints(approx, view_dir, baseline_m, standoff_m):
        reached = yield from ctx.move_camera(pose[:3, 3], approx, camera=camera, arm=arm)
        if not reached:
            return {"ok": False, "xyz": None, "reason": "viewpoint unreachable", "views": views}
        cam, img, dep = ctx.camera(camera), ctx.image(camera), ctx.depth(camera)
        uv = locate(img, cam, dep)
        views.append({"cam": cam, "uv": None if uv is None else [float(uv[0]), float(uv[1])]})
        if uv is None:
            return {"ok": False, "xyz": None, "reason": "target not found in a view", "views": views}
    out = triangulate_rays(views[0]["cam"], views[0]["uv"], views[1]["cam"], views[1]["uv"])
    out["views"] = [{"uv": v["uv"]} for v in views]
    return out


def look_closer(ctx, target_xyz, arm=None, standoff_m=0.16, locate=None, view_dir=None, camera=None):
    """Moves the wrist camera to standoff_m from target_xyz (along view_dir, default the current direction) and
    returns {"ok", "image", "depth", "cam", "xyz"}: xyz refined by locate + depth when both are available."""
    camera = camera or ctx.wrist_camera(arm)
    t = np.asarray(target_xyz, dtype=float)
    if view_dir is None:
        view_dir = camera_center(ctx.camera(camera)) - t
    reached = yield from ctx.move_camera(t + standoff_m * _unit(view_dir), t, camera=camera, arm=arm)
    if not reached:
        return {"ok": False, "reason": "viewpoint unreachable"}
    cam, img, dep = ctx.camera(camera), ctx.image(camera), ctx.depth(camera)
    out = {"ok": True, "image": img, "depth": dep, "cam": cam, "xyz": [float(v) for v in t]}
    if locate is not None:
        uv = locate(img, cam, dep)
        z = _depth_at(dep, uv) if uv is not None else None
        if z is not None:
            out["xyz"] = [float(v) for v in backproject(cam, uv, z)]
            out["uv"] = [float(uv[0]), float(uv[1])]
    return out


def compliant_insert(ctx, target_xyz, axis_world, depth_m, arm=None, **kw):
    """Runs SpiralInsert with ctx.ee_pos / ctx.move_ee. Returns {"ok", "phase", "progress_m", "cmds", "trace"}."""
    sm = SpiralInsert(target_xyz, axis_world, depth_m, **kw)
    trace = []
    while True:
        r = sm.next(ctx.ee_pos(arm))
        trace.append({k: r[k] for k in ("phase", "progress_m", "offset_i")})
        if r["cmd"] is None:
            return {"ok": r["phase"] == "done", "phase": r["phase"], "progress_m": r["progress_m"],
                    "cmds": sm.cmds, "reason": r.get("reason"), "trace": trace[-40:]}
        yield from ctx.move_ee(r["cmd"], arm=arm)


def articulated_arc(ctx, handle_xyz, pivot_xyz, hinge_axis, sweep_deg, arm=None, n_waypoints=8, stall_m=0.02):
    """Moves the (grasped) handle along the hinge arc, stopping on a stall. Returns {"ok", "phase", "i", "n"}."""
    pts, _ = arc_waypoints(handle_xyz, pivot_xyz, hinge_axis, sweep_deg, n_waypoints)
    f = ArcFollower(pts, stall_m)
    while True:
        r = f.next(ctx.ee_pos(arm))
        if r["cmd"] is None:
            return {"ok": r["phase"] == "done", "phase": r["phase"], "i": r["i"], "n": len(pts),
                    "residual_m": r["residual_m"]}
        yield from ctx.move_ee(r["cmd"], arm=arm)


def selftest():
    K = np.array([[200.0, 0.0, 128.0], [0.0, 200.0, 128.0], [0.0, 0.0, 1.0]])
    cam = {"K": K, "T_w2c": np.eye(4), "convention": "opencv"}
    u, v, z = project(cam, [0.1, -0.05, 0.8])
    assert np.allclose(backproject(cam, (u, v), z), [0.1, -0.05, 0.8], atol=1e-6)
    # two cameras 0.2 m apart looking at one point: the rays meet there
    target = np.array([0.05, 0.02, 0.0])
    cams = [cam_from_pose(K, look_at(eye, target)) for eye in ([-0.1, -0.3, 0.4], [0.1, -0.3, 0.4])]
    uvs = [project(c, target)[:2] for c in cams]
    tri = triangulate_rays(cams[0], uvs[0], cams[1], uvs[1])
    assert tri["ok"] and np.allclose(tri["xyz"], target, atol=1e-6) and tri["skew_m"] < 1e-9
    assert np.allclose(triangulate_views(cams, uvs)["xyz"], target, atol=1e-6)
    # a peg 2 mm off the hole: the spiral finds it
    hole, pos = np.array([0.002, 0.0]), np.array([0.0, 0.0, 0.0])
    sm = SpiralInsert([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.01)
    for _ in range(200):
        r = sm.next(pos)
        if r["cmd"] is None:
            break
        cmd = np.asarray(r["cmd"])
        in_hole = np.linalg.norm(cmd[:2] - hole) <= 0.0011
        pos = np.array([cmd[0], cmd[1], cmd[2] if in_hole else max(cmd[2], 0.0)])
    assert r["phase"] == "done", r
    pts, tans = arc_waypoints([0.3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 90.0, 6)
    assert np.allclose(pts[-1], [0.0, 0.3, 0.0], atol=1e-9) and np.allclose(tans[-1], [-1.0, 0.0, 0.0], atol=1e-9)
    follower, at = ArcFollower(pts), [0.3, 0.0, 0.0]
    while True:
        r = follower.next(at)
        if r["cmd"] is None:
            break
        at = r["cmd"]
    assert r["phase"] == "done"
    return 0

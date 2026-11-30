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
"""The oriented 3D extent of one object from its mask, a depth image and the camera calibration. Pure numpy.

obb_3d(mask, depth_m, K, T_w2c) back-projects the mask's pixels with valid depth to world points and reports the
object's position, its horizontal principal axis (yaw), its length, width and height, and the normal of its
best-fit plane. A miss is {"ok": False, "reason": ...}, never an exception.

K is the 3x3 pinhole matrix; T_w2c the world-to-camera transform (3x4 or 4x4) in OpenCV axes; depth_m is the z of
each pixel in the camera frame, in metres, with 0 or NaN for unknown (divide a millimetre depth image by 1000).
Pixels are (column, row) = (u, v) at integer coordinates.
"""
import math

import numpy as np

SPAN_Q = (0.02, 0.98)       # extent quantiles of a cloud of at least SPAN_MIN points (else min..max)
SPAN_MIN = 40
TOP_Q = 0.98                # z_band_m as one number: the band below this height quantile of the cloud
OUTLIER_K = 3.0             # a depth outlier: farther than OUTLIER_K scaled MADs from the median camera depth


def _fail(reason, n_pts=0):
    return {"ok": False, "reason": reason, "n_pts": int(n_pts)}


def erode(mask, n):
    """n passes of a 3x3 binary erosion (pixels outside the image count as background)."""
    m = np.asarray(mask, dtype=bool)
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


def obb_3d(mask, depth_m, K, T_w2c, min_pts=16, trim_q=0.05, erode_px=1, z_band_m=None):
    """The oriented 3D extent of the object under mask.

    The mask is eroded erode_px pixels (kept whole when fewer than min_pts pixels would remain). z_band_m keeps a
    height band: a pair (z_lo, z_hi) of world heights, or one number b for the points within b below the cloud's top.
    Depth outliers (mask pixels bleeding onto the background or an occluder: farther than 3 scaled MADs from the
    median camera depth) are dropped, at most the trim_q share on each side and only when min_pts points remain; an
    object's own depth spread is kept, since a quantile cut would clip its near and far corners and turn the yaw.

    Found: {"ok": True, "n_pts", "xyz" (the points' median, world metres), "major_axis_xy" (unit, the horizontal
    principal axis), "minor_axis_xy", "yaw_rad" / "yaw_deg" (the major axis's angle from world +x, in (-90, 90]
    degrees), "length_m" / "width_m" (the horizontal extents along the two axes), "height_m", "extent_lwh",
    "elongation" (length / width), "normal_xyz" (unit normal of the best-fit plane, z >= 0), "tilt_deg" (its angle
    from vertical), "align_yaw_deg" (= yaw_deg: along the long axis), "grasp_yaw_deg" (across the long axis, in
    [-90, 90)), "eroded", "trimmed"}. Yaws are world angles about +z; how a gripper's yaw maps onto them depends on
    the robot, so check it once before relying on it.
    """
    if not (isinstance(min_pts, int) and min_pts >= 3):
        raise ValueError("obb_3d: min_pts must be an int >= 3")
    if not (0.0 <= float(trim_q) < 0.5):
        raise ValueError("obb_3d: trim_q must be in [0, 0.5)")
    if not (isinstance(erode_px, int) and 0 <= erode_px <= 10):
        raise ValueError("obb_3d: erode_px must be an int in [0, 10]")
    d = np.asarray(depth_m, dtype=float)
    if d.ndim == 3:
        d = d[..., 0]
    if d.ndim != 2:
        return _fail("no_depth")
    mask = np.asarray(mask)
    mask = mask if mask.dtype == bool else mask > 0
    if mask.shape != d.shape:
        return _fail("mask_shape")
    if not mask.any():
        return _fail("empty_mask")
    valid = mask & np.isfinite(d) & (d > 0)
    eroded = erode(mask, erode_px) & valid if erode_px else valid
    use = eroded if int(eroded.sum()) >= min_pts else valid
    rows, cols = np.nonzero(use)
    if rows.size < min_pts:
        return _fail("too_few_points", rows.size)
    z_cam = d[rows, cols]
    K = np.asarray(K, dtype=float).reshape(3, 3)
    T = np.asarray(T_w2c, dtype=float).reshape(-1, 4)[:3]
    R, t = T[:, :3], T[:, 3]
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
        return _fail("too_few_points", n)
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

    def r4(x):
        return round(float(x), 4)
    return {"ok": True, "reason": None, "n_pts": n,
            "xyz": [r4(x) for x in np.median(pts, axis=0)], "major_axis_xy": [r4(ux), r4(uy)],
            "minor_axis_xy": [r4(-uy), r4(ux)], "yaw_rad": r4(yaw), "yaw_deg": round(yaw_deg, 2),
            "length_m": r4(length), "width_m": r4(width), "height_m": r4(height),
            "extent_lwh": [r4(length), r4(width), r4(height)], "elongation": round(length / max(width, 1e-4), 3),
            "normal_xyz": [r4(x) for x in nrm], "tilt_deg": round(tilt, 2), "align_yaw_deg": round(yaw_deg, 2),
            "grasp_yaw_deg": round(((yaw_deg + 180.0) % 180.0) - 90.0, 2),
            "eroded": bool(use is eroded and erode_px), "trimmed": trimmed}


def selftest():
    """A 12 x 4 cm bar turned 30 degrees on a table, seen from 0.8 m above: yaw, extents and position are recovered."""
    size, f = 240, 300.0
    K = np.array([[f, 0.0, size / 2], [0.0, f, size / 2], [0.0, 0.0, 1.0]])
    T = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.8]])
    vs, us = np.mgrid[0:size, 0:size].astype(float)
    x, y = (us - size / 2) * 0.8 / f, -(vs - size / 2) * 0.8 / f          # where each pixel's ray meets the table
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    along, across = (x - 0.02) * c + (y - 0.01) * s, -(x - 0.02) * s + (y - 0.01) * c
    mask = (np.abs(along) <= 0.06) & (np.abs(across) <= 0.02)
    depth = np.full((size, size), 0.8)
    got = obb_3d(mask, depth, K, T, erode_px=0)
    assert got["ok"] and abs(got["yaw_deg"] - 30.0) < 2.0, got
    assert abs(got["length_m"] - 0.12) < 0.01 and abs(got["width_m"] - 0.04) < 0.01 and got["height_m"] < 1e-6, got
    assert abs(got["xyz"][0] - 0.02) < 0.005 and abs(got["xyz"][1] - 0.01) < 0.005 and abs(got["xyz"][2]) < 1e-6
    assert abs(got["grasp_yaw_deg"] + 60.0) < 2.0 and got["tilt_deg"] < 1.0
    assert obb_3d(np.zeros_like(mask), depth, K, T)["reason"] == "empty_mask"
    assert obb_3d(mask, np.zeros_like(depth), K, T)["reason"] == "too_few_points"
    return 0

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
"""Metric depth from a monocular inverse-depth map and known geometry. A reference implementation.

The paper's RGB-only benchmark has no depth sensor: there, depth comes from a monocular model whose output is made
metric with known robot and table geometry. This module is a clean, self-contained reference implementation of
that method, written for this release and tested on synthetic scenes. It is not the code that produced the paper's
numbers, and it runs no depth model: you pass the model's output in.

The method. A monocular depth model (for example Depth Anything V2) predicts affine-invariant inverse depth d per
pixel: the true depth Z along the optical axis satisfies 1 / Z = a d + b, with a scale a and a shift b that are
unknown and change from image to image. Known geometry gives the metric depth at a few pixels (anchors). (a, b) is
fitted to the anchors by RANSAC followed by Huber-reweighted least squares, and then Z = 1 / (a d + b) everywhere.

Anchors are (row, col, depth_m) with depth along the optical axis. Their sources:
  plane_anchors      a pixel on a horizontal plane of known height (the table top, or the lowest pixel of an
                     object's mask): its ray meets the plane at a metric point
  point_anchors      known 3D points projected into the image (forward kinematics gives the gripper and the flange)
  triangulate        a point seen in two calibrated views (a head and a wrist camera): the two rays must pass within
                     3 cm of each other, and the point is the midpoint of their closest points
  match_along_ray    when the second view's pixel is not known: search along the first pixel's ray in the second
                     image and keep the depth whose image patch matches best (normalized cross-correlation >= 0.7)

Conventions (as x_harness/tools/scene_graph.py): pixels are (row, col) at integer pixel centres; K is the 3x3
pinhole matrix; T_w2c the world-to-camera transform (3x4 or 4x4), OpenCV axes (+z into the scene); metres.
"""
import numpy as np

MAX_RAY_GAP_M = 0.03        # triangulate: the two rays must pass this close
MIN_NCC = 0.7               # match_along_ray: the least patch correlation that counts as a match
INLIER_REL = 0.05           # fit: an anchor is an inlier when its depth is reproduced within 5 %
HUBER_REL = 0.02            # fit: residuals above 2 % of the anchor's inverse depth are down-weighted
MIN_ANCHORS = 3


def _camera(K, T_w2c):
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    E = np.asarray(T_w2c, dtype=np.float64).reshape(-1, 4)[:3]
    return K, E[:, :3], E[:, 3]


def pixel_ray(pixel, K, T_w2c):
    """(origin, direction) in the world frame of the ray through pixel (row, col); the direction has unit depth
    along the optical axis, so origin + z * direction is the point at camera depth z."""
    K, R, t = _camera(K, T_w2c)
    d_cam = np.array([(float(pixel[1]) - K[0, 2]) / K[0, 0], (float(pixel[0]) - K[1, 2]) / K[1, 1], 1.0])
    return -R.T @ t, R.T @ d_cam


def project(xyz, K, T_w2c):
    """(row, col, depth_m) of a world point; depth_m <= 0 means behind the camera."""
    K, R, t = _camera(K, T_w2c)
    p = R @ np.asarray(xyz, dtype=np.float64).reshape(3) + t
    if abs(p[2]) < 1e-9:
        return float("nan"), float("nan"), float(p[2])
    return float(K[1, 1] * p[1] / p[2] + K[1, 2]), float(K[0, 0] * p[0] / p[2] + K[0, 2]), float(p[2])


# ---------------------------------------------------------------- anchors
def plane_anchors(pixels, K, T_w2c, plane_z, max_depth_m=5.0):
    """[(row, col, depth_m)] of the pixels whose ray meets the horizontal plane z = plane_z in front of the camera."""
    out = []
    for row, col in pixels:
        origin, direction = pixel_ray((row, col), K, T_w2c)
        if abs(direction[2]) < 1e-9:
            continue
        z = (float(plane_z) - origin[2]) / direction[2]
        if 0.0 < z <= max_depth_m:
            out.append((int(row), int(col), float(z)))
    return out


def point_anchors(points, K, T_w2c, shape):
    """[(row, col, depth_m)] of known world points that project inside an image of shape (H, W)."""
    out = []
    for xyz in points:
        row, col, z = project(xyz, K, T_w2c)
        if z > 0 and 0 <= round(row) < shape[0] and 0 <= round(col) < shape[1]:
            out.append((int(round(row)), int(round(col)), float(z)))
    return out


def triangulate(pixel1, K1, T1, pixel2, K2, T2, max_gap_m=MAX_RAY_GAP_M):
    """The point seen at pixel1 in view 1 and at pixel2 in view 2: {"ok", "xyz", "gap_m", "depth1_m", "depth2_m"}.
    ok needs rays that are not parallel, pass within max_gap_m, and meet in front of both cameras; xyz is the
    midpoint of their closest points."""
    o1, d1 = pixel_ray(pixel1, K1, T1)
    o2, d2 = pixel_ray(pixel2, K2, T2)
    a, b, c = float(d1 @ d1), float(d1 @ d2), float(d2 @ d2)
    w = o1 - o2
    denom = a * c - b * b
    if denom < 1e-12 * a * c:
        return {"ok": False, "reason": "parallel rays", "xyz": None, "gap_m": None}
    s = (b * float(d2 @ w) - c * float(d1 @ w)) / denom
    u = (a * float(d2 @ w) - b * float(d1 @ w)) / denom
    p1, p2 = o1 + s * d1, o2 + u * d2
    gap = float(np.linalg.norm(p1 - p2))
    xyz = 0.5 * (p1 + p2)
    reason = "behind a camera" if s <= 0 or u <= 0 else (f"rays {gap:.3f} m apart" if gap > max_gap_m else None)
    return {"ok": reason is None, "reason": reason, "xyz": [float(v) for v in xyz], "gap_m": gap,
            "depth1_m": float(project(xyz, K1, T1)[2]), "depth2_m": float(project(xyz, K2, T2)[2])}


def _gray(image):
    image = np.asarray(image, dtype=np.float64)
    return image.mean(axis=2) if image.ndim == 3 else image


def _patch(gray, row, col, half):
    r, c = int(round(row)), int(round(col))
    if not (half <= r < gray.shape[0] - half and half <= c < gray.shape[1] - half):
        return None
    return gray[r - half:r + half + 1, c - half:c + half + 1]


def ncc(a, b):
    """Normalized cross-correlation of two equal patches, in [-1, 1]; 0 when one of them is flat."""
    a, b = a - a.mean(), b - b.mean()
    norm = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / norm) if norm > 1e-9 else 0.0


def match_along_ray(image1, pixel1, K1, T1, image2, K2, T2, depths, patch=9, min_ncc=MIN_NCC):
    """Depth of pixel1 (of image1) found by searching along its ray in image2: for each candidate depth, the point
    on the ray is projected into image2 and the patch there is compared with the patch around pixel1. Returns
    {"ok", "depth_m", "xyz", "ncc", "pixel2"}; ok needs a best correlation of at least min_ncc.

    Patches are compared as they are (no warp), so the two views should have a similar scale and rotation around
    the point, as a head camera and a wrist camera looking at the same table do only roughly. Treat a match as one
    more anchor for the robust fit, not as ground truth."""
    half = int(patch) // 2
    g1, g2 = _gray(image1), _gray(image2)
    ref = _patch(g1, pixel1[0], pixel1[1], half)
    if ref is None:
        return {"ok": False, "reason": "pixel1 is too close to the image border", "ncc": 0.0}
    origin, direction = pixel_ray(pixel1, K1, T1)
    best = {"ok": False, "reason": "no candidate projects inside image2", "ncc": -1.0}
    for z in depths:
        xyz = origin + float(z) * direction
        row, col, z2 = project(xyz, K2, T2)
        if z2 <= 0:
            continue
        other = _patch(g2, row, col, half)
        if other is None:
            continue
        score = ncc(ref, other)
        if score > best["ncc"]:
            best = {"depth_m": float(z), "xyz": [float(v) for v in xyz], "ncc": score,
                    "pixel2": [int(round(row)), int(round(col))]}
    if "depth_m" in best:
        best["ok"] = best["ncc"] >= min_ncc
        best["reason"] = None if best["ok"] else f"best correlation {best['ncc']:.2f} < {min_ncc}"
    return best


# ---------------------------------------------------------------- the fit
def _solve(d, y, w=None):
    """Least squares (a, b) of y = a d + b with optional weights, or None when d has no spread."""
    w = np.ones_like(d) if w is None else w
    sw, sd, sy = w.sum(), (w * d).sum(), (w * y).sum()
    sdd, sdy = (w * d * d).sum(), (w * d * y).sum()
    det = sw * sdd - sd * sd
    if abs(det) < 1e-12 * max(1.0, sw * sdd):
        return None
    return (sw * sdy - sd * sy) / det, (sdd * sy - sd * sdy) / det


def fit_scale_shift(d, z, *, trials=300, inlier_rel=INLIER_REL, huber_rel=HUBER_REL, irls_iters=10, seed=0,
                    min_anchors=MIN_ANCHORS):
    """Fit 1 / z = a d + b to anchors (d: the model's inverse depth there, z: their metric depth).

    RANSAC over two-anchor samples picks the model with the most inliers (an inlier reproduces its depth within
    inlier_rel; a must be positive, because inverse depth grows toward the camera); Huber-reweighted least squares
    on the inliers refines it. Returns {"ok", "a", "b", "inliers" (indices), "n", "median_rel_err", "reason"}."""
    d, z = np.asarray(d, dtype=np.float64).reshape(-1), np.asarray(z, dtype=np.float64).reshape(-1)
    keep = np.isfinite(d) & np.isfinite(z) & (z > 0)
    index = np.nonzero(keep)[0]
    d, y = d[keep], 1.0 / z[keep]
    n = int(d.size)
    fail = {"ok": False, "a": None, "b": None, "inliers": [], "n": n, "median_rel_err": None}
    if n < min_anchors:
        return dict(fail, reason=f"{n} anchors (need {min_anchors})")
    if n * (n - 1) // 2 <= trials:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        rng = np.random.default_rng(seed)
        pairs = [tuple(rng.choice(n, size=2, replace=False)) for _ in range(int(trials))]
    best, best_count = None, 0
    for i, j in pairs:
        if abs(d[i] - d[j]) < 1e-12:
            continue
        a = (y[i] - y[j]) / (d[i] - d[j])
        b = y[i] - a * d[i]
        if a <= 0:
            continue
        count = int((np.abs(a * d + b - y) <= inlier_rel * y).sum())
        if count > best_count:
            best, best_count = (a, b), count
    if best is None or best_count < min_anchors:
        return dict(fail, reason=f"no model with {min_anchors} inliers")
    a, b = best
    inliers = np.abs(a * d + b - y) <= inlier_rel * y
    for _ in range(int(irls_iters)):
        r = np.abs(a * d[inliers] + b - y[inliers])
        delta = huber_rel * y[inliers]
        w = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        solved = _solve(d[inliers], y[inliers], w)
        if solved is None or solved[0] <= 0:
            break
        na, nb = solved
        again = np.abs(na * d + nb - y) <= inlier_rel * y
        if again.sum() < min_anchors:
            break
        da = abs(na - a) / max(abs(a), 1e-9)
        db = abs(nb - b) / max(abs(b), 1e-9)
        a, b, inliers = na, nb, again
        if max(da, db) < 1e-6:
            break
    rel = np.abs(a * d[inliers] + b - y[inliers]) / y[inliers]
    return {"ok": True, "a": float(a), "b": float(b), "inliers": [int(i) for i in index[inliers]], "n": n,
            "median_rel_err": float(np.median(rel)), "reason": None}


def apply_scale_shift(inverse_depth, a, b, max_depth_m=10.0):
    """Metric depth (H, W) in metres from the model's inverse depth; 0 where it is unknown or beyond max_depth_m."""
    inv = float(a) * np.asarray(inverse_depth, dtype=np.float64) + float(b)
    out = np.zeros(inv.shape, dtype=np.float64)
    ok = np.isfinite(inv) & (inv > 1.0 / float(max_depth_m))
    out[ok] = 1.0 / inv[ok]
    return out


def metric_depth(inverse_depth, anchors, max_depth_m=10.0, **fit):
    """The metric depth image of one frame. inverse_depth: the model's (H, W) output; anchors: [(row, col,
    depth_m)] from the functions above. Returns the fit_scale_shift dict plus "depth_m" (H, W; None when not ok)."""
    inverse_depth = np.asarray(inverse_depth, dtype=np.float64)
    h, w = inverse_depth.shape[:2]
    inside = [(int(r), int(c), float(z)) for r, c, z in anchors if 0 <= int(r) < h and 0 <= int(c) < w]
    result = fit_scale_shift([inverse_depth[r, c] for r, c, _ in inside], [z for _, _, z in inside], **fit)
    result["depth_m"] = apply_scale_shift(inverse_depth, result["a"], result["b"], max_depth_m) if result["ok"] \
        else None
    return result


def to_millimetres(depth_m):
    """int16 millimetres with 0 for unknown: the depth format of obs["cameras"][name]["depth"]."""
    return np.clip(np.round(np.asarray(depth_m, dtype=np.float64) * 1000.0), 0, 32000).astype(np.int16)

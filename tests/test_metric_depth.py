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
"""The metric-depth reference implementation on synthetic scenes with known answers."""
import numpy as np
import pytest

from x_harness.tools import metric_depth as MD

K = np.array([[120.0, 0.0, 64.0], [0.0, 120.0, 48.0], [0.0, 0.0, 1.0]])
SHAPE = (96, 128)


def look_at(eye, target):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ eye
    return T


def table_depth(T, plane_z=0.0):
    """Camera depth of the plane z = plane_z at every pixel."""
    out = np.zeros(SHAPE)
    for r in range(SHAPE[0]):
        for c in range(SHAPE[1]):
            origin, direction = MD.pixel_ray((r, c), K, T)
            out[r, c] = (plane_z - origin[2]) / direction[2]
    return out


def texture(x, y):
    return 120 + 50 * np.sin(37.0 * x + 1.3) * np.cos(29.0 * y) + 40 * np.sin(61.0 * (x + y)) + 30 * np.cos(83.0 * (x - 2 * y))


def render(T):
    """A textured table seen from T: gray image (H, W)."""
    image = np.zeros(SHAPE)
    for r in range(SHAPE[0]):
        for c in range(SHAPE[1]):
            origin, direction = MD.pixel_ray((r, c), K, T)
            p = origin + (-origin[2] / direction[2]) * direction
            image[r, c] = texture(p[0], p[1])
    return image


HEAD = look_at([0.0, -0.55, 0.60], [0.0, 0.0, 0.0])


def test_rays_and_projection_are_inverse():
    origin, direction = MD.pixel_ray((30, 90), K, HEAD)
    point = origin + 0.8 * direction
    row, col, z = MD.project(point, K, HEAD)
    assert (row, col, z) == pytest.approx((30.0, 90.0, 0.8))
    assert origin == pytest.approx([0.0, -0.55, 0.60])


def test_plane_and_point_anchors():
    depth = table_depth(HEAD)
    anchors = MD.plane_anchors([(20, 30), (80, 100), (48, 64)], K, HEAD, plane_z=0.0)
    assert [a[:2] for a in anchors] == [(20, 30), (80, 100), (48, 64)]
    assert [a[2] for a in anchors] == pytest.approx([depth[20, 30], depth[80, 100], depth[48, 64]])
    assert MD.plane_anchors([(48, 64)], K, HEAD, plane_z=5.0) == []                 # the plane is behind the camera
    points = [[0.05, 0.02, 0.10], [0.0, 3.0, 5.0], [9.0, 0.0, 0.0]]                # gripper; behind; outside
    anchors = MD.point_anchors(points, K, HEAD, SHAPE)
    assert len(anchors) == 1 and anchors[0][2] == pytest.approx(MD.project(points[0], K, HEAD)[2])


def test_fit_recovers_scale_and_shift_despite_outliers():
    rng = np.random.default_rng(0)
    depth = table_depth(HEAD)
    a, b = 0.004, 0.35
    inverse = (1.0 / depth - b) / a                                 # what a monocular model would output
    pixels = [(int(r), int(c)) for r, c in zip(rng.integers(0, 96, 60), rng.integers(0, 128, 60))]
    anchors = MD.plane_anchors(pixels, K, HEAD, 0.0)
    anchors = [(r, c, z * (1 + rng.normal(0, 0.003))) for r, c, z in anchors]
    wrong = [(r, c, z * 1.6) for r, c, z in anchors[:15]]           # a quarter of them on an object, not the table
    fit = MD.metric_depth(inverse, wrong + anchors[15:])
    assert fit["ok"] and fit["a"] == pytest.approx(a, rel=0.03) and fit["b"] == pytest.approx(b, rel=0.03)
    assert len(fit["inliers"]) == 45 and min(fit["inliers"]) == 15
    assert np.abs(fit["depth_m"] / depth - 1).max() < 0.01
    plain = np.polyfit([inverse[r, c] for r, c, _ in wrong + anchors[15:]],
                       [1 / z for _, _, z in wrong + anchors[15:]], 1)
    assert abs(plain[0] / a - 1) > 0.03 or abs(plain[1] / b - 1) > 0.03   # ordinary least squares is pulled away
    mm = MD.to_millimetres(fit["depth_m"])
    assert mm.dtype == np.int16 and abs(int(mm[48, 64]) - round(depth[48, 64] * 1000)) <= 8


def test_fit_reports_why_it_fails():
    assert MD.fit_scale_shift([1.0, 2.0], [1.0, 0.5])["reason"] == "2 anchors (need 3)"
    flat = MD.fit_scale_shift([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0])
    assert not flat["ok"] and "no model" in flat["reason"]
    falling = MD.fit_scale_shift([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])     # inverse depth must grow with d
    assert not falling["ok"]
    result = MD.metric_depth(np.ones((4, 4)), [(0, 0, 1.0), (9, 9, 1.0)])
    assert not result["ok"] and result["depth_m"] is None and result["n"] == 1   # the anchor outside is dropped
    far = MD.apply_scale_shift(np.array([[0.0, 1.0, np.nan]]), 1.0, 0.0)
    assert far.tolist() == [[0.0, 1.0, 0.0]]


def test_triangulation_needs_rays_that_meet():
    wrist = look_at([0.20, -0.25, 0.35], [0.0, 0.0, 0.0])
    point = np.array([0.04, -0.03, 0.02])
    p1, p2 = MD.project(point, K, HEAD)[:2], MD.project(point, K, wrist)[:2]
    hit = MD.triangulate(p1, K, HEAD, p2, K, wrist)
    assert hit["ok"] and hit["xyz"] == pytest.approx(point, abs=1e-9) and hit["gap_m"] < 1e-9
    assert hit["depth1_m"] == pytest.approx(MD.project(point, K, HEAD)[2])
    miss = MD.triangulate(p1, K, HEAD, (p2[0] + 14, p2[1]), K, wrist)             # a wrong match, 14 pixels off
    assert not miss["ok"] and miss["gap_m"] > MD.MAX_RAY_GAP_M and "apart" in miss["reason"]
    assert MD.triangulate(p1, K, HEAD, (p2[0] + 14, p2[1]), K, wrist, max_gap_m=0.2)["ok"]
    assert MD.triangulate(p1, K, HEAD, p1, K, HEAD)["reason"] == "parallel rays"


def test_search_along_the_ray_finds_the_depth_of_the_best_patch():
    second = HEAD.copy()
    second[:3, 3] = HEAD[:3, 3] - HEAD[:3, :3] @ np.array([0.06, 0.0, 0.0])      # the same view, 6 cm to the side
    image1, image2 = render(HEAD), render(second)
    truth = table_depth(HEAD)[40, 70]
    depths = np.linspace(0.5, 1.2, 141)
    found = MD.match_along_ray(image1, (40, 70), K, HEAD, image2, K, second, depths)
    assert found["ok"] and found["ncc"] > 0.9 and found["depth_m"] == pytest.approx(truth, abs=0.02)
    assert MD.project(found["xyz"], K, HEAD)[:2] == pytest.approx((40, 70), abs=1e-6)
    flat = MD.match_along_ray(image1, (40, 70), K, HEAD, np.full(SHAPE, 100.0), K, second, depths)
    assert not flat["ok"] and "correlation" in flat["reason"]
    assert not MD.match_along_ray(image1, (1, 1), K, HEAD, image2, K, second, depths)["ok"]
    assert MD.ncc(np.ones((3, 3)), np.ones((3, 3))) == 0.0


def test_huber_irls_runs_multiple_iterations_and_improves_over_one_step():
    # True model: 1/z = 0.004 * d + 0.35. Outliers sit inside inlier_rel=0.10 (so the boolean inlier mask
    # never flips across iterations) but outside huber_rel=0.005. With a biased RANSAC start, irls_iters=1
    # stops early whereas irls_iters=20 converges to the Huber M-estimator optimum with much lower error & loss.
    a_true, b_true = 0.004, 0.35
    d_clean = np.linspace(50.0, 250.0, 25)
    y_clean = a_true * d_clean + b_true
    d_out = np.linspace(200.0, 250.0, 8)
    y_out = (a_true * d_out + b_true) * 1.08
    d = np.concatenate([d_clean, d_out])
    y = np.concatenate([y_clean, y_out])
    z = 1.0 / y

    def huber_loss(a, b, idx):
        r = np.abs(a * d[idx] + b - y[idx])
        delta = 0.005 * y[idx]
        return float(np.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta)).sum())

    fit1 = MD.fit_scale_shift(d, z, inlier_rel=0.10, huber_rel=0.005, irls_iters=1, trials=10, seed=4)
    fit20 = MD.fit_scale_shift(d, z, inlier_rel=0.10, huber_rel=0.005, irls_iters=20, trials=10, seed=4)
    assert fit1["ok"] and fit20["ok"] and fit1["inliers"] == fit20["inliers"]
    err1 = abs(fit1["a"] - a_true) / a_true + abs(fit1["b"] - b_true) / b_true
    err20 = abs(fit20["a"] - a_true) / a_true + abs(fit20["b"] - b_true) / b_true
    assert err20 < err1 * 0.25, (err1, err20, fit1, fit20)
    assert huber_loss(fit20["a"], fit20["b"], fit20["inliers"]) < huber_loss(fit1["a"], fit1["b"], fit1["inliers"])

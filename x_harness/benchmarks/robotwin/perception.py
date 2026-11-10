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

"""E8 RoboTwin 2.0 perception (the sensing half of the tool layer): T-Perc3D's scene graph on the rt cameras.

Port of scripts/e7/ms3/perception.py (E7-A), the same computation and scene_graph signature: eroded SAM 2 mask, depth
back-projection (pixel centres at +0.5), per-axis median xyz, 5-95 percentile extent, PCA yaw with major / minor
lengths in xy, color name, duplicate masks merged at IoU 0.8, optional point sample. Points are in the action frame
(RoboTwin's world frame, env.py). Changes for the RoboTwin table (our choices), in place of E7-A's ManiSkill bounds:
  - a detection is dropped when the median of its points is outside the table area (|x| <= TABLE_X, y in TABLE_Y,
    in world) or below MIN_Z, 2 cm under the lowest table top of the eight tasks (0.64, place_dual_shoes), so the
    floor and the room behind the table are dropped and flat things on the table are kept;
  - MAX_MAJOR_M is 0.45 m: the largest object of the eight tasks is the shoebox of place_dual_shoes (render-body
    box 0.30 x 0.16 m on a dev seed; the pot of lift_pot, the basket of place_object_basket and the laptop of
    open_laptop about 0.23 m: test_track probe) plus a margin, while the table (1.2 m and more in view) is dropped
    as background, and the wall behind the table (y >= 0.40) by TABLE_Y.
Pixels with depth 0 (the robot's own pixels and unknown depth, env.py) are left out of every statistic, and a
detection whose eroded mask has less than MIN_VALID_FRAC valid pixels is dropped as the robot.
"""
import math

import numpy as np

from avo_vla.tools import perc3d

TABLE_X, TABLE_Y, MIN_Z = 0.60, (-0.45, 0.40), 0.62
MAX_POINTS = 256
MIN_VALID_FRAC = 0.5
MAX_MAJOR_M = 0.45


def backproject(rows, cols, depth, K, T_w2c):
    """World points (N, 3) of pixels with depth > 0 (int16 mm), OpenCV K and world-to-camera [R|t], centres +0.5."""
    depth = np.asarray(depth).reshape(np.asarray(depth).shape[:2]).astype(np.float64)
    z = depth[rows, cols] / 1000.0
    keep = z > 0
    rows, cols, z = rows[keep], cols[keep], z[keep]
    K, E = np.asarray(K, dtype=np.float64), np.asarray(T_w2c, dtype=np.float64).reshape(-1, 4)[:3]
    cam = np.stack([(cols + 0.5 - K[0, 2]) * z / K[0, 0], (rows + 0.5 - K[1, 2]) * z / K[1, 1], z], axis=1)
    return (cam - E[:, 3]) @ E[:, :3]


def in_workspace(xyz):
    return abs(xyz[0]) <= TABLE_X and TABLE_Y[0] <= xyz[1] <= TABLE_Y[1] and xyz[2] >= MIN_Z


def _object(det, image, depth, K, T_w2c, n_points):
    mask = np.asarray(det["mask"], dtype=bool)
    core = perc3d.erode(mask)
    rows, cols = np.nonzero(core)
    if not len(rows):
        return None
    valid = np.asarray(depth).reshape(np.asarray(depth).shape[:2])[rows, cols] > 0
    if valid.mean() < MIN_VALID_FRAC:
        return None
    rows, cols = rows[valid], cols[valid]
    points = backproject(rows, cols, depth, K, T_w2c)
    if not len(points):
        return None
    xyz = np.median(points, axis=0)
    if not in_workspace(xyz):
        return None
    lo, hi = np.percentile(points, 5, axis=0), np.percentile(points, 95, axis=0)
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    yaw, major, minor = 0.0, float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if len(xy) >= 3:
        vals, vecs = np.linalg.eigh(np.cov(xy.T))
        v = vecs[:, int(np.argmax(vals))]
        yaw = math.atan2(v[1], v[0])
        yaw = yaw - math.pi if yaw > math.pi / 2 else (yaw + math.pi if yaw <= -math.pi / 2 else yaw)
        u = np.array([math.cos(yaw), math.sin(yaw)])
        a, b = xy @ u, xy @ np.array([-u[1], u[0]])
        major = float(np.percentile(a, 95) - np.percentile(a, 5))
        minor = float(np.percentile(b, 95) - np.percentile(b, 5))
    if major > MAX_MAJOR_M:
        return None
    rgb = np.median(np.asarray(image)[rows, cols].reshape(-1, 3), axis=0)
    obj = {"label": det["label"], "score": round(float(det["score"]), 4), "box": det["box"],
           "xyz": [round(float(v), 4) for v in xyz], "extent": [round(float(v), 4) for v in hi - lo],
           "z_top": round(float(hi[2]), 4), "yaw_deg": round(math.degrees(yaw), 2),
           "major_m": round(major, 4), "minor_m": round(minor, 4), "color": perc3d.color_name(rgb),
           "pixels": int(len(points)), "_mask": mask}
    if n_points:
        idx = np.linspace(0, len(points) - 1, min(len(points), n_points)).round().astype(int)
        obj["points"] = np.round(points[idx], 4).tolist()
    return obj


def scene_graph(detections, image, depth, K, T_w2c, n_points=0, keep_masks=False):
    """{"objects": [...], "relations": [...]} from /detect_masks detections (best first)."""
    n_points = int(min(max(int(n_points), 0), MAX_POINTS))
    objects = []
    for det in detections:
        obj = _object(det, image, depth, K, T_w2c, n_points)
        if obj is None or any(perc3d._iou(obj["_mask"], kept["_mask"]) > perc3d.DUPLICATE_IOU for kept in objects):
            continue
        objects.append(obj)
    for i, obj in enumerate(objects):
        obj["id"] = i
        if not keep_masks:
            del obj["_mask"]
    return {"objects": objects, "relations": perc3d.relations(objects)}

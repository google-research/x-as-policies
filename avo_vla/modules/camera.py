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

"""Trusted helper: front-camera pixels <-> world coordinates from the optional depth and camera fields.

ManiSkill conventions: int16 depth in mm, intrinsic_cv 3x3, extrinsic_cv world-to-camera [R|t]
(OpenCV axes). scripts/probe_camera_backproject.py (evaluation run) checked them: table pixels land
at z = 0.0014 m and a visible TCP back-projects within 1.1 cm. Imports numpy only, so synthesized
tracker packages can bundle this file unchanged.
"""
import numpy as np


def pixel_to_world(points, depth, intrinsic, extrinsic):
    """World xyz (m) of front-camera pixels [(row, col), ...], or None where depth is missing."""
    depth = np.asarray(depth).reshape(np.asarray(depth).shape[:2])
    K, E = np.asarray(intrinsic, dtype=np.float64), np.asarray(extrinsic, dtype=np.float64)[:3]
    R, t = E[:, :3], E[:, 3]
    out = []
    for row, col in points:
        r = int(np.clip(row, 0, depth.shape[0] - 1))
        c = int(np.clip(col, 0, depth.shape[1] - 1))
        z = float(depth[r, c]) / 1000.0
        if z <= 0:
            out.append(None)
            continue
        cam = np.array([(c - K[0, 2]) * z / K[0, 0], (r - K[1, 2]) * z / K[1, 1], z])
        out.append([round(float(v), 4) for v in R.T @ (cam - t)])
    return out


def world_to_pixel(xyz, intrinsic, extrinsic):
    """(row, col) of a world point [x, y, z] (m) on the front image."""
    K, E = np.asarray(intrinsic, dtype=np.float64), np.asarray(extrinsic, dtype=np.float64)[:3]
    cam = E[:, :3] @ np.asarray(xyz, dtype=np.float64) + E[:, 3]
    uv = K @ cam
    return [float(uv[1] / uv[2]), float(uv[0] / uv[2])]

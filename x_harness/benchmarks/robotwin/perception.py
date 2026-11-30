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
"""RoboTwin 2.0 scene graph: the 3D objects of masked detections, in the action frame (env.py).

The computation is the shared one (x_harness.benchmarks.base.object_scene_graph); this module holds the workspace
filter. A detection is dropped when the median of its points is outside the table area (|x| <= TABLE_X, y in TABLE_Y,
in the world frame) or below MIN_Z, 2 cm under the lowest table top of the tasks (0.64, place_dual_shoes), so the
floor and the room behind the table are dropped and flat things on the table are kept; or when it is longer than
MAX_MAJOR_M = 0.45 m in x-y: the largest task object is the shoebox of place_dual_shoes (about 0.30 x 0.16 m), while
the table (1.2 m and more in view) is dropped as background.
"""
from x_harness.benchmarks.base import MAX_POINTS, MIN_VALID_FRAC, backproject_centres as backproject  # noqa: F401
from x_harness.benchmarks.base import object_scene_graph

TABLE_X, TABLE_Y, MIN_Z = 0.60, (-0.45, 0.40), 0.62
MAX_MAJOR_M = 0.45


def in_workspace(xyz):
    return bool(abs(xyz[0]) <= TABLE_X and TABLE_Y[0] <= xyz[1] <= TABLE_Y[1] and xyz[2] >= MIN_Z)


def scene_graph(detections, image, depth, K, T_w2c, n_points=0, keep_masks=False):
    """{"objects": [...], "relations": [...]} from masked detections (best first)."""
    return object_scene_graph(detections, image, depth, K, T_w2c, n_points=n_points, keep_masks=keep_masks,
                              in_workspace=in_workspace, max_major_m=MAX_MAJOR_M)

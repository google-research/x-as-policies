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
"""ManiSkill3 scene graph: the 3D objects of masked detections, in the action frame (env.py).

The computation is the shared one (x_harness.benchmarks.base.object_scene_graph); this module holds the workspace
filter. A detection is dropped when the median of its points is outside the table area (|x| <= 0.45, |y| <= 0.50 in
the world frame, z >= -0.005, so PushT's flat goal is kept), or when it is longer than MAX_MAJOR_M = 0.40 m in x-y
(the table; the longest object of the tasks is under 0.30 m).
"""
from x_harness.benchmarks.base import MAX_POINTS, MIN_VALID_FRAC, backproject_centres as backproject  # noqa: F401
from x_harness.benchmarks.base import object_scene_graph

TABLE_X, TABLE_Y, MIN_Z = 0.45, 0.50, -0.005
MAX_MAJOR_M = 0.40


def in_workspace(xyz):
    return not (abs(xyz[0]) > TABLE_X or abs(xyz[1]) > TABLE_Y or xyz[2] < MIN_Z)


def scene_graph(detections, image, depth, K, T_w2c, n_points=0, keep_masks=False):
    """{"objects": [...], "relations": [...]} from masked detections (best first)."""
    return object_scene_graph(detections, image, depth, K, T_w2c, n_points=n_points, keep_masks=keep_masks,
                              in_workspace=in_workspace, max_major_m=MAX_MAJOR_M)

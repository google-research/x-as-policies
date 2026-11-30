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
"""LIBERO scene graph: the 3D objects of masked detections, in the action frame (env.py).

The computation is the shared one (x_harness.benchmarks.base.object_scene_graph); this module holds the workspace
filter. A detection is dropped when the median of its points is outside the action bounds (contract.XYZ_BOUNDS) or
below MIN_Z = -0.05 m (the table tops are at z = -0.012 to 0.017; below lie the table's sides and the floor), or when
it is longer than MAX_MAJOR_M = 0.50 m in x-y: the largest LIBERO fixtures (cabinet, stove, basket, wine rack) stay,
while the table top, wider than that in every view, is dropped as background.
"""
from x_harness.benchmarks.base import MAX_POINTS, MIN_VALID_FRAC, backproject_centres as backproject  # noqa: F401
from x_harness.benchmarks.base import object_scene_graph, within_bounds

from .contract import XYZ_BOUNDS

MIN_Z = -0.05
MAX_MAJOR_M = 0.50
in_workspace = within_bounds(XYZ_BOUNDS, MIN_Z)


def scene_graph(detections, image, depth, K, T_w2c, n_points=0, keep_masks=False):
    """{"objects": [...], "relations": [...]} from masked detections (best first)."""
    return object_scene_graph(detections, image, depth, K, T_w2c, n_points=n_points, keep_masks=keep_masks,
                              in_workspace=in_workspace, max_major_m=MAX_MAJOR_M)

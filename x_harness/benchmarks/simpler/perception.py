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
"""SimplerEnv scene graph: the 3D objects of masked detections, in the action frame (env.py).

The computation is the shared one (x_harness.benchmarks.base.object_scene_graph); this module holds the workspace
filter. Per robot family ("bridge": the WidowX robots, "google": the Google robot): a detection is dropped when the
median of its points is outside the family's action bounds (contract.FAMILY_BOUNDS) or below FAMILY_MIN_Z (the
bounds' lower z: below the table top), or when it is longer than MAX_MAJOR_M = 0.40 m in x-y: the task objects and
receptacles (towel, plate, basket, cans; up to about 0.3 m across) stay, the table top and the sink are dropped as
background.
"""
from x_harness.benchmarks.base import MAX_POINTS, MIN_VALID_FRAC, backproject_centres as backproject  # noqa: F401
from x_harness.benchmarks.base import object_scene_graph, within_bounds

from .contract import FAMILY_BOUNDS

FAMILY_MIN_Z = {"bridge": -0.15, "google": 0.45}
MAX_MAJOR_M = 0.40


def scene_graph(detections, image, depth, K, T_w2c, n_points=0, keep_masks=False, family="bridge"):
    """{"objects": [...], "relations": [...]} from masked detections (best first), for one robot family."""
    return object_scene_graph(detections, image, depth, K, T_w2c, n_points=n_points, keep_masks=keep_masks,
                              in_workspace=within_bounds(FAMILY_BOUNDS[family], FAMILY_MIN_Z[family]),
                              max_major_m=MAX_MAJOR_M)

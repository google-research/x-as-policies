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

"""Detection boxes [row0, col0, row1, col1] kept inside an H x W image (E7 registration 1).

Clamping each side on its own lets a box that starts in the last half-pixel row (or column) come out with
row0 > row1, and Pillow refuses to draw such a rectangle. clamp_box keeps 0 <= row0 <= row1 <= H - 1 and
0 <= col0 <= col1 <= W - 1.
"""


def clamp_box(box, h, w):
    """box [row0, col0, row1, col1] clamped into an h x w image, as floats."""
    r0, c0, r1, c1 = (float(v) for v in box)
    r0 = min(max(r0, 0.0), h - 1.0)
    c0 = min(max(c0, 0.0), w - 1.0)
    r1 = min(max(r1, r0), h - 1.0)
    c1 = min(max(c1, c0), w - 1.0)
    return [r0, c0, r1, c1]

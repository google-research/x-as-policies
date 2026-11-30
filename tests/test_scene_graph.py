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
"""x_harness/tools/scene_graph.py: 3D scene graphs from masks and depth, demonstration-video events, clamp_box."""
import random

import numpy as np
import pytest

from x_harness.tools import scene_graph as SG
from x_harness.tools.scene_graph import clamp_box

K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
T_W2C = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0]])  # 1 m above, looking down
H = W = 64
CASES = [
    ([63.6, 10.0, 63.9, 20.0], [63.0, 10.0, 63.0, 20.0]),   # starts in the last half-pixel row
    ([10.0, 63.7, 20.0, 63.95], [10.0, 63.0, 20.0, 63.0]),  # starts in the last half-pixel column
    ([30.0, 30.0, 20.0, 25.0], [30.0, 30.0, 30.0, 30.0]),   # row1 < row0 and col1 < col0
    ([-5.0, -3.0, 10.0, 12.0], [0.0, 0.0, 10.0, 12.0]),     # negative start
    ([-10.0, -10.0, -5.0, -5.0], [0.0, 0.0, 0.0, 0.0]),     # entirely above and left of the image
    ([50.0, 50.0, 80.0, 90.0], [50.0, 50.0, 63.0, 63.0]),   # past the bottom-right corner
    ([70.0, 70.0, 90.0, 90.0], [63.0, 63.0, 63.0, 63.0]),   # entirely past the bottom-right corner
]


def box_mask(r0, r1, c0, c1, size=64):
    m = np.zeros((size, size), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


def scene():
    image = np.full((64, 64, 3), 128, dtype=np.uint8)
    depth = np.full((64, 64, 1), 1000, dtype=np.int16)
    image[20:26, 20:44] = (200, 30, 30)
    depth[20:26, 20:44] = 950
    depth[50:60, 50:60] = 0

    def det(mask, score, label):
        return {"mask": mask, "score": score, "label": label, "box": [0, 0, 1, 1], "centroid": [0, 0]}
    dets = [det(box_mask(20, 26, 20, 44), 0.9, "bar"), det(box_mask(20, 26, 20, 44), 0.5, "bar"),
            det(box_mask(50, 60, 50, 60), 0.4, "hole"), det(box_mask(5, 15, 5, 15), 0.3, "table")]
    return image, depth, dets


def test_scene_graph_back_projects_and_filters():
    image, depth, dets = scene()
    graph = SG.scene_graph(dets, image, depth, K, T_W2C)
    assert [o["label"] for o in graph["objects"]] == ["bar"] and graph["objects"][0]["id"] == 0
    bar = graph["objects"][0]
    assert bar["xyz"] == pytest.approx([-0.0048, 0.0902, 0.05], abs=1e-3)
    assert bar["z_top"] == pytest.approx(0.05, abs=1e-3) and abs(bar["yaw"]) < 0.05
    assert bar["extent"][0] > 3 * bar["extent"][1] and bar["color"] == "red"
    assert graph["relations"] == []
    free = graph["free_place_xyz"]
    assert free == pytest.approx([0.0, -0.04, 0.0], abs=1e-6)
    assert np.hypot(free[0] - bar["xyz"][0], free[1] - bar["xyz"][1]) >= 0.12


def test_relations_and_free_place():
    bowl = {"xyz": [0.0, 0.0, 0.025], "extent": [0.2, 0.2, 0.05], "z_top": 0.05}
    on = {"xyz": [0.01, 0.0, 0.07], "extent": [0.04, 0.04, 0.04], "z_top": 0.09}
    rel = SG.relations([on, bowl])
    assert {"relation": "on_top_of", "subject": 0, "object": 1} in rel
    assert sum(r["relation"] == "nearest" for r in rel) == 2
    inside = dict(on, xyz=[0.01, 0.0, 0.03])
    assert {"relation": "inside", "subject": 0, "object": 1} in SG.relations([inside, bowl])
    assert SG.free_place([]) == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    spot = SG.free_place([bowl])
    assert 0.12 <= np.hypot(spot[0], spot[1]) <= 0.15


def demo_frames():
    frames = []
    for t in range(10):
        f = np.zeros((32, 32, 3), dtype=np.uint8)
        c0 = 2 + 3 * max(0, min(t, 6) - 2)
        f[10:16, c0:c0 + 6] = 255
        frames.append(f)
    return frames


def fake_track(calls):
    def track(frames, queries):
        calls.append(queries)
        rc = np.zeros((len(frames), len(queries), 2), dtype=np.float32)
        for t in range(len(frames)):
            rc[t, :, 0], rc[t, :, 1] = 12.5, 7.5 + 3 * max(0, min(t, 6) - 2)
        return {"rc": rc, "visible": np.ones((len(frames), len(queries)), dtype=bool)}
    return track


def test_demo_events_segment_track_and_waypoints():
    calls = []
    depth = np.full((32, 32, 1), 1000, dtype=np.int16)
    out = SG.demo_events(demo_frames(), fake_track(calls), depth, K, T_W2C)
    assert out["n_frames"] == 10 and len(out["events"]) == 1
    ev = out["events"][0]
    assert (ev["start_frame"], ev["end_frame"]) == (2, 6)
    assert ev["start_rc"] == [12.5, 7.5] and ev["end_rc"] == [12.5, 13.5]
    assert ev["motion_box"] == [10, 2, 15, 19]
    assert [c["pixels"] for c in ev["net_change"]] == [36, 36]
    assert calls == [[[2, 12.5, 7.5]]]
    assert [p[2] for p in ev["trajectory"]] == [7.5, 10.5, 13.5, 16.5, 19.5]
    assert [(w["frame"], w["rc"]) for w in out["waypoints"]] == [(2, [12.5, 7.5]), (6, [12.5, 19.5])]
    assert len(ev["end_xyz"]) == 3 and ev["end_xyz"][2] == pytest.approx(0.0, abs=1e-6)


def test_demo_events_single_pair_change_is_an_event():
    # Two objects appear between frames 3 and 4 and nothing else moves.
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(8)]
    for f in frames[4:]:
        f[4:10, 4:10] = 255
        f[20:26, 20:26] = 255
    calls = []
    out = SG.demo_events(frames, fake_track(calls))
    assert len(out["events"]) == 1 and len(calls) == 1
    ev = out["events"][0]
    assert (ev["start_frame"], ev["end_frame"]) == (3, 4) and ev["start_rc"] == ev["end_rc"]
    assert [c["pixels"] for c in ev["net_change"]] == [36, 36] and len(ev["trajectory"]) == 2


def test_demo_events_without_motion_or_video():
    calls = []
    still_frames = [np.zeros((32, 32, 3), dtype=np.uint8)] * 6
    assert SG.demo_events(still_frames, fake_track(calls)) == {"events": [], "waypoints": [], "n_frames": 6}
    assert SG.demo_events([], fake_track(calls)) == {"events": [], "waypoints": [], "n_frames": 0}
    assert calls == []
    with pytest.raises(ValueError, match="same-size uint8"):
        SG.demo_events([np.zeros((32, 32, 3), dtype=np.uint8), np.zeros((16, 16, 3), dtype=np.uint8)],
                       fake_track(calls))


def valid(box, h, w):
    r0, c0, r1, c1 = box
    return 0 <= r0 <= r1 <= h - 1 and 0 <= c0 <= c1 <= w - 1


def test_clamp_box_cases():
    for box, expected in CASES:
        assert clamp_box(box, H, W) == expected
    assert clamp_box([47.5, 63.5, 47.8, 63.9], 48, 64) == [47.0, 63.0, 47.0, 63.0]
    assert clamp_box(np.array([1, 2, 3, 4], np.int64), H, W) == [1.0, 2.0, 3.0, 4.0]


def test_clamp_box_invariant_idempotent_and_identity_inside():
    rng = random.Random(0)
    for _ in range(5000):
        h, w = rng.choice([(64, 64), (48, 80), (256, 256)])
        box = [rng.uniform(-20, h + 20), rng.uniform(-20, w + 20), rng.uniform(-20, h + 20), rng.uniform(-20, w + 20)]
        out = clamp_box(box, h, w)
        assert valid(out, h, w) and clamp_box(out, h, w) == out
        if valid(box, h, w):
            assert out == box


def test_per_side_clamp_would_break_the_box():
    """Positive control: clamping each side on its own turns the first case into row0 > row1."""
    y0, x0, y1, x1 = CASES[0][0]
    per_side = [max(0.0, y0), max(0.0, x0), min(H - 1.0, y1), min(W - 1.0, x1)]
    assert per_side[0] > per_side[2] and valid(clamp_box(CASES[0][0], H, W), H, W)

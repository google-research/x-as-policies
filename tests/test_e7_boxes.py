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

"""E7 registration 1: detection boxes are clamped to 0 <= row0 <= row1 <= H - 1 and 0 <= col0 <= col1 <= W - 1
in the detector, the FM server, and both overlay helpers."""
import importlib.util
import io
import random
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import synthesize_trackers as S  # noqa: E402
from avo_vla.online import scene as SC  # noqa: E402
from avo_vla.tools.boxes import clamp_box  # noqa: E402

H = W = 64
# (box, clamped) in a 64 x 64 image.
CASES = [
    ([63.6, 10.0, 63.9, 20.0], [63.0, 10.0, 63.0, 20.0]),   # starts in the last half-pixel row
    ([10.0, 63.7, 20.0, 63.95], [10.0, 63.0, 20.0, 63.0]),  # starts in the last half-pixel column
    ([30.0, 30.0, 20.0, 25.0], [30.0, 30.0, 30.0, 30.0]),   # row1 < row0 and col1 < col0
    ([-5.0, -3.0, 10.0, 12.0], [0.0, 0.0, 10.0, 12.0]),     # negative start
    ([-10.0, -10.0, -5.0, -5.0], [0.0, 0.0, 0.0, 0.0]),     # entirely above and left of the image
    ([50.0, 50.0, 80.0, 90.0], [50.0, 50.0, 63.0, 63.0]),   # past the bottom-right corner
    ([70.0, 70.0, 90.0, 90.0], [63.0, 63.0, 63.0, 63.0]),   # entirely past the bottom-right corner
]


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


def test_old_per_side_clamp_is_the_bug_pillow_refuses():
    """Positive control: the replaced per-side clamp turns case 0 into row0 > row1, and Pillow will not draw it."""
    from PIL import Image, ImageDraw
    y0, x0, y1, x1 = CASES[0][0]
    old = [max(0.0, y0), max(0.0, x0), min(H - 1.0, y1), min(W - 1.0, x1)]
    assert old[0] > old[2]
    with pytest.raises(ValueError):
        ImageDraw.Draw(Image.new("RGB", (W, H))).rectangle([old[1], old[0], old[3], old[2]], outline="#ffffff")


def test_overlays_draw_every_case():
    from PIL import Image
    frame = np.zeros((H, W, 3), np.uint8)
    boxes = [box for box, _ in CASES]
    for drawn in (boxes, [[round(v) for v in box] for box in boxes]):  # synthesize_trackers rounds candidates first
        candidates = [{"i": i, "box": box} for i, box in enumerate(drawn)]
        objects = [{"id": i, "box": box} for i, box in enumerate(drawn)]
        assert Image.open(io.BytesIO(S.overlay(frame, candidates))).size == (2 * W, 2 * H)
        assert Image.open(io.BytesIO(SC.boxed(frame, objects))).size == (2 * W, 2 * H)


def _old_overlay(frame, candidates, key, scale=2):
    """The overlay helpers before E7 (both drew the same way), for boxes that need no clamping."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(frame).resize((frame.shape[1] * scale, frame.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(image)
    for c in reversed(candidates):
        r0, c0, r1, c1 = (v * scale for v in c["box"])
        color = S.BOX_COLORS[c[key] % len(S.BOX_COLORS)]
        draw.rectangle([c0, r0, c1, r1], outline=color, width=2)
        label = str(c[key])
        left, top, right, bottom = draw.textbbox((c0 + 2, r0 + 1), label)
        draw.rectangle([left - 1, top - 1, right + 1, bottom + 1], fill="#000000")
        draw.text((c0 + 2, r0 + 1), label, fill=color)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def test_overlays_unchanged_for_boxes_inside_the_image():
    frame = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)
    boxes = [[4, 4, 12, 12], [14, 14, 28, 28], [0, 0, 63, 63], [40, 5, 41, 60]]
    candidates = [{"i": i, "box": b} for i, b in enumerate(boxes)]
    objects = [{"id": i, "box": [float(v) for v in b]} for i, b in enumerate(boxes)]
    assert S.overlay(frame, candidates) == _old_overlay(frame, candidates, "i")
    assert SC.boxed(frame, objects) == _old_overlay(frame, objects, "id")


class _Inputs(dict):
    input_ids = None

    def to(self, device):
        return self


def test_detector_clamps_boxes():
    torch = pytest.importorskip("torch")
    from avo_vla.tools import fm_models

    class Processor:
        def __call__(self, **kwargs):
            return _Inputs()

        def post_process_grounded_object_detection(self, out, *args, **kwargs):
            # GroundingDINO boxes are [x0, y0, x1, y1]: x is the column, y the row.
            xyxy = [[b[1], b[0], b[3], b[2]] for b, _ in CASES]
            return [{"boxes": torch.tensor(xyxy, dtype=torch.float64),
                     "scores": torch.linspace(0.9, 0.3, len(CASES), dtype=torch.float64),
                     "labels": ["cube"] * len(CASES), "text_labels": ["cube"] * len(CASES)}]

    detector = object.__new__(fm_models.Detector)
    detector.name, detector.device, detector.processor, detector.model = "gdino", "cpu", Processor(), lambda **kw: None
    dets = detector(np.zeros((H, W, 3), np.uint8), "cube")
    assert [d["box"] for d in dets] == [expected for _, expected in CASES]


def test_fm_server_clamps_before_sam_and_in_the_reply():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("serve_fm_tools_e7", ROOT / "scripts/serve_fm_tools.py")
    F = importlib.util.module_from_spec(spec)
    saved = list(sys.path)  # the server puts ROOT and ~/envs/fm_extra first on sys.path
    try:
        spec.loader.exec_module(F)
    finally:
        sys.path[:] = saved
    prompted = []

    def segmenter(image, boxes):
        prompted.extend(boxes)
        return [np.zeros(image.shape[:2], bool) for _ in boxes], [0.5] * len(boxes)

    tools = object.__new__(F.Tools)
    tools.threshold, tools.lock, tools.segmenter = 0.1, threading.Lock(), segmenter
    tools.detector = lambda image, text, threshold: [{"box": list(box), "score": 0.9 - 0.1 * i, "label": "cube"}
                                                     for i, (box, _) in enumerate(CASES)]
    out = tools.detect({"image": np.zeros((H, W, 3), np.uint8), "text": "cube"})
    expected = [e for _, e in CASES]
    assert prompted == expected and [d["box"] for d in out] == expected
    for d in out:  # empty masks fall back to the box: centre and mask_box inside the image too
        assert valid(d["mask_box"], H, W) and valid(d["centroid"] * 2, H, W)

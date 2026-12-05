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
"""The perception client, the wire encoding and the server's request checks, with fake models over real HTTP."""
import threading

import numpy as np
import pytest

from x_harness.core.errors import InfrastructureError, ToolInputError
from x_harness.tools import perception as P
from x_harness.tools import perception_server as S


class Models:
    """Fakes of the three models; they record what they were given."""

    def __init__(self):
        self.boxes, self.fail = None, False

    def detector(self, image, text, threshold):
        if self.fail:
            raise RuntimeError("the GPU went away")
        phrases = [text] if isinstance(text, str) else text
        # one box hanging over the bottom-right corner, one per phrase after it, best first
        return [{"box": [60.4, 60.2, 70.0, 99.0], "score": 0.91, "label": phrases[0]}] + [
            {"box": [4.0, 4.0, 12.0, 12.0], "score": 0.5 - 0.1 * i, "label": p} for i, p in enumerate(phrases[1:])]

    def segmenter(self, image, boxes):
        self.boxes = [list(b) for b in boxes]
        masks = []
        for r0, c0, r1, c1 in boxes:
            m = np.zeros(image.shape[:2], bool)
            m[int(r0):int(r1) + 1, int(c0):int(c1) + 1] = True
            masks.append(m)
        if len(masks) > 1:
            masks[1][:] = False                                   # an empty mask: the box centre stands in
        return masks, [0.9] * len(masks)

    def tracker(self, frames, points, stride):
        rc = np.tile(np.array([[p[1:] for p in points]], np.float64), (len(frames), 1, 1)) + stride
        return rc, np.ones(rc.shape[:2])

    def depth(self, image):
        return np.full(image.shape[:2], 0.25)


@pytest.fixture
def served():
    models = Models()
    tools = S.Tools(models.detector, models.segmenter, models.tracker, models.depth, threshold=0.1, stride=2,
                    config={"detector": "fake"})
    server = S.serve(tools, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield models, f"http://127.0.0.1:{server.server_address[1]}", tools
    server.shutdown()
    server.server_close()


IMAGE = np.zeros((64, 64, 3), np.uint8)


def test_encoding_round_trips_arrays_and_refuses_object_arrays():
    from collections.abc import Mapping
    from x_harness.benchmarks.sim import _Cameras

    value = {"a": np.arange(6, dtype=np.int16).reshape(2, 3), "b": [np.float32(1.5), (True, None, "x")],
             "m": np.array([[True, False]])}
    back = P.decode(P.encode(value))
    assert back["a"].dtype == np.int16 and back["a"].tolist() == [[0, 1, 2], [3, 4, 5]] and back["m"].dtype == bool
    assert back["b"] == [1.5, [True, None, "x"]]
    back["a"][0, 0] = 9                                           # a decoded array is writable

    class CustomMapping(Mapping):
        def __init__(self, data):
            self._data = data
        def __getitem__(self, k):
            return self._data[k]
        def __iter__(self):
            return iter(self._data)
        def __len__(self):
            return len(self._data)

    cams = _Cameras(["front"], lambda _n: {"rgb": np.ones((2, 2, 3), dtype=np.uint8)})
    back_map = P.decode(P.encode(CustomMapping({"cams": cams})))
    assert back_map["cams"]["front"]["rgb"].shape == (2, 2, 3)

    with pytest.raises(ValueError, match="object arrays"):
        P.encode({"x": np.array([object()])})
    with pytest.raises(ValueError, match="object arrays"):
        P.decode({"__array__": "", "dtype": "object", "shape": [0]})


def test_detect_clamps_boxes_before_segmentation_and_in_the_reply(served):
    models, url, _ = served
    client = P.PerceptionClient(url)
    assert client.config["detector"] == "fake" and client.config["depth"] is True
    dets = client.detect(IMAGE, ["cup", "plate"])
    assert models.boxes == [[60.4, 60.2, 63.0, 63.0], [4.0, 4.0, 12.0, 12.0]]        # clamped before the masks
    assert dets[0]["box"] == [60.4, 60.2, 63.0, 63.0] and dets[0]["label"] == "cup" and dets[0]["area"] == 16
    assert dets[1]["area"] == 0 and dets[1]["centroid"] == [8.0, 8.0] and dets[1]["mask_box"] == [4, 4, 12, 12]
    assert "mask" not in dets[0]
    masks = client.detect_masks(IMAGE, "cup", threshold=0.3)
    assert masks[0]["mask"].dtype == bool and masks[0]["mask"].shape == (64, 64) and masks[0]["mask"].sum() == 16
    assert client.stats()["calls"]["detect"]["n"] == 1 and set(client.stats()["calls"]) == {
        "health", "detect", "detect_masks"}


def test_track_and_depth(served):
    _, url, _ = served
    client = P.PerceptionClient(url)
    frames = np.zeros((3, 16, 16, 3), np.uint8)
    out = client.track(frames, [(0, 4, 5), (1, 6.5, 7)])
    assert out["rc"].shape == (3, 2, 2) and out["rc"].dtype == np.float32 and out["visible"].dtype == bool
    assert out["rc"][0].tolist() == [[6.0, 7.0], [8.5, 9.0]]                         # the default stride, 2
    assert client.track(frames, [(0, 4, 5)], stride=1)["rc"][0].tolist() == [[5.0, 6.0]]
    one = client.track(frames[:1], [(0, 4, 5)])                                       # one frame: no model call
    assert one["rc"].tolist() == [[[4.0, 5.0]]] and one["visible"].tolist() == [[True]]
    depth = client.depth(IMAGE)
    assert depth.shape == (64, 64) and depth.dtype == np.float32 and float(depth[0, 0]) == 0.25


@pytest.mark.parametrize("call, message", [
    (lambda c: c.detect(np.zeros((64, 64, 3), np.float32), "cup"), "image must be uint8"),
    (lambda c: c.detect(np.zeros((4, 4, 3), np.uint8), "cup"), "H, W >= 8"),
    (lambda c: c.detect(IMAGE, ""), "non-empty string"),
    (lambda c: c.detect(IMAGE, ["x"] * 17), "1..16"),
    (lambda c: c.detect(IMAGE, "cup", threshold=1.5), "threshold must be in"),
    (lambda c: c.track(np.zeros((2, 16, 16, 3), np.uint8), [(5, 1, 1)]), "outside the clip"),
    (lambda c: c.track(np.zeros((2, 16, 16, 3), np.uint8), []), "1..64 triples"),
    (lambda c: c.track(np.zeros((2, 16, 16, 3), np.uint8), [(0, 1, 1)], stride=0), "stride must be"),
    (lambda c: c.post("detect", {"text": "cup"}), "KeyError"),
])
def test_malformed_requests_are_the_callers_error(served, call, message):
    client = P.PerceptionClient(served[1])
    with pytest.raises(ToolInputError, match=message):
        call(client)
    assert isinstance(ToolInputError("x"), ValueError)            # raised inside policy code as a ValueError


def test_server_and_transport_faults_are_infrastructure_errors(served):
    models, url, tools = served
    client = P.PerceptionClient(url)
    models.fail = True
    with pytest.raises(InfrastructureError, match="the GPU went away"):
        client.detect(IMAGE, "cup")
    with pytest.raises(InfrastructureError, match="unknown route"):
        client.post("no_such_route", {})
    tools.depth_model = None
    with pytest.raises(InfrastructureError, match="without a depth model"):
        client.depth(IMAGE)
    with pytest.raises(InfrastructureError, match="failed"):
        P.PerceptionClient("http://127.0.0.1:9", timeout=2)
    assert P.PerceptionClient("http://127.0.0.1:9", check=False).config is None


def test_token_and_loopback_rules():
    models = Models()
    tools = S.Tools(models.detector, models.segmenter, models.tracker)
    with pytest.raises(SystemExit, match="refusing to listen on 0.0.0.0"):
        S.serve(tools, "0.0.0.0", 0)
    assert S.is_loopback("127.0.0.1") and S.is_loopback("localhost") and S.is_loopback("::1")
    assert not S.is_loopback("0.0.0.0") and not S.is_loopback("10.0.0.5") and not S.is_loopback("example.org")
    server = S.serve(tools, "127.0.0.1", 0, token="s3cret")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert P.PerceptionClient(url, token="s3cret").config["depth"] is False
        for token in (None, "wrong"):
            with pytest.raises(InfrastructureError):
                P.PerceptionClient(url, token=token or "")
    finally:
        server.shutdown()
        server.server_close()


def test_mask_summary():
    mask = np.zeros((8, 8), bool)
    assert S.mask_summary(mask) is None
    mask[2:4, 5:8] = True
    assert S.mask_summary(mask) == {"centroid": [2.5, 6.0], "area": 6, "mask_box": [2, 5, 3, 7]}


def test_server_runs_without_cotracker_and_reports_503_on_track(monkeypatch, capsys):
    import sys
    import types

    models = Models()

    fake_pm = types.SimpleNamespace(
        env_paths=lambda: [],
        DETECTORS={"gdino": "fake/gdino"},
        SAM2="fake/sam2",
        DEPTH="fake/depth",
        Detector=lambda _name: models.detector,
        Segmenter=lambda: models.segmenter,
        PointTracker=lambda _mode: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'cotracker'")),
        DepthEstimator=lambda: models.depth,
    )
    monkeypatch.setitem(sys.modules, "x_harness.tools.perception_models", fake_pm)
    tools = S.load_tools(detector="gdino", tracker="online", depth=False)
    err = capsys.readouterr().err
    assert "CoTracker unavailable" in err and "XHARNESS_COTRACKER_PATH" in err
    assert tools.tracker is None and tools.config["tracker"] is None
    # Direct Tools(..., tracker=None) also surfaces tracker=False in /health config
    assert S.Tools(models.detector, models.segmenter, None).config["tracker"] is False

    server = S.serve(tools, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        client = P.PerceptionClient(url)
        assert client.config["detector"] == "gdino" and client.config["tracker"] is None
        assert len(client.detect(IMAGE, "cup")) == 1
        frames = np.zeros((2, 16, 16, 3), np.uint8)
        with pytest.raises(InfrastructureError, match="XHARNESS_COTRACKER_PATH"):
            client.track(frames, [(0, 4, 5)])
    finally:
        server.shutdown()
        server.server_close()

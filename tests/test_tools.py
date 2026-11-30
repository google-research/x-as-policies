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
"""The tool registry, the built-in geometry tools, the vision facade with its budgets, and the color stand-in."""
import numpy as np
import pytest

from x_harness.core.errors import InfrastructureError
from x_harness.tools import ColorPerception, ToolBox, Vision, get_registered_tools, register_tool, unregister_tool
from x_harness.tools import toolbox as T
from x_harness.tools.vision import CALLS_PER_EPISODE, CALLS_PER_PROGRAM_CALL

K = np.array([[110.0, 0.0, 48.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]])


def camera(height=0.9):
    """A camera looking straight down at a table (z = 0) with a red block whose top is at z = 0.05."""
    R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T_w2c = np.eye(4)
    T_w2c[:3, :3], T_w2c[:3, 3] = R, -R @ np.array([0.0, 0.0, height])
    rgb = np.full((96, 96, 3), (205, 208, 214), np.uint8)
    depth = np.full((96, 96), int(height * 1000), np.int16)
    rgb[30:40, 50:60], depth[30:40, 50:60] = (220, 40, 40), int((height - 0.05) * 1000)
    rgb[70:80, 20:36] = (40, 195, 70)
    return {"rgb": rgb, "depth": depth, "K": K, "T_w2c": T_w2c}


def test_built_in_tools_project_and_back_project_consistently():
    cam = camera()
    row, col, z = T.world_to_pixel(cam, [0.05, -0.02, 0.05])
    assert z == pytest.approx(0.85)
    assert T.pixel_to_world(cam, row, col, z) == pytest.approx([0.05, -0.02, 0.05], abs=1e-9)
    blob = T.color_blob_3d(cam, (220, 40, 40))
    assert blob["ok"] and blob["pixels"] == 100 and blob["xyz"][2] == pytest.approx(0.05, abs=1e-3)
    assert T.pixel_to_world(cam, *blob["pixel"]) == pytest.approx(blob["xyz"], abs=1e-3)       # depth from the image
    assert not T.color_blob_3d(cam, (0, 0, 255))["ok"]
    assert T.table_height(cam) == pytest.approx(0.0, abs=1e-3)
    no_depth = dict(cam, depth=None)
    assert T.table_height(no_depth) is None and T.pixel_to_world(no_depth, 5, 5) is None
    assert T.color_blob_3d(no_depth, (220, 40, 40)) == {"ok": False, "reason": "no depth"}


def test_register_tool_lists_the_tool_and_vision_exposes_it():
    @register_tool(category="demo")
    def twice(x):
        """Two times x.

        A second paragraph that the prompt does not show."""
        return 2 * x
    try:
        assert get_registered_tools("demo")["twice"].description == "Two times x."
        vision = Vision()
        assert vision.twice(4) == 8
        text = vision.describe()
        assert "vision.twice(x)  [demo] Two times x." in text and "vision.detect(" in text
        assert "second paragraph" not in text
    finally:
        unregister_tool("twice")
    assert "twice" not in get_registered_tools()
    with pytest.raises(AttributeError, match="no tool 'twice'"):
        Vision().twice
    with pytest.raises(ValueError, match="public Python identifier"):
        register_tool(name="_hidden")(lambda: 0)


def test_toolbox_can_hold_its_own_tools_only():
    box = ToolBox(include_registered=False, extra={"area": lambda w, h: w * h})
    assert box.names() == ["area"] and box.call("area", 2, 3) == 6 and "world_to_pixel" not in box
    assert "vision.area(w, h)" in box.describe_for_prompt()
    assert ToolBox(include_registered=False).describe_for_prompt() == "No extra tools."
    assert set(ToolBox(categories=("geometry",)).names()) == {
        "arc_waypoints", "object_obb_3d", "pixel_to_world", "probe_offsets",
        "table_height", "triangulate_pixels", "world_to_pixel"}
    with pytest.raises(KeyError, match="no tool 'missing'"):
        box.call("missing")


def test_color_stand_in_finds_named_colors_only():
    cam = camera()
    backend = ColorPerception()
    found = backend.post("detect_masks", {"image": cam["rgb"], "text": ["the red block", "green pad", "a mug"]})
    assert [d["label"] for d in found] == ["green pad", "the red block"]          # largest blob first
    red = found[1]
    assert red["box"] == [30, 50, 39, 59] and red["centroid"] == [34.5, 54.5] and int(red["mask"].sum()) == 100
    assert "mask" not in backend.post("detect", {"image": cam["rgb"], "text": ["red"]})[0]
    assert ColorPerception.color_of("a GREY-ish cup.") == "gray" and ColorPerception.color_of("cup") is None
    with pytest.raises(InfrastructureError):
        backend.post("track", {})


def test_vision_checks_inputs_and_returns_only_documented_keys():
    cam = camera()
    vision = Vision(ColorPerception())
    dets = vision.detect(cam["rgb"], "red block")
    assert set(dets[0]) == {"box", "score", "label", "centroid"}
    graph = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red block"])
    assert [o["label"] for o in graph["objects"]] == ["red block"]
    assert graph["objects"][0]["xyz"][2] == pytest.approx(0.05, abs=2e-3)
    for bad_image in (cam["rgb"].astype(float), cam["rgb"][..., 0], "image"):
        with pytest.raises(ValueError, match="uint8"):
            vision.detect(bad_image, "red")
    for bad_text in ("", [], ["x"] * 17, ["ok", 3], "y" * 201):
        with pytest.raises(ValueError, match="phrase"):
            vision.detect(cam["rgb"], bad_text)
    for bad_threshold in (0, 1.0, "0.5", True):
        with pytest.raises(ValueError, match="threshold"):
            vision.detect(cam["rgb"], "red", bad_threshold)
    with pytest.raises(ValueError, match="depth must match"):
        vision.get_scene_graph(cam["rgb"], cam["depth"][:10], cam["K"], cam["T_w2c"], ["red"])
    assert vision.stats()["calls"] == 3      # refused inputs are not counted; the camera check comes after admission


def test_vision_budgets_per_program_call_and_per_episode():
    cam = camera()
    vision = Vision(ColorPerception())
    for _ in range(CALLS_PER_PROGRAM_CALL):
        vision.detect(cam["rgb"], "red")
    with pytest.raises(ValueError, match="16 vision calls per program call"):
        vision.detect(cam["rgb"], "red")
    vision.start_window()
    vision.detect(cam["rgb"], "red")                        # a new program call has a new window
    small = Vision(ColorPerception(), calls_per_episode=3)
    for _ in range(3):
        small.start_window()
        small.detect(cam["rgb"], "red")
    small.start_window()
    with pytest.raises(ValueError, match="3 vision calls per episode"):
        small.detect(cam["rgb"], "red")
    assert CALLS_PER_EPISODE == 200


def test_vision_without_a_backend_is_an_infrastructure_fault_and_passes_the_threshold():
    cam = camera()
    with pytest.raises(InfrastructureError, match="no perception backend"):
        Vision().detect(cam["rgb"], "red")

    class Recorder:
        def __init__(self):
            self.calls = []

        def post(self, route, payload):
            self.calls.append((route, payload.get("threshold"), payload["text"]))
            return []
    backend = Recorder()
    vision = Vision(backend, scene_graph_fn=lambda dets, *a, **k: {"n_points": k["n_points"]})
    vision.detect(cam["rgb"], "mug")
    vision.detect(cam["rgb"], ["mug", "cup"], 0.3)
    assert vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"][:3], "mug", n_points=7) == {
        "n_points": 7}
    assert backend.calls == [("detect", None, ["mug"]), ("detect", 0.3, ["mug", "cup"]),
                             ("detect_masks", 0.15, ["mug"])]


def test_vision_default_scene_graph_schema_mask_meta_track_depth_and_geometry_tools():
    cam = camera()
    vision = Vision(ColorPerception())
    graph = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red block"], n_points=5)
    obj = graph["objects"][0]
    for key in ("yaw_deg", "major_m", "minor_m", "points"):
        assert key in obj, key
    assert len(obj["points"]) == 5

    # SAM 2 mask metadata is preserved in Vision.detect(); track, analyze_demo_video and depth forward to backend
    class RichBackend:
        def post(self, route, payload):
            if route == "detect":
                return [{"box": [1, 2, 10, 12], "score": 0.9, "label": "cup", "centroid": [5.5, 7.0],
                         "area": 88, "mask_box": [1, 2, 10, 12], "mask_iou": 0.94, "extra_ignored": 1}]
            if route == "track":
                n_t, n_p = len(payload["frames"]), len(payload["points"])
                rc = np.zeros((n_t, n_p, 2), dtype=np.float32)
                rc[-1, 0] = [10.0, 20.0]
                return {"rc": rc, "visible": np.ones((n_t, n_p), dtype=bool)}
            if route == "depth":
                return np.full(payload["image"].shape[:2], 0.5, dtype=np.float32)
            raise AssertionError(route)

    rich = Vision(RichBackend())
    d = rich.detect(cam["rgb"], "cup")[0]
    assert d["area"] == 88 and d["mask_box"] == [1, 2, 10, 12] and d["mask_iou"] == 0.94
    assert "extra_ignored" not in d
    tr = rich.track([cam["rgb"], cam["rgb"]], [[0, 1.0, 2.0]])
    assert tr["rc"].shape == (2, 1, 2) and tr["visible"].all()
    # Exercise analyze_demo_video with real frame motion + init_depth/K/T_w2c so track & end_xyz both run
    f0 = np.full_like(cam["rgb"], 20)
    f1 = f0.copy()
    f1[16:30, 16:30] = 240
    f2 = f0.copy()
    f2[32:44, 52:62] = 240
    demo = rich.analyze_demo_video([f0, f1, f2], init_rgb=f2, init_depth=cam["depth"], K=cam["K"], T_w2c=cam["T_w2c"])
    assert demo["n_frames"] == 3 and len(demo["events"]) == 1 and demo["events"][0]["end_xyz"] is not None
    assert rich.depth(cam["rgb"]).shape == cam["rgb"].shape[:2]

    # Newly exposed 3D geometry tools are callable via Vision
    cam2 = camera(height=0.9)
    cam2["T_w2c"] = cam["T_w2c"].copy()
    cam2["T_w2c"][:3, 3] = -cam["T_w2c"][:3, :3] @ np.array([0.25, 0.0, 0.9])
    pt = [0.05, -0.02, 0.05]
    r1, c1, _ = vision.world_to_pixel(cam, pt)
    r2, c2, _ = vision.world_to_pixel(cam2, pt)
    tri = vision.triangulate_pixels(cam, (r1, c1), cam2, (r2, c2))
    assert tri["ok"] and tri["xyz"] == pytest.approx(pt, abs=1e-4)
    mask = np.zeros((96, 96), dtype=bool)
    mask[30:40, 50:60] = True
    obb = vision.object_obb_3d(cam, mask)
    assert obb["ok"] and obb["xyz"][2] == pytest.approx(0.05, abs=2e-3)
    arc = vision.arc_waypoints([0.3, 0.0, 0.2], [0.0, 0.0, 0.2], [0.0, 0.0, 1.0], 90.0, n_waypoints=4)
    assert len(arc) == 4 and arc[-1] == pytest.approx([0.0, 0.3, 0.2], abs=1e-6)
    offsets = vision.probe_offsets(0.004, [0.0, 0.0, 1.0])
    assert len(offsets) >= 4 and all(abs(o[2]) < 1e-9 for o in offsets)

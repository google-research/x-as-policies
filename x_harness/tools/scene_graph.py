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

"""3D scene graphs and demonstration-video events from detections, masks, depth and point tracks.

Pure numpy over what a perception server returns (masks from /detect_masks, tracks from /track), so every rule can
be tested without a model. Images are indexed (row, col); boxes are [row0, col0, row1, col1], not xyxy. Depth is
int16 or uint16 millimetres with 0 for unknown. K is the 3x3 pinhole matrix and T_w2c the world-to-camera
transform (3x4 or 4x4) in OpenCV axes: +x right, +y down, +z into the scene.

  erode, color_name, relations     shared by every benchmark's scene graph (x_harness/benchmarks/<name>/perception.py)
  scene_graph, free_place          the tabletop scene graph of the table bounds below, with a free spot to place at
  demo_events                      motion events of a demonstration video, by frame differencing and point tracks
  clamp_box                        a detection box kept inside the image

The table bounds (|x| <= 0.40, |y| <= 0.45, z >= 0.003) and the 0.12 m clearance of free_place describe one
tabletop; benchmarks with other workspaces pass their own bounds in their perception module. The other numbers
(erosion, percentiles, color bins, relation tolerances, frame-difference thresholds, caps) are choices of this code.
"""
import colorsys
import math

import numpy as np

TABLE_X, TABLE_Y, MIN_Z = 0.40, 0.45, 0.003
FREE_CLEARANCE = 0.12
FREE_GRID_X, FREE_GRID_Y, FREE_GRID_STEP = 0.30, 0.35, 0.02
ERODE_ITERATIONS = 2
DUPLICATE_IOU = 0.8
XY_TOLERANCE = 0.01
TOP_TOLERANCE = 0.005
DIFF_THRESHOLD = 25
MIN_CHANGED_PIXELS = 20
MAX_GAP = 2
# One pair is enough: the containers that cover the cubes in the VideoUnmask and VideoUnmaskSwap demonstrations
# appear from one frame to the next.
MIN_PAIRS = 1
MAX_EVENTS = 16
MAX_COMPONENTS = 4
RDP_TOLERANCE = 4.0


def erode(mask, iterations=ERODE_ITERATIONS):
    """3x3 binary erosion; returns the input when erosion would leave nothing."""
    out = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        padded = np.pad(out, 1, constant_values=False)
        nxt = np.ones_like(out)
        for dr in (0, 1, 2):
            for dc in (0, 1, 2):
                nxt &= padded[dr:dr + out.shape[0], dc:dc + out.shape[1]]
        if not nxt.any():
            return out
        out = nxt
    return out


def backproject(rows, cols, depth, K, T_w2c):
    """World points (N, 3) of pixels with depth > 0 (int16 mm), OpenCV world-to-camera [R|t]."""
    depth = np.asarray(depth).reshape(np.asarray(depth).shape[:2]).astype(np.float64)
    z = depth[rows, cols] / 1000.0
    keep = z > 0
    rows, cols, z = rows[keep], cols[keep], z[keep]
    K, E = np.asarray(K, dtype=np.float64), np.asarray(T_w2c, dtype=np.float64).reshape(-1, 4)[:3]
    cam = np.stack([(cols - K[0, 2]) * z / K[0, 0], (rows - K[1, 2]) * z / K[1, 1], z], axis=1)
    return (cam - E[:, 3]) @ E[:, :3]


def color_name(rgb):
    r, g, b = (float(v) / 255.0 for v in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.2:
        return "black"
    if s < 0.2:
        return "white" if v > 0.75 else "gray"
    hue = h * 360.0
    for limit, name in ((15, "red"), (40, "orange"), (70, "yellow"), (165, "green"), (195, "cyan"),
                        (255, "blue"), (290, "purple"), (345, "pink")):
        if hue < limit:
            return name
    return "red"


MAX_POINTS = 256


def _object(det, image, depth, K, T_w2c, n_points=0):
    mask = np.asarray(det["mask"], dtype=bool)
    core = erode(mask)
    rows, cols = np.nonzero(core)
    if not len(rows):
        return None
    points = backproject(rows, cols, depth, K, T_w2c)
    if not len(points):
        return None
    xyz = np.median(points, axis=0)
    if abs(xyz[0]) > TABLE_X or abs(xyz[1]) > TABLE_Y or xyz[2] < MIN_Z:
        return None
    lo, hi = np.percentile(points, 5, axis=0), np.percentile(points, 95, axis=0)
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    yaw, major, minor = 0.0, float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if len(xy) >= 3:
        vals, vecs = np.linalg.eigh(np.cov(xy.T))
        vx, vy = vecs[:, int(np.argmax(vals))]
        yaw = math.atan2(vy, vx)
        yaw = yaw - math.pi if yaw > math.pi / 2 else (yaw + math.pi if yaw <= -math.pi / 2 else yaw)
        u = np.array([math.cos(yaw), math.sin(yaw)])
        a, b = xy @ u, xy @ np.array([-u[1], u[0]])
        major = float(np.percentile(a, 95) - np.percentile(a, 5))
        minor = float(np.percentile(b, 95) - np.percentile(b, 5))
    rgb = np.median(np.asarray(image)[rows, cols].reshape(-1, 3), axis=0)
    obj = {"label": det["label"], "score": det["score"], "box": det["box"], "centroid": det["centroid"],
           "xyz": [round(float(v), 4) for v in xyz], "extent": [round(float(v), 4) for v in hi - lo],
           "z_top": round(float(hi[2]), 4), "yaw": round(yaw, 4), "yaw_deg": round(math.degrees(yaw), 2),
           "major_m": round(major, 4), "minor_m": round(minor, 4), "color": color_name(rgb),
           "pixels": int(len(points)), "_mask": mask}
    if n_points:
        idx = np.linspace(0, len(points) - 1, min(len(points), n_points)).round().astype(int)
        obj["points"] = np.round(points[idx], 4).tolist()
    return obj


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else 0.0


def relations(objects):
    """inside / on_top_of (subject's xy within the object's footprint, subject's footprint smaller;
    on_top_of when the subject's median z is above the object's top, inside otherwise) and, per
    object, its nearest other object."""
    out = []
    for i, a in enumerate(objects):
        for j, b in enumerate(objects):
            if i == j:
                continue
            within = (abs(a["xyz"][0] - b["xyz"][0]) <= b["extent"][0] / 2 + XY_TOLERANCE
                      and abs(a["xyz"][1] - b["xyz"][1]) <= b["extent"][1] / 2 + XY_TOLERANCE)
            if within and a["extent"][0] * a["extent"][1] < b["extent"][0] * b["extent"][1]:
                rel = "on_top_of" if a["xyz"][2] > b["z_top"] - TOP_TOLERANCE else "inside"
                out.append({"relation": rel, "subject": i, "object": j})
    for i, a in enumerate(objects):
        others = [(float(np.linalg.norm(np.subtract(a["xyz"], b["xyz"]))), j) for j, b in enumerate(objects) if j != i]
        if others:
            d, j = min(others)
            out.append({"relation": "nearest", "subject": i, "object": j, "distance_m": round(d, 4)})
    return out


def free_place(objects):
    """The grid point nearest the table centre whose xy distance to every object is at least
    FREE_CLEARANCE, as [x, y, 0.0]; None when there is none."""
    # Integer multiples of the step, so the grid contains the centre (0, 0).
    xs, ys = (np.arange(-n, n + 1) * FREE_GRID_STEP for n in (int(math.floor(b / FREE_GRID_STEP + 1e-9))
                                                             for b in (FREE_GRID_X, FREE_GRID_Y)))
    grid = np.array([(x, y) for x in xs for y in ys])
    if objects:
        centres = np.array([o["xyz"][:2] for o in objects])
        clear = np.min(np.linalg.norm(grid[:, None, :] - centres[None, :, :], axis=2), axis=1) >= FREE_CLEARANCE
        grid = grid[clear]
    if not len(grid):
        return None
    x, y = grid[int(np.argmin(np.linalg.norm(grid, axis=1)))]
    return [round(float(x), 4), round(float(y), 4), 0.0]


def check_camera(image, depth, K, T_w2c):
    image, depth = np.asarray(image), np.asarray(depth)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be uint8 (H, W, 3), got {image.dtype} {image.shape}")
    if depth.shape[:2] != image.shape[:2]:
        raise ValueError(f"depth must be aligned with image {image.shape[:2]}, got {depth.shape}")
    if np.asarray(K).shape != (3, 3) or np.asarray(T_w2c).size not in (12, 16):
        raise ValueError("K must be 3x3 and T_w2c 3x4 (or 4x4)")


def scene_graph(detections, image, depth, K, T_w2c, n_points=0):
    """{"objects": [...], "relations": [...], "free_place_xyz"} from /detect_masks detections."""
    n_points = int(min(max(int(n_points), 0), MAX_POINTS))
    objects = []
    for det in detections:
        obj = _object(det, image, depth, K, T_w2c, n_points=n_points)
        if obj is None or any(_iou(obj["_mask"], kept["_mask"]) > DUPLICATE_IOU for kept in objects):
            continue
        objects.append(obj)
    for i, obj in enumerate(objects):
        del obj["_mask"]
        obj["id"] = i
    return {"objects": objects, "relations": relations(objects), "free_place_xyz": free_place(objects)}


def components(mask, min_pixels=MIN_CHANGED_PIXELS):
    """4-connected components of a bool mask, largest first: {"centroid", "box", "pixels"}."""
    seen, out = np.zeros_like(mask, dtype=bool), []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        seen[r0, c0], stack, members = True, [(r0, c0)], []
        while stack:
            r, c = stack.pop()
            members.append((r, c))
            for v, u in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and mask[v, u] and not seen[v, u]:
                    seen[v, u] = True
                    stack.append((v, u))
        if len(members) >= min_pixels:
            pts = np.array(members)
            out.append({"centroid": [round(float(pts[:, 0].mean()), 1), round(float(pts[:, 1].mean()), 1)],
                        "box": [int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max())],
                        "pixels": len(members)})
    return sorted(out, key=lambda c: -c["pixels"])


def changed(a, b):
    return np.abs(b.astype(np.int16) - a.astype(np.int16)).max(axis=2) > DIFF_THRESHOLD


def motion_segments(frames):
    """[(first pair, last pair)] of runs of frame pairs with at least MIN_CHANGED_PIXELS changed pixels,
    runs closer than MAX_GAP pairs merged, runs shorter than MIN_PAIRS dropped. Pair k is frames k, k+1."""
    moving = [int(changed(a, b).sum()) >= MIN_CHANGED_PIXELS for a, b in zip(frames[:-1], frames[1:])]
    runs = []
    for k, m in enumerate(moving):
        if not m:
            continue
        if runs and k - runs[-1][1] - 1 <= MAX_GAP:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    return [(s, e) for s, e in runs if e - s + 1 >= MIN_PAIRS]


def rdp(points, tolerance=RDP_TOLERANCE):
    """Indices kept by Ramer-Douglas-Peucker simplification of a 2D polyline."""
    if len(points) < 3:
        return list(range(len(points)))
    p = np.asarray(points, dtype=np.float64)
    a, b = p[0], p[-1]
    ab = b - a
    norm = float(np.linalg.norm(ab))
    rel = p - a
    d = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / norm if norm > 0 else np.linalg.norm(rel, axis=1)
    k = int(np.argmax(d))
    if d[k] <= tolerance:
        return [0, len(points) - 1]
    left, right = rdp(points[:k + 1], tolerance), rdp(points[k:], tolerance)
    return left[:-1] + [k + i for i in right]


def _centroid(mask):
    rows, cols = np.nonzero(mask)
    return [round(float(rows.mean()), 1), round(float(cols.mean()), 1)] if len(rows) else None


def check_frames(frames):
    frames = [np.asarray(f) for f in frames]
    if frames and not all(f.dtype == np.uint8 and f.ndim == 3 and f.shape == frames[0].shape for f in frames):
        raise ValueError("demo_rgb must be same-size uint8 (H, W, 3) frames")
    return frames


def demo_events(frames, track, depth=None, K=None, T_w2c=None):
    """{"events", "waypoints", "n_frames"} of a demonstration video; track(frames, queries) is the FM
    point tracker. With depth, K and T_w2c of the first execution frame (the scene the demo ends in),
    each event also gets end_xyz."""
    frames = check_frames(frames)
    if len(frames) < 2:
        return {"events": [], "waypoints": [], "n_frames": len(frames)}
    segments = motion_segments(frames)
    if len(segments) > MAX_EVENTS:
        segments = sorted(sorted(segments, key=lambda s: s[0] - s[1])[:MAX_EVENTS])
    events = []
    for s, e in segments:
        masks = [changed(frames[k], frames[k + 1]) for k in range(s, e + 1)]
        union = np.logical_or.reduce(masks)
        rows, cols = np.nonzero(union)
        events.append({"start_frame": s, "end_frame": e + 1,
                       "motion_box": [int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())],
                       "start_rc": _centroid(np.logical_or.reduce(masks[:2])),
                       "end_rc": _centroid(np.logical_or.reduce(masks[-2:])),
                       "net_change": components(changed(frames[s], frames[e + 1]))[:MAX_COMPONENTS]})
    if events:
        result = track(frames, [[ev["start_frame"], *ev["start_rc"]] for ev in events])
        rc, visible = np.asarray(result["rc"]), np.asarray(result["visible"])
        for n, ev in enumerate(events):
            span = range(ev["start_frame"], ev["end_frame"] + 1)
            ev["trajectory"] = [[t, round(float(rc[t, n, 0]), 1), round(float(rc[t, n, 1]), 1), bool(visible[t, n])]
                                for t in span]
    waypoints = []
    for n, ev in enumerate(events):
        path = [p[1:3] for p in ev["trajectory"]]
        waypoints += [{"event": n, "frame": ev["trajectory"][k][0], "rc": path[k]} for k in rdp(path)]
    if depth is not None and K is not None and T_w2c is not None:
        for ev in events:
            r, c = (int(np.clip(round(v), 0, n - 1)) for v, n in zip(ev["end_rc"], np.asarray(depth).shape[:2]))
            pts = backproject(np.array([r]), np.array([c]), depth, K, T_w2c)
            ev["end_xyz"] = [round(float(v), 4) for v in pts[0]] if len(pts) else None
    return {"events": events, "waypoints": waypoints, "n_frames": len(frames)}


def clamp_box(box, h, w):
    """box [row0, col0, row1, col1] clamped into an h x w image, as floats, with 0 <= row0 <= row1 <= h - 1 and
    0 <= col0 <= col1 <= w - 1. Clamping each side on its own lets a box that starts in the last half-pixel row
    come out with row0 > row1, which image libraries refuse to draw."""
    r0, c0, r1, c1 = (float(v) for v in box)
    r0 = min(max(r0, 0.0), h - 1.0)
    c0 = min(max(c0, 0.0), w - 1.0)
    r1 = min(max(r1, r0), h - 1.0)
    c1 = min(max(c1, c0), w - 1.0)
    return [r0, c0, r1, c1]

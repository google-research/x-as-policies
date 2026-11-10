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

"""What the e6 Track B arms show the model: the scene graph and the demonstration analysis the harness computes
with the e5 T-Perc3D tools, the camera images, the robot's proprioception, and the progress measure of the Hybrid
guard (per action, with the loop watchdog's thresholds).

A tool call the FM server rejects as invalid (ToolInputError) is shown to the model as an error; a server or
transport failure (InfrastructureError) propagates, so the episode is rerun instead of scored.
"""
import io

import numpy as np

from avo_vla.harness.contracts import ToolInputError
from avo_vla.online import prompts as P
from avo_vla.tools import loop_watchdog as W
from avo_vla.tools.boxes import clamp_box

# synthesize_trackers.BOX_COLORS, the colors of the e5 probe overlays (tests/test_e6_online.py checks they agree).
BOX_COLORS = ("#ff00ff", "#00ffff", "#ffff00", "#ff8000", "#ffffff", "#8000ff")
CAMERA_KEYS = ("front_image", "front_depth", "front_camera_intrinsic", "front_camera_extrinsic")


def png(frame):
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(np.asarray(frame)).save(out, format="PNG")
    return out.getvalue()


def boxed(frame, objects, scale=2):
    """PNG of the frame enlarged `scale`x with each scene-graph object's box drawn and labeled with its id, drawn
    lowest score first (objects come highest score first), as synthesize_trackers.overlay draws probe candidates."""
    from PIL import Image, ImageDraw
    frame = np.asarray(frame)
    image = Image.fromarray(frame).resize((frame.shape[1] * scale, frame.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(image)
    for obj in reversed(objects):
        r0, c0, r1, c1 = (v * scale for v in clamp_box(obj["box"], *frame.shape[:2]))
        color = BOX_COLORS[obj["id"] % len(BOX_COLORS)]
        draw.rectangle([c0, r0, c1, r1], outline=color, width=2)
        label = str(obj["id"])
        left, top, right, bottom = draw.textbbox((c0 + 2, r0 + 1), label)
        draw.rectangle([left - 1, top - 1, right + 1, bottom + 1], fill="#000000")
        draw.text((c0 + 2, r0 + 1), label, fill=color)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def rounded(value, digits=3):
    """value with every float (numpy scalars and arrays included) rounded, for the prompt."""
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    if isinstance(value, np.ndarray):
        return rounded(value.tolist(), digits)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits)
    return value


def sample_indices(n, k=P.MAX_DEMO_FRAMES):
    """k evenly spaced frame indices from 0 to n - 1, first and last included (all of them when n <= k)."""
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def has_frames(frames):
    return frames is not None and len(frames) > 0


class Scene:
    def __init__(self, vision, kinematics_source, phrases):
        """vision: the controller's FMVision (all four tools); kinematics_source: the task's trusted kinematics.py
        (synthesize_trackers.kinematics_source); phrases: the default scene-graph queries."""
        namespace = {}
        exec(compile(kinematics_source, "kinematics.py", "exec"), namespace)
        self.eef_position, self.gripper_opening = namespace["eef_position"], namespace["gripper_opening"]
        self.vision, self.phrases = vision, [str(p) for p in phrases][:P.MAX_QUERIES]
        if not self.phrases:
            raise ValueError("Scene needs at least one default query")

    def graph(self, obs, queries=None):
        """(scene graph for the prompt, its objects, its free_place_xyz) on obs's front camera; queries default to
        the phrases. On an error: ({"error": ...}, [], None)."""
        queries = list(queries or self.phrases)
        missing = [k for k in CAMERA_KEYS if obs.get(k) is None]
        if missing:
            return {"error": f"the observation lacks {', '.join(missing)}"}, [], None
        try:
            graph = self.vision.get_scene_graph(*(obs[k] for k in CAMERA_KEYS), queries)
        except ToolInputError as exc:
            return {"error": f"ValueError: {exc}"}, [], None
        return rounded(graph), graph["objects"], graph.get("free_place_xyz")

    def demo(self, initial_obs):
        """(analysis for the prompt, or None on a task without demonstration frames; the shown frame indices).
        Called once per episode, on the observation after reset, with that observation's depth and camera."""
        frames = initial_obs.get("demo_frames")
        if not has_frames(frames):
            return None, []
        indices = sample_indices(len(frames))
        try:
            result = self.vision.analyze_demo_video(list(frames), None, initial_obs.get("front_depth"),
                                                    initial_obs.get("front_camera_intrinsic"),
                                                    initial_obs.get("front_camera_extrinsic"))
        except ToolInputError as exc:
            return {"error": f"ValueError: {exc}"}, indices
        out = {"events": [{k: v for k, v in ev.items() if k != "trajectory"} for ev in result["events"]],
               "waypoints": result["waypoints"][:P.MAX_WAYPOINTS], "n_frames": result["n_frames"]}
        if len(result["waypoints"]) > P.MAX_WAYPOINTS:
            out["waypoints_total"] = len(result["waypoints"])
        return rounded(out), indices

    def proprio(self, state):
        """(tool center point [x, y, z] in m, gripper opening in m) of a robot_state, rounded for the prompt."""
        tcp = [round(float(v), 3) for v in np.asarray(self.eef_position(state), dtype=np.float64).reshape(3)]
        return tcp, round(float(self.gripper_opening(state)), 4)

    def no_progress(self, start_state, outcome):
        """Hybrid guard: during the action, the tool center point stayed within the watchdog's MAX_DISPLACEMENT of
        where it started and the gripper opening (start included) spanned less than its MAX_GRIPPER_RANGE."""
        start = np.asarray(self.eef_position(start_state), dtype=np.float64).reshape(3)
        states = outcome.get("chunk_states")
        states = list(states) if states is not None else []
        tcps = [np.asarray(self.eef_position(s), dtype=np.float64).reshape(3) for s in states]
        grips = [float(self.gripper_opening(start_state))] + [float(self.gripper_opening(s)) for s in states]
        displacement = max((float(np.linalg.norm(t - start)) for t in tcps), default=0.0)
        return displacement < W.MAX_DISPLACEMENT and float(np.ptp(grips)) < W.MAX_GRIPPER_RANGE

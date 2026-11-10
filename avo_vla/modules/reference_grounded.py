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

"""Human-written reference grounded-subgoal predictor (not produced by AVO search).

Covers ButtonUnmask, VideoUnmask and BinFill for the symbolic-grounded checkpoint, reading
only public observations. Subgoal text copies the benchmark templates, with pixel
<row, col> points on the 256x256 front image; offsets were measured on the 100 train
demonstrations per task (H5 revision a5e4e25).

Stage switches wait for physical evidence and lean late: the checkpoint was trained on both the
online label and the later planner label, while an early switch can fail the episode (a
container put down before it counts as picked up leaves the pick task pending, and picking the
next one then fails). Evidence is the settled finger width and the TCP height from the joints,
read at every executed step (chunk_states), so a chunk can finish more than one stage; frames
only place targets.

v4 changes after closed-loop failures of v3 (val seeds 7/17/27, episodes 0-19): the policy holds
objects at settled widths 0.018-0.028, not only the 0.018 of the demonstrations, and a press
counts only once the TCP reaches the button (v3 also switched after the gripper had been closed
for three chunks, while the policy sometimes closes it and hovers without pressing).

v5: a container stage ends only on TCP height. v4 also ended it 12 steps after the hidden cube
reappeared; in all 8 container failures of v4 that fired with the TCP at 0.114-0.149 (6 of them
held at width 0.028, likely a tilted grasp), before the container cleared 0.15, so the pick never
registered.

v6 (BinFill): cube targets prefer cubes clear of the bin board; of v4's targets within 20 px of the
bin label 3 of 8 were never grasped (40-60 chunks each), against 3 of 162 beyond 30 px. A cube stage
that runs STUCK_CHUNKS without a hold moves on to another cube of the color (v4's successful cube
stages lasted at most 22 chunks).

v7 (BinFill): cube targets follow the order in which cubes of the color appeared. In dynamic episodes
the env holds cube idx >= 1 of each color off the table until step 50*idx and the planner picks idx
0, 1, ... in turn, so "the second blue cube" names the second blue cube to appear. All 23 unsuccessful
pick visits of v4 and v6 (val seeds 7/17/27) aimed at a cube other than the one the oracle subgoal
names for that ordinal and color, against 3 of 129 when they agreed; the failed targets included cubes
the oracle picks without trouble when named with their own ordinal. Cubes visible from the first frame
tie, and the v6 preferences decide among them.
"""
import math
import re

import numpy as np

from avo_vla.modules.base_tracker import BaseMemoryTracker, ExecutionAction

CHANNEL = {"red": 0, "green": 1, "blue": 2}
NUMBER = {w: i + 1 for i, w in enumerate("one two three four five six seven eight nine ten".split())}
ORDINAL = "first second third fourth fifth sixth seventh eighth ninth tenth".split()

CUBE_TO_CONTAINER = (-3.0, -0.5)  # Unmask: container label minus t0 centroid of the cube it hides
CUBE_TO_LABEL = (-0.4, -0.4)      # BinFill: cube label minus centroid of its saturated pixels
HOLE_TO_BIN = (1.3, -0.6)         # BinFill: bin label minus centroid of the dark hole at t0

HOLD_WIDTH = (0.005, 0.030)   # settled around a cube (0.018-0.020) or container (0.018-0.028); closed on nothing reads 0-0.004
SETTLE_STEPS, SETTLE_DELTA = 3, 0.0005  # fingers moved less than this per step: stalled on an object or paused
GRIPPER_OPEN = 0.035          # fully open is 0.04
MIN_CUBE_PIXELS = 15
BIN_CLEAR, NEAR_BIN = 12, 26  # px from the bin label: on the board rim; fingers would meet the 5 cm board
STUCK_CHUNKS, SKIP_RADIUS = 24, 8
MATCH_RADIUS = 6   # px; distinct cubes sit at least ~15 px apart on the front image
STABLE_FRAMES = 4  # a new blob counts as a cube once still for this many frames (a carried cube moves)
CHUNK = 16

# TCP height (m) at which a stage has certainly registered; online labels switch at TCP z
# 0.054-0.089 (cube clears 0.05), 0.170-0.179 (container clears 0.15) and, descending,
# between 0.0313 and 0.0259 (button pressed; closed-loop presses bottom out at 0.024-0.025,
# aborted ones at 0.054 or higher). After lifting a container the demonstrations peak at TCP z
# 0.195-0.206 within 60 steps, and v4's successful closed-loop switches at 0.186-0.214.
CUBE_LIFTED_Z = 0.10
CONTAINER_LIFTED_Z = 0.185
PRESSED_Z = 0.026

# Franka Panda modified-DH rows (a_{i-1}, d_i, alpha_{i-1}), then flange 0.107 m plus TCP 0.1034 m.
# The benchmark's robot base sits at world z = 0 (checked against obs/eef_state_raw).
PANDA_DH = ((0, 0.333, 0), (0, 0, -math.pi / 2), (0, 0.316, math.pi / 2), (0.0825, 0, math.pi / 2),
            (-0.0825, 0.384, -math.pi / 2), (0, 0, math.pi / 2), (0.088, 0, math.pi / 2), (0, 0.2104, 0))


def tcp_height(joints):
    T = np.eye(4)
    for i, (a, d, alpha) in enumerate(PANDA_DH):
        theta = float(joints[i]) if i < 7 else 0.0
        ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d],
                          [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])
    return float(T[2, 3])


def _image(value):
    img = None if value is None else np.asarray(value)
    return img if img is not None and img.ndim == 3 and img.shape[-1] == 3 else None


def color_mask(image, color):
    img = np.asarray(image).astype(np.int16)
    c = CHANNEL[color]
    a, b = [i for i in range(3) if i != c]
    return (img[..., c] > 120) & (img[..., a] < 40) & (img[..., b] < 40)


def centroid(mask):
    rows, cols = np.nonzero(mask)
    return (float(rows.mean()), float(cols.mean())) if len(rows) else None


def blobs(mask, min_pixels=1):
    """4-connected components as (pixel count, (row, col) centroid)."""
    seen = np.zeros(mask.shape, dtype=bool)
    found = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        stack, pixels = [(r0, c0)], []
        while stack:
            r, c = stack.pop()
            pixels.append((r, c))
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        if len(pixels) >= min_pixels:
            arr = np.array(pixels, dtype=float)
            found.append((len(pixels), (arr[:, 0].mean(), arr[:, 1].mean())))
    return found


def button_point(image):
    img = np.asarray(image).astype(np.int16)
    mask = ((abs(img[..., 0] - img[..., 1]) < 6) & (abs(img[..., 1] - img[..., 2]) < 6)
            & (img[..., 0] > 155) & (img[..., 0] < 200))
    mask[:40] = False  # robot base
    return centroid(mask)


def bin_point(image):
    dark = np.asarray(image).astype(np.int16).max(axis=-1) < 50
    dark[:40] = False
    found = blobs(dark, min_pixels=30)
    if not found:
        return None
    _, (r, c) = max(found)
    return (r + HOLE_TO_BIN[0], c + HOLE_TO_BIN[1])


def shift(point, offset):
    return (point[0] + offset[0], point[1] + offset[1])


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fmt(point):
    return f"<{int(round(point[0]))}, {int(round(point[1]))}>"


class WorkingMemoryTracker(BaseMemoryTracker):
    def __init__(self):
        self.set_task("")

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        obs = initial_obs or {}
        self.goal = task_goal or ""
        first = _image(obs.get("first_frame"))
        front = _image(obs.get("front_image"))
        first = front if first is None else first
        self.steps = 0
        self.stage = 0
        self.width, self.settled, self.chunk_z = None, 0, []
        self.targets = {}
        self.cube_target = None
        self.skip, self.stage_chunks = [], 0
        self.seen, self.pending = {}, {}  # color -> [(first step, point)]; unconfirmed [point, step, frames]
        self.button = button_point(first) if first is not None and "press the button" in self.goal else None
        self.bin = None
        if "into the bin" in self.goal:
            self.bin = bin_point(first) if first is not None else None
            self.stages = []
            for word, color in re.findall(r"\b(" + "|".join(NUMBER) + r") (red|green|blue) cubes?\b", self.goal):
                for i in range(NUMBER[word]):
                    self.stages += [("cube", color, i), ("put", None, 0)]
                self.seen[color], self.pending[color] = [], []
            for frame in (first, front):
                if frame is not None:
                    for color in self.seen:
                        self.seen[color] += [(0, p) for _, p in self._cubes(frame, color)
                                             if self._first_seen(color, p) is None]
            self.stages.append(("press", None, 0))
            self._retarget(front if front is not None else first)
        else:
            colors = re.findall(r"(red|green|blue) cube", self.goal)
            for color in colors:
                point = centroid(color_mask(first, color)) if first is not None else None
                if point:
                    self.targets[color] = shift(point, CUBE_TO_CONTAINER)
            self.stages = [("press", None, 0)] if "press the button" in self.goal else []
            for i, color in enumerate(colors):
                if i:
                    self.stages.append(("putdown", None, 0))
                self.stages.append(("container", color, i))

    def _cubes(self, frame, color):
        """Visible cubes of a color off the bin as (pixel count, label point)."""
        found = [(n, shift(p, CUBE_TO_LABEL)) for n, p in blobs(color_mask(frame, color), MIN_CUBE_PIXELS)]
        return [(n, p) for n, p in found if self.bin is None or dist(p, self.bin) > BIN_CLEAR]

    def _first_seen(self, color, point):
        steps = [s for s, p in self.seen.get(color, []) if dist(p, point) <= MATCH_RADIUS]
        return min(steps) if steps else None

    def _register(self, frame, step):
        """Record when each cube first stood still in view."""
        for color, pending in self.pending.items():
            kept = []
            for _, p in self._cubes(frame, color):
                if self._first_seen(color, p) is not None:
                    continue
                old = next((c for c in pending if dist(c[0], p) <= MATCH_RADIUS), None)
                entry = [p, step, 0] if old is None else old
                entry[2] += 1
                if entry[2] >= STABLE_FRAMES:
                    self.seen[color].append((entry[1], entry[0]))
                else:
                    kept.append(entry)
            self.pending[color] = kept  # blobs that moved or vanished start over

    def _retarget(self, frame):
        """Aim the current cube stage at the earliest-appeared visible cube of its color that is off
        the bin; among cubes seen equally early prefer ones not given up on, clear of the board, then
        the largest."""
        self.cube_target = None
        if frame is None or self.stage >= len(self.stages) or self.stages[self.stage][0] != "cube":
            return
        color = self.stages[self.stage][1]
        found = self._cubes(frame, color)
        found = [(n, p) for n, p in found if all(dist(p, s) > SKIP_RADIUS for s in self.skip)] or found
        if found:
            def rank(item):
                n, p = item
                seen = self._first_seen(color, p)
                near = self.bin is not None and dist(p, self.bin) <= NEAR_BIN
                return (math.inf if seen is None else seen, near, -n)
            self.cube_target = min(found, key=rank)[1]

    def _prompt(self):
        if not self.stages:
            return None
        kind, color, index = self.stages[min(self.stage, len(self.stages) - 1)]
        if kind == "press":
            return f"press the button at {fmt(self.button)}" if self.button else "press the button"
        if kind == "putdown":
            return "put down the container"
        if kind == "put":
            return f"put it into the bin at {fmt(self.bin)}" if self.bin else "put it into the bin"
        if kind == "cube":
            where = f" at {fmt(self.cube_target)}" if self.cube_target else ""
            return f"pick up the {ORDINAL[index]} {color} cube{where}"
        target = self.targets.get(color)
        where = f" at {fmt(target)}" if target else ""
        return f"pick up the container{where} that hides the {color} cube"

    def get_action(self):
        return ExecutionAction(subgoal_prompt=self._prompt(), step_budget=CHUNK, language_mode="symbolic")

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        outcome = outcome or {}
        states = [np.asarray(s, dtype=float).reshape(-1) for s in outcome.get("chunk_states") or []]
        frames = [_image(f) for f in outcome.get("chunk_frames") or []]
        if not states and outcome.get("robot_state") is not None:  # end-of-chunk state only
            states = [np.asarray(outcome["robot_state"], dtype=float).reshape(-1)]
            frames = frames[-1:] or [_image(outcome.get("front_image"))]
        frames = [None] * (len(states) - len(frames)) + frames[-len(states):] if states else []
        self.steps += int(outcome.get("executed_steps") or 0)
        self.chunk_z = []
        before = self.stage
        for i, (state, frame) in enumerate(zip(states, frames)):
            self._observe(state)
            if frame is not None and self.pending:
                self._register(frame, self.steps - len(states) + i + 1)
        self.stage_chunks = self.stage_chunks + 1 if self.stage == before else 0
        cube = self.stage < len(self.stages) and self.stages[self.stage][0] == "cube"
        if cube and self.cube_target and self.stage_chunks >= STUCK_CHUNKS and not self._holding():
            self.skip.append(self.cube_target)
            self.cube_target, self.stage_chunks = None, 0
        last = next((f for f in reversed(frames) if f is not None), None)
        if self.cube_target is None and last is not None:
            self._retarget(last)

    def _holding(self):
        return self.width is not None and self.settled >= SETTLE_STEPS and HOLD_WIDTH[0] < self.width < HOLD_WIDTH[1]

    def _observe(self, state):
        if not state.size:
            return
        width = float(state[-1])
        z = tcp_height(state[:7]) if state.size >= 8 else None
        self.settled = self.settled + 1 if self.width is not None and abs(width - self.width) < SETTLE_DELTA else 1
        self.width = width
        if z is not None:
            self.chunk_z.append(z)
        if self.stage >= len(self.stages):
            return
        holding = self._holding()
        emptied = self.settled >= SETTLE_STEPS and width <= HOLD_WIDTH[0]  # fingers met: nothing between them
        kind = self.stages[self.stage][0]
        if kind == "press":
            advance = z is not None and z <= PRESSED_Z
        elif kind == "container":
            last = self.stage == len(self.stages) - 1
            advance = not last and holding and z is not None and z > CONTAINER_LIFTED_Z
        elif kind == "cube":
            advance = holding and z is not None and z > CUBE_LIFTED_Z
        elif kind == "put" and emptied:
            # Dropped on the way: the env still waits for this cube to land in the bin, so fetch it again.
            self.stage -= 1
            self.cube_target = None
            return
        else:  # putdown / put: done once the gripper lets go (a dropped container also counts as put down)
            advance = width > GRIPPER_OPEN or (kind == "putdown" and emptied)
        if advance:
            self.stage += 1
            self.cube_target = None

    def get_context_summary(self):
        kind = self.stages[self.stage][0] if self.stage < len(self.stages) else "done"
        points = {c: fmt(p) for c, p in self.targets.items()}
        z = f"{min(self.chunk_z):.3f}-{max(self.chunk_z):.3f}" if self.chunk_z else None
        width = None if self.width is None else f"{self.width:.4f}"
        return (f"stage {self.stage}/{len(self.stages)} ({kind}); button={self.button and fmt(self.button)}; "
                f"bin={self.bin and fmt(self.bin)}; containers={points}; "
                f"cube_target={self.cube_target and fmt(self.cube_target)}; skip={[fmt(p) for p in self.skip]}; "
                f"steps={self.steps}; stage_chunks={self.stage_chunks}; chunk_z={z}; width={width} settled={self.settled}")


SpatialTracker = WorkingMemoryTracker

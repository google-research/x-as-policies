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
"""Stand-ins for the Real YAM runner tests: a robot adapter, a policy server, synthetic scenes, recordings and two
small programs. Written from the wire contract; nothing here comes from a lab."""
import json

import numpy as np

from x_harness.benchmarks.real_yam import env as E
from x_harness.benchmarks.real_yam import wire as W

GRAY = (90, 90, 90)
COLORS = {"red": (220, 30, 30), "yellow": (230, 210, 30), "green": (30, 220, 40), "blue": (30, 60, 220)}
TWO_BIN_PROMPTS = ["wait; target bin is left", "wait; target bin is right", "open left bin", "open right bin"]
BEAN_PROMPTS = ["wait for the light", "scoop the beans", "put down the scoop"]
LOWER = np.array([-3.0] * 6 + [0.0] + [-3.0] * 6 + [0.0], np.float32)
UPPER = np.array([3.0] * 6 + [1.0] + [3.0] * 6 + [1.0], np.float32)
ROBOTS = []                     # every robot create_robot made, newest last
SCENE = {"left": None, "right": None, "lamp": None}     # what the live robot's head camera shows


def blank(h=480, w=640):
    return np.full((h, w, 3), GRAY, np.uint8)


def bins_image(left=None, right=None, h=480, w=640):
    """A gray table with an optional colored object in the left and in the right half (None: that bin is covered)."""
    im = blank(h, w)
    for color, c0 in ((left, w // 4), (right, 3 * w // 4)):
        if color is not None:
            im[h // 2 - 20:h // 2 + 20, c0 - 20:c0 + 20] = COLORS[color]
    return im


def lamp_image(color=None, h=120, w=160):
    im = blank(h, w)
    if color is not None:
        im[20:30, 70:80] = COLORS[color]
    return im


class FakeRobot:
    def __init__(self):
        self.lower, self.upper, self.max_delta = LOWER, UPPER, 1.0
        self.state = np.zeros(14, np.float32)
        self.sent, self.holds, self.stopped = [], 0, False

    def get_obs(self):
        top = bins_image(SCENE["left"], SCENE["right"]) if SCENE["lamp"] is None else lamp_image(SCENE["lamp"], 480, 640)
        return {"top": top, "left_wrist": blank(), "right_wrist": blank(), "state": self.state.copy()}

    def validate_action(self, action):
        return True

    def send_action(self, action):
        self.sent.append(np.asarray(action).copy())
        self.state = np.asarray(action, np.float32).copy()
        return {"max_delta": 0.01}

    def hold(self):
        self.holds += 1

    def stop(self):
        self.stopped = True


def create_robot():
    """The adapter factory of the tests: --adapter _yam_fakes:create_robot."""
    ROBOTS.append(FakeRobot())
    return ROBOTS[-1]


class FakePolicy:
    """What a policy server looks like to the runner: metadata at the handshake, then 30 x 14 replies."""

    def __init__(self, metadata, spoil=None):
        self.metadata, self.spoil = metadata, spoil
        self.infer_calls, self.prompts, self.closed = 0, [], False

    def get_server_metadata(self):
        return self.metadata

    def infer(self, request):
        self.infer_calls += 1
        self.prompts.append(request["prompt"])
        ramp = np.arange(1, W.HORIZON + 1, dtype=np.float32)[:, None] * 0.01
        actions = request["state"][None] + np.repeat(ramp, W.DIM, axis=1)
        actions[:, list(W.GRIPPERS)] = 0.5
        if self.spoil is not None:
            self.spoil(actions)
        return {"actions": actions}

    def close(self):
        self.closed = True


def profile(task, path, **metadata):
    prompts = TWO_BIN_PROMPTS if task == "two_bin" else BEAN_PROMPTS
    doc = {"task": task, "metadata": dict({"checkpoint": "ckpt_test", "norm_sha256": "0" * 64, "prompts": prompts},
                                           **metadata)}
    path.write_text(json.dumps(doc))
    return doc


def server_metadata(doc, **changes):
    return {**W.COMMON_METADATA, **doc["metadata"], **changes}


def two_bin_episode(left="red", right="yellow", query="red", n=(40, 40, 90), covered=True, h=120, w=160):
    """observe (objects visible) -> cover (both hidden when covered) -> open (arms move)."""
    n_obs, n_cov, n_open = n
    hidden = bins_image(None, None, h, w) if covered else bins_image(left, right, h, w)
    top = [bins_image(left, right, h, w)] * n_obs + [hidden] * (n_cov + n_open)
    T = len(top)
    state = np.zeros((T, 14), np.float32)
    state[n_obs + n_cov:, 0] = np.linspace(0.0, 0.9, n_open)
    wrist = [blank(h, w)] * T
    meta = {"query": query, "phase_windows": {"observe": [0, n_obs], "cover_check": [n_obs, n_obs + n_cov],
                                              "query": [n_obs + n_cov, T]}}
    return E.ArrayEpisode(np.stack(top), np.stack(wrist), np.stack(wrist), state,
                          np.concatenate([state[1:], state[-1:]]), None, meta)


def bean_episode(wait=20, n_move=120, h=120, w=160):
    """The lamp is off, turns yellow after `wait` frames, then the arms move."""
    lamp = [None] * wait + ["yellow"] * (n_move + 10)
    T = len(lamp)
    state = np.zeros((T, 14), np.float32)
    state[wait + 10:, 0] = np.linspace(0.0, 1.2, n_move)
    top = np.stack([lamp_image(c, h, w) for c in lamp])
    wrist = np.stack([blank(h, w)] * T)
    return E.ArrayEpisode(top, wrist, wrist, state, np.concatenate([state[1:], state[-1:]]), None, {})


def save_npz(episode, path):
    arrays = dict(top=episode.top, left_wrist=episode.left_wrist, right_wrist=episode.right_wrist,
                  state=episode.states, actions=episode.actions)
    for k, v in episode.meta.items():
        arrays[f"meta_{k}"] = np.array(json.dumps(v))
    np.savez_compressed(path, **arrays)
    return path


# Remembers which color is in which bin while the bins are open, verifies that both are covered, and after the
# query opens the bin that held the named color. Without a memory of the contents it aborts.
TWO_BIN_PROGRAM = '''
class Program:
    def __init__(self):
        self.phase, self.contents, self.covered = None, {}, 0
        self.query, self.side, self.sent, self.instruction = None, None, 0, "unset"

    def set_task(self, instruction, obs, vision):
        self.instruction = instruction
        self.phase = obs.get("phase_hint")
        self.look(obs, vision)

    def reveal_query(self, query):
        self.query, self.side = query, None
        for side, color in self.contents.items():
            if color in query.lower():
                self.side = side

    def look(self, obs, vision):
        head = obs["images"]["head"]
        regions = vision.color_regions(head, min_sat=0.5, min_val=0.4, min_area=30, stride=1)
        if self.phase == "observe":
            for r in regions:
                side = "left" if r["centroid"][1] < head.shape[1] / 2 else "right"
                self.contents.setdefault(side, r["color"])
        elif self.phase == "cover_check":
            self.covered = self.covered + 1 if not regions else 0

    def get_action(self):
        if self.phase == "observe":
            if len(self.contents) == 2:
                return {"control": "done", "note": "contents seen"}
            return {"control": "hold", "steps": 5, "note": "looking"}
        if self.phase == "cover_check":
            if self.covered >= 3:
                return {"control": "done", "note": "covers verified"}
            return {"control": "hold", "steps": 5, "note": "waiting for the covers"}
        if self.query is None or self.side is None:
            return {"control": "abort", "note": "no memory of the bin contents for this query"}
        if self.sent >= 60:
            return {"control": "done", "note": "opened " + self.side}
        return {"control": "policy", "steps": 30, "subgoal": "open " + self.side + " bin",
                "note": "instruction_was_none=" + str(self.instruction is None)}

    def update_step(self, outcome, obs, vision):
        if outcome.get("control") == "phase":
            self.phase = outcome["phase"]
        elif outcome.get("control") == "policy":
            self.sent += outcome.get("executed_steps", 0)
        self.look(obs, vision)
'''

# Waits (a passive prompt) until the lamp is yellow, scoops for SCOOP steps, then says done. With QUIT it says
# done as soon as it sees the yellow light, without scooping.
BEAN_PROGRAM = '''
SCOOP, QUIT = %(scoop)d, %(quit)r


class Program:
    def set_task(self, instruction, obs, vision):
        self.go, self.sent = False, 0
        self.look(obs, vision)

    def look(self, obs, vision):
        spots = vision.color_regions(obs["images"]["head"], hue=60.0, hue_tol=20.0, min_area=20, stride=1)
        self.go = self.go or bool(spots)

    def get_action(self):
        if not self.go:
            return {"control": "policy", "steps": 5, "subgoal": "wait for the light"}
        if QUIT or self.sent >= SCOOP:
            return {"control": "done", "note": "scooped %%d steps" %% self.sent}
        return {"control": "policy", "steps": 30, "subgoal": "scoop the beans"}

    def update_step(self, outcome, obs, vision):
        if outcome.get("control") == "policy" and not outcome.get("passive"):
            self.sent += outcome.get("executed_steps", 0)
        self.look(obs, vision)
'''


def bean_program(scoop=60, quit=False):
    return BEAN_PROGRAM % {"scoop": scoop, "quit": quit}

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
"""What a model is told before it writes or revises policy code, and how its reply is read.

build_context(...) assembles one text: the program contract (or the rules of a structured form), the benchmark's
facts about the robot and its actions, the vision tools, optional skill cards, and the task. extract_code(reply)
takes the program out of a reply; failure_report(row) turns one failed training episode into a few lines.
"""
import base64
import json
import math
import re
from collections.abc import Mapping

import numpy as np

from x_harness.core.errors import ToolInputError
from x_harness.program import forms
from x_harness.program.contract import CONTRACT_TEXT
from x_harness.program.host import DEFAULT_IMPORTS

REPORTS_PER_ROUND = 3           # failed training episodes shown in one evolution round
NOTES_MAX_CHARS = 3000          # the notes a model carries from round to round
REPORT_ACTIONS = 6              # the last actions of an episode shown in its report
DEFAULT_VIDEO_FRAMES = 8        # max keyframes per demo or failed-episode clip in multimodal context
_DATA_URI_PREFIX = "data:image/png;base64,"
_CLAUSE_SPLIT = re.compile(
    r"[,.;:!?]+|\b(?:and|then|onto|into|from|to|with|across|over|under|inside|on|in|for|by)\b", re.I)
_LEAD_WORDS = re.compile(
    r"^(?:(?:pick\s+up|put\s+down|set\s+down|turn\s+on|turn\s+off|push|pull|place|move|put|observe|track|"
    r"lift|open|close|grasp|grab|drop|stack|pour|wipe|press|slide|reach|the|a|an|it|its|that|this)\s+)+", re.I)
_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
_NOTES = re.compile(r"^NOTES:[ \t]*\n(.*?)(?=^```|\Z)", re.S | re.M)


def build_context(benchmark, task, *, form="freeform", episode=None, vision=None, skill_cards=None, extra=None):
    """The text a model reads before writing policy code for one task. episode: a live training episode, for
    benchmarks whose facts depend on the scene; skill_cards: text from x_harness.tools.skill_cards; extra: any
    further sections (strings)."""
    form = forms.canonical(form)
    parts = ["== THE PROGRAM CONTRACT ==\n" + CONTRACT_TEXT]
    if form != "freeform":
        parts.append(f"== THE FORM TO WRITE: {form} (it replaces the class above) ==\n" + forms.GUIDE[form])
    parts.append("Allowed imports: " + ", ".join(DEFAULT_IMPORTS) + ".")
    facts = episode.describe() if episode is not None and hasattr(episode, "describe") else benchmark.describe(task)
    parts.append("== THE ROBOT AND ITS ACTIONS ==\n" + facts)
    vision = vision if vision is not None else benchmark.make_vision(task)
    if hasattr(vision, "describe"):
        parts.append("== VISION AND TOOLS ==\n" + vision.describe())
    if skill_cards is not None:
        cards_text = skill_cards.prompt_text(task) if hasattr(skill_cards, "prompt_text") else str(skill_cards)
        cards_text = cards_text.strip()
        if cards_text:
            if cards_text.startswith("== SKILL CARDS"):
                parts.append(cards_text)
            else:
                parts.append("== SKILL CARDS (helpers and lessons from other tasks) ==\n" + cards_text)
    parts += list(extra or [])
    instruction = episode.instruction if episode is not None else (
        benchmark.task_instruction(task) if hasattr(benchmark, "task_instruction") else None)
    parts.append(f"== THE TASK ==\nTask: {task}." + (f" Instruction: {instruction}" if instruction else ""))
    return "\n\n".join(parts)


def extract_code(reply):
    """The program in a model's reply: the last ```python block, or the whole reply when it has no block and looks
    like a module. None when there is no program."""
    blocks = _BLOCK.findall(reply or "")
    if blocks:
        return blocks[-1].strip("\n") + "\n"
    text = (reply or "").strip()
    return text + "\n" if text.startswith(("class Program", "import ", "from ", "def ", '"""')) else None


def extract_notes(reply):
    """The notes a reply wants kept for later rounds (a "NOTES:" section before the code), cut to NOTES_MAX_CHARS."""
    found = _NOTES.search(reply or "")
    return found.group(1).strip()[:NOTES_MAX_CHARS] if found else None


def _short(value, limit=160):
    text = json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def failure_report(row):
    """A failed training episode as a few lines: how it ended, the program's error if any, task progress, and its
    last actions with their outcomes (from the benchmark's diagnostics, training split only)."""
    lines = [f"Seed {row.get('seed')}: {row.get('status')} after {row.get('steps')} of {row.get('budget')} steps"
             + (f", task progress {row['progress']:.2f}" if row.get("progress") is not None else "") + "."]
    if row.get("program_error"):
        lines.append(f"  Program error: {row['program_error'][:400]}")
    diag = row.get("diagnostics") if isinstance(row.get("diagnostics"), dict) else {}
    skip = ("actions", "task", "seed", "success", "steps", "budget", "progress")
    facts = {k: v for k, v in diag.items() if k not in skip and (
        not isinstance(v, (list, dict)) or (isinstance(v, list) and len(v) <= 4))}
    if facts:
        lines.append("  At the end: " + _short(facts, 400))
    for entry in list(diag.get("actions") or [])[-REPORT_ACTIONS:]:
        outcome = entry.get("outcome") or entry.get("report") or {}
        lines.append(f"  step {entry.get('start_step')}: {_short(entry.get('action'))} -> "
                     + _short({k: outcome.get(k) for k in ("status", "steps", "success", "holding", "tcp_xyz")
                               if k in outcome}))
    return "\n".join(lines)


def instruction_queries(instruction, max_queries=6):
    """Extract concise object phrases from a task instruction for pre-coding perception queries."""
    text = str(instruction or "").strip()
    if not text:
        return []
    out, seen = [], set()
    for chunk in _CLAUSE_SPLIT.split(text):
        phrase = _LEAD_WORDS.sub("", chunk.strip()).strip(" '\"()")
        phrase = re.sub(r"\s+", " ", phrase)
        key = phrase.lower()
        if len(phrase) >= 3 and key not in seen:
            seen.add(key)
            out.append(phrase)
            if len(out) >= max_queries:
                break
    return out or [text[:80]]


def sample_keyframes(frames, max_frames=DEFAULT_VIDEO_FRAMES):
    """Uniformly subsample a sequence of frames to at most max_frames, keeping first and last frames."""
    items = list(frames or [])
    cap = max(1, int(max_frames))
    n = len(items)
    if n <= cap:
        return items
    if cap == 1:
        return [items[0]]
    idx = [round(i * (n - 1) / (cap - 1)) for i in range(cap)]
    dedup = list(dict.fromkeys(idx))
    return [items[i] for i in dedup]


def _video_part(frames, fps=2.0, max_frames=DEFAULT_VIDEO_FRAMES):
    """Build a pre-subsampled vlm.py {"video": ..., "fps": 1.0} part capped to at most max_frames frames."""
    items = list(frames or [])
    if not items:
        return None
    cap = max(1, int(max_frames))
    if len(items) <= 1 or cap == 1:
        return {"video": [items[0]], "fps": 1.0}
    step = max(1, int(round(float(fps))))
    min_step = math.ceil((len(items) - 1) / (cap - 1))
    stride = max(step, min_step)
    idx = list(range(0, len(items), stride))
    if idx[-1] != len(items) - 1:
        idx.append(len(items) - 1)
    return {"video": [items[i] for i in idx], "fps": 1.0}


def _uint8_rgb(image):
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 3:
        return None
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            if finite.size and float(np.min(finite)) >= 0.0 and float(np.max(finite)) <= 1.0:
                arr = np.rint(finite * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = np.rint(finite).clip(0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _obs_summary_lines(obs, seed=None):
    lines = [f"== INITIAL TRAINING OBSERVATION{f' (seed {seed})' if seed is not None else ''} =="]
    if not isinstance(obs, Mapping):
        return lines
    tcp = obs.get("tcp")
    if isinstance(tcp, Mapping):
        lines.append("Initial TCP: " + _short(tcp, 240))
    bounds = obs.get("xyz_bounds")
    if bounds is not None:
        lines.append("Workspace xyz_bounds: " + _short(bounds, 160))
    cams = obs.get("cameras")
    if isinstance(cams, Mapping) and cams:
        desc = []
        for name, cam in cams.items():
            if isinstance(cam, Mapping) and cam.get("rgb") is not None:
                shape = tuple(np.asarray(cam["rgb"]).shape)
                has_depth = cam.get("depth") is not None
                desc.append(f"{name}{shape}" + ("+depth" if has_depth else ""))
        if desc:
            lines.append("Cameras: " + ", ".join(desc))
    return lines


def initial_observation_parts(obs, *, vision=None, instruction="", seed=None, video_fps=2.0,
                              max_video_frames=DEFAULT_VIDEO_FRAMES):
    """Multimodal VLM parts for an initial training episode: compact state summary, initial camera RGB frames,
    optional pre-coding scene graph (when a perception backend is configured), and demo video frames if present."""
    if not isinstance(obs, Mapping):
        return []
    parts = ["\n".join(_obs_summary_lines(obs, seed=seed))]
    cams = obs.get("cameras")
    scene_done = False
    if isinstance(cams, Mapping):
        for name, cam in cams.items():
            if not isinstance(cam, Mapping):
                continue
            rgb = _uint8_rgb(cam.get("rgb")) if cam.get("rgb") is not None else None
            if rgb is not None:
                parts.append(f"[Initial camera view: {name}]")
                parts.append(rgb)
            if (not scene_done and vision is not None and getattr(vision, "_backend", None) is not None
                    and rgb is not None and cam.get("depth") is not None
                    and cam.get("K") is not None and cam.get("T_w2c") is not None):
                queries = instruction_queries(instruction)
                if queries:
                    if hasattr(vision, "start_window"):
                        vision.start_window()
                    try:
                        sg = vision.get_scene_graph(rgb, cam["depth"], cam["K"], cam["T_w2c"], queries)
                    except ToolInputError:
                        sg = None
                    if isinstance(sg, dict):
                        objs = [{k: o[k] for k in ("label", "xyz", "extent", "z_top", "score") if k in o}
                                for o in (sg.get("objects") or [])[:12]]
                        summary = {"camera": name, "queries": queries, "objects": objs}
                        if sg.get("relations"):
                            summary["relations"] = sg["relations"][:12]
                        parts.append("== INITIAL SCENE GRAPH (pre-coding perception output) ==\n"
                                     + _short(summary, 1200))
                        scene_done = True
    else:
        images = obs.get("images")
        if isinstance(images, Mapping):
            for name, img in images.items():
                rgb = _uint8_rgb(img) if img is not None else None
                if rgb is not None:
                    parts.append(f"[Initial camera view: {name}]")
                    parts.append(rgb)
    demo = obs.get("demo_frames")
    if demo is not None and len(demo) > 0:
        demo_rgbs = [rgb for rgb in (_uint8_rgb(f) for f in demo) if rgb is not None]
        vp = _video_part(demo_rgbs, fps=video_fps, max_frames=max_video_frames)
        if vp is not None:
            parts.append(f"[Demonstration video ({len(demo_rgbs)} raw frames)]")
            parts.append(vp)
    return parts


def failure_video_parts(row, *, max_frames=DEFAULT_VIDEO_FRAMES):
    """Extract subsampled PNG keyframes from a failed training episode's trace as multimodal VLM parts."""
    trace = row.get("trace")
    if not isinstance(trace, list) or not trace:
        return []
    pngs = []
    for frame in trace:
        uri = frame.get("image") if isinstance(frame, Mapping) else None
        if isinstance(uri, str) and uri.startswith(_DATA_URI_PREFIX):
            try:
                pngs.append({"png": base64.b64decode(uri[len(_DATA_URI_PREFIX):])})
            except (ValueError, TypeError):
                continue
    if not pngs:
        return []
    sampled = sample_keyframes(pngs, max_frames=max_frames)
    seed = row.get("seed")
    return [f"[Failed training rollout keyframes: seed {seed} ({len(sampled)} of {len(pngs)} frames)]",
            {"video": sampled, "fps": 1.0}]

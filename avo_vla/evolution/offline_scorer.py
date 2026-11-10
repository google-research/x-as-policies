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

"""Open-loop scoring of grounded-subgoal trackers against expert H5 labels (train split only).

An expert episode is replayed the way the runtime presents it: demo frames at reset, then
chunks of executed frames. Every subgoal the tracker issues is compared with the benchmark's
labels at that step. grounded_subgoal_online switches as soon as the env registers a stage;
grounded_subgoal switches later, when the planner segment ends. The checkpoint was trained on
each half the time, so a prediction matching either is in distribution ("ok" / "window");
switching before the online label is "early", after the planner label "late".

"kind" metrics drop color and ordinal words, for tasks whose stage order the goal does not
determine (BinFill lists colors in a fixed order but executes them in a seeded random one).
The tracker never changes the trajectory, so this ranks perception and switch timing;
closed-loop recovery still needs simulator rollouts.
"""
import argparse
import inspect
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np

from avo_vla.harness.contracts import runtime_observation

AT_POINT = re.compile(r"\s*\bat\s*<[^<>]*>")
POINT = re.compile(r"<\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*>")
KIND_WORDS = re.compile(r"\b(?:red|green|blue|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b")
TIMINGS = ("ok", "window", "early", "late", "wrong")


def split_subgoal(text):
    """Return (normalized phrase without coordinates, (row, col) or None)."""
    if not text:
        return None, None
    match = POINT.search(text)
    phrase = " ".join(POINT.sub("", AT_POINT.sub("", text)).lower().split())
    return phrase, (float(match.group(1)), float(match.group(2))) if match else None


def kind_of(phrase):
    return " ".join(KIND_WORDS.sub("", phrase).split()) if phrase else phrase


def _text(value):
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0] if value.size else None
    return value.decode() if isinstance(value, bytes) else value


def load_episode(h5, episode, camera=False):
    group = h5[f"episode_{episode}"]
    count = sum(1 for k in group if k.startswith("timestep_"))
    steps = [group[f"timestep_{t}"] for t in range(count)]
    extra = {}
    if camera:
        # The optional fields env_tools.RoboMMEEnvTool(capture_camera=True) passes (arm I6-fm).
        extra = {"depth": np.stack([s["obs/front_depth"][()] for s in steps]).astype(np.int16),
                 "extrinsic": np.stack([s["obs/front_camera_extrinsic"][()] for s in steps]).astype(np.float64),
                 "intrinsic": np.asarray(group["setup/front_camera_intrinsic"][()], dtype=np.float64).reshape(3, 3)}
    return {
        **extra,
        "episode": episode,
        "task_goal": _text(group["setup/task_goal"][()]),
        "front": np.stack([s["obs/front_rgb"][()] for s in steps]),
        "wrist": np.stack([s["obs/wrist_rgb"][()] for s in steps]),
        # Same 8-dim packing as env_runner.pack_state: 7 joints plus one finger width.
        "state": np.stack([np.concatenate([s["obs/joint_state"][()], s["obs/gripper_state"][()][:1]]).astype(np.float32)
                           for s in steps]),
        "label": [_text(s["info/grounded_subgoal_online"][()]) for s in steps],
        "planner": [_text(s["info/grounded_subgoal"][()]) for s in steps],
        "demo": [bool(s["info/is_video_demo"][()]) for s in steps],
    }


def _call(method, *args, **kwargs):
    params = inspect.signature(method).parameters
    if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return method(*args, **kwargs)


def _camera(ep, t):
    if "depth" not in ep:
        return {}
    return {"front_depth": ep["depth"][t].reshape(256, 256, 1), "front_camera_intrinsic": ep["intrinsic"],
            "front_camera_extrinsic": ep["extrinsic"][t].reshape(-1, 4)[:3]}


def replay(tracker, ep, task, phase=0, vision_tool=None):
    """Drive one tracker through one expert episode; return per-decision records.

    A nonzero phase cuts the first chunk to that many steps, shifting every later chunk
    boundary against the expert's stage events as a different closed-loop pace would.
    Episodes loaded with camera=True also pass the front depth and camera fields.
    """
    front, wrist, state, labels = ep["front"], ep["wrist"], ep["state"], ep["label"]
    planner = ep.get("planner") or labels
    start = sum(ep["demo"])  # first executable timestep; runtime demo_frames = images[:-1]
    last = len(front) - 1
    reset = {"task_name": task, "task_goal": ep["task_goal"], "episode_id": ep["episode"],
             "first_frame": front[0], "demo_frames": list(front[:start]), "front_image": front[start],
             "wrist_image": wrist[start], "robot_state": state[start], **_camera(ep, start)}
    _call(tracker.set_task, ep["task_goal"], initial_obs=runtime_observation(reset), vision_tool=vision_tool)
    records, t, index = [], start, 0
    while t < last:
        index += 1
        action = tracker.get_action()
        action.validate()
        if action.stop_override or action.abort_reason:
            records.append({"t": t, "prediction": None, "label": labels[t], "planner": planner[t], "stopped": True})
            break
        records.append({"t": t, "prediction": action.subgoal_prompt, "label": labels[t], "planner": planner[t]})
        budget = phase if index == 1 and phase > 0 else max(1, action.step_budget)
        end = min(t + budget, last)
        outcome = runtime_observation({
            "executed_steps": end - t, "total_steps": end - start, "stop_flag": False,
            "success_flag": "unknown", "status": "unknown", "episode_status": "running",
            "action_status": "unknown", "front_image": front[end], "wrist_image": wrist[end],
            "robot_state": state[end], "chunk_frames": list(front[t + 1:end + 1]),
            "chunk_states": list(state[t + 1:end + 1]),
            "sampled_keyframes": [front[t], front[end]], **_camera(ep, end),
            "visual_verification": {"judgment": "UNKNOWN", "action_completed": False, "reason": "Not verified"}})
        _call(tracker.update_step, index, action.subgoal_prompt, outcome, current_obs=outcome, vision_tool=vision_tool)
        t = end
    return records


def _timing(pred, online, planner, segments, segment, reached):
    """Classify one prediction; return (timing, index of the online segment it refers to).

    A phrase from a later (earlier) online segment means switching too early (late). Phrases
    recur (BinFill alternates pick and put), so the prediction is taken to refer to the nearest
    occurrence the tracker has not already moved past (`reached`, the last segment it matched).
    """
    if pred == online:
        return "ok", segment
    if pred == planner:
        return "window", reached
    hits = [i for i, s in enumerate(segments) if s == pred]
    if not hits:
        return "wrong", reached
    hit = min([i for i in hits if i >= reached] or [max(hits)], key=lambda i: abs(i - segment))
    return ("early" if hit > segment else "late"), hit


def score_episode(records):
    """Annotate records in place and return episode-level counts."""
    for level, norm in (("", lambda p: p), ("kind_", kind_of)):
        segments = []  # ordered online label phrases, one per contiguous segment
        for r in records:
            phrase = norm(split_subgoal(r["label"])[0])
            if not segments or segments[-1] != phrase:
                segments.append(phrase)
            r[level + "segment"] = len(segments) - 1
        reached = 0
        for r in records:
            pred = norm(split_subgoal(r["prediction"])[0])
            online = norm(split_subgoal(r["label"])[0])
            planner = norm(split_subgoal(r.get("planner", r["label"]))[0])
            r[level + "timing"], reached = _timing(pred, online, planner, segments, r[level + "segment"], reached)
    for r in records:
        r["phrase_ok"] = r["timing"] == "ok"
        ppt = split_subgoal(r["prediction"])[1]
        ref = {"ok": r["label"], "window": r.get("planner")}.get(r["timing"])
        if ref is not None:
            lpt = split_subgoal(ref)[1]
            if lpt and ppt:
                r["point_error"] = math.dist(lpt, ppt)
            elif lpt:
                r["point_missing"] = True
            r["point_kind"] = kind_of(split_subgoal(ref)[0])
    return {"decisions": len(records), "phrase_ok": sum(r["phrase_ok"] for r in records),
            "all_phrase_ok": all(r["phrase_ok"] for r in records),
            "all_acceptable": all(r["timing"] in ("ok", "window") for r in records),
            "all_kind_acceptable": all(r["kind_timing"] in ("ok", "window") for r in records)}


def _points(errors):
    if not errors:
        return {"points_scored": 0}
    return {"points_scored": len(errors), "point_error_median": statistics.median(errors),
            "point_error_p90": float(np.percentile(errors, 90)), "point_error_max": max(errors),
            "point_within_5px": sum(e <= 5 for e in errors) / len(errors)}


def summarize(episodes):
    records = [r for e in episodes for r in e["records"]]
    n = max(1, len(records))
    kinds = sorted({r["point_kind"] for r in records if "point_error" in r})
    return {
        "episodes": len(episodes), "decisions": len(records),
        "phrase_accuracy": sum(r["phrase_ok"] for r in records) / n,
        "acceptable_rate": sum(r["timing"] in ("ok", "window") for r in records) / n,
        "kind_acceptable_rate": sum(r["kind_timing"] in ("ok", "window") for r in records) / n,
        "episodes_all_phrase_ok": sum(e["counts"]["all_phrase_ok"] for e in episodes) / max(1, len(episodes)),
        "episodes_all_acceptable": sum(e["counts"]["all_acceptable"] for e in episodes) / max(1, len(episodes)),
        "episodes_all_kind_acceptable": sum(e["counts"]["all_kind_acceptable"] for e in episodes) / max(1, len(episodes)),
        "timing": {k: sum(r["timing"] == k for r in records) for k in TIMINGS},
        "kind_timing": {k: sum(r["kind_timing"] == k for r in records) for k in TIMINGS},
        "point_missing": sum(bool(r.get("point_missing")) for r in records),
        **_points([r["point_error"] for r in records if "point_error" in r]),
        "points_by_kind": {k: _points([r["point_error"] for r in records if r.get("point_kind") == k and "point_error" in r])
                           for k in kinds},
    }


def parse_episodes(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def score(module, task, path, episode_ids, phases, isolate=False, vision=None, camera=False):
    """Replay every (episode, phase) with a fresh tracker.

    isolate runs the tracker in the restricted candidate process the closed-loop runner uses,
    so untrusted code never shares a process with the open H5 file; a replay the tracker
    crashes is kept as an error entry with no decisions. vision is the runner's vision tool
    (arm I6-fm: avo_vla/tools/fm_tools.FMVision) and camera adds the depth and camera fields.
    """
    import h5py
    if isolate:
        from avo_vla.evolution.candidate_worker import CandidateProcess
        make = lambda: CandidateProcess(module, vision, task_name=task)
    else:
        from avo_vla.evolution.packages import load_module
        make = load_module(module).WorkingMemoryTracker
    episodes = []
    with h5py.File(path, "r") as h5:
        for episode in episode_ids:
            ep = load_episode(h5, episode, camera=camera)
            for phase in phases:
                entry = {"episode": episode, "phase": phase, "task_goal": ep["task_goal"]}
                tracker = None
                try:
                    tracker = make()
                    records = replay(tracker, ep, task, phase=phase, vision_tool=vision)
                    episodes.append({**entry, "records": records, "counts": score_episode(records)})
                except Exception as exc:
                    if not isolate:
                        raise
                    episodes.append({**entry, "records": [], "error": f"{type(exc).__name__}: {exc}"[-1500:],
                                     "counts": {"decisions": 0, "phrase_ok": 0, "all_phrase_ok": False,
                                                "all_acceptable": False, "all_kind_acceptable": False}})
                finally:
                    if isolate and tracker is not None:
                        tracker.close()
    return episodes


def first_mismatches(episodes, limit=12):
    """One example per replay, up to limit: its crash, else its first wrong kind or point, else its
    first wrong color/ordinal. Kind errors come first because a color order the goal does not
    determine (BinFill) would otherwise make every example the same unobservable first pick."""
    out = []
    for e in episodes:
        if len(out) >= limit:
            break
        if e.get("error"):
            out.append({"episode": e["episode"], "phase": e["phase"], "error": e["error"]})
            continue
        kind = [r for r in e["records"] if r["kind_timing"] not in ("ok", "window")
                or r.get("point_error", 0) > 5 or r.get("point_missing")]
        exact = [r for r in e["records"] if r["timing"] not in ("ok", "window")]
        r = (kind or exact or [None])[0]
        if r is None:
            continue
        item = {"episode": e["episode"], "phase": e["phase"], "t": r["t"], "timing": r["timing"],
                "kind_timing": r["kind_timing"], "prediction": r["prediction"], "label": r["label"], "planner": r["planner"]}
        if "point_error" in r:
            item["point_error"] = round(r["point_error"], 1)
        out.append(item)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--module", required=True, help="Tracker module or package entry defining WorkingMemoryTracker")
    p.add_argument("--task", required=True)
    p.add_argument("--h5_dir", default="data/robomme_data_h5")
    p.add_argument("--episodes", default="0-99", help="e.g. 0-99 or 0-9,50")
    p.add_argument("--phases", default="0", help="Comma-separated first-chunk lengths to replay each episode with, e.g. 0,4,8,12")
    p.add_argument("--isolate", action="store_true", help="Run the tracker in the restricted candidate process")
    p.add_argument("--out", help="Write summary, first mismatches and per-decision records as JSON")
    p.add_argument("--show", type=int, default=0, help="Print decisions of the first N episodes that are not all correct")
    args = p.parse_args(argv)
    path = Path(args.h5_dir).resolve() / f"record_dataset_{args.task}.h5"
    if "test" in path.parts:
        raise SystemExit("Offline scoring reads train demonstrations only")
    from avo_vla.evolution.packages import module_hash
    phases = [int(x) for x in args.phases.split(",")]
    episodes = score(args.module, args.task, path, parse_episodes(args.episodes), phases, isolate=args.isolate)
    summary = {"task": args.task, "module": str(Path(args.module).resolve()), "module_hash": module_hash(args.module),
               "h5": str(path), "episode_ids": args.episodes, "phases": phases, "isolated": args.isolate,
               "errors": sum(bool(e.get("error")) for e in episodes), **summarize(episodes)}
    print(json.dumps(summary, indent=2))
    shown = 0
    for e in episodes:
        if shown >= args.show or e["counts"]["all_acceptable"] and all(r.get("point_error", 0) <= 5 for r in e["records"]):
            continue
        shown += 1
        print(f"--- episode {e['episode']} phase {e['phase']}: {e['task_goal']}")
        for r in e["records"]:
            err = f" err={r['point_error']:.1f}" if "point_error" in r else ""
            print(f"  t={r['t']:4d} {r['timing']:6s}{err} pred={r['prediction']!r} label={r['label']!r} planner={r['planner']!r}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"summary": summary, "first_mismatches": first_mismatches(episodes),
                                              "episodes": episodes}, indent=1, default=str))
    return summary


if __name__ == "__main__":
    main()

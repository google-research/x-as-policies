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

"""Text digests of RoboMME train demonstrations, the offline input of arms I6 and I8.

Each episode becomes its setup (task goal, difficulty, fail-recover mode) and its execution cut
into segments of one online grounded subgoal: steps, simple subgoal, and the end-effector position
and gripper opening at the segment's start and end plus its lowest z. Video-demo steps are only
counted. Episodes are picked by a fixed rule, the first `per_difficulty` of each difficulty in index
order, so the selection never looks at outcomes.

  python scripts/demo_digest.py --tasks BinFill,StopCube --out runs/w1/demo_digest.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

H5_DIR = Path.home() / "avo-vla/data/robomme_data_h5"
TASKS = ["BinFill", "PickXtimes", "SwingXtimes", "StopCube", "VideoUnmask", "VideoUnmaskSwap", "ButtonUnmask",
         "ButtonUnmaskSwap", "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube",
         "InsertPeg", "PatternLock", "RouteStick"]


def _text(value):
    value = value[()] if hasattr(value, "shape") else value
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    return value.decode() if isinstance(value, bytes) else str(value)


def _steps(episode):
    return sorted((k for k in episode if k.startswith("timestep_")), key=lambda k: int(k.split("_")[1]))


def select_episodes(h5, per_difficulty):
    chosen, seen = [], {}
    for name in sorted((k for k in h5 if k.startswith("episode_")), key=lambda k: int(k.split("_")[1])):
        level = _text(h5[name]["setup"]["difficulty"])
        if seen.get(level, 0) < per_difficulty:
            seen[level] = seen.get(level, 0) + 1
            chosen.append(name)
    return chosen


def digest_episode(episode):
    setup = episode["setup"]
    goal = setup["task_goal"][()]
    goal = _text(goal[0] if isinstance(goal, np.ndarray) and goal.size else goal)
    out = {"task_goal": goal, "difficulty": _text(setup["difficulty"]),
           "fail_recover_mode": _text(setup["fail_recover_mode"]) if "fail_recover_mode" in setup else None,
           "demo_video_steps": 0, "execution_steps": 0, "segments": [], "completed": False}
    current = None
    for name in _steps(episode):
        step = episode[name]
        info, obs = step["info"], step["obs"]
        if bool(info["is_video_demo"][()]):
            out["demo_video_steps"] += 1
            continue
        index = out["execution_steps"]
        out["execution_steps"] += 1
        xyz = [round(float(v), 3) for v in np.asarray(obs["eef_state"][()]).reshape(-1)[:3]]
        width = round(float(np.asarray(obs["gripper_state"][()]).sum()), 3)
        subgoal = _text(info["grounded_subgoal_online"])
        if current is None or subgoal != current["grounded"]:
            current = {"grounded": subgoal, "simple": _text(info["simple_subgoal_online"]), "start": index,
                       "xyz_start": xyz, "gripper_start": width, "min_z": xyz[2]}
            out["segments"].append(current)
        current.update(end=index, xyz_end=xyz, gripper_end=width, min_z=min(current["min_z"], xyz[2]))
        out["completed"] = out["completed"] or bool(info["is_completed"][()])
    return out


def digest_task(task, per_difficulty=2, h5_dir=H5_DIR):
    import h5py
    with h5py.File(Path(h5_dir) / f"record_dataset_{task}.h5", "r") as h5:
        return [{"episode": name, **digest_episode(h5[name])} for name in select_episodes(h5, per_difficulty)]


def first_frame(task, episode, h5_dir=H5_DIR):
    """The first execution front frame (uint8 HxWx3) of a train episode."""
    import h5py
    with h5py.File(Path(h5_dir) / f"record_dataset_{task}.h5", "r") as h5:
        ep = h5[episode]
        for name in _steps(ep):
            if not bool(ep[name]["info"]["is_video_demo"][()]):
                return np.asarray(ep[name]["obs"]["front_rgb"][()])
    raise ValueError(f"{task} {episode} has no execution step")


def render(digests):
    """The digest as the plain text given to the writing model."""
    lines = []
    for d in digests:
        lines.append(f"Demonstration {d['episode']} (difficulty {d['difficulty']}, fail-recover mode "
                     f"{d['fail_recover_mode']}): {d['demo_video_steps']} video-demo steps, then "
                     f"{d['execution_steps']} execution steps, {'completed' if d['completed'] else 'not completed'}.")
        for s in d["segments"]:
            lines.append(f"  steps {s['start']}-{s['end']}: {s['grounded']} | end effector xyz {s['xyz_start']} -> "
                         f"{s['xyz_end']} (lowest z {s['min_z']}), gripper opening {s['gripper_start']} -> {s['gripper_end']} m")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--per_difficulty", type=int, default=2)
    p.add_argument("--h5_dir", default=str(H5_DIR))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = {t: digest_task(t, args.per_difficulty, args.h5_dir) for t in args.tasks.split(",")}
    Path(args.out).write_text(json.dumps(out, indent=1))
    for task, digests in out.items():
        print(task, len(digests), "episodes,", sum(len(d["segments"]) for d in digests), "segments")


if __name__ == "__main__":
    main()

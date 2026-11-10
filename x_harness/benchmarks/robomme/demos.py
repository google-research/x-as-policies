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

"""E11: the training demonstrations in the writing model's request, as E2-E5 gave them (scripts/synthesize_trackers.py
build_request): the upstream subgoal planner's prompt for the task (load_prompts().prompt_dict_grounded), the training
set's task goals, the frozen digest of six training demonstrations per task (data/cluster_runs/v2/w1/demo_digest.json,
written by scripts/demo_digest.py: the first two of each difficulty level in index order) and their first execution
"front" frames. train_goals and goal_block are copied from synthesize_trackers.py, which needs the whole E2-E5 harness
to import. Needs h5py and the training H5 files (the cluster); nothing is imported at module level.
"""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
DIGEST = REPO / "data" / "cluster_runs" / "v2" / "w1" / "demo_digest.json"
DIGEST_SHA256 = "7874daf1"  # prefix of the frozen digest's sha256 (E2-E5's)
MAX_GOALS = 50


def _demo_digest():
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    import demo_digest
    return demo_digest


def digests(task):
    raw = DIGEST.read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith(DIGEST_SHA256), DIGEST
    return json.loads(raw)[task]


# ---- copied from scripts/synthesize_trackers.py (train_goals, goal_block) ----
def train_goals(task, h5_dir):
    import h5py
    _text = _demo_digest()._text
    with h5py.File(Path(h5_dir) / f"record_dataset_{task}.h5", "r") as h5:
        return sorted({_text(h5[n]["setup"]["task_goal"]) for n in h5 if n.startswith("episode_")})


def goal_block(goals):
    if len(goals) <= MAX_GOALS:
        return f"all {len(goals)} distinct", "\n".join(goals)
    stride = -(-len(goals) // MAX_GOALS)
    shown = goals[::stride]
    return f"{len(shown)} of {len(goals)} distinct, every {stride}th in sorted order", "\n".join(shown)
# ---- end of the copy ----


def request_parts(task):
    """The demonstrations paragraph's texts and images: {"prompt", "goal_note", "goals", "n_demo", "digest" (the
    rendered digest), "episodes", "first_frames" (uint8 (256, 256, 3) arrays, in the digest's order)}."""
    from avo_vla.harness.vlm_subgoal import load_prompts
    demo_digest = _demo_digest()
    found = digests(task)
    goal_note, goals = goal_block(train_goals(task, demo_digest.H5_DIR))
    frames = [demo_digest.first_frame(task, d["episode"]) for d in found]
    assert all(f.shape == (256, 256, 3) and str(f.dtype) == "uint8" for f in frames), [f.shape for f in frames]
    return {"prompt": load_prompts().prompt_dict_grounded[task].strip(), "goal_note": goal_note, "goals": goals,
            "n_demo": len(found), "digest": demo_digest.render(found), "episodes": [d["episode"] for d in found],
            "first_frames": frames}

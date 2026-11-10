#!/usr/bin/env python3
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

"""Print reviewable server/client commands. Never submit jobs or start processes."""
import argparse
import json
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avo_vla.evolution.experiment_store import runtime_hash

def plan(matrix, phase, selected=None, fixed_module="avo_vla/modules/fixed_tracker.py"):
    tasks = matrix["heldout_task_families"] if phase == "heldout" else matrix["development_tasks"]
    if phase == "final":
        tasks = {**matrix["development_tasks"], **matrix["heldout_task_families"]}
    episodes = matrix["final_episode_ids"] if phase == "final" else matrix["development_episode_ids"]
    if episodes != list(range(episodes[0], episodes[0] + len(episodes))):
        raise ValueError("The CLI requires a contiguous episode range")
    commands = []
    for policy in matrix["policies"]:
        relative = "pi05_baseline/pi05_baseline" if policy == "pi05_baseline" else "mme_vla_suite/perceptual-framesamp-modul"
        checkpoint = str(ROOT / "robomme_policy_learning/runs/ckpts" / relative / "79999")
        server = [sys.executable, "scripts/serve_harness_policy.py", "--checkpoint", checkpoint, "--policy_type", policy]
        for family, task in tasks.items():
            for arm in matrix["arms"]:
                optimize = phase != "final" and arm in ("agent", "simple")
                command = ["python", "-m", "avo_vla.main", "--task", task,
                    "--mode", "evolve" if optimize else "eval",
                    "--dataset", matrix["final_split"] if phase == "final" else matrix["development_split"],
                    "--policy_type", policy, "--checkpoint", checkpoint,
                    "--episodes", str(len(episodes)), "--start_episode", str(episodes[0]),
                    "--policy_seeds", ",".join(map(str, matrix["policy_seeds"])),
                    "--max_steps", str(matrix["max_steps"]), "--max_subgoals", str(matrix["max_subgoals"]),
                    "--max_rollouts", str(matrix["max_rollouts"]),
                    "--max_model_calls", str(matrix["max_model_calls"]), "--wall_seconds", str(matrix["wall_seconds"])]
                if optimize:
                    command += ["--strategy", arm, "--generations", str(matrix["max_candidates"]),
                                "--module_path", "avo_vla/modules/native_tracker.py"]
                elif arm == "native":
                    command += ["--runtime_mode", "native", "--module_path", "none", "--no_vision"]
                elif arm == "fixed":
                    command += ["--runtime_mode", "tracker", "--module_path", fixed_module]
                else:
                    key = f"{policy}/{task}/{arm}"
                    if not selected or key not in selected:
                        raise ValueError(f"Final evaluation requires an explicit frozen module for {key}")
                    path = Path(selected[key])
                    if not path.is_file():
                        raise ValueError(f"Missing frozen module: {path}")
                    command += ["--runtime_mode", "tracker", "--module_path", str(path.resolve())]
                command += ["--experiment_arm", arm]
                commands.append({"family":family,"task":task,"policy":policy,"arm":arm,
                    "phase":phase,"command":shlex.join(command),
                    "server_command":shlex.join(server).replace(shlex.quote(sys.executable), "python", 1),
                    "server_environment":"robomme_policy", "client_environment":"robomme"})
    return {"runtime_hash":runtime_hash(),"phase":phase,
            "warning":"Print-only plan. Freeze this manifest before heldout-family adaptation. Historical test scenes have already been inspected.",
            "commands":commands}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix",default="avo_vla/config/experiment_matrix.json")
    p.add_argument("--phase",choices=["development","heldout","final"],default="development")
    p.add_argument("--selected_modules",help="JSON mapping policy/task/arm to an explicit frozen module path")
    p.add_argument("--fixed_module",default="avo_vla/modules/fixed_tracker.py")
    args=p.parse_args()
    selected=json.loads(Path(args.selected_modules).read_text()) if args.selected_modules else None
    print(json.dumps(plan(json.loads(Path(args.matrix).read_text()),args.phase,selected,args.fixed_module),indent=2))

if __name__=="__main__":
    main()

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
"""The ten benchmarks through one interface, and what this machine can run.

    python examples/04_benchmarks_and_cli.py

For every benchmark: its status, what its contract accepts and refuses, and what happens when an episode is
started here. The mock benchmark runs. A simulator benchmark whose simulator is not installed answers with an
InfrastructureError that says what to install, never with a failed episode. The same information is on the
command line: `xharness list` and `xharness doctor`.
"""
import importlib

import x_harness as xh
from x_harness import cli

# One action per benchmark that its contract accepts, and one it must refuse.
SAMPLES = {
    "mock": ("point_gripper", {"control": "move", "xyz": [0.1, 0.0, 0.05]}),
    "libero": ("panda", {"control": "pick", "xyz": [0.5, 0.0, 0.1], "yaw_deg": 90}),
    "maniskill": ("panda", {"control": "push", "xyz": [0.0, 0.0, 0.02], "xyz_end": [0.1, 0.0, 0.02]}),
    "robocasa": ("panda_omron", {"control": "policy", "instruction": "open the drawer", "steps": 100}),
    "robomme": ("panda_wristcam", {"control": "policy", "instruction": None, "steps": 50}),
    "robotwin": ("aloha_agilex", {"control": "move", "arm": "left", "xyz": [0.0, 0.0, 0.9]}),
    "simpler": ("google_robot_static", {"control": "move", "xyz": [0.6, 0.0, 0.85]}),
    "vlabench": ("franka", {"control": "place", "xyz": [0.0, 0.0, 0.9]}),
}
REFUSED = {"control": "move", "xyz": [99.0, 0.0, 0.0]}


def main():
    print(f"{'benchmark':<10} {'status':<36} {'tasks':>5}  what happens here")
    for spec in xh.list_specs():
        benchmark = xh.make_benchmark(spec.name)
        tasks = benchmark.tasks()
        seed = spec.train_seeds[0] if spec.train_seeds else 0
        try:
            episode = benchmark.make_episode(tasks[0] if tasks else "any", seed)
            outcome = episode.execute(SAMPLES[spec.name][1])
            what = f"runs: {SAMPLES[spec.name][1]['control']} -> {outcome['status']}"
        except xh.InfrastructureError as exc:
            what = "cannot start: " + str(exc).split(". ")[0][:70]
        print(f"{spec.name:<10} {spec.status:<36} {len(tasks):>5}  {what}")

    print("\nEvery contract checks actions before a simulator sees them:")
    for name, (robot, action) in SAMPLES.items():
        contract = importlib.import_module(f"x_harness.benchmarks.{name}.contract")
        clean = contract.validate_action(action, robot)
        try:
            contract.validate_action(dict(REFUSED, arm="left") if name == "robotwin" else REFUSED, robot)
            refused = "accepted (unexpected)"
        except xh.ProgramError as exc:
            refused = str(exc)
        print(f"  {name:<10} accepts {clean['control']:<7} refuses x = 99: {refused[:60]}")

    print("\nThe split guard: a test seed is refused unless test evaluation is asked for.")
    try:
        xh.make_benchmark("mock").make_episode("pick_cube", 0, split="test")
    except xh.SplitViolation as exc:
        print(f"  {exc}")

    print("\n$ xharness doctor mock libero robodojo")
    cli.main(["doctor", "mock", "libero", "robodojo"])


if __name__ == "__main__":
    main()

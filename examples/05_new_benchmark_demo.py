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
"""Add your own benchmark: one file, registered, run and evolved through the same interface.

    python examples/05_new_benchmark_demo.py

The benchmark here has no arm kinematics at all: a thermostat that the base policy drives toward a set point. It is
"policy-only": the only way to act is to let the policy run under an instruction, as on a robot that is driven
purely through its policy's prompts. Policy code still adds something: the policy overshoots when it is left
running, and the code stops it in time.

What a benchmark needs (the same four parts as x_harness/benchmarks/_template/, in one file here):
  a task table and seeds, an action contract, an Episode, and a Benchmark with a BenchmarkSpec.
"""
import random

import x_harness as xh
from x_harness.benchmarks import STATUS_VERIFIED, ActionContract

TASKS = {"reach_setpoint": dict(robot="thermostat", horizon=30,
                                instruction="Bring the room to the set point and say done when it is there.")}
TRAIN_SEEDS, TEST_SEEDS = tuple(range(1000, 1010)), tuple(range(10))
CONTROLS = {"thermostat": ("policy", "hold", "done")}
CONTRACT = ActionContract(CONTROLS, ((0.0, 0.0),) * 3, max_policy_steps=10, max_hold_steps=5)
SPEC = xh.BenchmarkSpec(
    name="thermostat", display_name="Thermostat (example)", robot="a heater with a prompt-driven policy",
    engine="pure Python", cameras=(), depth="none", controls=CONTROLS["thermostat"], train_seeds=TRAIN_SEEDS,
    test_seeds=TEST_SEEDS, shipped_tasks=len(TASKS), paper_tasks=0, status=STATUS_VERIFIED,
    example_tasks=("reach_setpoint",), notes="An example of a policy-only benchmark.")
DESCRIBE = """A room with a heater. obs["temperature"] is the room's temperature and obs["setpoint"] the target.
Actions: {"control": "policy", "instruction": text, "steps": n} with n from 1 to 10: the heater's policy runs for n
steps (it heats or cools by up to 1 degree per step toward the set point, and keeps going past it);
{"control": "hold", "steps": n}; {"control": "done"}: the episode ends, and succeeds when the temperature is within
0.5 of the set point. The outcome has "status", "steps" and "temperature"."""


def heater_policy(obs, instruction):
    """The base policy: full power toward the set point, with momentum (it does not stop at the set point)."""
    temperature, setpoint, last = obs["state"]
    push = 1.0 if temperature < setpoint else -1.0
    return [0.5 * push + 0.5 * last]


class ThermostatEpisode(xh.Episode):
    def __init__(self, task, seed, policy):
        rng = random.Random(seed)
        self.task, self.seed, self.policy = task, seed, policy
        self.instruction, self.budget = TASKS[task]["instruction"], TASKS[task]["horizon"]
        self.temperature, self.setpoint = round(rng.uniform(10, 16), 1), round(rng.uniform(19, 24), 1)
        self.steps, self.success, self.done_called, self.last = 0, False, False, 0.0

    @property
    def over(self):
        return self.done_called or self.steps >= self.budget

    def observe(self):
        return {"temperature": round(self.temperature, 2), "setpoint": self.setpoint,
                "controls": list(CONTROLS["thermostat"]), "remaining_steps": self.budget - self.steps,
                "env_step": self.steps}

    def execute(self, action):
        action = CONTRACT.validate(action, "thermostat")             # ProgramError when the contract is broken
        start = self.steps
        if action["control"] == "policy":
            for _ in range(action["steps"]):
                self.last = float(self.policy.predict({"state": [self.temperature, self.setpoint, self.last]},
                                                      action["instruction"])[0])
                self.temperature += self.last
                self.steps += 1
                if self.steps >= self.budget:
                    break
        elif action["control"] == "hold":
            self.steps += action["steps"]
            self.last = 0.0
        else:
            self.done_called = True
            self.success = abs(self.temperature - self.setpoint) <= 0.5
        return {"control": action["control"], "status": "done", "steps": self.steps - start,
                "temperature": round(self.temperature, 2), "success": self.success}

    def diagnostics(self):
        super().diagnostics()                                        # refuses on a test episode
        gap = abs(self.temperature - self.setpoint)
        return {"success": self.success, "final_gap": round(gap, 2), "progress": round(max(0.0, 1 - gap / 10), 3)}


class Thermostat(xh.Benchmark):
    spec = SPEC

    def __init__(self, policy=heater_policy, *, allow_test=False, test_log=None):
        super().__init__(allow_test=allow_test, test_log=test_log)
        self.policy = xh.make_policy(policy)

    def tasks(self):
        return list(TASKS)

    def _episode(self, task, seed):
        return ThermostatEpisode(task, seed, self.policy)

    def describe(self, task=None):
        return DESCRIBE

    def max_policy_steps(self, task=None):
        return 10


# Policy code for it: run the policy in short chunks and stop when the set point is reached.
STOP_IN_TIME = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.instruction, self.obs = instruction, obs

    def get_action(self):
        gap = abs(self.obs["temperature"] - self.obs["setpoint"])
        if gap <= 0.5:
            return {"control": "done"}
        return {"control": "policy", "instruction": self.instruction, "steps": 1 if gap < 3 else 3}

    def update_step(self, outcome, obs, vision):
        self.obs = obs
'''


def main():
    xh.register_benchmark("thermostat", Thermostat)
    benchmark = xh.make_benchmark("thermostat")
    print(f"registered: {xh.get_spec('thermostat').display_name}, tasks {benchmark.tasks()}")

    fence = "`" * 3
    model = xh.ScriptedVLM([f"Stop the heater in time.\n{fence}python\n{STOP_IN_TIME.strip()}\n{fence}\n"])
    loop = xh.EvolutionLoop(benchmark, "reach_setpoint", model, start="auto", rounds=2)
    result = loop.run()
    scores = result["history"][0]["scores"]
    print(f"the policy alone, run until the budget ends: {scores['policy_wrapper']['successes']}/10 "
          "(it never says done)")
    print(f"policy code that stops it in time:            {scores['draft']['successes']}/10")
    held_out = xh.evaluate(xh.make_benchmark("thermostat", allow_test=True), result["source"], "reach_setpoint",
                           TEST_SEEDS, split="test")
    print(f"the same code on the 10 test seeds:           {held_out['successes']}/10")
    assert result["start"] == "draft" and result["evaluation"]["successes"] == 10 and held_out["successes"] == 10
    print("To make it permanent: copy x_harness/benchmarks/_template and register it (docs/extending.md).")


if __name__ == "__main__":
    main()

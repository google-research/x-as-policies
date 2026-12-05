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
"""The one adapter between the harness and the simulator packages (libero, maniskill, robocasa, robomme, robotwin,
simpler, vlabench).

Each of those packages has the same modules: tasks (the task table and seeds), contract (the action check),
perception (the scene graph), facts (what a model is told), primitives (motions and the policy client) and env
(make_env and Episode, which import the simulator). SimBenchmark turns such a package into a Benchmark, and
SimEpisode turns its env.Episode into an Episode of the harness:

  - the simulator is imported only when the first episode is made; a missing simulator is an InfrastructureError
    that says how to install it;
  - every action passes the package's contract (ProgramError) before the simulator sees it;
  - an exception inside the simulator or its policy server is an InfrastructureError, so it is never scored as a
    failure of the policy code;
  - the policy server's address is bound when the benchmark is built (policy="ws://..." or "http://..."), or read
    from XHARNESS_POLICY_URL by the package's client.

Status: these adapters need their external simulator and are not exercised by this repository's tests, which cover
the adapter logic here with a stand-in package (tests/test_benchmarks.py).
"""
import copy
import importlib
import os
from collections.abc import ItemsView, Mapping, ValuesView

from x_harness.benchmarks.base import Benchmark, Episode
from x_harness.core.errors import InfrastructureError, ProgramError, SplitViolation
from x_harness.tools.perception import URL_ENV as PERCEPTION_URL_ENV
from x_harness.tools.vision import Vision


class _Cameras(dict):
    """Read-only lazy dict for obs["cameras"]: renders each camera on first read and caches it for the observation."""

    def __init__(self, names, render):
        self._names, self._render, self._seen = list(names), render, {}
        super().__init__({name: None for name in self._names})

    def __getitem__(self, name):
        if name not in self._names:
            raise KeyError(name)
        if name not in self._seen:
            self._seen[name] = self._render(name)
        return self._seen[name]

    def get(self, name, default=None):
        if name not in self._names:
            return default
        return self[name]

    def values(self):
        return ValuesView(self)

    def items(self):
        return ItemsView(self)

    def copy(self):
        return {name: self[name] for name in self._names}

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return copy.deepcopy(self.copy(), memo)

    def __or__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        out = self.copy()
        out.update({k: other[k] for k in other})
        return out

    def __ror__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        out = {k: other[k] for k in other}
        out.update(self.copy())
        return out

    def __repr__(self):
        return f"{type(self).__name__}({list(self)!r})"

    def __eq__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        return len(self) == len(other) and set(self) == set(other) and all(self[k] == other[k] for k in self._names)

    def _readonly(self, *args, **kwargs):
        raise TypeError("_Cameras is read-only")

    __setitem__ = __delitem__ = pop = popitem = clear = update = setdefault = __ior__ = _readonly


class _LazyPerception:
    """A PerceptionClient made at the first call, so building a benchmark needs no perception server."""

    def __init__(self, url):
        self.url, self._client = url, None

    def post(self, route, payload):
        if self._client is None:
            from x_harness.tools.perception import PerceptionClient
            self._client = PerceptionClient(self.url)
        return self._client.post(route, payload)


class SimEpisode(Episode):
    """An env.Episode of a simulator package behind the harness's Episode interface."""

    def __init__(self, benchmark, raw, task, seed):
        self.benchmark, self.raw, self.task, self.seed = benchmark, raw, task, int(seed)
        self.contract = benchmark.module("contract")
        self.robot = getattr(raw, "robot", None) or benchmark.module("tasks").TASKS[task]["robot"]
        self.budget = int(raw.budget)

    @property
    def instruction(self):
        return getattr(self.raw, "instruction", None) or self.benchmark.module("tasks").TASKS[self.task]["instruction"]

    @property
    def steps(self):
        return int(self.raw.steps)

    @property
    def success(self):
        return bool(self.raw.success)

    @property
    def over(self):
        return bool(self.raw.over)

    @property
    def done_called(self):
        return bool(getattr(self.raw, "done_called", False))

    @property
    def failed(self):
        return bool(getattr(self.raw, "failed", False))

    def bounds(self):
        fn = getattr(self.contract, "bounds_of", None)
        return fn(self.robot) if fn is not None else self.contract.XYZ_BOUNDS

    def observe(self):
        obs = {"cameras": _Cameras(self.raw.camera_names(), self.raw.camera), "tcp": self.raw.tcp_state(),
               "controls": list(self.contract.CONTROLS[self.robot]), "robot": self.robot,
               "xyz_bounds": [list(b) for b in self.bounds()],
               "remaining_steps": max(0, self.budget - self.steps), "env_step": self.steps}
        if hasattr(self.raw, "demo_frames"):
            obs["demo_frames"] = list(self.raw.demo_frames)
        return obs

    def execute(self, action):
        clean = self.contract.validate_action(action, self.robot)
        try:
            outcome = self.raw.execute(clean)
        except (ProgramError, InfrastructureError):
            raise
        except Exception as exc:  # noqa: BLE001  (whatever the simulator raises is not the program's fault)
            raise InfrastructureError(f"{self.benchmark.spec.name}: the simulator failed during "
                                      f"{clean['control']!r}: {type(exc).__name__}: {exc}") from exc
        sim_error = getattr(self.raw, "sim_error", None)
        if sim_error is None and isinstance(outcome, dict):
            sim_error = outcome.get("sim_error")
        if sim_error:
            raise InfrastructureError(f"{self.benchmark.spec.name}: simulator error during "
                                      f"{clean['control']!r}: {sim_error}")
        outcome.setdefault("control", clean["control"])
        outcome.setdefault("status", "done")
        outcome.setdefault("action", clean)
        outcome.setdefault("note", clean.get("note", ""))
        return outcome

    def describe(self):
        """The package's facts for this episode: scene, controls, bounds, observation keys and outcome keys."""
        facts, meta = self.benchmark.module("facts"), dict(self.raw.meta())
        meta.setdefault("task", self.task)
        meta.setdefault("robot", self.robot)
        return describe_from_facts(facts, meta)

    def diagnostics(self):
        if self.split == "test":
            raise SplitViolation("diagnostics are not available on a test episode")
        out = dict(self.raw.summary())
        out["actions"] = list(getattr(self.raw, "actions", []))
        return out

    def close(self):
        close = getattr(self.raw, "close", None)
        if callable(close):
            close()


def describe_from_facts(facts, meta):
    """One text from a package's facts module and an episode's meta."""
    lines = [facts.scene(meta), "", "Actions:"] + list(facts.control_lines(meta)) + [
        "", facts.bounds(meta), "", 'obs["cameras"] is ' + facts.camera_keys(meta) + ".",
        'obs["tcp"] is ' + facts.tcp_keys(meta)]
    if hasattr(facts, "demo_obs"):
        lines.append('obs["demo_frames"] is ' + facts.demo_obs(meta) + ".")
    lines += ["", "The outcome of an action has:", facts.outcome(meta)]
    if hasattr(facts, "EPISODE_FAIL"):
        lines += ["", f"Episode end: the episode also ends {facts.EPISODE_FAIL}."]
    return "\n".join(lines)


class SimBenchmark(Benchmark):
    """A simulator package as a Benchmark. Subclasses set spec and package."""

    package = ""

    def __init__(self, policy=None, *, perception=None, allow_test=False, test_log=None, hide_success=False,
                 video=False, **env_options):
        super().__init__(allow_test=allow_test, test_log=test_log)
        if policy is not None and not isinstance(policy, str):
            raise TypeError(f"{self.spec.name} takes the address of a policy server (policy='ws://host:port' or "
                            "'http://host:port'), not a policy object: its policy client builds the observations")
        self.policy_url, self.perception = policy, perception
        self.hide_success, self.video, self.env_options = bool(hide_success), bool(video), env_options
        self._envs = {}

    def module(self, name):
        """A module of the package. "env" and "primitives" import the simulator."""
        try:
            return importlib.import_module(f"{self.package}.{name}")
        except ImportError as exc:
            if name in ("tasks", "contract", "perception", "facts"):
                raise
            raise InfrastructureError(f"{self.spec.name}: the simulator is not importable ({exc}). "
                                      f"{self.spec.setup}") from exc

    def tasks(self):
        return list(self.module("tasks").TASKS)

    def _episode(self, task, seed):
        env_module = self.module("env")
        try:
            if task not in self._envs:
                self._envs[task] = env_module.make_env(task, hide_success=self.hide_success, **self.env_options)
            raw = env_module.Episode(self._envs[task], task, seed, video=self.video)
        except (InfrastructureError, ProgramError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise InfrastructureError(f"{self.spec.name}: cannot start {task} seed {seed}: "
                                      f"{type(exc).__name__}: {exc}") from exc
        raw.policy_url = self.policy_url          # read by the package's policy client at the first policy action
        return SimEpisode(self, raw, task, seed)

    def scene_graph_fn(self, task):
        return self.module("perception").scene_graph

    def make_vision(self, task=None):
        backend = self.perception
        if backend is None and os.environ.get(PERCEPTION_URL_ENV):
            backend = os.environ[PERCEPTION_URL_ENV]
        if isinstance(backend, str):
            backend = _LazyPerception(backend)
        return Vision(backend, scene_graph_fn=self.scene_graph_fn(task))

    def _task_table(self):
        tasks_mod = self.module("tasks")
        if "condition" in self.env_options and hasattr(tasks_mod, "tasks_for"):
            return tasks_mod.tasks_for(self.env_options["condition"])
        return tasks_mod.TASKS

    def task_instruction(self, task):
        spec = self._task_table().get(task)
        return spec.get("instruction") if isinstance(spec, dict) else None

    def _offline_meta(self, task):
        table = self._task_table()
        if task is None:
            task = next(iter(table))
        if task not in table:
            raise KeyError(f"{self.spec.name} has no task {task!r}; tasks: {list(table)}")
        spec = table[task]
        robot = spec["robot"]
        if self.spec.name == "maniskill":
            cameras = ["base", "hand"] if robot in ("panda_wristcam", "panda_stick") else ["base"]
        else:
            cameras = list(self.spec.cameras)
        meta = {"task": task, "robot": robot, "cameras": cameras}
        for key in ("family", "video_demo"):
            if key in spec:
                meta[key] = spec[key]
        return meta

    def describe(self, task=None):
        return describe_from_facts(self.module("facts"), self._offline_meta(task))

    def max_policy_steps(self, task=None):
        return getattr(self.module("contract"), "MAX_POLICY_STEPS", None)

    def close(self):
        for env in self._envs.values():
            close = getattr(env, "close", None)
            if callable(close):
                close()
        self._envs = {}

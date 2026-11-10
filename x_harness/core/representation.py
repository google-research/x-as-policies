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

"""Axis 3 — Pluggable Policy Structures (X) and Closed-Loop Agents.

In *X as Policy*, a Policy Structure ``X`` defines an executable representation space
(e.g., Python Coroutines ``CoRo``, Teleo-Reactive Rules ``TR``, Behavior Trees ``BT``,
Symbolic ``PDDL``, Relational Keypoint Constraints ``ReKep``, or your own new ``X``)
that wraps a frozen Base Policy ``pi`` and Embodied ToolBox ``T``.

Researchers inventing a new representation ``X`` subclass :class:`BaseRepresentation`
and register it with :func:`register_representation`::

    import x_harness as xh

    @xh.register_representation("my_ltl_graph")
    class LTLGraphRepresentation(xh.BaseRepresentation):
        paradigm = "Temporal Logic Skill Graph"

        def synthesis_prompt(self, task_goal: str, toolbox_docs: str) -> str:
            return f"Synthesize a Program class for {task_goal} using:\\n{toolbox_docs}"
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
import tempfile
from typing import Any, Callable

from x_harness.compiler import sandbox as _verifier
from x_harness.core.policy import BasePolicy, make_policy
from x_harness.core.tools import ToolBox
from x_harness.core.types import Observation, PrimitiveAction, Registry, StepOutcome

REPRESENTATION_REGISTRY: Registry[type["BaseRepresentation"]] = Registry("representation")
AGENT_REGISTRY: Registry[type["BaseAgent"]] = Registry("agent")


def register_representation(
    name: str, **metadata: Any
) -> Callable[[type["BaseRepresentation"]], type["BaseRepresentation"]]:
    """Register an executable Policy Structure X class."""
    return REPRESENTATION_REGISTRY.register(name, **metadata)


def register_agent(name: str, **metadata: Any) -> Callable[[type["BaseAgent"]], type["BaseAgent"]]:
    """Register a closed-loop Agent class."""
    return AGENT_REGISTRY.register(name, **metadata)


def list_representations() -> list[dict[str, Any]]:
    return REPRESENTATION_REGISTRY.describe()


def list_agents() -> list[dict[str, Any]]:
    return AGENT_REGISTRY.describe()


class BaseAgent(ABC):
    """Minimal 3-method closed-loop agent interface executed by ``HarnessPipeline.run_episodes``."""

    name: str = "base_agent"

    def reset(self, task_goal: str, initial_obs: Observation) -> None:
        """Initialize per-episode working memory before step 0."""

    @abstractmethod
    def act(self, obs: Observation) -> PrimitiveAction | dict[str, Any]:
        """Return the next primitive action given the latest ``Observation``."""

    def observe_outcome(self, outcome: StepOutcome) -> None:
        """Receive feedback from the last primitive execution (optional)."""


@register_agent("native_policy", description="Direct closed-loop execution of the frozen Base Policy pi (VLA-P0).")
class NativePolicyAgent(BaseAgent):
    """System-1 baseline: delegates directly to the underlying Base Policy ``pi`` without residual X."""

    name = "native_policy"

    def __init__(self, policy: str | BasePolicy = "mock_reaching", *, steps_per_call: int = 4) -> None:
        self.policy = make_policy(policy)
        self.steps_per_call = steps_per_call
        self._goal = ""

    def reset(self, task_goal: str, initial_obs: Observation) -> None:
        self._goal = task_goal
        self.policy.reset(seed=int(initial_obs.extra.get("seed", 0)))

    def act(self, obs: Observation) -> PrimitiveAction:
        return PrimitiveAction(
            control="call_vla",
            params={"steps": self.steps_per_call, "instruction": self._goal},
            note="native_policy",
        )


@register_agent("compiled_program", description="Executes a sandboxed Policy Structure X `Program` instance.")
class CompiledProgramAgent(BaseAgent):
    """Executes any verified ``Program`` class (`start` / `act` / optional `observe`) with a ``ToolBox``."""

    name = "compiled_program"

    def __init__(self, program: Any, *, toolbox: ToolBox | None = None, representation: str = "coro") -> None:
        self.program = program
        self.toolbox = toolbox or ToolBox()
        self.representation = representation
        self._last_outcome: dict[str, Any] | None = None

    def reset(self, task_goal: str, initial_obs: Observation) -> None:
        self._last_outcome = None
        obs_dict = initial_obs.to_dict()
        obs_dict["toolbox"] = self.toolbox
        if hasattr(self.program, "start"):
            _verifier.call_program(self.program.start, task_goal, obs_dict)
        elif hasattr(self.program, "reset"):
            _verifier.call_program(self.program.reset, task_goal, obs_dict)

    def act(self, obs: Observation) -> PrimitiveAction:
        obs_dict = obs.to_dict()
        obs_dict["toolbox"] = self.toolbox
        obs_dict["last_outcome"] = self._last_outcome
        raw = _verifier.call_program(self.program.act, obs_dict)
        return PrimitiveAction.from_any(raw)

    def observe_outcome(self, outcome: StepOutcome) -> None:
        self._last_outcome = outcome.to_dict()
        if hasattr(self.program, "observe"):
            _verifier.call_program(self.program.observe, self._last_outcome)


@register_agent("online_vlm", description="System-2 online VLM/LLM supervisor querying a model or custom planner.")
class OnlineVLMAgent(BaseAgent):
    """Clean reference System-2 online agent calling any LLM/VLM (OpenAI, Anthropic, Gemini, or callable)."""

    name = "online_vlm"

    def __init__(
        self,
        planner_fn: Callable[[str, Observation, ToolBox], dict[str, Any]] | None = None,
        *,
        toolbox: ToolBox | None = None,
        provider: str = "openai",
        model: str = "gpt-4.1",
    ) -> None:
        self.toolbox = toolbox or ToolBox()
        self.planner_fn = planner_fn
        self.provider = provider
        self.model = model
        self._goal = ""
        self._history: list[str] = []

    def reset(self, task_goal: str, initial_obs: Observation) -> None:
        self._goal = task_goal
        self._history.clear()

    def _default_llm_plan(self, obs: Observation) -> dict[str, Any]:
        from avo_vla.harness.llm_clients import make_model_client

        client, _, _ = make_model_client(self.model, self.provider, timeout=60)
        prompt = (
            f"Task goal: {self._goal}\n"
            f"Step: {obs.step}, TCP xyz: {obs.tcp_xyz.tolist()}, Gripper open: {obs.gripper_open}\n"
            f"Recent history: {self._history[-5:]}\n"
            f"{self.toolbox.describe_for_prompt()}\n"
            'Respond ONLY with JSON action, e.g. {"control": "move_ee", "xyz": [x, y, z]} or {"control": "done"}.'
        )
        reply = client.models.generate_content(model=self.model, contents=prompt)
        text = reply.text.strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            return {"control": "call_vla", "steps": 4, "instruction": self._goal}
        return json.loads(text[start : end + 1])

    def act(self, obs: Observation) -> PrimitiveAction:
        if self.planner_fn is not None:
            raw = self.planner_fn(self._goal, obs, self.toolbox)
        else:
            raw = self._default_llm_plan(obs)
        action = PrimitiveAction.from_any(raw)
        self._history.append(f"s{obs.step}:{action.control}")
        return action


class BaseRepresentation(ABC):
    """Abstract base class for an executable Policy Structure X."""

    name: str = "custom_x"
    paradigm: str = "Executable Python Policy Structure"
    reference_module: str | None = None

    def verify_static(self, source: str) -> list[str]:
        """Run AST safety verification plus any representation-specific structural checks."""
        problems = list(_verifier.static_problems(source))
        if not problems and "class Program" not in source:
            problems.append("Candidate source must define `class Program` with `start(task_goal, obs)` and `act(obs)`.")
        return problems

    def synthesis_prompt(self, task_goal: str, toolbox_docs: str) -> str:
        """Build the coder prompt instructing an LLM to synthesize a candidate program in structure X."""
        return (
            f"Synthesize a self-contained Python policy residual in representation `{self.name}` ({self.paradigm}).\n"
            f"Task Goal: {task_goal}\n"
            "Requirements:\n"
            "1. Use only Python stdlib and `numpy` (no OS/network/subprocess imports).\n"
            "2. Define `class Program:` with `start(self, task_goal, obs)` and `act(self, obs) -> dict`.\n"
            "3. Valid action dicts: `{'control': 'move_ee', 'xyz': [x, y, z]}`, "
            "`{'control': 'gripper', 'value': 0.0|1.0}`, "
            "`{'control': 'call_vla', 'steps': k, 'instruction': subgoal}`, or `{'control': 'done'}`.\n\n"
            f"{toolbox_docs}\n"
        )

    def compile(self, source: str, *, toolbox: ToolBox | None = None) -> CompiledProgramAgent:
        """Verify ``source`` in the AST safety verifier and instantiate a :class:`CompiledProgramAgent`."""
        problems = self.verify_static(source)
        if problems:
            raise _verifier.ProgramError("Static verification failed: " + "; ".join(problems))
        with tempfile.TemporaryDirectory(prefix=f"xharness_{self.name}_") as tmp:
            path = Path(tmp) / "program.py"
            path.write_text(source, encoding="utf-8")
            program = _verifier.load_program(path)
        return CompiledProgramAgent(program, toolbox=toolbox, representation=self.name)


def _register_builtin_representations() -> None:
    specs = [
        ("coro", "Imperative Python Coroutine with explicit phase yield & commit gates", "x_harness.representations.coro"),
        ("tr", "Teleo-Reactive prioritized condition-action rule table", "x_harness.representations.tr"),
        ("bt", "Behavior Tree (Sequence, Fallback, Condition, Action ticks)", "x_harness.representations.bt"),
        ("pddl", "Symbolic PDDL classical planner over grounded predicates", "x_harness.representations.pddl"),
        ("pddl_online", "Closed-loop replanning PDDL representation", "x_harness.representations.pddl_online"),
        ("rekep", "Relational 3D keypoint constraint solver", "x_harness.representations.rekep"),
    ]
    for rep_name, desc, mod_path in specs:
        cls = type(
            f"{rep_name.title().replace('_', '')}Representation",
            (BaseRepresentation,),
            {"name": rep_name, "paradigm": desc, "reference_module": mod_path, "__doc__": desc},
        )
        REPRESENTATION_REGISTRY.register(rep_name, paradigm=desc, module=mod_path)(cls)


_register_builtin_representations()


def make_representation(rep: str | BaseRepresentation, **kwargs: Any) -> BaseRepresentation:
    if isinstance(rep, BaseRepresentation):
        return rep
    cls = REPRESENTATION_REGISTRY.get(rep)
    return cls(**kwargs)


def make_agent(agent: str | BaseAgent, **kwargs: Any) -> BaseAgent:
    if isinstance(agent, BaseAgent):
        return agent
    cls = AGENT_REGISTRY.get(agent)
    return cls(**kwargs)

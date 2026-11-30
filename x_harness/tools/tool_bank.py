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
"""A four-hook tool bank around frozen policy code. A reference implementation.

The paper reports that, with the policy code held fixed, evolving a shared bank of four hooks (episode
initialization, detection refinement, action expansion, per-step hook) does as well as evolving the code itself.
This module is a clean, self-contained reference implementation of that idea, written for this release and tested
on the built-in mock benchmark. It is not the code that produced the paper's numbers.

A tool bank is one audited Python module (the same audit as policy code) that defines any of:

    def init_episode(instruction, obs, vision):          # once per episode -> a state dict the other hooks get
    def refine_detections(detections, query, state):     # after every vision.detect -> the detections to return
    def expand_action(action, obs, state):               # before an action runs -> an action or a list of actions
    def on_step(outcome, obs, state):                     # after an action of the program ran -> None, or a list of
                                                         # extra actions to run before the program acts again

BankedHost(host, bank) runs a ProgramHost with a bank around it and has the same new() / call() interface, so the
runner and the evolution loop take either. The program itself is unchanged and unaware of the bank:
  - its vision.detect results pass through refine_detections;
  - each action it returns passes through expand_action; when that gives several actions, they run in order and the
    program's update_step gets the outcome of the last one (with the newest observation);
  - after that, on_step may add actions (a retry, a regrasp); the program does not see their outcomes, only the
    observation that follows them. At most MAX_EXTRA_ACTIONS extra actions run per action of the program.
A hook that fails counts as a failure of the code under test (ProgramError), like the program's own.
"""
import hashlib
import os

from x_harness.core.errors import ProgramError
from x_harness.program.host import CALL_DEADLINE_S, DEFAULT_IMPORTS, AuditLimits, call_guarded, load_module

HOOKS = {"init_episode": 3, "refine_detections": 3, "expand_action": 3, "on_step": 3}   # hook -> parameters
MAX_EXTRA_ACTIONS = 8
HOOK_DEADLINE_S = 10.0

BANK_TEXT = """Write one Python module, a tool bank, that defines any of these functions (leave out what you do not need):

    def init_episode(instruction, obs, vision):       # once per episode; return a dict: the state of the other hooks
    def refine_detections(detections, query, state):  # after every vision.detect of the policy code; return the list
    def expand_action(action, obs, state):            # before an action runs; return one action or a list of actions
    def on_step(outcome, obs, state):                  # after an action of the policy code ran; return None or a
                                                      # list of extra actions to run before the policy code acts again

The policy code is fixed; only this module changes. The same rules as for policy code apply: import only the allowed
modules; no file, network or process access; no names or attributes that start and end with two underscores."""


class ToolBank:
    """An audited tool-bank source and its hook functions. ToolBank("") is the empty bank: every hook is a no-op."""

    def __init__(self, source="", *, name="tool_bank.py", allowed_imports=DEFAULT_IMPORTS, limits=AuditLimits(),
                 deadline_s=HOOK_DEADLINE_S):
        self.source, self.name, self.deadline_s = source, name, float(deadline_s)
        self.sha256 = hashlib.sha256(source.encode()).hexdigest()
        scope = load_module(source, name=name, allowed_imports=allowed_imports, limits=limits,
                            deadline_s=CALL_DEADLINE_S["load"]) if source.strip() else {}
        self.hooks = {}
        for hook, argc in HOOKS.items():
            fn = scope.get(hook)
            if fn is None:
                continue
            code = getattr(fn, "__code__", None)
            if not callable(fn) or code is None or code.co_argcount != argc:
                raise ProgramError(f"{name}: {hook} must be a function of {argc} parameters")
            self.hooks[hook] = fn
        self.calls = {hook: 0 for hook in HOOKS}

    @classmethod
    def from_file(cls, path, **kw):
        with open(path, encoding="utf-8") as f:
            return cls(f.read(), name=os.path.basename(str(path)), **kw)

    def call(self, hook, *args):
        """The hook's return value, or None when the bank does not define it."""
        fn = self.hooks.get(hook)
        if fn is None:
            return None
        self.calls[hook] += 1
        return call_guarded(f"{self.name} {hook}", lambda: fn(*args), self.deadline_s)


class _BankedVision:
    """The program's vision with refine_detections applied to detect and get_scene_graph; every other attribute
    passes through."""

    def __init__(self, vision, bank, state):
        self._vision, self._bank, self._state = vision, bank, state

    def _refine(self, found, query):
        refined = self._bank.call("refine_detections", found, query, self._state)
        if refined is None:
            return found
        if not isinstance(refined, list) or not all(isinstance(d, dict) for d in refined):
            raise ProgramError(f"{self._bank.name} refine_detections must return a list of detections")
        return refined

    def detect(self, image, text, threshold=None):
        return self._refine(self._vision.detect(image, text, threshold), text)

    def get_scene_graph(self, image, depth, K, T_w2c, queries, threshold=None, n_points=0):
        if "refine_detections" not in self._bank.hooks or getattr(self._vision, "_backend", None) is None:
            return self._vision.get_scene_graph(image, depth, K, T_w2c, queries, threshold=threshold, n_points=n_points)
        inner = self._vision._backend
        refine = self._refine

        class _RefiningBackend:
            def post(self, route, payload):
                found = inner.post(route, payload)
                return refine(found, queries) if route == "detect_masks" else found

        self._vision._backend = _RefiningBackend()
        try:
            return self._vision.get_scene_graph(image, depth, K, T_w2c, queries, threshold=threshold, n_points=n_points)
        finally:
            self._vision._backend = inner

    def __getattr__(self, name):
        return getattr(self._vision, name)


def _actions(value, what):
    """[actions] from a hook's return value (None, one action or a list of actions)."""
    if value is None:
        return []
    items = [value] if isinstance(value, dict) else value
    if not isinstance(items, (list, tuple)) or not all(isinstance(a, dict) for a in items):
        raise ProgramError(f"{what} must return an action dict or a list of them")
    return [dict(a) for a in items]


class BankedHost:
    """A ProgramHost run with a ToolBank around it. Same interface as the host: new(), call(name, *args)."""

    def __init__(self, host, bank):
        self.host, self.bank = host, bank
        self.form, self.source, self.name = host.form, host.source, host.name
        self.sha256 = hashlib.sha256((host.sha256 + bank.sha256).encode()).hexdigest()
        self._reset()

    def _reset(self):
        self.state, self.obs, self.queue = {}, None, []
        self.last_outcome, self.extra, self.in_extra = None, 0, False

    def __getattr__(self, name):                 # latency(), reset_stats(), stuck, ...: the host's own
        return getattr(self.host, name)

    def new(self):
        self._reset()
        return self.host.new()

    def call(self, name, *args):
        if name == "set_task":
            instruction, obs, vision = args
            self.obs = obs
            state = self.bank.call("init_episode", instruction, obs, vision)
            if state is not None and not isinstance(state, dict):
                raise ProgramError(f"{self.bank.name} init_episode must return a dict or None")
            self.state = state or {}
            return self.host.call("set_task", instruction, obs, _BankedVision(vision, self.bank, self.state))
        if name == "get_action":
            if not self.queue:
                action = self.host.call("get_action")
                if not isinstance(action, dict):
                    return action                    # the runner reports the contract breach
                expanded = _actions(self.bank.call("expand_action", action, self.obs, self.state),
                                    f"{self.bank.name} expand_action") or [action]
                expanded = expanded[:1 + MAX_EXTRA_ACTIONS]
                self.queue, self.extra, self.in_extra = expanded, len(expanded) - 1, False
            return self.queue.pop(0)
        if name == "update_step":
            outcome, obs, vision = args
            self.obs = obs
            if isinstance(outcome, dict) and outcome.get("control") == "rescue":
                self.queue, self.in_extra, self.extra, self.last_outcome = [], False, 0, outcome
                return self.host.call("update_step", outcome, obs,
                                      _BankedVision(vision, self.bank, self.state))
            if not self.in_extra:
                self.last_outcome = outcome
            if self.queue:
                return None                          # more actions of this expansion or of on_step are waiting
            if not self.in_extra:
                more = _actions(self.bank.call("on_step", outcome, obs, self.state), f"{self.bank.name} on_step")
                more = more[:max(0, MAX_EXTRA_ACTIONS - self.extra)]
                if more:
                    self.queue, self.in_extra, self.extra = more, True, self.extra + len(more)
                    return None
            self.in_extra = False
            return self.host.call("update_step", self.last_outcome, obs,
                                  _BankedVision(vision, self.bank, self.state))
        return self.host.call(name, *args)

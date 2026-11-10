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

"""The program contract of C1-a (R-X3 / R-X3-prim), shared by the runtime and the
offline synthesizer checks. Pure numpy: it never imports XPolicyLab, so the
synthesizer can load it by path.

A program is one Python module defining ``class Program`` with

    set_task(instruction: str, obs: dict, vision) -> None
    get_action() -> dict
    update_step(outcome: dict, obs: dict, vision) -> None

The runtime calls set_task once at the first decision, then alternates
get_action and update_step. ``obs`` is built by :func:`program_obs`;
``outcome`` describes how the previous action went. An action is a dict:

    {"control": "policy", "steps": n}   pi0.5 drives both arms for n env steps
    {"control": "move", "targets": {...}}  move_eef targets
    {"control": "hold", "steps": n}     hold both arms and grippers for n steps

plus an optional "note" string. Which controls an arm may use is
:data:`ARM_CONTROLS`; ``obs["controls"]`` lists them. Anything else is a
program error, which ends the episode as a failure (candidate_error, scored 0).
So is a source that :func:`static_problems` refuses: one that catches
BaseException or imports anything but numpy and the standard library (minus
the modules that could defeat the per-call timeout), and so is running past an
episode budget.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import signal
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Our choices for C1-a, fixed before synthesis.
MAX_STEPS = 250                      # = the L2 run_policy cap (10 s at 25 Hz)
NOTE_MAX_CHARS = 300
DETECT_MAX_PHRASES = 16              # = the FM server's own cap
DETECT_MAX_CHARS = 200
DETECT_CALLS_PER_PROGRAM_CALL = 16
DETECT_CALLS_PER_EPISODE = 1000
PROGRAM_CALL_TIMEOUT_S = 60.0        # wall clock per program call, detect time included
PROGRAM_SECONDS_PER_EPISODE = 900.0  # wall clock of all program calls in one episode, detect included
CAMERAS = ("head", "left_wrist", "right_wrist")

# The C1-a arms. Each has the tool set of one Step 5 online arm, so the
# comparison isolates offline program vs per-step VLM loop.
ARM_CONTROLS: dict[str, tuple[str, ...]] = {
    "x3": ("policy", "move", "hold"),     # R-X3: R-L2-fm's run_policy + move_eef (+ detect)
    "x3prim": ("move", "hold"),           # R-X3-prim: R-L3-fm's move_eef (+ detect), no VLA
    "x3pol": ("policy", "hold"),          # optional ablation, not a main arm: no move_eef
}
ARMS = ("left", "right")
STATE_AXES = ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg", "gripper")
_ACTION_KEYS = frozenset({"control", "steps", "targets", "note"})


class ProgramError(Exception):
    """The program broke the contract: exception, timeout or invalid action."""


def arm_controls(*, allow_policy: bool, allow_move: bool) -> tuple[str, ...]:
    """The controls of an arm, in ARM_CONTROLS order; hold is always allowed."""
    controls = tuple(c for c, on in (("policy", allow_policy), ("move", allow_move), ("hold", True)) if on)
    if controls not in ARM_CONTROLS.values():
        raise ValueError(f"allow_policy={allow_policy} allow_move={allow_move} is not a C1-a arm")
    return controls


class _ProgramTimeout(BaseException):
    """Raised by the alarm; a BaseException so `except Exception` cannot swallow it."""


def canonical_camera(name: str) -> str | None:
    lowered = str(name).lower()
    if "head" in lowered or lowered.endswith("high"):
        return "head"
    if "left" in lowered:
        return "left_wrist"
    if "right" in lowered:
        return "right_wrist"
    return None


def canonical_images(images: dict[str, Any]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, image in images.items():
        key = canonical_camera(name)
        if key is None or key in out:
            raise ValueError(f"camera {name!r} does not map to exactly one of {CAMERAS}")
        # A copy: the env's arrays are also what pi0.5 is sent, and a program
        # may write into what it is given.
        out[key] = np.array(image, dtype=np.uint8, copy=True, order="C")
    if set(out) != set(CAMERAS):
        raise ValueError(f"cameras {sorted(images)} map to {sorted(out)}, expected {list(CAMERAS)}")
    return out


def arm_state(pose_mod: Any, flange_pose: Any, gripper: Any) -> dict[str, float]:
    values = pose_mod.pose_to_values(np.asarray(flange_pose, dtype=np.float64).reshape(-1)[:7])
    values["gripper"] = float(np.asarray(gripper, dtype=np.float64).reshape(-1)[0])
    return {axis: float(values[axis]) for axis in STATE_AXES}


def program_obs(*, instruction: str, images: dict[str, Any], left: dict[str, float],
                right: dict[str, float], env_step: int, remaining_steps: int, step_lim: int,
                control_hz: float, controls: tuple[str, ...]) -> dict[str, Any]:
    return {
        "instruction": instruction,
        "images": canonical_images(images),
        "left": dict(left),
        "right": dict(right),
        "env_step": int(env_step),
        "remaining_steps": int(remaining_steps),
        "step_lim": int(step_lim),
        "control_hz": float(control_hz),
        "controls": list(controls),
    }


def _real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_action(action: Any, *, controls: tuple[str, ...], pose_mod: Any) -> dict[str, Any]:
    if controls not in ARM_CONTROLS.values():
        raise ValueError(f"controls {controls} are not a C1-a arm")
    if not isinstance(action, dict):
        raise ProgramError(f"get_action returned {type(action).__name__}, expected a dict")
    extra = set(action) - _ACTION_KEYS
    if extra:
        raise ProgramError(f"unknown action keys {sorted(extra)}; allowed {sorted(_ACTION_KEYS)}")
    control = action.get("control")
    if control not in controls:
        raise ProgramError(f"control must be one of {list(controls)}, got {control!r}")
    note = action.get("note", "")
    if note is None:
        note = ""
    if not isinstance(note, str) or len(note) > NOTE_MAX_CHARS:
        raise ProgramError(f"note must be a string of at most {NOTE_MAX_CHARS} characters")
    if control in ("policy", "hold"):
        steps = action.get("steps")
        if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
            raise ProgramError(f"{control} needs an int steps in [1, {MAX_STEPS}], got {steps!r}")
        if action.get("targets") is not None:
            raise ProgramError(f"targets is only for control='move'")
        return {"control": control, "steps": steps, "targets": None, "note": note}
    targets = action.get("targets")
    if action.get("steps") is not None:
        raise ProgramError("steps is not used by control='move'; the move speed is fixed")
    if not isinstance(targets, dict) or not targets:
        raise ProgramError("move needs a non-empty targets dict")
    labels = pose_mod.labels()
    clean: dict[str, float] = {}
    for label, value in targets.items():
        if label not in labels:
            raise ProgramError(f"unknown target {label!r}; valid: {', '.join(labels)}")
        if not _real(value):
            raise ProgramError(f"target {label!r} must be a finite number, got {value!r}")
        low, high = pose_mod.bounds(label)
        if not low <= float(value) <= high:
            raise ProgramError(f"target {label!r}={value} is outside [{low}, {high}]")
        clean[label] = float(value)
    return {"control": "move", "steps": None, "targets": clean, "note": note}


class Vision:
    """What a program sees as ``vision``: detect only, with input checks and call budgets.

    One instance per episode; the per-call window is reset by the runtime.
    """

    def __init__(self, detect_fn: Callable[[np.ndarray, Any, float | None], list]) -> None:
        self._detect_fn = detect_fn
        self._window = 0
        self.calls = 0
        self.phrases = 0
        self.seconds = 0.0

    def start_window(self) -> None:
        self._window = 0

    def detect(self, image: Any, text: Any, threshold: Any = None) -> list:
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 \
                or image.shape[2] != 3 or min(image.shape[:2]) < 8:
            raise ValueError("image must be a uint8 (H, W, 3) array with H, W >= 8")
        phrases = [text] if isinstance(text, str) else text
        if not isinstance(phrases, list) or not 1 <= len(phrases) <= DETECT_MAX_PHRASES or not all(
                isinstance(p, str) and 0 < len(p.strip()) <= DETECT_MAX_CHARS for p in phrases):
            raise ValueError(f"text must be a phrase or a list of 1 to {DETECT_MAX_PHRASES} non-empty "
                             f"phrases of at most {DETECT_MAX_CHARS} characters")
        if threshold is not None and not (_real(threshold) and 0.0 < float(threshold) < 1.0):
            raise ValueError("threshold must be None or a number in (0, 1)")
        if self._window >= DETECT_CALLS_PER_PROGRAM_CALL:
            raise ValueError(f"at most {DETECT_CALLS_PER_PROGRAM_CALL} detect calls per program call")
        if self.calls >= DETECT_CALLS_PER_EPISODE:
            raise ValueError(f"at most {DETECT_CALLS_PER_EPISODE} detect calls per episode")
        self._window += 1
        self.calls += 1
        self.phrases += len(phrases)
        started = time.monotonic()
        try:
            return self._detect_fn(np.ascontiguousarray(image), text,
                                   None if threshold is None else float(threshold))
        finally:
            self.seconds += time.monotonic() - started


def static_problems(source: str) -> list[str]:
    """What in the source breaks the contract before it runs.

    The timeout is an alarm that raises a BaseException; a loop around a bare
    ``except:`` or ``except BaseException`` could catch it forever, and the
    banned modules could block the alarm or run work outside it. Imports are
    limited to numpy and the standard library, which is all the synthesizer's
    replay checks and the runtime both have.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"syntax error: {error}"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                names = ["bare except"]
            else:
                types = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
                names = [ast.unparse(t) for t in types
                         if ast.unparse(t).split(".")[-1] in ("BaseException", "KeyboardInterrupt", "SystemExit")]
            for n in names:
                problems.append(f"line {node.lineno}: {n} is not allowed; catch Exception instead")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                problems.append(f"line {node.lineno}: relative imports are not allowed")
                continue
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for module in modules:
                top = module.split(".")[0]
                if top in _BANNED_MODULES:
                    problems.append(f"line {node.lineno}: import of {module} is not allowed")
                elif top != "numpy" and (top not in sys.stdlib_module_names or top.startswith("_")):
                    problems.append(f"line {node.lineno}: import of {module} is not allowed; "
                                    "only numpy and the standard library")
    return problems


_BANNED_MODULES = frozenset({
    "signal", "threading", "_thread", "multiprocessing", "subprocess", "concurrent",
    "asyncio", "ctypes", "socket",
})


def load_program(path: Path) -> Any:
    """Import the program file under a fresh module name and build Program()."""
    problems = static_problems(Path(path).read_text(encoding="utf-8"))
    if problems:
        raise ProgramError("program refused before import: " + "; ".join(problems))
    name = f"x3_program_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProgramError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        call_program(spec.loader.exec_module, module)
        if not isinstance(getattr(module, "Program", None), type):
            raise ProgramError("the module defines no class Program")
        return call_program(module.Program)
    finally:
        sys.modules.pop(name, None)


def call_program(fn: Callable[..., Any], *args: Any, timeout_s: float = PROGRAM_CALL_TIMEOUT_S) -> Any:
    """Run one program call; any exception, exit or overrun becomes ProgramError.

    The alarm only works on the main thread; elsewhere the call runs unbounded.
    It re-fires every 0.5 s after expiry, so a program that catches
    BaseException cannot swallow it for good, and a call that returns after
    swallowing it still counts as an overrun. Infrastructure failures
    (BaseException subclasses other than SystemExit) propagate unchanged.
    """
    name = getattr(fn, "__name__", "call")
    use_alarm = threading.current_thread() is threading.main_thread()
    # Cleared as soon as the call is over, so an alarm that lands while this
    # function is cleaning up is a no-op rather than an escaping exception.
    armed = use_alarm

    def _expire(signum, frame):
        if armed:
            raise _ProgramTimeout()

    previous = None
    if use_alarm:
        previous = signal.signal(signal.SIGALRM, _expire)
        signal.setitimer(signal.ITIMER_REAL, timeout_s, 0.5)
    started = time.monotonic()
    failure: ProgramError | None = None
    result = None
    try:
        try:
            result = fn(*args)
        finally:
            armed = False
        if use_alarm and time.monotonic() - started > timeout_s:
            failure = ProgramError(f"{name} exceeded {timeout_s:g}s")
    except _ProgramTimeout:
        failure = ProgramError(f"{name} exceeded {timeout_s:g}s")
    except ProgramError as error:
        failure = error
    except (Exception, SystemExit) as error:
        detail = "".join(traceback.format_exception(type(error), error, error.__traceback__)[-6:])
        failure = ProgramError(f"{name} raised {type(error).__name__}: {error}\n{detail}")
    finally:
        armed = False
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    if failure is not None:
        raise failure
    return result

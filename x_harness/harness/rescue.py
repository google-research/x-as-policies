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
"""Semi-online rescue: frozen policy code runs first; a model is asked only when something has visibly gone wrong.

Three parts, usable separately:

  Watchdog   task-neutral triggers computed from the outcomes and observations of the running program. It knows
             no task: it looks at where the arms are, what the grippers read and whether moves arrive.
               blocked_moves  two moves in a row refused or stopped early
               empty_jaw      an arm lifted with a gripper that closed on nothing
               drop           a holding gripper suddenly reads empty without a gripper command
               stagnation     nothing moved over many steps of policy or move actions
               no-progress    a longer window in which no arm left a small ball (a flag, asked about, not a trigger)
  Rules      when a model is consulted, and what its answer means (pure functions and constants):
               late_incomplete  one question once 82% of the step budget is used
               no_progress      a question when the watchdog's no-progress flag is up (at most twice)
               drop             a question after a drop flag (at most twice)
               predone_reject   a claimed "done" with 15% or more of the budget left is checked (at most twice)
               layer1_undone    the program finished without a confirmed done (once)
               program_error    the program itself failed
             A progress question hands control over only on an explicit "no": a "yes" or no answer leaves the
             program running.
  Rescue     the bounded take-over: up to 24 model turns per episode, each under a deadline, within a wall-clock
             budget per episode. Each turn the model returns one action of the benchmark's contract, or done, abort,
             or handback (return control to the program, where the mode allows it).

Modes: "full_watchdog" (everything above) and "undone_only" (no check while the program runs: one question when it
says done, and a take-over only on layer1_undone or program_error; no handback).

The numbers are the ones the paper's rescue stage used, with the per-benchmark ones gathered in Thresholds: the
gripper readings and stillness windows depend on the robot, so set them for yours. Every event is one record
(rescue_record) and check_records verifies a finished episode's records against the rules above.
"""
import hashlib
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from x_harness.core.errors import InfrastructureError, ProgramError, ToolInputError
from x_harness.harness.vlm import CachedVLM, VLMClient

MODES = ("full_watchdog", "undone_only")
MAX_RESCUE_TURNS = 24
RESCUE_TURN_S = 420             # per-turn deadline (s)
RESCUE_EPISODE_S = 2400         # the model-turn wall budget of one episode (s)
RESCUE_TURN_MIN_S = 60          # no turn starts with less budget left (s)
PREDONE_FRAC = Fraction(15, 100)
PREDONE_MAX = 2
UNDONE_PREDONE_MAX = 1          # end-of-program checks of an undone_only episode
LATE_FRAC = Fraction(82, 100)
NOPROG_FRAC = Fraction(25, 100)
NOPROG_MAX = 2                  # no_progress questions per episode
DROP_MAX = 2                    # drop questions per episode; later drop flags are ignored
UNDONE_MAX = 1                  # layer1_undone hand-overs per episode
WATCHDOG_TRIGGERS = ("blocked_moves", "empty_jaw", "drop", "stagnation")
TRIGGERS = WATCHDOG_TRIGGERS + ("predone_reject", "program_error", "no_progress", "layer1_undone",
                                "late_incomplete")
PROGRESS_TRIGGERS = ("no_progress", "late_incomplete", "drop")     # gated by a question answered "no"
UNDONE_ONLY_TRIGGERS = ("layer1_undone", "program_error")
EXHAUST_PREFIXES = ("turns:", "deadline:", "budget:")
RECORD_KINDS = ("trigger", "turn", "handback", "exhausted", "predone_check", "progress_check", "layer1_end")
REFUSED = ("unreachable", "invalid", "refused")
MOVE_CONTROLS = ("move", "pick", "place", "push", "move_both")
ONLINE_TRIGGER = "full_online"  # not a rescue: the trigger of an episode the model controls from its first step
VIABLE_Q = ("Is the robot actively making viable progress toward finishing the task in the remaining steps (yes), or "
            "is it stalled / off-target / failing (no)?")
DROP_Q = ("The gripper reading just closed to empty. Was the object intentionally placed / released at its target or "
          "is execution still on track (yes), or did the object accidentally slip / drop away from its target (no)?")
PREDONE_Q = ("The robot's program reports that the task is complete. Looking at the camera views, is the task "
             "complete (yes) or not (no)?")


class Refused(ValueError):
    """A rescue setting that is not allowed (an unknown mode)."""


@dataclass(frozen=True)
class Thresholds:
    """The watchdog's numbers. Positions in metres; "jaw" is the benchmark's gripper reading (larger = more open)."""

    empty_jaw: float = 0.008        # a gripper reads below this when it closed on nothing
    hold_max: float = 0.88          # ... and at most this while it holds something
    lift_m: float = 0.03            # an arm that rose this much with an empty jaw after a grasp attempt
    open_seen: float = 0.05         # a jaw reading above this within grasp_window observations: a grasp attempt
    grasp_window: int = 3
    drop_delta: float = 0.004       # a held jaw closing by this much to below empty_jaw: a drop
    still_m: float = 0.01           # stagnation: no arm moved more than this ...
    still_grip: float = 0.002       # ... nor any jaw changed more than this ...
    stagnation_steps: int = 200     # ... over this many env steps of policy / move actions
    blocked_run: int = 2            # consecutive refused or blocked-early moves
    noprog_m: float = 0.035         # no-progress: no arm left a ball of this radius around its first point ...
    noprog_grip: float = 0.15       # ... nor any jaw changed more than this ...
    noprog_min_steps: int = 128     # ... over max(this, NOPROG_FRAC of the step budget) env steps


# Presets. The simulator presets match each benchmark's gripper units and grasp-opening range so closing an open
# empty gripper during a policy action never fires a false drop; "mock" fits the built-in benchmark's 24-step episodes.
PRESETS = {
    "robodojo": Thresholds(stagnation_steps=200, noprog_grip=0.15),
    "robocasa": Thresholds(stagnation_steps=300, noprog_grip=0.02, hold_max=0.070),
    "libero": Thresholds(stagnation_steps=200, noprog_grip=0.02, hold_max=0.070),
    "maniskill": Thresholds(stagnation_steps=150, noprog_grip=0.02, hold_max=0.050),
    "robomme": Thresholds(stagnation_steps=250, noprog_grip=0.02, hold_max=0.050),
    "robotwin": Thresholds(stagnation_steps=200, noprog_grip=0.02, hold_max=0.080),
    "vlabench": Thresholds(stagnation_steps=200, noprog_grip=0.02, hold_max=0.075),
    "simpler": Thresholds(stagnation_steps=30, noprog_min_steps=20, noprog_grip=0.15, hold_max=0.88),
    "mock": Thresholds(stagnation_steps=6, noprog_min_steps=8, noprog_grip=0.01, hold_max=0.05, open_seen=0.05),
}


# ---------------------------------------------------------------- rules (pure)
def rescue_mode(value):
    """The mode (None: "full_watchdog") or Refused: an unknown mode is refused, never replaced by the default."""
    if value is None:
        return MODES[0]
    if value not in MODES:
        raise Refused(f"rescue mode must be one of {MODES}, got {value!r}")
    return value


def layer1_watch(mode):
    """True when the checks that run while the program runs are on (the watchdog and the progress questions)."""
    return rescue_mode(mode) == "full_watchdog"


def trigger_allowed(mode, trigger):
    return trigger in (TRIGGERS if rescue_mode(mode) == "full_watchdog" else UNDONE_ONLY_TRIGGERS)


def handback_allowed(mode, undone):
    """True when a rescue turn may return control to the program: full_watchdog, and no layer1_undone hand-over in
    the episode (a program that already said it was finished has nothing to resume)."""
    return layer1_watch(mode) and int(undone) == 0


def predone_due(env_step, step_lim, verified):
    """True when a claimed done is checked: at least PREDONE_FRAC of the step budget left and fewer than
    PREDONE_MAX checks so far."""
    try:
        left, lim = int(step_lim) - int(env_step), int(step_lim)
    except (TypeError, ValueError):
        return False
    return lim > 0 and Fraction(left, lim) >= PREDONE_FRAC and int(verified) < PREDONE_MAX


def late_due(env_step, step_lim):
    if type(env_step) is not int or type(step_lim) is not int or step_lim <= 0:
        return False
    return Fraction(env_step, step_lim) >= LATE_FRAC


def noprog_steps(step_lim, min_steps=128):
    """The no-progress window (env steps) of an episode, or None when step_lim is unknown."""
    if type(step_lim) is not int or step_lim <= 0:
        return None
    return max(int(min_steps), math.ceil(NOPROG_FRAC * step_lim))


def progress_due(env_step, step_lim, late_asked, noprog, noprog_asked):
    """The progress question due after an outcome of the program: "late_incomplete" (once), else "no_progress"
    (the watchdog's flag is up and fewer than NOPROG_MAX were asked), else None."""
    if not late_asked and late_due(env_step, step_lim):
        return "late_incomplete"
    if noprog and int(noprog_asked) < NOPROG_MAX:
        return "no_progress"
    return None


def progress_fires(due, answer):
    """True when the question of trigger due hands control over: only on an explicit "no" (answer False)."""
    if due not in PROGRESS_TRIGGERS:
        raise ValueError(f"progress trigger {due!r}")
    return answer is False


def drop_due(drop_asked):
    return int(drop_asked) < DROP_MAX


def undone_due(undone):
    return int(undone) < UNDONE_MAX


def turn_deadline(budget_left, turn_s=RESCUE_TURN_S, min_s=RESCUE_TURN_MIN_S):
    """The deadline (s) of the next model turn, or None when less than min_s of the episode's budget is left."""
    left = float(budget_left)
    return None if left < min_s else min(float(turn_s), left)


# ---------------------------------------------------------------- records
def rescue_record(kind, mode, **fields):
    """One rescue event as a dict. kind: one of RECORD_KINDS; mode: the episode's rescue mode."""
    if kind not in RECORD_KINDS:
        raise ValueError(f"rescue record kind {kind!r}")
    rescue_mode(mode)
    if mode == "undone_only" and (kind in ("progress_check", "handback") or (
            kind == "trigger" and fields.get("trigger") not in UNDONE_ONLY_TRIGGERS)):
        raise ValueError(f"undone_only: no {kind} record of trigger {fields.get('trigger')!r}")
    return dict({"kind": kind, "rescue_mode": mode, "trigger": None, "turn": None, "outcome": None, "env_step": None},
                **fields)


def check_records(records, mode=None):
    """[problems] of one episode's rescue records, in order: known kinds and triggers; one mode; turns numbered
    1..n and at most MAX_RESCUE_TURNS; an exhausted record says why; in full_watchdog a gated trigger follows its
    question answered "no", and the per-episode caps on questions hold; in undone_only a layer1_undone hand-over
    follows the one end-of-program check answered "no", and nothing follows a check with another answer."""
    bad, last_check, checks, full_checks, held = [], None, [], 0, False
    asked = {t: 0 for t in PROGRESS_TRIGGERS}
    modes = sorted({str(r.get("rescue_mode")) for r in records})
    if len(modes) > 1 or (mode is not None and modes and modes != [mode]):
        bad.append(f"rescue modes {modes}" + (f", expected {mode}" if mode else ""))
    turns = [r.get("turn") for r in records if r.get("kind") == "turn"]
    if turns != list(range(1, len(turns) + 1)) or len(turns) > MAX_RESCUE_TURNS:
        bad.append(f"turns {turns} are not 1..n (n <= {MAX_RESCUE_TURNS}) in order")
    for i, r in enumerate(records, 1):
        kind, trigger, m = r.get("kind"), r.get("trigger"), r.get("rescue_mode")
        if kind not in RECORD_KINDS:
            bad.append(f"record {i}: kind {kind!r}")
        if kind == "trigger" and trigger not in TRIGGERS + (ONLINE_TRIGGER,):
            bad.append(f"record {i}: trigger {trigger!r}")
        if kind == "exhausted" and not str(r.get("outcome") or "").startswith(EXHAUST_PREFIXES):
            bad.append(f"record {i}: exhausted without a reason")
        if m == "full_watchdog":
            if kind == "predone_check":
                full_checks += 1
            if kind == "progress_check":
                if trigger not in PROGRESS_TRIGGERS:
                    bad.append(f"record {i}: progress_check of {trigger!r}")
                else:
                    asked[trigger] += 1
                    last_check = r
            if kind == "trigger" and trigger in PROGRESS_TRIGGERS and not (
                    last_check is not None and last_check.get("trigger") == trigger
                    and last_check.get("outcome") == "no"):
                bad.append(f"record {i}: trigger {trigger} without its question answered no before it")
        elif m == "undone_only":
            if kind in ("progress_check", "handback") or (kind == "trigger" and trigger not in UNDONE_ONLY_TRIGGERS):
                bad.append(f"record {i}: undone_only has no {kind} of {trigger!r}")
            if kind == "predone_check":
                checks.append(r)
                held = held or r.get("outcome") != "no"
            elif held and kind in ("trigger", "turn", "exhausted"):
                bad.append(f"record {i}: {kind} after an end-of-program check not answered no")
            if kind == "trigger" and trigger == "layer1_undone" and not any(c.get("outcome") == "no" for c in checks):
                bad.append(f"record {i}: layer1_undone without an end-of-program check answered no")
    caps = {"drop": DROP_MAX, "no_progress": NOPROG_MAX, "late_incomplete": 1}
    bad += [f"{asked[t]} progress questions of {t} (at most {caps[t]})" for t in asked if asked[t] > caps[t]]
    if full_checks > PREDONE_MAX:
        bad.append(f"{full_checks} pre-done checks (at most {PREDONE_MAX})")
    if len(checks) > UNDONE_PREDONE_MAX:
        bad.append(f"{len(checks)} end-of-program checks (at most {UNDONE_PREDONE_MAX})")
    return bad


# ---------------------------------------------------------------- watchdog
def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def tcp_arms(obs):
    """{arm: (x, y, z, jaw)} of an observation of the program contract: obs["tcp"] is one arm's state {"xyz",
    "gripper_opening_m"} or {arm name: such a state}. Arms without finite values are left out."""
    tcp = obs.get("tcp") if isinstance(obs, dict) else None
    if not isinstance(tcp, dict):
        return {}
    arms = {"arm": tcp} if "xyz" in tcp else {k: v for k, v in tcp.items() if isinstance(v, dict)}
    out = {}
    for name, state in arms.items():
        xyz = state.get("xyz")
        if "gripper_opening_m" in state:
            jaw = state["gripper_opening_m"]
        elif "gripper" in state:
            jaw = state["gripper"]
        elif "gripper_closedness" in state and _num(state["gripper_closedness"]):
            jaw = max(0.0, 1.0 - float(state["gripper_closedness"]))
        else:
            jaw = 0.0
        if isinstance(xyz, (list, tuple)) and len(xyz) == 3 and all(_num(v) for v in xyz) and _num(jaw):
            out[name] = (float(xyz[0]), float(xyz[1]), float(xyz[2]), float(jaw))
    return out


def outcome_steps(outcome):
    n = outcome.get("executed_steps", outcome.get("steps"))
    return int(n) if type(n) is int and n > 0 else 0


class Watchdog:
    """observe(outcome, obs, step_lim) after every executed action of the program -> a trigger name or None.

    arms_of(obs) -> {arm: (x, y, z, jaw)}: the state adapter of the benchmark (default: tcp_arms). After a trigger
    the detector state of that trigger restarts, so new evidence is needed to fire it again. The no-progress window
    does not return a trigger: it raises the flag noprog, which the caller turns into a question (consume_noprog).
    fired and noprog_hits keep what happened, also when enabled is False (then observe only returns None)."""

    def __init__(self, thresholds=Thresholds(), arms_of=tcp_arms, enabled=True):
        self.t, self.arms_of, self.enabled = thresholds, arms_of, enabled
        self.still_steps = int(thresholds.stagnation_steps)
        self.prev, self.blocked = None, 0
        self.jaws = []              # the last grasp_window {arm: jaw}
        self.window = []            # [(executed steps, {arm: state})] of policy / move actions
        self.pwindow = []           # the no-progress window, as window
        self.fired, self.noprog, self.noprog_hits = [], False, []

    def _stall(self, outcome):
        status = outcome.get("status")
        return status in REFUSED or status == "short" or bool(outcome.get("contact_stall"))

    @staticmethod
    def _grip_commanded(outcome, arm):
        action = outcome.get("action")
        act_arm = action.get("arm") if isinstance(action, dict) else outcome.get("arm")
        if act_arm is None or act_arm == arm:
            if outcome.get("control") in ("gripper", "pick", "place"):
                return True
            if isinstance(action, dict) and (action.get("gripper") is not None or action.get("value") is not None):
                return True
        if isinstance(action, dict):
            sub = action.get(arm)
            if isinstance(sub, dict) and sub.get("gripper") is not None:
                return True
        targets = outcome.get("targets") or {}
        return isinstance(targets, dict) and any(str(k).startswith(arm) and "grip" in str(k) for k in targets)

    def observe(self, outcome, obs, step_lim=None):
        if not isinstance(outcome, dict):
            return None
        t = self.t
        now = self.arms_of(obs)
        prev, self.prev = self.prev, now
        control = outcome.get("control")
        moving = "move" if control in MOVE_CONTROLS else ("policy" if control == "policy" else None)
        fire = None
        if moving == "move":
            self.blocked = self.blocked + 1 if self._stall(outcome) else 0
            if self.blocked >= t.blocked_run:
                fire, self.blocked = "blocked_moves", 0
        if fire is None and prev:
            for arm, (x, y, z, jaw) in now.items():
                if arm not in prev:
                    continue
                pz, pjaw = prev[arm][2], prev[arm][3]
                opened = any(j.get(arm, 0.0) > t.open_seen for j in self.jaws)
                if z - pz >= t.lift_m and jaw < t.empty_jaw and pjaw < t.empty_jaw and opened:
                    fire, self.jaws = "empty_jaw", []
                    break
                if (t.empty_jaw <= pjaw <= t.hold_max and jaw < t.empty_jaw and pjaw - jaw >= t.drop_delta
                        and not self._grip_commanded(outcome, arm)):
                    fire = "drop"
                    break
        self.jaws = (self.jaws + [{a: v[3] for a, v in now.items()}])[-t.grasp_window:]
        if moving is not None:
            entry = (outcome_steps(outcome), now)
            self.window.append(entry)
            total = 0
            for i in range(len(self.window) - 1, -1, -1):
                total += self.window[i][0]
                if total >= self.still_steps:
                    self.window = self.window[i:]
                    break
            if fire is None and total >= self.still_steps and self._still(self.window):
                fire, self.window = "stagnation", []
            self._noprog(entry, step_lim, obs)
        if fire is not None:
            self.fired.append({"trigger": fire, "env_step": obs.get("env_step") if isinstance(obs, dict) else None})
        return fire if self.enabled else None

    def _noprog(self, entry, step_lim, obs):
        need = noprog_steps(step_lim, self.t.noprog_min_steps)
        if need is None:
            return
        self.pwindow.append(entry)
        total, start = 0, None
        for i in range(len(self.pwindow) - 1, 0, -1):     # the oldest entry's state is the start point
            total += self.pwindow[i][0]
            if total >= need:
                start = i - 1
                break
        if start is None:
            return
        self.pwindow = self.pwindow[start:]
        if self._in_ball(self.pwindow):
            self.noprog = True
            self.noprog_hits.append({"env_step": obs.get("env_step") if isinstance(obs, dict) else None,
                                     "window_steps": total})
            self.pwindow = self.pwindow[-1:]

    def consume_noprog(self):
        flag, self.noprog = self.noprog, False
        return flag

    def _in_ball(self, window):
        """True when every arm of the window's first state stayed within noprog_m of that point and its jaw within
        noprog_grip."""
        states = [s for _, s in window if s]
        if len(states) < 2:
            return False
        for arm, first in states[0].items():
            pts = [s[arm] for s in states if arm in s]
            if any(math.dist(p[:3], first[:3]) > self.t.noprog_m for p in pts):
                return False
            jaws = [p[3] for p in pts]
            if max(jaws) - min(jaws) > self.t.noprog_grip:
                return False
        return True

    def _still(self, window):
        states = [s for _, s in window if s]
        if len(states) < 2:
            return False
        for arm in states[0]:
            pts = [s[arm] for s in states if arm in s]
            for k, lim in ((0, self.t.still_m), (1, self.t.still_m), (2, self.t.still_m), (3, self.t.still_grip)):
                vals = [p[k] for p in pts]
                if max(vals) - min(vals) > lim:
                    return False
        return True


# ---------------------------------------------------------------- talking to the model
def first_json_object(text):
    """The first JSON object in a model reply, or ValueError."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError("no JSON object in the reply")


def yes_no(text):
    """True / False for a reply that starts with yes / no (case and punctuation ignored), else None."""
    words = (text or "").strip().lower().lstrip("\"'*([ ").split(maxsplit=1)
    head = words[0].rstrip(".,:;!\"'*)]") if words else ""
    return {"yes": True, "no": False}.get(head)


def camera_images(obs, limit=3):
    """Up to limit RGB images of an observation's cameras, in camera order."""
    cameras = obs.get("cameras") if isinstance(obs, Mapping) else None
    images = []
    for name in list(cameras or [])[:limit]:
        cam = cameras[name]
        rgb = cam.get("rgb") if isinstance(cam, Mapping) else None
        if rgb is not None:
            images.append(rgb)
    return images


TOOL_RESULT_MAX_CHARS = 1200


def _json_safe(value):
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    return value


def _compact_tool_result(result, limit=TOOL_RESULT_MAX_CHARS):
    text = json.dumps(_json_safe(result), default=str)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _static_state_lines(obs):
    """Episode-invariant schema lines (workspace bounds, controls, camera names) for KV-cache prefix stability."""
    if not isinstance(obs, Mapping):
        return []
    lines = []
    bounds = obs.get("xyz_bounds")
    if isinstance(bounds, (list, tuple)) and len(bounds) == 3:
        try:
            rounded = [[round(float(lo), 4), round(float(hi), 4)] for lo, hi in bounds]
            lines.append(f"Workspace xyz_bounds: {rounded}")
        except (TypeError, ValueError):
            pass
    controls = obs.get("controls")
    if isinstance(controls, (list, tuple)) and controls:
        lines.append("Available controls: " + ", ".join(str(c) for c in controls))
    cameras = obs.get("cameras")
    if isinstance(cameras, Mapping) and cameras:
        lines.append("Cameras: " + ", ".join(str(k) for k in cameras))
    return lines


def _volatile_state_lines(obs):
    """Per-turn volatile TCP lines placed in the suffix after the static prompt prefix."""
    if not isinstance(obs, Mapping):
        return []
    tcp = obs.get("tcp")
    if not isinstance(tcp, Mapping):
        return []
    arms = {"arm": tcp} if "xyz" in tcp else {k: v for k, v in tcp.items() if isinstance(v, Mapping)}
    parts = []
    for name, st in arms.items():
        xyz = st.get("xyz")
        if isinstance(xyz, (list, tuple)) and len(xyz) == 3 and all(_num(v) for v in xyz):
            xyz_s = [round(float(v), 4) for v in xyz]
            grip = None
            for key in ("gripper_opening_m", "gripper_closedness", "gripper"):
                if key in st and _num(st[key]):
                    grip = f"{key}={round(float(st[key]), 4)}"
                    break
            label = "" if len(arms) == 1 and name == "arm" else f"{name} "
            parts.append(f"{label}xyz={xyz_s}" + (f", {grip}" if grip else ""))
    return ["Current TCP: " + "; ".join(parts)] if parts else []


def _state_lines(obs):
    """Compact lines summarizing current TCP state, xyz_bounds, and controls from obs."""
    return _volatile_state_lines(obs) + _static_state_lines(obs)


class Rescue:
    """The Semi-online guard of one episode. The runner (x_harness/harness/runner.py) calls three hooks and gives
    the rescue a way to act:

        after_step(action, outcome, obs) -> None (the program goes on) or a trigger name to hand over on
        program_done(action)             -> ("accept", status) or ("hand_over", trigger)
        take_over(trigger, detail, act)  -> "handback" or the final status; act(action) runs one action and
                                            returns its outcome (ProgramError when the contract refuses it)

    vlm: a client with generate(contents, system=, timeout=) (x_harness/harness/vlm.py; ScriptedVLM in tests).
    describe: the benchmark's text about its robot and actions, shown in every turn.
    vision: optional Vision object enabling {"control": "tool", "name": ..., "args": {...}} queries during take-over."""

    def __init__(self, vlm, *, mode=None, thresholds=Thresholds(), arms_of=tcp_arms, watchdog=None, describe="",
                 instruction="", max_turns=MAX_RESCUE_TURNS, turn_s=RESCUE_TURN_S, episode_s=RESCUE_EPISODE_S,
                 ask_s=90.0, effort=None, retries=0, clock=time.monotonic, images_of=camera_images, no_program=False,
                 vision=None, sft_writer=None):
        self.vlm, self.mode, self.no_program = vlm, rescue_mode(mode), bool(no_program)
        self.watching = layer1_watch(self.mode)
        self.wd = (watchdog or Watchdog(thresholds, arms_of)) if self.watching else None
        self.describe, self.instruction, self.vision = describe, instruction, vision
        self.sft_writer = sft_writer
        self.system = "You supervise a robot. Answer exactly in the format asked for."
        self.max_turns, self.turn_s, self.ask_s = int(max_turns), float(turn_s), float(ask_s)
        self.effort, self.retries = effort, int(retries)
        self.budget_left, self.clock, self.images_of = float(episode_s), clock, images_of
        self.records, self.triggers, self._sft_turns = [], [], []
        self.turns = self.vlm_calls = self.predone_n = self.undone = self.noprog_asked = self.drop_asked = 0
        self.late_asked = False
        self.obs, self.env_step, self.step_lim = {}, 0, 0

    # ---- bookkeeping
    def see(self, obs, env_step, step_lim):
        """The runner's latest observation and step count (what a question or a turn is asked about)."""
        self.obs, self.env_step, self.step_lim = obs, int(env_step), int(step_lim)

    def _rec(self, kind, **fields):
        record = rescue_record(kind, self.mode, env_step=self.env_step, **fields)
        self.records.append(record)
        return record

    def _generate(self, parts, timeout):
        self.vlm_calls += 1
        kw = {"system": self.system, "timeout": timeout}
        if self.effort is not None:
            kw["effort"] = self.effort
        if isinstance(self.vlm, (VLMClient, CachedVLM)):
            kw["retries"] = self.retries
        try:
            return self.vlm.generate(parts, **kw).text
        except InfrastructureError as exc:
            if getattr(exc, "code", None) == 408:       # a timeout is "no reply"; any other fault is not scored
                return None
            raise

    def ask(self, question):
        """(answer, word): True / False / None and "yes" / "no" / "none"."""
        text = self._generate([f"Task: {self.instruction}\n{question}\nAnswer yes or no.",
                               *self.images_of(self.obs)], self.ask_s)
        answer = yes_no(text)
        return answer, {True: "yes", False: "no"}.get(answer, "none")

    # ---- hooks while the program runs
    def after_step(self, action, outcome, obs):
        if not self.watching:
            return None
        fire = self.wd.observe(dict(outcome, action=action), obs, self.step_lim)
        if fire == "drop":
            if not drop_due(self.drop_asked):
                return None
            self.drop_asked += 1
            answer, word = self.ask(DROP_Q)
            self._rec("progress_check", trigger="drop", outcome=word)
            return "drop" if progress_fires("drop", answer) else None
        if fire is not None:
            return fire
        due = progress_due(self.env_step, self.step_lim, self.late_asked, self.wd.consume_noprog(), self.noprog_asked)
        if due is None:
            return None
        if due == "late_incomplete":
            self.late_asked = True
        else:
            self.noprog_asked += 1
        answer, word = self.ask(VIABLE_Q)
        self._rec("progress_check", trigger=due, outcome=word)
        return due if progress_fires(due, answer) else None

    def program_done(self, action):
        """The program returned done (not yet executed). ("accept", status): run the done; ("hand_over", trigger)."""
        self._rec("layer1_end", outcome="done")
        if self.mode == "full_watchdog":
            ask = predone_due(self.env_step, self.step_lim, self.predone_n)
        else:
            ask = self.predone_n < UNDONE_PREDONE_MAX
        word = None
        if ask:
            self.predone_n += 1
            answer, word = self.ask(PREDONE_Q)
            self._rec("predone_check", outcome=word)
            if answer is True:
                return "accept", "done_verified"
            if answer is False and self.mode == "full_watchdog":
                return "hand_over", "predone_reject"
        if word != "no":         # not asked (e.g. <15% budget left) or no clear "no": the done stands, unverified
            return "accept", "done_unverified"
        if undone_due(self.undone):
            self.undone += 1
            return "hand_over", "layer1_undone"
        return "accept", "done_unverified"

    # ---- vision tools during take-over
    def _camera(self, name=None):
        cameras = self.obs.get("cameras") if isinstance(self.obs, Mapping) else None
        if not isinstance(cameras, Mapping) or not cameras:
            raise ValueError("observation has no cameras")
        cam_name = next(iter(cameras)) if name is None else name
        if cam_name not in cameras:
            raise ValueError(f"unknown camera {cam_name!r}; available: {list(cameras)}")
        return cameras[cam_name]

    def _run_tool(self, action):
        if self.vision is None:
            raise ValueError("vision tools are not available in this rescue")
        name = action.get("name")
        if not isinstance(name, str) or not name or name.startswith("_"):
            raise ValueError(f"invalid tool name {name!r}")
        args = action.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("tool 'args' must be a JSON object")
        if hasattr(self.vision, "start_window"):
            self.vision.start_window()
        if name == "detect":
            cam = self._camera(args.get("camera"))
            if "text" not in args:
                raise ValueError("detect needs 'text'")
            return self.vision.detect(cam["rgb"], args["text"], threshold=args.get("threshold"))
        if name == "get_scene_graph":
            cam = self._camera(args.get("camera"))
            queries = args["phrases"] if "phrases" in args else args.get("queries")
            if queries is None:
                raise ValueError("get_scene_graph needs 'phrases'")
            return self.vision.get_scene_graph(
                cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], queries,
                threshold=args.get("threshold"), n_points=args.get("n_points", 0))
        toolbox = getattr(self.vision, "_toolbox", None)
        if toolbox is None or name not in toolbox:
            raise ValueError(f"unknown vision tool {name!r}")
        resolved = dict(args)
        cameras = self.obs.get("cameras") if isinstance(self.obs, Mapping) else None
        if isinstance(cameras, Mapping):
            for key in ("camera", "camera1", "camera2"):
                if isinstance(resolved.get(key), str) and resolved[key] in cameras:
                    resolved[key] = cameras[resolved[key]]
        return toolbox.get(name)(**resolved)

    # ---- the take-over
    def turn_prompt(self, trigger, detail, history):
        # Static episode-invariant prefix first (KV-cache friendly), volatile per-turn state last.
        lines = [
            "You control a robot directly, one action per turn. You see its camera views." if self.no_program else
            "You supervise a robot whose control program was stopped by a task-neutral watchdog. You see its camera "
            "views.",
            f"Task: {self.instruction}",
        ]
        if self.describe:
            lines += ["About the robot and its actions:", self.describe]
        lines += _static_state_lines(self.obs)
        lines += ["Reply with one JSON object and nothing else: the next action in the action format above, or",
                  '  {"control": "done"}      the task is complete',
                  '  {"control": "abort"}     stop: the task cannot be finished']
        if self.vision is not None:
            toolbox = getattr(self.vision, "_toolbox", None)
            extra = ", ".join(toolbox.names()) if toolbox is not None and hasattr(toolbox, "names") else ""
            tools_hint = "detect, get_scene_graph" + (f", {extra}" if extra else "")
            lines.append(
                f'  {{"control": "tool", "name": "...", "args": {{...}}}}  query vision without stepping '
                f'(tools: {tools_hint}; detect/get_scene_graph take "camera" plus "text" or "phrases")')
        lines += [
            f"Why you were called: {trigger}" + (f" ({str(detail)[:300]})" if detail else "") + ".",
            f"Steps used: {self.env_step} of {self.step_lim}. Turn {self.turns + 1} of {self.max_turns}.",
        ]
        lines += _volatile_state_lines(self.obs)
        if self.can_hand_back():
            lines.append('  {"control": "handback"}  return control to the program, which resumes from this state')
        if history:
            lines += ["Earlier turns:"] + [f"  {h}" for h in history[-8:]]
        return "\n".join(lines)

    def can_hand_back(self):
        return not self.no_program and handback_allowed(self.mode, self.undone)

    def _buffer_sft(self, user_parts, text, *, trigger, turn, outcome, control=None):
        if self.sft_writer is None:
            return
        self._sft_turns.append({
            "user_parts": user_parts, "assistant_text": text, "trigger": trigger,
            "turn": int(turn), "outcome": outcome, "control": control,
        })

    def flush_sft(self, *, benchmark=None, task=None, seed=None, split="train", tier="semi_online",
                  episode_status=None, episode_success=None):
        """Write buffered take-over turns to sft_writer with episode outcomes and clear the buffer."""
        if self.sft_writer is None or not self._sft_turns:
            self._sft_turns = []
            return 0
        turns, self._sft_turns = self._sft_turns, []
        src = "full_online" if self.no_program else "rescue"
        for item in turns:
            self.sft_writer.record_turn(
                src,
                system=self.system,
                user_parts=item["user_parts"],
                assistant_text=item["assistant_text"],
                split=split,
                metadata={
                    "benchmark": benchmark,
                    "task": task,
                    "seed": seed,
                    "tier": tier,
                    "mode": self.mode,
                    "trigger": item["trigger"],
                    "turn": item["turn"],
                    "control": item["control"],
                    "outcome": item["outcome"],
                    "episode_status": episode_status,
                    "episode_success": bool(episode_success) if episode_success is not None else None,
                    "model": getattr(self.vlm, "model", None),
                },
            )
        return len(turns)

    def take_over(self, trigger, detail, act, limit_reached=lambda: False):
        """Model turns until done / abort / handback, the step limit, or the turn or time budget runs out.
        Returns "handback", "rescue_done", "aborted", "step_limit" or "rescue_exhausted"."""
        if not (trigger_allowed(self.mode, trigger) or (self.no_program and trigger == ONLINE_TRIGGER)):
            raise RuntimeError(f"trigger {trigger!r} is not allowed in {self.mode}")
        self.triggers.append({"trigger": trigger, "env_step": self.env_step})
        self._rec("trigger", trigger=trigger, outcome=str(detail)[:300] if detail else None)
        history = []
        while True:
            if limit_reached():
                return "step_limit"
            if self.turns >= self.max_turns:
                self._rec("exhausted", trigger=trigger, outcome=f"turns: {self.turns} of {self.max_turns} used")
                return "rescue_exhausted"
            deadline = turn_deadline(self.budget_left, self.turn_s)
            if deadline is None:
                self._rec("exhausted", trigger=trigger, outcome=f"budget: {self.budget_left:.1f} s left")
                return "rescue_exhausted"
            prompt = self.turn_prompt(trigger, detail, history)
            turn_parts = [prompt, *self.images_of(self.obs)]
            t0 = self.clock()
            text = self._generate(turn_parts, deadline)
            seconds = max(0.0, self.clock() - t0)
            before, self.budget_left = self.budget_left, max(0.0, self.budget_left - seconds)
            self.turns += 1
            base = dict(trigger=trigger, turn=self.turns, turns_left=self.max_turns - self.turns,
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), seconds=round(seconds, 3),
                        deadline_s=deadline, budget_left_s=round(before, 3))
            if text is None:        # the model may still be answering: the episode's rescue ends here
                self._rec("turn", outcome=f"deadline: no reply within {deadline:.0f} s", **base)
                self._rec("exhausted", trigger=trigger, outcome=f"deadline: turn {self.turns} had no reply")
                return "rescue_exhausted"
            try:
                action = first_json_object(text)
            except ValueError as exc:
                rec_out = f"invalid: {exc}"
                self._rec("turn", outcome=rec_out, **base)
                self._buffer_sft(turn_parts, text, trigger=trigger, turn=self.turns, outcome=rec_out)
                history.append(f"turn {self.turns}: invalid reply ({exc})")
                continue
            control = action.get("control")
            if control == "handback":
                if not self.can_hand_back():
                    self._rec("turn", outcome="handback refused", **base)
                    self._buffer_sft(turn_parts, text, trigger=trigger, turn=self.turns,
                                     outcome="handback refused", control=control)
                    history.append(f"turn {self.turns}: handback is not available in this episode")
                    continue
                self._rec("turn", outcome="handback", **base)
                self._rec("handback", trigger=trigger)
                self._buffer_sft(turn_parts, text, trigger=trigger, turn=self.turns,
                                 outcome="handback", control=control)
                return "handback"
            if control == "abort":
                self._rec("turn", outcome="abort", **base)
                self._buffer_sft(turn_parts, text, trigger=trigger, turn=self.turns, outcome="abort", control=control)
                return "aborted"
            if control == "tool":
                tool_name = action.get("name")
                try:
                    tool_result = self._run_tool(action)
                except (ToolInputError, ProgramError, ValueError, KeyError, TypeError) as exc:
                    rec_out = f"invalid: tool {exc}"[:300]
                    self._rec("turn", outcome=rec_out, **base)
                    self._buffer_sft(turn_parts, text, trigger=trigger, turn=self.turns,
                                     outcome=rec_out, control=control)
                    history.append(f"turn {self.turns}: tool {tool_name!r} failed ({exc})")
                    continue
                summary = _compact_tool_result(tool_result)
                rec_out = f"tool: {tool_name}"
                self._rec("turn", outcome=rec_out, **base)
                self._buffer_sft(turn_parts, text, trigger=trigger, turn=self.turns, outcome=rec_out, control=control)
                history.append(f"turn {self.turns}: tool {tool_name} -> {summary}")
                continue
            try:
                outcome = act(action)
            except ProgramError as exc:
                rec_out = f"invalid: {exc}"[:300]
                self._rec("turn", outcome=rec_out, **base)
                self._buffer_sft(turn_parts, text, trigger=trigger, turn=self.turns, outcome=rec_out, control=control)
                history.append(f"turn {self.turns}: the action was refused ({exc})")
                continue
            rec_out = f"{control}: {outcome.get('status')}"
            self._rec("turn", outcome=rec_out, **base)
            self._buffer_sft(turn_parts, text, trigger=trigger, turn=self.turns, outcome=rec_out, control=control)
            if control == "done":
                return "rescue_done"
            history.append(f"turn {self.turns}: {json.dumps(action)[:160]} -> {outcome.get('status')}, "
                           f"{outcome_steps(outcome)} steps")

    def summary(self):
        return {"mode": self.mode, "turns": self.turns, "vlm_calls": self.vlm_calls, "triggers": self.triggers,
                "records": len(self.records), "problems": check_records(self.records, self.mode),
                "budget_left_s": round(self.budget_left, 3),
                "watchdog": None if self.wd is None else {"fired": self.wd.fired, "noprog_hits": self.wd.noprog_hits}}

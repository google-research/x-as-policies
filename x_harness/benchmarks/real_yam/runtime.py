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
"""The Real YAM episode: policy code on a prompt-driven robot, with the gates a real robot needs.

  The program   class Program with set_task(instruction, obs, vision), get_action(), update_step(outcome, obs,
                vision) and, for a task with masked phases, reveal_query(query). get_action returns exactly one of
                    {"control": "policy", "steps": 1..30, "subgoal": <one of obs["valid_prompts"]>, "note": str}
                    {"control": "hold",   "steps": 1..30, "note": str}
                    {"control": "done",   "note": str}        {"control": "abort", "note": str}
                The subgoal is the base policy's prompt, one to one (contract.py).
  Offline       the program alone; no model call of any kind at test time (checked: vlm_calls == 0).
  Semi-online   the program runs with no model call; the rescue rules (x_harness/harness/rescue.py) decide when a
                model gets bounded turns:
                  undone_only    one end-of-program completion question; "no" -> layer1_undone; program_error
                  full_watchdog  also the JointWatchdog (stagnation; the no-progress window) and the late question
                                 (no_progress / late_incomplete hand over only on an explicit "no"), predone_reject
                A turn returns policy(subgoal, steps) / hold / done / abort / handback (where the mode allows it);
                every event is a record, checked with rescue.check_records at the end of the episode.
  Masked phases (two_bin: observe, cover_check): the program gets instruction None, may only hold / done / abort,
                and the policy cannot run. The query reaches the program only through reveal_query(query), and only
                after the program reported the cover_check phase done (covers verified) inside its budget;
                otherwise the episode is refused with no policy inference.
  memory_removed  a control run: the program instance is replaced by a fresh one at the task's memory boundary
                (two_bin: when the query phase starts; bean_scoop: at the first request to move) and no request to
                move passes the gate; the result is always a refusal (exit status 2) and records who refused
                (refused_by: the program's abort, the gate, or "no_motion" when the episode ran out without a
                request to move) and that no inference was issued.
  Static audit  host(source, masked): x_harness.program.host.ProgramHost with contract.AUDIT_LIMITS: no file /
                network / process access, imports from a short allowlist, no dunder or private attribute access, a
                cap on numeric literals and on literal tables (a program cannot carry memorized coordinates);
                subgoals are checked against the server's prompts at run time.

Exit codes (EXIT): 0 the episode ran to its end, 1 error, 2 refused.
"""
import hashlib
import json
import math
import os
import time

from x_harness.core.errors import InfrastructureError, ProgramError
from x_harness.harness import rescue as R
from x_harness.program.host import ProgramHost

from . import contract as C
from . import env as E
from . import wire as W
from .tasks import TASKS
from .vision import VisionError

TIERS = ("offline", "semi_online")
YAM_RESCUE_MODES = ("undone_only", "full_watchdog")
# JointWatchdog thresholds (joint encoders in rad; grippers normalized to [0, 1]). Checked against training
# recordings of the two tasks: under a moving prompt the longest stretch with every joint inside STILL_RAD was
# about 70 steps, so stagnation at 150 steps does not fire on a recorded demonstration; the longest stay inside
# the NOPROG_RAD ball was under 70 steps against no-progress windows of 128 and 450 steps.
STILL_RAD = 0.01                # stagnation: no arm joint moved more than this ...
STILL_GRIP = 0.01               # ... nor any gripper changed more than this ...
STAGNATION_STEPS_YAM = 150      # ... over this many env steps of moving policy actions (5 s at 30 Hz)
NOPROG_RAD = 0.05               # no-progress: every joint stayed within this of its first reading ...
NOPROG_GRIP = 0.05              # ... and no gripper changed more than this over rescue.noprog_steps(step_lim)
RESCUE_TURN_STEPS = 150         # env steps one rescue turn may ask for (run as slices of at most 30)
NOTE_MAX = 500
CALL_DEADLINE_S = {"load": 10.0, "set_task": 30.0, "reveal_query": 30.0, "get_action": 2.0, "update_step": 30.0}
PREDONE_Q = ("The robot's program reports that the task is complete. Looking at the camera views, is the task "
             "complete (yes) or not (no)?")
EXIT = {"ok": 0, "error": 1, "refused": 2}


class VlmError(RuntimeError):
    """The model behind a Semi-online run could not be used."""


def host(source, masked=False, name="program.py"):
    """The audited ProgramHost of a Real YAM program (AuditError when the audit refuses it). masked: the task has
    masked phases, so the program must also define reveal_query(self, query)."""
    return ProgramHost(source, name=name, allowed_imports=C.ALLOWED_IMPORTS, limits=C.AUDIT_LIMITS,
                       deadlines=CALL_DEADLINE_S, methods=C.MASKED_METHODS if masked else None)


def host_from_file(path, masked=False):
    with open(path, encoding="utf-8") as f:
        return host(f.read(), masked=masked, name=os.path.basename(str(path)))


check_action = C.validate_action


# ---------------------------------------------------------------- watchdog
def yam_arms(obs):
    """{arm: (joints6, 0.0, 0.0, 1.0 + gripper)} for rescue.Watchdog: the constant "z" and a "jaw" in [1, 2]
    keep its Cartesian empty_jaw and drop detectors silent; stillness and no-progress are judged on the joints."""
    out = {}
    for arm in ("left", "right"):
        st = obs.get(arm) if isinstance(obs, dict) else None
        if not isinstance(st, dict):
            continue
        try:
            joints = tuple(float(v) for v in st["joints"])
            grip = float(st["gripper"])
        except (KeyError, TypeError, ValueError):
            continue
        if len(joints) == 6 and all(map(math.isfinite, joints)) and math.isfinite(grip):
            out[arm] = (joints, 0.0, 0.0, 1.0 + min(1.0, max(0.0, grip)))
    return out


class JointWatchdog(R.Watchdog):
    """rescue.Watchdog on the 14 YAM encoders: stagnation and the no-progress window in joint space (rad) plus
    the gripper readings. blocked_moves needs a "move" control (the YAM has none) and empty_jaw a Cartesian lift:
    neither can fire. observe() is fed one outcome per executed action; a passive policy action is fed as a hold."""

    def __init__(self, enabled=True, still_rad=STILL_RAD, still_grip=STILL_GRIP, noprog_rad=NOPROG_RAD,
                 noprog_grip=NOPROG_GRIP, still_steps=STAGNATION_STEPS_YAM):
        super().__init__(R.Thresholds(stagnation_steps=int(still_steps)), arms_of=yam_arms, enabled=enabled)
        self.still_rad, self.still_grip = float(still_rad), float(still_grip)
        self.noprog_rad, self.noprog_grip = float(noprog_rad), float(noprog_grip)

    def _still(self, window):
        states = [s for _, s in window if s]
        if len(states) < 2:
            return False
        for arm in states[0]:
            pts = [s[arm] for s in states if arm in s]
            for k in range(6):
                vals = [p[0][k] for p in pts]
                if max(vals) - min(vals) > self.still_rad:
                    return False
            jaws = [p[3] for p in pts]
            if max(jaws) - min(jaws) > self.still_grip:
                return False
        return True

    def _in_ball(self, window):
        states = [s for _, s in window if s]
        if len(states) < 2:
            return False
        for arm, first in states[0].items():
            pts = [s[arm] for s in states if arm in s]
            if any(max(abs(a - b) for a, b in zip(p[0], first[0])) > self.noprog_rad for p in pts):
                return False
            jaws = [p[3] for p in pts]
            if max(jaws) - min(jaws) > self.noprog_grip:
                return False
        return True


# ---------------------------------------------------------------- the model of the Semi-online tier
class NullVlm:
    """The offline tier's model: there is none. Any call is a bug."""
    calls = 0

    def ask(self, question, images, context=None):
        raise RuntimeError("offline tier: no model call is allowed")

    turn = ask


class ModelSupervisor:
    """The two things a rescue asks a model, over a client of x_harness.harness.vlm (or ScriptedVLM):
      ask(question, images, context) -> True / False / None      a yes / no question about the camera views
      turn(prompt, images, deadline_s) -> the reply text, or None when no reply came within the deadline
    Images are sent at every other pixel. A timeout is "no reply"; any other endpoint fault propagates as an
    InfrastructureError, so an outage is never recorded as the robot's failure."""

    def __init__(self, vlm, ask_timeout=90.0, stride=2):
        self.vlm, self.ask_timeout, self.stride = vlm, float(ask_timeout), int(stride)
        self.calls = 0
        self.seconds = []

    def _generate(self, text, images, timeout):
        self.calls += 1
        t0 = time.monotonic()
        parts = [text] + [im[::self.stride, ::self.stride].copy() for im in images]
        try:
            return self.vlm.generate(parts, system="You supervise a robot. Answer exactly in the format asked for.",
                                     timeout=timeout).text
        except InfrastructureError as exc:
            if getattr(exc, "code", None) == 408:
                return None
            raise
        finally:
            self.seconds.append(time.monotonic() - t0)

    def ask(self, question, images, context=None):
        return R.yes_no(self._generate(question + "\nAnswer yes or no.", images, self.ask_timeout))

    def turn(self, prompt, images, deadline_s):
        text = self._generate(prompt, images, float(deadline_s))
        return text if isinstance(text, str) and text.strip() else None


def parse_turn(text, valid_prompts, handback=True):
    """The action of a rescue turn's reply (the first JSON object in it), or ValueError:
    {"action": "policy", "subgoal": <prompt>, "steps": 1..RESCUE_TURN_STEPS} | {"action": "hold", "steps": ...} |
    {"action": "done"} | {"action": "abort"} | {"action": "handback"}."""
    obj = None
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
                break
            except ValueError:
                continue
    if not isinstance(obj, dict):
        raise ValueError("no JSON object in the reply")
    kind = obj.get("action")
    if kind not in ("policy", "hold", "done", "abort", "handback"):
        raise ValueError(f"action {kind!r}")
    out = {"action": kind}
    if kind in ("policy", "hold"):
        steps = obj.get("steps")
        if type(steps) is not int or not 1 <= steps <= RESCUE_TURN_STEPS:
            raise ValueError(f"steps must be an int in 1..{RESCUE_TURN_STEPS}")
        out["steps"] = steps
    if kind == "policy":
        subgoal = C.check_subgoal(obj.get("subgoal"))
        if subgoal is None or subgoal not in valid_prompts:
            raise ValueError(f"subgoal {subgoal!r} is not one of the policy server's prompts")
        out["subgoal"] = subgoal
    return out


# ---------------------------------------------------------------- episode
class Episode:
    """One episode of one task. run() -> the result dict (status, exit_code, counters, rescue and watchdog summaries).
    phase_enter(phase) is called when a phase starts (the live runner prompts the operator there, a replay seeks its
    window) and returns the query for the query phase. The caller owns the robot: it calls env.stop() afterwards."""

    def __init__(self, host, env, task, vision, tier="offline", rescue_mode=None, vlm=None, phase_enter=None,
                 memory_removed=False, recorder=None, rescue_dir=None, episode=0, seed=0, layout=0,
                 phase_budget=None, step_lim=None, watchdog=None, clock=time.monotonic, keep_trace=False):
        if task not in TASKS:
            raise ValueError(f"task must be one of {sorted(TASKS)}")
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}")
        self.name, self.task = task, TASKS[task]
        self.host, self.env, self.vision, self.tier = host, env, vision, tier
        self.mode = None
        if tier == "semi_online":
            self.mode = R.rescue_mode(rescue_mode)
            if self.mode not in YAM_RESCUE_MODES:
                raise R.Refused(f"rescue mode {self.mode!r} is not a Real YAM mode (one of {YAM_RESCUE_MODES})")
            if vlm is None:
                raise ValueError("the semi_online tier needs a model (a ModelSupervisor)")
        elif rescue_mode is not None:
            raise ValueError("the offline tier has no rescue mode")
        self.vlm = vlm if tier == "semi_online" else NullVlm()
        self.memory_removed = bool(memory_removed)
        self.rescue_on = tier == "semi_online" and not self.memory_removed
        self.watch = self.rescue_on and R.layer1_watch(self.mode)
        self.wd = (watchdog or JointWatchdog(enabled=True)) if self.watch else None
        self.phase_enter = phase_enter or (lambda phase: None)
        self.recorder, self.rescue_dir, self.clock = recorder, rescue_dir, clock
        self.episode, self.seed, self.layout = int(episode), int(seed), int(layout)
        self.budgets = dict(self.task["phase_budget"], **(phase_budget or {}))
        self.step_lim = int(step_lim if step_lim is not None else self.task["step_lim"])
        self.trace = [] if keep_trace else None
        self.lines, self.triggers = [], []
        self.turns, self.budget_left = 0, float(R.RESCUE_EPISODE_S)
        self.predone_n = self.undone = self.noprog_asked = 0
        self.late_asked = False
        self.phase, self.query, self.instruction = None, None, self.task["instruction"]
        self.total_steps = 0
        self.boundary_done = False
        self.refused_by = None
        self.last_obs = None

    # -- records
    def _trace(self, **fields):
        fields = dict(fields, phase=self.phase, total_steps=self.total_steps)
        if self.recorder is not None:
            self.recorder.trace(**fields)
        if self.trace is not None:
            self.trace.append(fields)

    def _event(self, event, **fields):
        if self.recorder is not None:
            self.recorder.event(event, **fields)

    def _rec(self, kind, **kw):
        rec = R.rescue_record(kind, self.mode, episode=self.episode, env_step=self.env.env_step,
                              step_lim=self.env.step_lim, time=round(time.time(), 3), **kw)
        self.lines.append(rec)
        if self.rescue_dir is not None:
            os.makedirs(self.rescue_dir, exist_ok=True)
            path = os.path.join(self.rescue_dir, f"rescue_{os.getpid()}_{self.episode:03d}.jsonl")
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        self._event("rescue_record", kind=kind, trigger=rec["trigger"], outcome=rec["outcome"], turn=rec["turn"])
        return rec

    def _images(self, obs):
        return [obs["images"][k] for k in ("head", "left_wrist", "right_wrist")]

    def _ask(self, question):
        obs = self.env.obs()
        context = {"task": self.name, "instruction": self._layer2_instruction(), "env_step": self.env.env_step,
                   "step_lim": self.env.step_lim}
        answer = self.vlm.ask(f"{self._layer2_instruction()}\n{question}", self._images(obs), context)
        return answer, {True: "yes", False: "no"}.get(answer, "none")

    def _layer2_instruction(self):
        if self.instruction is not None:
            return f"Task: {self.instruction}"
        return "Task: " + self.task["query_instruction"].format(query=self.query)

    # -- program calls
    def _call(self, name, *args):
        return self.host.call(name, *args)

    def _end(self, status, kind="ok", **kw):
        self.env.discard_queue(status)
        out = {"status": status, "kind": kind, "exit_code": EXIT[kind]}
        out.update(kw)
        return out

    # -- run
    def run(self):
        t0 = self.clock()
        try:
            result = self._run()
        except VisionError as exc:
            result = self._end("error", "error", reason=f"vision: {exc}")
        except W.PolicyGateClosed as exc:
            self.refused_by = self.refused_by or "gate"
            result = self._end("refused", "refused", reason=str(exc))
        return self._finish(result, self.clock() - t0)

    def _run(self):
        env, task = self.env, self.task
        self.host.reset_stats()
        try:
            self.host.new()
        except ProgramError as exc:             # Program() itself failed: nothing has run and nothing will
            return self._end("program_error", "error", reason=str(exc))
        first = True
        for phase in task["phases"]:
            self.phase = phase
            masked = phase in task["masked"]
            query = self.phase_enter(phase)
            env.phase_hint = phase if task["masked"] else None
            env.restart_steps(self.budgets[phase] if masked else self.step_lim)
            if not masked and task["masked"]:
                if not isinstance(query, str) or not query.strip():
                    return self._end("error", "error", reason="no query was given for the query phase")
                self.query = query.strip()
                if self.memory_removed and task["memory_boundary"] == phase:
                    try:
                        self._reset_memory()
                    except ProgramError as exc:
                        return self._end("program_error", "error", reason=str(exc))
                    first = True
            obs = self.last_obs = env.obs()
            self._event("phase", phase=phase, masked=masked, step_lim=env.step_lim)
            try:
                if first:
                    self._call("set_task", None if task["masked"] else self.instruction, obs, self.vision)
                    first = False
                else:
                    self._call("update_step", {"control": "phase", "status": "enter", "phase": phase,
                                               "env_step": env.env_step}, obs, self.vision)
                if not masked and task["masked"]:
                    self._call("reveal_query", self.query)
            except ProgramError as exc:
                if masked or not self.rescue_on:
                    return self._end("program_error", "error", reason=str(exc))
                done = self._program_error(exc)
                if done is not None:
                    return done
            if masked:
                done = self._masked_phase(phase)
                if done is not None:
                    return done
        return self._layer1()

    def _reset_memory(self):
        """memory_removed: a fresh program instance; whatever the old one observed is gone."""
        self.host.new()
        self.boundary_done = True
        self._event("memory_removed", phase=self.phase, env_step=self.env.env_step)

    def _masked_phase(self, phase):
        """Sensors only. The program holds (and watches) until it reports the phase done; None: go on."""
        env = self.env
        verified = False
        while env.env_step < env.step_lim and not getattr(env, "exhausted", False):
            try:
                action = check_action(self._call("get_action"), env.valid_prompts, policy_allowed=False)
            except ProgramError as exc:
                return self._end("program_error", "error", reason=f"{phase}: {exc}")
            if action["control"] == "abort":
                self.refused_by = "program"
                self._trace(layer=1, control="abort", note=action["note"], env_step=env.env_step)
                return self._end("refused", "refused", reason=f"abort in {phase}", note=action["note"])
            if action["control"] == "done":
                verified = True
                self._trace(layer=1, control="done", note=action["note"], env_step=env.env_step)
                break
            out = env.hold(min(action["steps"], env.step_lim - env.env_step))
            self._after(out, action, 1)
            if out["executed_steps"] == 0:
                break
            try:
                self.last_obs = env.obs()
                self._call("update_step", out, self.last_obs, self.vision)
            except ProgramError as exc:
                return self._end("program_error", "error", reason=f"{phase}: {exc}")
        self._event("phase_end", phase=phase, verified=verified, env_step=env.env_step)
        if phase in self.task["require_verified"] and not verified:
            self.refused_by = "cover_check"
            return self._end("refused", "refused", reason=f"{phase} was not verified: the query is not revealed")
        return None

    def _after(self, out, action, layer):
        self.total_steps += out["executed_steps"]
        self._trace(layer=layer, control=out["control"], subgoal=out.get("subgoal"), steps=out["requested_steps"],
                    executed=out["executed_steps"], status=out["status"], passive=bool(out.get("passive")),
                    note=action.get("note"), env_step=out["env_step"], chunks=out.get("chunks"))

    def _execute(self, action, layer):
        """One policy / hold action on the env -> (outcome, None) or (None, the result that ends the episode)."""
        env = self.env
        if action["control"] == "policy":
            moving = not (env.passive_policy == "hold" and E.is_passive(action["subgoal"], env.passive_prefixes))
            if self.memory_removed and moving:
                self.refused_by = "gate"
                return None, self._end("refused", "refused", reason="memory removed: the request to move "
                                       f"({action['subgoal']!r}) was refused before any inference")
            try:
                out = env.policy(action["subgoal"], action["steps"])
            except E.MotionRefused as exc:
                self.refused_by = "operator"
                return None, self._end("refused", "refused", reason=str(exc))
            except E.ChunkRejected as exc:
                return None, self._end("error", "error", reason=f"chunk rejected: {exc}")
        else:
            out = env.hold(action["steps"])
        self._after(out, action, layer)
        if out["status"] == "dry_run":
            return None, self._end("dry_run", reason="dry run: one validated chunk, no command sent")
        return out, None

    def _limit(self):
        return self.env.env_step >= self.env.step_lim or getattr(self.env, "exhausted", False)

    def _layer1(self):
        env = self.env
        while True:
            if self._limit():
                if self.rescue_on:
                    self._rec("layer1_end", outcome="step_limit")
                return self._end("step_limit")
            try:
                action = check_action(self._call("get_action"), env.valid_prompts)
            except ProgramError as exc:
                done = self._program_error(exc)
                if done is not None:
                    return done
                continue
            control = action["control"]
            if control == "abort":
                self.refused_by = "program"
                self._trace(layer=1, control="abort", note=action["note"], env_step=env.env_step)
                if self.rescue_on:
                    self._rec("layer1_end", outcome="abort")
                return self._end("refused", "refused", reason="program abort", note=action["note"])
            if control == "done":
                env.discard_queue("done")
                self._trace(layer=1, control="done", note=action["note"], env_step=env.env_step)
                done = self._layer1_done(action)
                if done is not None:
                    return done
                continue
            if (self.memory_removed and not self.boundary_done and self.task["memory_boundary"] == "first_motion"
                    and control == "policy" and not E.is_passive(action["subgoal"], env.passive_prefixes)):
                try:
                    self._reset_memory()        # the request is dropped; the fresh instance decides from here
                    self._call("set_task", self.instruction, env.obs(), self.vision)
                except ProgramError as exc:
                    return self._end("program_error", "error", reason=str(exc))
                continue
            out, end = self._execute(action, 1)
            if end is not None:
                return end
            obs = self.last_obs = env.obs()
            try:
                self._call("update_step", out, obs, self.vision)
            except ProgramError as exc:
                done = self._program_error(exc)
                if done is not None:
                    return done
                continue
            if self.watch:
                done = self._watch(out, obs)
                if done is not None:
                    return done

    def _watch(self, out, obs):
        """full_watchdog's checks after one outcome of the program; None: the program goes on."""
        env = self.env
        fire = self.wd.observe(dict(out, control="hold") if out.get("passive") else out, obs, env.step_lim)
        if fire is not None:
            return self._hand_over(fire)
        due = R.progress_due(env.env_step, env.step_lim, self.late_asked, self.wd.consume_noprog(),
                             self.noprog_asked)
        if due is None:
            return None
        if due == "late_incomplete":
            self.late_asked = True
        else:
            self.noprog_asked += 1
        answer, word = self._ask(R.VIABLE_Q)
        self._rec("progress_check", trigger=due, outcome=word)
        return self._hand_over(due) if R.progress_fires(due, answer) else None

    def _layer1_done(self, action):
        """The program said done. None: the program goes on (a rescue handed back)."""
        if not self.rescue_on:
            return self._end("done", note=action["note"])
        env = self.env
        self._rec("layer1_end", outcome="done")
        if self.mode == "full_watchdog":
            ask = R.predone_due(env.env_step, env.step_lim, self.predone_n)
        else:
            ask = self.predone_n < R.UNDONE_PREDONE_MAX
        word = None
        if ask:
            self.predone_n += 1
            answer, word = self._ask(PREDONE_Q)
            self._rec("predone_check", outcome=word)
            if answer is True:
                return self._end("done_verified", note=action["note"])
            if answer is False and self.mode == "full_watchdog":
                return self._hand_over("predone_reject")
        if self.mode == "undone_only" and word != "no":     # no answer: the done stands, unverified
            return self._end("done_unverified", note=action["note"])
        if R.undone_due(self.undone):
            self.undone += 1
            return self._hand_over("layer1_undone")
        return self._end("done_unverified", note=action["note"])

    def _program_error(self, exc):
        self._event("program_error", error=str(exc), env_step=self.env.env_step)
        self._trace(layer=1, control="error", note=str(exc)[:NOTE_MAX], env_step=self.env.env_step)
        if not self.rescue_on:
            return self._end("program_error", "error", reason=str(exc))
        return self._hand_over("program_error", str(exc))

    # -- the rescue
    def _hand_over(self, trigger, detail=None):
        """The rescue takes over on trigger. None: it handed control back to the program; else the episode's
        result."""
        if not R.trigger_allowed(self.mode, trigger):
            raise RuntimeError(f"trigger {trigger!r} is not allowed in {self.mode}")
        env = self.env
        env.pause("rescue")
        self.triggers.append({"trigger": trigger, "env_step": env.env_step})
        self._rec("trigger", trigger=trigger, outcome=detail[:300] if detail else None)
        history = []
        while True:
            if self._limit():
                return self._end("step_limit", layer=2)
            if self.turns >= R.MAX_RESCUE_TURNS:
                self._rec("exhausted", trigger=trigger, outcome=f"turns: {self.turns} of {R.MAX_RESCUE_TURNS} used")
                return self._end("rescue_exhausted", reason="turns")
            deadline = R.turn_deadline(self.budget_left)
            if deadline is None:
                self._rec("exhausted", trigger=trigger, outcome=f"budget: {self.budget_left:.1f} s left")
                return self._end("rescue_exhausted", reason="budget")
            obs = self.last_obs = env.obs()
            prompt = self._turn_prompt(trigger, detail, history)
            t0 = self.clock()
            text = self.vlm.turn(prompt, self._images(obs), deadline)
            seconds = max(0.0, self.clock() - t0)
            before, self.budget_left = self.budget_left, max(0.0, self.budget_left - seconds)
            self.turns += 1
            base = dict(trigger=trigger, turn=self.turns, turns_left=R.MAX_RESCUE_TURNS - self.turns,
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), seconds=round(seconds, 3),
                        deadline_s=deadline, budget_left_s=round(before, 3))
            if text is None:        # its chat may still be answering: the episode's rescue ends here
                self._rec("turn", outcome=f"deadline: no reply within {deadline:.0f} s", **base)
                self._rec("exhausted", trigger=trigger, outcome=f"deadline: turn {self.turns} had no reply")
                return self._end("rescue_exhausted", reason="deadline")
            try:
                act = parse_turn(text, env.valid_prompts)
            except ValueError as exc:
                self._rec("turn", outcome=f"invalid: {exc}"[:300], **base)
                history.append(f"turn {self.turns}: invalid reply ({exc})")
                continue
            kind = act["action"]
            if kind == "handback":
                if not R.handback_allowed(self.mode, self.undone):
                    self._rec("turn", outcome="handback refused", **base)
                    history.append(f"turn {self.turns}: handback is not available in this episode")
                    continue
                self._rec("turn", outcome="handback", **base)
                self._rec("handback", trigger=trigger)
                try:
                    self._call("update_step", {"control": "rescue", "status": "handback", "trigger": trigger,
                                               "turns": self.turns, "env_step": env.env_step}, env.obs(),
                               self.vision)
                except ProgramError as exc:
                    return self._program_error(exc)
                return None
            if kind in ("done", "abort"):
                self._rec("turn", outcome=kind, **base)
                if kind == "abort":
                    self.refused_by = "rescue"
                    return self._end("refused", "refused", reason="rescue abort", layer=2)
                return self._end("rescue_done", layer=2)
            executed = 0
            while executed < act["steps"] and not self._limit():
                step = dict(control=kind, steps=min(E.MAX_STEPS, act["steps"] - executed), note=f"rescue {trigger}")
                if kind == "policy":
                    step["subgoal"] = act["subgoal"]
                out, end = self._execute(step, 2)
                if end is not None:
                    self._rec("turn", subgoal=act.get("subgoal"), outcome=f"{kind}: ended ({end['status']})", **base)
                    return end
                executed += out["executed_steps"]
                if out["executed_steps"] == 0:
                    break
            self._rec("turn", subgoal=act.get("subgoal"), outcome=f"{kind}: {executed} steps", **base)
            history.append(f"turn {self.turns}: {kind} {act.get('subgoal') or ''} for {executed} steps")

    def _turn_prompt(self, trigger, detail, history):
        env = self.env
        can_hand_back = R.handback_allowed(self.mode, self.undone)
        lines = [
            "You supervise a bimanual YAM robot whose control program was stopped by a task-neutral watchdog. You see "
            "the head camera and both wrist cameras (pure RGB).",
            self._layer2_instruction(),
            f"Why you were called: {trigger}" + (f" ({detail[:300]})" if detail else "") + ".",
            f"Steps used: {env.env_step} of {env.step_lim}. Turn {self.turns + 1} of {R.MAX_RESCUE_TURNS}.",
            "The robot only understands these trained prompts (use one verbatim as the subgoal):",
            *[f"  - {p}" for p in env.valid_prompts],
            "Reply with one JSON object and nothing else:",
            f'  {{"action": "policy", "subgoal": "<prompt>", "steps": <1..{RESCUE_TURN_STEPS}>}}  run that prompt',
            f'  {{"action": "hold", "steps": <1..{RESCUE_TURN_STEPS}>}}  stand still and look again',
            '  {"action": "done"}  the task is complete      {"action": "abort"}  stop: the task cannot be finished',
        ]
        if can_hand_back:
            lines.append('  {"action": "handback"}  return control to the program, which resumes from this state')
        if history:
            lines += ["Earlier turns:"] + [f"  {h}" for h in history[-8:]]
        return "\n".join(lines)

    # -- result
    def _finish(self, result, seconds):
        env, policy = self.env, getattr(self.env, "policy_client", None)
        infer_calls = getattr(policy, "infer_calls", None)
        if self.memory_removed and result["kind"] == "ok":
            # the control never ends as a normal episode: nothing moved, and nothing may
            self.refused_by = "no_motion"
            result = dict(result, status="refused", kind="refused", exit_code=EXIT["refused"],
                          reason=f"memory removed: the episode ended ({result['status']}) without any motion",
                          status_before=result["status"])
        problems = []
        if self.lines:
            problems = R.check_records(self.lines, self.mode)
        vlm_calls = int(getattr(self.vlm, "calls", 0))
        if self.tier == "offline" and (vlm_calls or self.lines):
            problems.append(f"offline tier with {vlm_calls} model calls / {len(self.lines)} rescue records")
        if self.memory_removed and (infer_calls or env.chunks or env.policy_steps):
            problems.append(f"memory removed, but {infer_calls} inference calls / {env.policy_steps} policy steps")
        if problems:
            result = dict(result, status="integrity_error", kind="error", exit_code=EXIT["error"],
                          reason="; ".join(problems[:6]), status_before=result["status"])
        result.update(
            task=self.name, tier=self.tier, rescue_mode=self.mode, memory_removed=self.memory_removed,
            refused_by=self.refused_by, phase=self.phase, query=self.query, env_step=env.env_step,
            step_lim=env.step_lim, total_steps=self.total_steps, policy_steps=env.policy_steps,
            hold_steps=env.hold_steps, passive_steps=env.passive_steps, chunks=env.chunks,
            discarded_targets=env.discarded, policy_infer_calls=infer_calls, vlm_calls=vlm_calls,
            seconds=round(seconds, 3),
            rescue={"turns": self.turns, "triggers": self.triggers, "records": len(self.lines),
                    "problems": problems, "budget_left_s": round(self.budget_left, 3)},
            watchdog=None if self.wd is None else {"fired": self.wd.fired, "noprog_hits": self.wd.noprog_hits},
            program={"sha256": self.host.sha256, "instances": self.host.instances, "latency": self.host.latency()},
            vision=self.vision.stats() if hasattr(self.vision, "stats") else None)
        self._event("result", status=result["status"], exit_code=result["exit_code"])
        return result


def run_episode(host, env, task, vision, **kw):
    return Episode(host, env, task, vision, **kw).run()

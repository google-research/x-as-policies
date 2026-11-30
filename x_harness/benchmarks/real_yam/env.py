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
"""Environments of the Real YAM runtime.

  program_obs(...)   the observation policy code sees (RGB images and 14 encoders; no depth, no camera matrices, no
                     kinematics)
  YamLiveEnv         the robot: a BridgeRobot (or any module:factory adapter) plus the policy server
  YamReplayEnv       a recorded episode replayed deterministically (the frames are the recording's whatever the
                     program does; a policy server, when given, is asked on the recorded observations and its chunks are
                     compared with the recorded actions)
  RunRecorder        one run directory: RESULT.json, run.jsonl, trace.jsonl, chunk_*.npz

Both envs execute the two controls policy code may ask for: policy(prompt, steps) and hold(steps), steps 1..30 at
30 Hz. A policy reply is 30 targets; the targets not yet executed stay queued while the prompt stays the same and are
discarded at once when the prompt changes, on a hold, and at done / abort (discard_queue). Each control returns an
outcome dict: control, status ("done" | "short" | "dry_run"), requested_steps, executed_steps, subgoal, env_step,
frames (head images, one per executed step when the env has them), frame_steps, states, chunks, infer_seconds.
A passive prompt (the task's passive_prefixes: trained "wait ..." prompts during which the robot stands still) is by
default executed as a hold: no inference, no command; the outcome keeps control "policy", the prompt as its subgoal
and passive True (passive_policy "infer" sends it to the server like any other prompt).
Nothing here decides anything about a task: no thresholds on pixels, no prompt choice.

Safety, live env: motion is off by default (a dry run reads sensors, asks the server once, validates and records the
reply, and sends nothing); every reply is validated as a whole before its first target is sent; targets are paced
at 30 Hz; the operator's confirmation gate runs before the first command; stop() always asks the robot to hold.
"""
import json
import time
from pathlib import Path

import numpy as np

from . import wire as W

MAX_STEPS = 30


class MotionRefused(RuntimeError):
    """The operator did not confirm motion."""


class ChunkRejected(ValueError):
    """A policy reply failed validation; no part of it was sent."""


def readonly(array):
    """A read-only view: a program cannot write into the env's (or a recording's) arrays."""
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


def program_obs(raw, env_step, step_lim, valid_prompts, phase_hint=None):
    state = W.numeric(raw["state"], (W.DIM,), "state")
    return {
        "images": {"head": readonly(raw["top"]), "left_wrist": readonly(raw["left_wrist"]),
                   "right_wrist": readonly(raw["right_wrist"])},
        "state": state.copy(),
        "left": {"joints": state[0:6].copy(), "gripper": float(state[6])},
        "right": {"joints": state[7:13].copy(), "gripper": float(state[13])},
        "env_step": int(env_step), "step_lim": int(step_lim), "valid_prompts": list(valid_prompts),
        "phase_hint": phase_hint,
    }


def is_passive(prompt, prefixes):
    return isinstance(prompt, str) and prompt.startswith(tuple(prefixes))


class RunRecorder:
    """One run directory, created new (never written into an existing one)."""

    def __init__(self, directory, echo=None, trace_echo=None):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=False)
        self._run = (self.dir / "run.jsonl").open("x")
        self._trace = (self.dir / "trace.jsonl").open("x")
        self.echo, self.trace_echo = echo, trace_echo       # echo(event line), trace_echo(trace fields): display only
        self.chunks = 0

    @staticmethod
    def _plain(value):
        if isinstance(value, dict):
            return {str(k): RunRecorder._plain(v) for k, v in value.items() if k not in ("frames", "images")}
        if isinstance(value, (list, tuple)):
            return [RunRecorder._plain(v) for v in value]
        if isinstance(value, np.ndarray):
            return value.tolist() if value.size <= 64 else {"array": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    def event(self, event, **fields):
        line = json.dumps(dict(event=event, time=round(time.time(), 3), **self._plain(fields)))
        self._run.write(line + "\n")
        self._run.flush()
        if self.echo is not None:
            self.echo(line)

    def trace(self, **fields):
        self._trace.write(json.dumps(self._plain(fields)) + "\n")
        self._trace.flush()
        if self.trace_echo is not None:
            self.trace_echo(fields)

    def chunk(self, raw, prompt, actions, executed_targets, infer_seconds, max_delta=None, env_step=None, extra=None):
        """chunk_NNNN.npz: the exact observation, prompt, the whole predicted reply, the targets selected for
        execution, max |target - state| and timing."""
        arrays = dict(state=np.asarray(raw["state"], np.float32), prompt=np.array(prompt),
                      actions=np.asarray(actions, np.float32),
                      executed_targets=np.asarray(executed_targets, np.float32),
                      infer_seconds=np.float64(infer_seconds),
                      max_delta=np.float64(np.nan if max_delta is None else max_delta),
                      env_step=np.int64(-1 if env_step is None else env_step))
        for src, dst in W.CAMERAS:
            arrays[dst] = np.ascontiguousarray(np.asarray(raw[src]).transpose(2, 0, 1))
        arrays.update(extra or {})
        path = self.dir / f"chunk_{self.chunks:04d}.npz"
        np.savez_compressed(path, **arrays)
        self.chunks += 1
        return path

    def result(self, result):
        (self.dir / "RESULT.json").write_text(json.dumps(self._plain(result), indent=2, allow_nan=False) + "\n")

    def close(self):
        for f in (self._run, self._trace):
            if not f.closed:
                f.close()


class _Env:
    live = False

    def __init__(self, valid_prompts, step_lim, recorder=None, execute=W.EXECUTE, passive_prefixes=(),
                 passive_policy="hold", policy_frames=False):
        if type(step_lim) is not int or step_lim < 1 or type(execute) is not int or not 1 <= execute <= W.HORIZON:
            raise ValueError("step_lim must be positive; execute must be 1..30")
        if passive_policy not in ("hold", "infer"):
            raise ValueError("passive_policy must be 'hold' or 'infer'")
        self.valid_prompts, self.step_lim, self.execute = list(valid_prompts), step_lim, execute
        self.passive_prefixes, self.passive_policy = tuple(passive_prefixes), passive_policy
        self.policy_frames = bool(policy_frames)
        self.recorder = recorder
        self.env_step = 0
        self.phase_hint = None
        self.policy_steps = self.hold_steps = self.passive_steps = self.chunks = self.discarded = 0
        self.infer_seconds = []
        self._queue, self._queue_prompt = [], None

    def _check(self, steps, prompt=None):
        if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
            raise ValueError(f"steps must be 1..{MAX_STEPS}")
        if prompt is not None and prompt not in self.valid_prompts:
            raise ValueError(f"prompt {prompt!r} is not one of the server's prompts")

    def discard_queue(self, why):
        """Drop the queued targets of the last reply (prompt change, hold, done, abort)."""
        n = len(self._queue)
        if n:
            self.discarded += n
            if self.recorder is not None:
                self.recorder.event("discard_queue", why=why, dropped=n, prompt=self._queue_prompt,
                                    env_step=self.env_step)
        self._queue, self._queue_prompt = [], None
        return n

    def obs(self):
        return program_obs(self.raw(), self.env_step, self.step_lim, self.valid_prompts, self.phase_hint)

    def policy(self, prompt, steps):
        self._check(steps, prompt)
        if self.passive_policy == "hold" and is_passive(prompt, self.passive_prefixes):
            self.discard_queue("passive_prompt")
            out = self._hold(steps, prompt)
            out.update(control="policy", subgoal=prompt, passive=True, chunks=0, infer_seconds=[])
            self.passive_steps += out["executed_steps"]
            return out
        if prompt != self._queue_prompt:
            self.discard_queue("prompt_change")
        out = self._policy(prompt, steps)
        self.policy_steps += out["executed_steps"]
        return out

    def hold(self, steps):
        self._check(steps)
        self.discard_queue("hold")
        out = self._hold(steps, None)
        self.hold_steps += out["executed_steps"]
        return out

    def restart_steps(self, step_lim):
        """A new phase: env_step restarts at 0 with the phase's own step budget."""
        if type(step_lim) is not int or step_lim < 1:
            raise ValueError("step_lim must be a positive int")
        self.discard_queue("phase")
        self.env_step, self.step_lim = 0, step_lim

    def pause(self, why="pause"):
        """Stand still while something slow happens (a rescue model turn): drop the queue; the live env also asks
        the bridge to hold the measured pose."""
        self.discard_queue(why)

    def _outcome(self, control, status, requested, executed, **kw):
        out = {"control": control, "status": status, "requested_steps": requested, "executed_steps": executed,
               "env_step": self.env_step}
        out.update(kw)
        return out


class YamLiveEnv(_Env):
    """policy / hold on the robot. motion False (the default) is the dry run: a policy action reads the sensors,
    asks the server, validates and records the reply and sends nothing. motion_gate(prompt) is called once, before
    the first command of the run; it raises MotionRefused unless the operator confirms."""
    live = True

    def __init__(self, robot, policy, valid_prompts, step_lim, motion=False, execute=W.EXECUTE, recorder=None,
                 motion_gate=None, clock=time.monotonic, sleep=time.sleep, **env):
        super().__init__(valid_prompts, step_lim, recorder, execute, **env)
        self.robot, self.policy_client, self.motion, self.motion_gate = robot, policy, bool(motion), motion_gate
        self.clock, self.sleep = clock, sleep
        self.lower, self.upper = W.check_limits(robot.lower, robot.upper)
        self.max_delta = float(getattr(robot, "max_delta", W.MAX_DELTA))
        self.confirmed = motion_gate is None
        self.sent = 0
        self._last_send = None
        self._raw = None            # a full observation not yet followed by a command or a hold step

    def raw(self):
        self._raw = W.check_raw_obs(self.robot.get_obs())
        return self._raw

    def _fresh_raw(self):
        raw, self._raw = self._raw, None
        return raw if raw is not None else W.check_raw_obs(self.robot.get_obs())

    def _pace(self):
        if self._last_send is not None:
            self.sleep(max(0.0, self._last_send + 1.0 / W.HZ - self.clock()))
        self._last_send = self.clock()

    def _top(self):
        top = getattr(self.robot, "get_top", None)
        return top() if callable(top) else W.check_raw_obs(self.robot.get_obs())

    def _policy(self, prompt, steps):
        executed, chunks, secs, deltas, states, frames, frame_steps = 0, 0, [], [], [], [], []
        while executed < steps:
            seen = None
            if not self._queue:
                raw = seen = self._fresh_raw()
                request = W.pack_observation(raw, prompt, self.valid_prompts)
                t0 = self.clock()
                reply = self.policy_client.infer(request)
                dt = self.clock() - t0
                try:
                    if not isinstance(reply, dict) or "actions" not in reply:
                        raise ValueError("policy reply has no actions")
                    targets = W.check_chunk(reply["actions"], raw["state"], self.lower, self.upper, self.max_delta,
                                            self.execute)
                    for a in targets:      # the adapter checks its own limits; nothing is sent here
                        if self.robot.validate_action(a.copy()) is not True:
                            raise ValueError("robot adapter rejected a target")
                except ValueError as exc:
                    if self.recorder is not None:
                        self.recorder.event("chunk_rejected", prompt=prompt, error=str(exc), env_step=self.env_step)
                    raise ChunkRejected(str(exc)) from exc
                first = float(np.max(np.abs(targets[0] - raw["state"])))
                self.chunks += 1
                chunks += 1
                secs.append(dt)
                self.infer_seconds.append(dt)
                if self.recorder is not None:
                    self.recorder.chunk(raw, prompt, W.check_actions(reply["actions"]), targets, dt, first,
                                        self.env_step)
                    self.recorder.event("chunk", prompt=prompt, motion=self.motion, infer_seconds=dt,
                                        selected=len(targets), first_target_delta=first, env_step=self.env_step)
                if not self.motion:
                    return self._outcome("policy", "dry_run", steps, executed, subgoal=prompt, chunks=chunks,
                                         infer_seconds=secs, frames=frames, frame_steps=frame_steps, states=states)
                self._queue, self._queue_prompt = [a for a in targets], prompt
            if not self.confirmed:
                self.motion_gate(prompt)        # raises MotionRefused
                self.confirmed = True
            target = self._queue.pop(0)
            self._pace()
            self._raw = None
            if self.policy_frames:      # the head frame and encoders this target is sent at (as a replay shows them)
                seen = seen if seen is not None else self._top()
                frames.append(W.check_image(seen["top"], "top"))
                states.append(W.numeric(seen["state"], (W.DIM,), "state"))
                frame_steps.append(self.env_step)
            reply = self.robot.send_action(target.copy())
            if isinstance(reply, dict) and "max_delta" in reply:
                deltas.append(float(reply["max_delta"]))
            self.sent += 1
            self.env_step += 1
            executed += 1
        return self._outcome("policy", "done", steps, executed, subgoal=prompt, chunks=chunks, infer_seconds=secs,
                             frames=frames, frame_steps=frame_steps, states=states,
                             max_delta=max(deltas) if deltas else None)

    def _robot_hold(self):
        """Ask the bridge to hold the measured pose (only in a run that may move; a dry run sends nothing at all:
        the bridge's own watchdog holds after 1 s without commands)."""
        hold = getattr(self.robot, "hold", None)
        if self.motion and self.sent and callable(hold):
            hold()

    def _hold(self, steps, label):
        """Hold the measured pose for steps camera frames (30 Hz at most): one head frame and state per step."""
        self._robot_hold()
        frames, frame_steps, states = [], [], []
        for _ in range(steps):
            self._pace()
            self._raw = None
            raw = self._top()
            frames.append(W.check_image(raw["top"], "top"))
            states.append(W.numeric(raw["state"], (W.DIM,), "state"))
            frame_steps.append(self.env_step)
            self.env_step += 1
        return self._outcome("hold", "done", steps, steps, frames=frames, frame_steps=frame_steps, states=states)

    def pause(self, why="pause"):
        self.discard_queue(why)
        self._robot_hold()

    def stop(self):
        self.discard_queue("stop")
        self.robot.stop()


class YamReplayEnv(_Env):
    """A recorded episode as the world. episode: len(episode) frames; episode.frame(t) -> {top, left_wrist,
    right_wrist, state}; episode.head(t) -> the top image; episode.actions -> float32 (T, 14) recorded targets or None.
    The window [start, stop) is what the env may show (seek moves it); env_step counts steps executed in this run.
    labels[t] is the prompt the program had active at recorded frame t (None: hold, or never reached)."""

    def __init__(self, episode, valid_prompts, policy=None, step_lim=None, recorder=None, execute=W.EXECUTE,
                 start=0, stop=None, lag=None, **env):
        n = len(episode)
        if n < 1:
            raise ValueError("empty episode")
        super().__init__(valid_prompts, int(step_lim) if step_lim is not None else n, recorder, execute, **env)
        self.episode, self.policy_client = episode, policy
        self.labels = [None] * n
        self.controls = [None] * n
        self.lag, self.lagged, self._active = lag, 0, None
        self.mae, self.hold_mae = [], []
        self.seek(start, n if stop is None else stop)

    def seek(self, start, stop=None):
        n = len(self.episode)
        stop = n if stop is None else stop
        if not 0 <= start <= stop <= n:
            raise ValueError(f"window [{start}, {stop}) outside the episode's {n} frames")
        self.discard_queue("seek")
        self.t, self.end = int(start), int(stop)

    @property
    def exhausted(self):
        return self.t >= self.end

    def raw(self):
        return W.check_raw_obs(self.episode.frame(min(self.t, len(self.episode) - 1)), lab_shape=False)

    def _skip_lag(self):
        """lag() -> the frames that passed while the program waited for a slow tool since the last action. They are
        never shown, do not count as steps, and keep the prompt that was active (controls[t] == "lag")."""
        n = 0 if self.lag is None else max(0, min(int(self.lag()), self.end - self.t))
        for t in range(self.t, self.t + n):
            self.labels[t], self.controls[t] = self._active, "lag"
        self.t += n
        self.lagged += n

    def _advance(self, steps, control, label):
        self._active = label
        n = min(steps, self.end - self.t)
        frames = [readonly(self.episode.head(t)) for t in range(self.t, self.t + n)]
        states = [W.numeric(self.episode.state(t), (W.DIM,), "state") for t in range(self.t, self.t + n)]
        frame_steps = list(range(self.env_step, self.env_step + n))
        for t in range(self.t, self.t + n):
            self.labels[t], self.controls[t] = label, control
        self.t += n
        self.env_step += n
        return n, frames, frame_steps, states

    def _policy(self, prompt, steps):
        self._skip_lag()
        want = min(steps, self.end - self.t)
        chunks, secs, done = 0, [], 0
        while done < want:                      # the same reply bookkeeping as the live env
            if not self._queue:
                if self.policy_client is not None:
                    t = self.t + done
                    raw = W.check_raw_obs(self.episode.frame(t), lab_shape=False)
                    t0 = time.monotonic()
                    reply = self.policy_client.infer(W.pack_observation(raw, prompt, self.valid_prompts))
                    dt = time.monotonic() - t0
                    try:
                        if not isinstance(reply, dict) or "actions" not in reply:
                            raise ValueError("policy reply has no actions")
                        pred = W.check_actions(reply["actions"])
                    except ValueError as exc:
                        raise ChunkRejected(str(exc)) from exc
                    secs.append(dt)
                    self.infer_seconds.append(dt)
                    extra = {}
                    rec = self.episode.actions
                    if rec is not None:
                        k = min(W.HORIZON, len(rec) - t)
                        ref = np.asarray(rec[t:t + k], np.float32)
                        extra = {"recorded_actions": ref,
                                 "action_mae": np.float64(np.abs(pred[:k] - ref).mean()),
                                 "hold_mae": np.float64(np.abs(raw["state"][None] - ref).mean())}
                        self.mae.append(float(extra["action_mae"]))
                        self.hold_mae.append(float(extra["hold_mae"]))
                    if self.recorder is not None:
                        self.recorder.chunk(raw, prompt, pred, pred[:self.execute], dt, None, self.env_step + done,
                                            extra)
                        self.recorder.event("chunk", prompt=prompt, motion=False, infer_seconds=dt, frame=t,
                                            action_mae=extra.get("action_mae"), hold_mae=extra.get("hold_mae"))
                self.chunks += 1
                chunks += 1
                self._queue, self._queue_prompt = [None] * self.execute, prompt
            take = min(len(self._queue), want - done)
            del self._queue[:take]
            done += take
        n, frames, frame_steps, states = self._advance(want, "policy", prompt)
        if not self.policy_frames:      # what the live env of this task returns for a moving policy action
            frames, frame_steps, states = [], [], []
        return self._outcome("policy", "done" if n == steps else "short", steps, n, subgoal=prompt, chunks=chunks,
                             infer_seconds=secs, frames=frames, frame_steps=frame_steps, states=states)

    def _hold(self, steps, label):
        self._skip_lag()
        n, frames, frame_steps, states = self._advance(steps, "hold" if label is None else "policy", label)
        return self._outcome("hold", "done" if n == steps else "short", steps, n, frames=frames,
                             frame_steps=frame_steps, states=states)

    def stop(self):
        self.discard_queue("stop")


class ArrayEpisode:
    """An episode held in memory (tests, .npz replays): top / left_wrist / right_wrist uint8 (T, H, W, 3), state and
    actions float32 (T, 14), subtask: the recorded prompt of each frame (optional)."""

    def __init__(self, top, left_wrist, right_wrist, state, actions=None, subtask=None, meta=None):
        self.top, self.left_wrist, self.right_wrist = top, left_wrist, right_wrist
        self.states = np.asarray(state, np.float32)
        self.actions = None if actions is None else np.asarray(actions, np.float32)
        self.subtask = None if subtask is None else [str(s) for s in subtask]
        self.meta = dict(meta or {})
        n = len(self.states)
        if not (len(top) == len(left_wrist) == len(right_wrist) == n) or self.states.shape != (n, W.DIM):
            raise ValueError("episode arrays must share their length; state must be (T, 14)")

    def __len__(self):
        return len(self.states)

    def head(self, t):
        return np.asarray(self.top[t])

    def state(self, t):
        return self.states[t]

    def frame(self, t):
        return {"top": np.asarray(self.top[t]), "left_wrist": np.asarray(self.left_wrist[t]),
                "right_wrist": np.asarray(self.right_wrist[t]), "state": self.states[t]}

    @classmethod
    def load_npz(cls, path):
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            meta = {k[5:]: json.loads(z[k].item()) for k in keys if k.startswith("meta_")}     # JSON text
            return cls(z["top"], z["left_wrist"], z["right_wrist"], z["state"],
                       z["actions"] if "actions" in keys else None,
                       z["subtask"] if "subtask" in keys else None, meta)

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
"""Real YAM runner: one episode of one task, on the robot or on a recorded episode.

Live (your hardware bridge on tcp://127.0.0.1:6001 and your policy server on localhost:8000 running):

    python -m x_harness.benchmarks.real_yam.run --task two_bin --program p.py --profile two_bin.json   # dry run
    ... --execute-motion                    # asks the operator to type OPEN before the first command
    ... --task bean_scoop --execute-motion  # asks for START before the episode
    ... --memory-removed                    # control run: must refuse; exit status 2

Without --execute-motion nothing is commanded: sensors are read, the policy is asked once, its 30 x 14 reply is
validated and recorded, and the run ends. --memory-removed opens no policy connection at all and exits with status 2.
two_bin trial protocol: the operator shows the bin contents (Enter), covers both bins (Enter), and types the object
to retrieve only after the program has verified the covers; the query is never a command-line argument in a live
run.

Replay (no robot; a recording as .npz, see env.ArrayEpisode.load_npz):

    ... --task bean_scoop --program p.py --profile bean_scoop.json --replay episode.npz --no-policy
    ... --task two_bin    --program p.py --profile two_bin.json    --replay episode.npz --host gpu-node --port 8000

--profile names the server profile (profiles.py): the run refuses a policy server whose metadata differs.
Exit status: 0 the episode ran to its end (done, step limit, dry run); 2 refused (program abort, covers not verified,
operator did not confirm, memory removed); 1 error. The run directory (default runs/<task>_<timestamp>/) holds
RESULT.json, run.jsonl, trace.jsonl, chunk_*.npz and, in the semi_online tier, rescue/*.jsonl. The robot is
always told to hold in `finally`, also on Ctrl-C.

While a run goes on, one "[yam] ..." line is printed for READY, each phase, each new prompt and the program's last
word (--quiet: none); the last line printed is always the result as one JSON object.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from x_harness.core.errors import InfrastructureError
from x_harness.program.host import AuditError

from . import env as E
from . import profiles as P
from . import runtime as RT
from . import vision as V
from . import wire as W
from .tasks import TASKS


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--program", required=True, help="the policy code (program.py)")
    p.add_argument("--profile", help="the server profile (JSON, see profiles.py): the policy server must match it")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--adapter", default=W.DEFAULT_ADAPTER,
                   help="module:factory of the robot (default: the localhost bridge client)")
    p.add_argument("--execute-motion", action="store_true", help="send targets to the robot (default: dry run)")
    p.add_argument("--memory-removed", action="store_true",
                   help="control run: the program's memory is removed; must refuse with 0 policy inferences")
    p.add_argument("--replay", help="a recorded episode (.npz) instead of the robot")
    p.add_argument("--no-policy", action="store_true", help="replay without a policy server")
    p.add_argument("--query", help="replay only: the two_bin query (default: the recording's)")
    p.add_argument("--tier", default="offline", choices=RT.TIERS)
    p.add_argument("--rescue-mode", choices=RT.YAM_RESCUE_MODES, help="semi_online: the rescue mode")
    p.add_argument("--vlm-model", help="semi_online: the model id (x_harness/harness/vlm.py)")
    p.add_argument("--vlm-provider", default="auto", help="semi_online: openai, local, anthropic, gemini or vertex")
    p.add_argument("--vlm-effort", help="semi_online: reasoning/thinking effort (low, medium, high)")
    p.add_argument("--vision-mode", default="cpu", choices=V.MODES,
                   help="cpu: NumPy primitives only; server: also the perception server's detect and track")
    p.add_argument("--perception-url", help="vision mode server: the perception server (default: localhost)")
    p.add_argument("--steps", type=int, help="step budget of the task phase (default: the task's)")
    p.add_argument("--execute", type=int, default=W.EXECUTE, help="targets executed per 30-step reply (1..30)")
    p.add_argument("--passive-policy", choices=("hold", "infer"),
                   help="a 'wait' / 'light' prompt holds without inference (default) or is sent to the server")
    p.add_argument("--any-server", action="store_true",
                   help="check only the common wire contract, not a profile (never with --execute-motion)")
    p.add_argument("--out", "--record-dir", dest="out", help="run directory (must not exist)")
    p.add_argument("--quiet", action="store_true", help="print the result line only")
    args = p.parse_args(argv)
    if args.replay and args.execute_motion:
        p.error("--execute-motion is for the robot, not for --replay")
    if args.no_policy and not (args.replay or args.memory_removed):
        p.error("--no-policy needs --replay")
    if args.query and not args.replay:
        p.error("--query is for --replay; in a live run the operator types it after the covers are verified")
    if args.tier == "semi_online" and not (args.vlm_model and args.rescue_mode):
        p.error("--tier semi_online needs --rescue-mode and --vlm-model")
    if args.tier == "offline" and (args.vlm_model or args.rescue_mode):
        p.error("--rescue-mode / --vlm-model are for --tier semi_online")
    if not args.profile and not args.any_server:
        p.error("--profile is needed: the server profile this program was written for (or --any-server)")
    if args.any_server and (args.execute_motion or args.no_policy or args.memory_removed):
        p.error("--any-server is for dry runs and replays against a live server; motion needs --profile, and "
                "--no-policy / --memory-removed take their prompts from the profile")
    if args.memory_removed and args.tier != "offline":
        p.error("--memory-removed runs in the offline tier")
    if args.steps is not None and args.steps < 1:
        p.error("--steps must be positive")
    if not 1 <= args.execute <= W.HORIZON:
        p.error("--execute must be 1..30")
    return args


def load_episode(path):
    path = Path(path)
    if path.suffix == ".npz":
        return E.ArrayEpisode.load_npz(path)
    raise ValueError("--replay takes an .npz episode (env.ArrayEpisode.load_npz)")


class OperatorEcho:
    """What the operator sees while a run goes on: READY, the phases, each new prompt, a rejected reply, the
    program's last word. Display only; every line repeats a record of run.jsonl or trace.jsonl."""

    def __init__(self, out):
        self.out, self.prompt = out, None

    def event(self, line):
        e = json.loads(line)
        kind = e.get("event")
        if kind == "start":
            mode = "replay" if not e.get("live") else "MOTION" if e.get("motion") else "dry run, no command is sent"
            self.out(f"[yam] READY: {e.get('task')}, {mode}, tier {e.get('tier')}, vision {e.get('vision_mode')}"
                     + (", memory removed" if e.get("memory_removed") else ""))
        elif kind == "phase":
            self.out(f"[yam] phase {e.get('phase')}" + (" (sensors only)" if e.get("masked") else ""))
        elif kind == "phase_end":
            self.out(f"[yam] phase {e.get('phase')}: {'verified' if e.get('verified') else 'not verified'}")
        elif kind == "memory_removed":
            self.out("[yam] memory removed: the program starts again with nothing observed")
        elif kind == "chunk_rejected":
            self.out(f"[yam] policy reply rejected, nothing sent: {e.get('error')}")
        elif kind == "unpinned_warning":
            keys = ", ".join(e.get("keys") or ())
            self.out(f"[yam] WARNING: profile does not pin {keys}" + (" (--execute-motion)" if e.get("motion") else ""))

    def trace(self, rec):
        prompt = rec.get("subgoal")
        if prompt and prompt != self.prompt:
            self.prompt = prompt
            self.out(f"[yam] step {rec.get('env_step')}: prompt {prompt!r}"
                     + (" (hold, no inference)" if rec.get("passive") else ""))
        if rec.get("control") in ("done", "abort", "error"):
            who = "program" if rec.get("layer") == 1 else "rescue"
            self.out(f"[yam] {who} {rec['control']}: {rec.get('note')}")


def say(text):
    print(text, flush=True)


def main(argv=None, input_fn=input, out=say, connect=None, make_vlm=None):
    """Run one episode; returns the exit status. input_fn / out: the operator's keyboard and screen; connect(host,
    port) -> a policy client (default: wire.PolicyClient); make_vlm(provider, model) -> a model client (default:
    x_harness.harness.vlm.make_vlm). The last three exist for tests."""
    args = parse_args(argv)
    task = TASKS[args.task]
    live = not args.replay
    run_dir = Path(args.out) if args.out else Path("runs") / f"{args.task}_{time.strftime('%Y%m%d_%H%M%S')}"
    try:                    # the static audit and the profile come before anything else: no connection is opened
        host = RT.host_from_file(args.program, masked=bool(task["masked"]))
        profile = None
        if args.profile:
            profile = P.load_profile(args.profile)
            if profile["task"] != args.task:
                raise ValueError(f"profile {args.profile} is for task {profile['task']!r}, not {args.task!r}")
        echo = None if args.quiet else OperatorEcho(out)
        recorder = E.RunRecorder(run_dir, echo=echo and echo.event,      # a new directory; an existing one is
                                 trace_echo=echo and echo.trace)         # never written into
    except (AuditError, OSError, UnicodeDecodeError, ValueError) as exc:
        out(json.dumps({"status": "error", "exit_code": RT.EXIT["error"],
                        "reason": f"refused to start: {type(exc).__name__}: {exc}"}))
        return RT.EXIT["error"]
    policy = robot = env = None
    result = {"status": "error", "kind": "error", "exit_code": RT.EXIT["error"], "reason": "did not start"}
    settings = {"args": {k: v for k, v in vars(args).items()}, "live": live, "motion": bool(args.execute_motion),
                "program_sha256": host.sha256, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        # the policy: none at all for the memory-removed control and for --no-policy
        pinned = profile["metadata"] if profile else None
        if args.memory_removed or args.no_policy:
            policy = W.ClosedPolicy(pinned, reason="--memory-removed" if args.memory_removed else "--no-policy")
        else:
            policy = (connect or W.PolicyClient)(args.host, args.port)
        metadata = policy.get_server_metadata()
        prompts = W.check_metadata(metadata, pinned)        # the identity pin: a server that differs is refused
        settings["server"] = {k: metadata.get(k) for k in sorted(pinned or {}) if k != "prompts"}
        settings["unpinned"] = P.unpinned(profile) if profile else list(P.RECOMMENDED)
        if settings["unpinned"] and (args.execute_motion or live):
            recorder.event("unpinned_warning", keys=list(settings["unpinned"]), motion=bool(args.execute_motion))
        vision = V.YamVision(args.vision_mode, args.perception_url)
        vlm = None
        if args.tier == "semi_online":
            if make_vlm is None:
                from x_harness.harness.vlm import make_vlm
            client = (make_vlm(args.vlm_provider, args.vlm_model, effort=args.vlm_effort)
                      if args.vlm_effort else make_vlm(args.vlm_provider, args.vlm_model))
            vlm = RT.ModelSupervisor(client)
        env_kw = dict(execute=args.execute, recorder=recorder, passive_prefixes=task["passive_prefixes"],
                      passive_policy=args.passive_policy or task["passive_policy"],
                      policy_frames=task["policy_frames"])
        step_lim = args.steps or task["step_lim"]
        confirmed = {"query": None}
        if live:
            robot = W.load_robot(args.adapter)

            def motion_gate(prompt):
                word = task["confirm"]
                if input_fn(f"About to move with prompt {prompt!r}. Type {word} to start motion: ").strip() != word:
                    raise E.MotionRefused(f"operator did not type {word}")
            gate = motion_gate if task["confirm_at"] == "first_motion" else None
            env = E.YamLiveEnv(robot, policy, prompts, step_lim, motion=args.execute_motion, motion_gate=gate,
                               **env_kw)
            if args.execute_motion and task["confirm_at"] == "start":
                word = task["confirm"]
                if input_fn(f"The robot will move on its own once the task starts. Type {word} to begin: "
                            ).strip() != word:
                    raise E.MotionRefused(f"operator did not type {word}")

            def phase_enter(phase):
                text = task["operator"].get(phase)
                if text is None:
                    return None
                answer = input_fn(text if text.endswith(": ") else text + " ")
                return answer if phase == "query" else None
        else:
            episode = load_episode(args.replay)
            env = E.YamReplayEnv(episode, prompts, policy=None if args.no_policy or args.memory_removed else policy,
                                 step_lim=min(step_lim, len(episode)), **env_kw)
            confirmed["query"] = args.query or episode.meta.get("query")
            windows = episode.meta.get("phase_windows")       # {"observe": [a, b], ...} when the recording has them

            def phase_enter(phase):
                if isinstance(windows, dict) and phase in windows:
                    env.seek(int(windows[phase][0]), int(windows[phase][1]))
                return confirmed["query"] if phase == "query" else None
        budget = None
        if not live and isinstance(episode.meta.get("phase_windows"), dict):
            budget = {ph: max(1, int(b) - int(a)) for ph, (a, b) in episode.meta["phase_windows"].items()
                      if ph in task["masked"]}
        recorder.event("start", task=args.task, live=live, motion=bool(args.execute_motion), tier=args.tier,
                       rescue_mode=args.rescue_mode, vision_mode=args.vision_mode,
                       memory_removed=args.memory_removed, prompts=prompts, program_sha256=host.sha256)
        result = RT.run_episode(
            host, env, args.task, vision, tier=args.tier, rescue_mode=args.rescue_mode, vlm=vlm,
            phase_enter=phase_enter, memory_removed=args.memory_removed, recorder=recorder,
            rescue_dir=str(run_dir / "rescue") if args.tier == "semi_online" else None, phase_budget=budget,
            step_lim=min(step_lim, len(episode)) if not live else step_lim)
        if not live and env.mae:
            result["action_mae"] = float(sum(env.mae) / len(env.mae))
            result["hold_mae"] = float(sum(env.hold_mae) / len(env.hold_mae))
        if env.infer_seconds:
            secs = sorted(env.infer_seconds)
            result["infer_seconds"] = {"n": len(secs), "median": secs[len(secs) // 2], "max": secs[-1],
                                       "median_after_first": sorted(env.infer_seconds[1:] or secs)[
                                           len(env.infer_seconds[1:] or secs) // 2]}
    except KeyboardInterrupt:
        result = {"status": "interrupted", "kind": "error", "exit_code": RT.EXIT["error"], "reason": "Ctrl-C"}
    except E.MotionRefused as exc:
        result = {"status": "refused", "kind": "refused", "exit_code": RT.EXIT["refused"], "reason": str(exc),
                  "refused_by": "operator"}
    except (W.WireError, InfrastructureError, ValueError, OSError, RuntimeError) as exc:
        result = {"status": "error", "kind": "error", "exit_code": RT.EXIT["error"],
                  "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        stop_error = None
        try:                                    # the robot holds whatever happened above
            if env is not None:
                env.stop()
            elif robot is not None:
                robot.stop()
        except Exception as exc:                # noqa: BLE001 - reported, the result is still written
            stop_error = f"{type(exc).__name__}: {exc}"
        try:
            if policy is not None:
                policy.close()
        except Exception:                       # noqa: BLE001
            pass
        result = dict(result, run_dir=str(run_dir), settings=settings, stop_error=stop_error,
                      commands_sent=getattr(env, "sent", 0) if live else 0,
                      policy_infer_calls=getattr(policy, "infer_calls", 0))
        if stop_error and result["exit_code"] == 0:
            result.update(status="error", kind="error", exit_code=RT.EXIT["error"], reason=f"stop: {stop_error}")
        recorder.result(result)
        recorder.close()
    out(json.dumps({k: result.get(k) for k in ("status", "exit_code", "reason", "refused_by", "note", "env_step",
                                               "policy_steps", "chunks", "policy_infer_calls", "commands_sent",
                                               "vlm_calls", "run_dir")}))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())

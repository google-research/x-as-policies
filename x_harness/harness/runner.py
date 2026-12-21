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
"""The one episode loop, the three run-time tiers, and a helper that says which to use.

    host = ProgramHost.from_file("program.py")
    result = run_episode(host, episode, vision)                       # Offline: policy code alone, no model call
    result = run_episode(host, episode, vision, rescue=Rescue(vlm))   # Semi-online: a model only on failure signals
    result = run_full_online(vlm, episode, vision, describe=...)      # Full-online: the model chooses every action

The loop: set_task once, then get_action / execute / update_step until the episode is over. vision.start_window()
is called before every call of the program (the per-call vision budget).

Who is to blame. A ProgramError (the program raised, overran its deadline, or returned an action the benchmark's
contract refuses) fails the episode: status "program_error", success False. In the Semi-online tier the rescue takes
over instead. An InfrastructureError (simulator, policy server, perception server, model endpoint) is not caught
here: it propagates, so a broken setup can never turn into a 0% result.

evaluate(...) runs a program over seeds and returns one row per episode.
"""
from collections.abc import Mapping

from x_harness.core.collections import LazyReadOnlyDict
from x_harness.core.errors import ProgramError
from x_harness.harness import rescue as R
from x_harness.harness.replay import capture_frame
from x_harness.program.contract import check_action_shape
from x_harness.program.host import ProgramHost

TIERS = ("offline", "semi_online", "full_online")
MAX_ACTIONS_PER_STEP = 4        # a program that makes this many actions per budgeted step without ending is stuck


class _ClonedMapping(LazyReadOnlyDict):
    """Read-only lazy dict clone of a Mapping (e.g. SimEpisode._Cameras) without eagerly triggering lazy renders."""

    def __init__(self, inner):
        self._inner = inner
        super().__init__(inner)

    def __getitem__(self, key):
        if not super().__contains__(key):
            raise KeyError(key)
        return _clone_value(self._inner[key])


def _clone_value(val):
    if type(val) is dict:
        return {k: _clone_value(v) for k, v in val.items()}
    if isinstance(val, _ClonedMapping):
        return _ClonedMapping(val._inner)
    if isinstance(val, Mapping):
        return _ClonedMapping(val)
    if isinstance(val, list):
        return [_clone_value(x) for x in val]
    if hasattr(val, "copy") and hasattr(val, "shape") and hasattr(val, "dtype"):
        return val.copy()
    return val


def _clone_obs(obs):
    """Deep-isolate observation containers and array buffers so policy code cannot mutate runner/rescue state."""
    if not isinstance(obs, Mapping):
        return obs
    return _clone_value(obs)


def _stamp_obs(obs, step, seq):
    """Return a shallow copy of obs with deterministic monotonic snapshot_id without reading lazy mappings."""
    if not isinstance(obs, Mapping):
        return obs
    out = dict(obs) if type(obs) is dict else {k: obs[k] for k in obs}
    out["snapshot_id"] = f"s{int(step)}_{int(seq)}"
    return out


def _result(status, episode, **more):
    out = {"status": status, "success": bool(episode.success), "steps": int(episode.steps),
           "budget": int(episode.budget), "program_error": None, "vlm_calls": 0, "rescue": None}
    out.update(more)
    return out


def run_episode(host, episode, vision, *, rescue=None, tier=None, trace=None, split="train", benchmark_name=None):
    """Run policy code on one episode. host: a ProgramHost (or anything with new() / call()); rescue: a
    x_harness.harness.rescue.Rescue for the Semi-online tier; trace: an optional list to append replay frames to.
    Returns {"status", "success", "steps", "budget", "actions", "program_error", "vlm_calls", "rescue", "latency",
    "vision", "tier"}.

    status: "success" (the benchmark's success check), "done" (the program said done without success),
    "failed" (the environment ended the episode in failure), "step_limit", "program_error", and from a rescue
    "rescue_done", "rescue_exhausted", "aborted"."""
    tier = tier or ("semi_online" if rescue is not None else "offline")
    actions, error, final = 0, None, None
    active_trigger = None
    snap_seq = 0

    def next_obs():
        nonlocal snap_seq
        raw = episode.observe()
        stamped = _stamp_obs(raw, episode.steps, snap_seq)
        snap_seq += 1
        return stamped

    if hasattr(host, "reset_stats"):
        host.reset_stats()
    init_obs = next_obs()
    if trace is not None:
        trace.append(capture_frame(init_obs, step=episode.steps, source="init"))
    if rescue is not None:
        rescue.instruction = rescue.instruction or episode.instruction
        rescue.see(init_obs, episode.steps, episode.budget)

    def act(action):                                    # one action of a rescue turn
        clean = check_action_shape(action)
        outcome = episode.execute(clean)
        after = next_obs()
        rescue.see(after, episode.steps, episode.budget)
        if trace is not None:
            trace.append(capture_frame(after, step=episode.steps, source="rescue", action=clean, outcome=outcome,
                                       trigger=active_trigger))
        return outcome

    def take_over(trigger, detail=None):
        """None: the program goes on (handback); else the final status."""
        nonlocal active_trigger
        active_trigger = trigger
        rescue.see(next_obs(), episode.steps, episode.budget)
        try:
            status = rescue.take_over(trigger, detail, act, lambda: episode.over)
        finally:
            active_trigger = None
        if status != "handback":
            return status
        note = {"control": "rescue", "status": "handback", "trigger": trigger, "env_step": episode.steps}
        try:
            vision.start_window()
            host.call("update_step", dict(note), _clone_obs(next_obs()), vision)
        except ProgramError as exc:
            return take_over("program_error", str(exc))
        return None

    def failed(exc, last_action=None):
        nonlocal error
        error = str(exc)
        if trace is not None:
            trace.append(capture_frame(next_obs(), step=episode.steps, source="program_error",
                                       action=last_action, error=error))
        return "program_error" if rescue is None else take_over("program_error", error)

    try:
        host.new()
        vision.start_window()
        host.call("set_task", episode.instruction, _clone_obs(init_obs), vision)
    except ProgramError as exc:
        final = failed(exc)
    limit = MAX_ACTIONS_PER_STEP * max(1, int(episode.budget)) + 16
    while final is None and not episode.over:
        if actions >= limit:
            final = failed(ProgramError(f"{actions} actions without using the step budget: the program is stuck"))
            if final is None:
                actions = 0
                continue
            break
        action = None
        try:
            vision.start_window()
            action = check_action_shape(host.call("get_action"))
            if action["control"] == "done" and rescue is not None:
                rescue.see(next_obs(), episode.steps, episode.budget)
                verdict, value = rescue.program_done(action)
                if verdict == "hand_over":
                    final = take_over(value)
                    continue
            outcome = episode.execute(action)
            actions += 1
            obs = next_obs()
            if trace is not None:
                trace.append(capture_frame(obs, step=episode.steps, source="program", action=action, outcome=outcome))
            if rescue is not None and not episode.over:
                rescue.see(obs, episode.steps, episode.budget)
            vision.start_window()
            host.call("update_step", dict(outcome) if isinstance(outcome, dict) else outcome, _clone_obs(obs), vision)
        except ProgramError as exc:
            final = failed(exc, last_action=action)
            continue
        if rescue is not None and not episode.over:
            trigger = rescue.after_step(action, outcome, obs)
            if trigger is not None:
                final = take_over(trigger)
    if final is None or episode.success:
        if episode.success:
            final = "success"
        elif getattr(episode, "failed", False):
            final = "failed"
        elif getattr(episode, "done_called", False):
            final = "done"
        else:
            final = "step_limit"
    if rescue is not None and getattr(rescue, "sft_writer", None) is not None:
        rescue.flush_sft(
            benchmark=benchmark_name, task=getattr(episode, "task", None), seed=getattr(episode, "seed", None),
            split=split, tier=tier, episode_status=final, episode_success=episode.success,
        )
    summary = rescue.summary() if rescue is not None else None
    return _result(final, episode, actions=actions, program_error=error, tier=tier, rescue=summary,
                   vlm_calls=summary["vlm_calls"] if summary else 0,
                   latency=host.latency() if hasattr(host, "latency") else {},
                   vision=vision.stats() if hasattr(vision, "stats") else None,
                   program_sha256=getattr(host, "sha256", None))


def run_full_online(vlm, episode, vision=None, *, describe="", max_turns=None, trace=None, split="train",
                    benchmark_name=None, **rescue_options):
    """The Full-online tier: no policy code; the model returns one action per turn from the first step, under the
    same turn deadline and episode budget as a rescue. max_turns defaults to the episode's step budget."""
    opts = dict(rescue_options)
    opts.setdefault("vision", vision)
    rescue = R.Rescue(vlm, describe=describe, instruction=episode.instruction, no_program=True,
                      max_turns=max_turns or max(1, int(episode.budget)), **opts)
    snap_seq = 0

    def next_obs():
        nonlocal snap_seq
        raw = episode.observe()
        stamped = _stamp_obs(raw, episode.steps, snap_seq)
        snap_seq += 1
        return stamped

    init_obs = next_obs()
    if trace is not None:
        trace.append(capture_frame(init_obs, step=episode.steps, source="init"))

    def act(action):
        clean = check_action_shape(action)
        outcome = episode.execute(clean)
        after = next_obs()
        rescue.see(after, episode.steps, episode.budget)
        if trace is not None:
            trace.append(capture_frame(after, step=episode.steps, source="rescue", action=clean, outcome=outcome,
                                       trigger=R.ONLINE_TRIGGER))
        return outcome
    rescue.see(init_obs, episode.steps, episode.budget)
    status = rescue.take_over(R.ONLINE_TRIGGER, "no program: you choose every action", act, lambda: episode.over)
    if episode.success:
        final = "success"
    elif status == "step_limit" and getattr(episode, "failed", False):
        final = "failed"
    else:
        final = status
    if getattr(rescue, "sft_writer", None) is not None:
        rescue.flush_sft(
            benchmark=benchmark_name, task=getattr(episode, "task", None), seed=getattr(episode, "seed", None),
            split=split, tier="full_online", episode_status=final, episode_success=episode.success,
        )
    summary = rescue.summary()
    return _result(final, episode, actions=sum(r["kind"] == "turn" for r in rescue.records), tier="full_online",
                   rescue=summary, vlm_calls=summary["vlm_calls"], latency={}, program_sha256=None,
                   vision=vision.stats() if hasattr(vision, "stats") else None)


def evaluate(benchmark, program, task, seeds, *, split="train", tier="offline", form="freeform", vlm=None,
             rescue_options=None, make_host=None, diagnostics=True, trace=False, sft_writer=None):
    """Run one program over seeds. program: source text, a ProgramHost, or None for the Full-online tier.
    Returns {"task", "split", "tier", "n", "successes", "rate", "progress", "episodes": [row per seed]}; a row is
    the run_episode result plus "seed" and, on the train split, "diagnostics" and "progress" (when the benchmark
    reports one). When trace=True, each episode row also includes "trace" frames suitable for export_replay().
    InfrastructureError propagates; SplitViolation when a seed is not of the split."""
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
    if tier != "offline" and vlm is None:
        raise ValueError(f"the {tier} tier needs a vlm")
    effective_sft = sft_writer or (rescue_options or {}).get("sft_writer")
    if effective_sft is not None and split == "test" and not getattr(effective_sft, "allow_test", False):
        from x_harness.core.errors import SplitViolation
        raise SplitViolation("refusing to export test-split trajectories to SFT without allow_test=True")
    host = None
    if tier != "full_online":
        if program is None:
            raise ValueError(f"the {tier} tier needs a program")
        host = program if hasattr(program, "call") else (make_host or (lambda s: ProgramHost(s, form=form)))(program)
    bm_name = getattr(getattr(benchmark, "spec", None), "name", None)
    rows = []
    for seed in seeds:
        episode = benchmark.make_episode(task, seed, split=split)
        try:
            vision = benchmark.make_vision(task)
            describe = episode.describe() if hasattr(episode, "describe") else benchmark.describe(task)
            ep_trace = [] if trace else None
            if tier == "full_online":
                opts = dict(rescue_options or {})
                if sft_writer is not None:
                    opts.setdefault("sft_writer", sft_writer)
                row = run_full_online(vlm, episode, vision, describe=describe, trace=ep_trace,
                                      split=split, benchmark_name=bm_name, **opts)
            else:
                rescue = None
                if tier == "semi_online":
                    opts = dict(rescue_options or {})
                    opts.setdefault("vision", vision)
                    if sft_writer is not None:
                        opts.setdefault("sft_writer", sft_writer)
                    rescue = R.Rescue(vlm, describe=describe, instruction=episode.instruction, **opts)
                row = run_episode(host, episode, vision, rescue=rescue, tier=tier, trace=ep_trace,
                                  split=split, benchmark_name=bm_name)
            row["seed"] = int(seed)
            if trace:
                row["trace"] = ep_trace
            if diagnostics and split == "train":
                row["diagnostics"] = episode.diagnostics()
                if isinstance(row["diagnostics"], dict) and "progress" in row["diagnostics"]:
                    row["progress"] = float(row["diagnostics"]["progress"])
            row.setdefault("progress", 1.0 if row["success"] else 0.0)
            rows.append(row)
        finally:
            episode.close()
    n = len(rows)
    wins = sum(r["success"] for r in rows)
    return {"task": task, "split": split, "tier": tier, "n": n, "successes": wins, "rate": wins / n if n else 0.0,
            "progress": sum(r["progress"] for r in rows) / n if n else 0.0, "episodes": rows}


def recommend_tier(*, has_policy=True, in_distribution=True, needs_memory_or_logic=False, accurate_depth=True,
                   train_episodes=10, offline_success=None, vlm_at_test_time=True, target=0.9):
    """Which harness to build for a task, following the paper's takeaways (a starting point, not a rule).

    How to use the base policy (Takeaway 5): delegate directly on skills it was trained on; guide it with
    sub-goals and add logic on memory, reasoning or shifted tasks; switch to 3D primitives where depth is accurate
    and the policy fails. When to call a model (Takeaways 3 and 7): never in the loop; run evolved policy code
    Offline, and add Semi-online rescue when failures remain after evolution. Returns {"tier", "policy_use",
    "evolve_rounds", "why"}."""
    why = []
    if not has_policy:
        use = "primitives"
        why.append("no base policy: perception tools and motion primitives" + (
            "" if accurate_depth else "; without accurate depth expect lower accuracy (primitives need it)"))
    elif in_distribution and not needs_memory_or_logic:
        use = "delegate"
        why.append("a trained skill: call the policy with the task instruction and keep its accuracy")
    else:
        use = "subgoals_and_logic"
        why.append("memory, reasoning or a shifted task: guide the policy with sub-goals and keep state in code"
                   + ("; switch to 3D primitives where the policy fails" if accurate_depth else ""))
    rounds = 0 if train_episodes <= 0 else (8 if train_episodes >= 10 else 4)
    why.append(f"{rounds} gated evolution rounds on {train_episodes} training episodes" if rounds else
               "no training episodes: the first draft runs as it is")
    tier = "offline"
    if vlm_at_test_time and (rounds == 0 or (offline_success is not None and offline_success < target)):
        tier = "semi_online"
        why.append("failures remain after evolution: let a model rescue on failure signals only" if rounds else
                   "unevolved code: let a model rescue on failure signals")
    else:
        why.append("closed-loop policy code with no model call at test time")
    return {"tier": tier, "policy_use": use, "evolve_rounds": rounds, "why": why}

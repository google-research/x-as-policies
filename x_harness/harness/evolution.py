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
"""Evolving policy code from training episodes, under the paper's selection gate.

    loop = EvolutionLoop(benchmark, "pick_cube", vlm, rounds=8, out="programs/mock/pick_cube/my_vlm.py")
    result = loop.run()                 # writes my_vlm.py and its entry in FROZEN.json; result["source"] is it

One round: the model is shown the current program, up to three failed training episodes (how each ended, the
program's error, its last actions), what happened in earlier rounds, and its own notes (at most 3,000 characters);
it sends a new program; the new program is run on all training episodes; the gate decides.

The selection gate, in four parts (SelectionGate, EvolutionLoop):
  1. A candidate replaces the current program only if it solves strictly more training episodes and breaks at most
     two that the current program solves (max_regressions).
  2. Tie-break: with equal successes, the one with the higher mean task progress on the training episodes wins.
  3. Rejected-fix merge: the next round shows the last rejected candidate's program and which training episodes it
     fixed and broke, so a near miss can be repaired instead of started over.
  4. Policy-alone start: a wrapper that only calls the base policy is scored on the training episodes, and
     evolution starts from it when the first draft solves fewer.
ungated=True switches the gate off (every candidate that loads replaces the program): the paper's ablation.

Train / test: only training seeds are accepted (the benchmark's split guard refuses anything else), and the model
never sees a test episode. A model reply cache (x_harness.harness.vlm.CachedVLM) makes a re-run cost nothing.

Frozen programs. A program is frozen as <directory>/<name>.py with an entry in <directory>/FROZEN.json:
    {"schema": 1, "benchmark": ..., "task": ..., "programs": {"<name>.py": {"sha256", "form", "tier", "author" or
     "vlm", "train_seeds", "scores": {"final": {"successes", "n", "progress"}}, "frozen_at", ...}}}
load_frozen(path) returns the source and its entry and refuses a file whose text no longer matches the recorded
sha256. A frozen file is never overwritten: freezing onto an existing name with another text is an error.
The loop is tested with ScriptedVLM (tests/test_evolution.py); with a real model, wrap it in CachedVLM.
"""
import hashlib
import json
import os
import time

from x_harness.core.errors import ProgramError
from x_harness.harness import context as C
from x_harness.harness.runner import evaluate
from x_harness.program import forms
from x_harness.program.host import AuditError, ProgramHost

FROZEN_SCHEMA = 1
MAX_REGRESSIONS = 2
ROUNDS = 8
DRAFT_ATTEMPTS = 2
WRAPPER = '''class Program:
    """The base policy alone: the task instruction, a chunk at a time, until the episode ends."""

    def set_task(self, instruction, obs, vision):
        self.instruction = instruction

    def get_action(self):
        return {"control": "policy", "instruction": self.instruction, "steps": %d}

    def update_step(self, outcome, obs, vision):
        pass
'''
FORM_WRAPPERS = {
    "freeform": WRAPPER,
    "coro": '''class Program:
    def __init__(self, instruction, ctx):
        self.instruction = instruction

    def run(self, ctx):
        while True:
            ctx = yield {"control": "policy", "instruction": self.instruction, "steps": %d}
''',
    "rules": '''RULES = [("run_policy", "always_true", "step_policy", 999)]


class Program:
    def start(self, instruction, ctx):
        self.instruction = instruction

    def update_beliefs(self, ctx):
        pass

    def step_policy(self, ctx):
        return {"control": "policy", "instruction": self.instruction, "steps": %d}
''',
    "bt": '''class Program:
    def start(self, instruction, ctx):
        self.instruction = instruction

    def observe(self, ctx):
        pass

    def never(self, ctx):
        return False

    def step_policy(self, ctx):
        return {"control": "policy", "instruction": self.instruction, "steps": %d}


TREE = Action("step_policy", done_if="never", actions=999)
''',
    "pddl": '''GOAL = ["done"]
OPERATORS = [
    {"name": "run_policy", "pre": [], "add": ["done"], "del": [], "cost": 1.0, "act": "step_policy",
     "max_actions": 999},
]


class Program:
    def start(self, instruction, ctx):
        self.instruction = instruction

    def observe(self, ctx):
        pass

    def get_predicates(self, ctx):
        return []

    def step_policy(self, ctx):
        return {"control": "policy", "instruction": self.instruction, "steps": %d}
''',
    "rekep": '''STAGES = [
    {"name": "run_policy", "mode": "policy", "instruction": %r, "steps": %d, "done": "never", "actions": 999,
     "on_timeout": "END"},
]


class Program:
    def start(self, instruction, ctx):
        pass

    def update_keypoints(self, ctx):
        return {}

    def never(self, tcp, keypoints):
        return False
''',
}
WRITE_REQUEST = """== YOUR TASK NOW ==
Write the program for this task. Send a short rationale first, then ONE ```python block with the whole file."""
REVISE_REQUEST = """== YOUR TASK NOW ==
Improve the current program. Send the complete new file: a short rationale first (what went wrong, what you
changed), then optionally a section that starts with a line "NOTES:" (lessons to keep for later rounds, at most
%d characters), then ONE ```python block with the whole file.
How it is judged: it runs on the same %d training episodes. %s
Fix causes, not single episodes: after evolution the program is frozen and run on episodes nobody has seen."""
GATE_TEXT = ("It replaces the current program only if it solves more of them and breaks at most %d that the current "
             "program solves; with the same number solved, higher task progress wins.")
UNGATED_TEXT = "It replaces the current program whenever it loads (no comparison is made)."


def sha(source):
    return hashlib.sha256(source.encode()).hexdigest()


def summarize(evaluation):
    return {"successes": evaluation["successes"], "n": evaluation["n"], "progress": round(evaluation["progress"], 4)}


def compare(champion, candidate):
    """Two evaluations of the same seeds -> {"fixed": seeds the candidate solves and the champion does not,
    "regressed": seeds the champion solves and the candidate does not}."""
    a = {r["seed"]: bool(r["success"]) for r in champion["episodes"]}
    b = {r["seed"]: bool(r["success"]) for r in candidate["episodes"]}
    if set(a) != set(b):
        raise ValueError("the two evaluations ran different seeds")
    return {"fixed": sorted(s for s in a if b[s] and not a[s]), "regressed": sorted(s for s in a if a[s] and not b[s])}


class SelectionGate:
    """Parts 1 and 2 of the selection gate. decide(champion, candidate) -> {"accept", "verdict", "fixed",
    "regressed"}; verdicts: "promoted", "promoted_on_progress", "rejected_no_gain", "rejected_regressions",
    "ungated"."""

    def __init__(self, max_regressions=MAX_REGRESSIONS, ungated=False, progress_eps=1e-6):
        self.max_regressions, self.ungated, self.progress_eps = int(max_regressions), bool(ungated), progress_eps

    def describe(self):
        return {"max_regressions": self.max_regressions, "ungated": self.ungated}

    def text(self):
        return UNGATED_TEXT if self.ungated else GATE_TEXT % self.max_regressions

    def decide(self, champion, candidate):
        delta = compare(champion, candidate)
        if self.ungated:
            return dict(delta, accept=True, verdict="ungated")
        if len(delta["regressed"]) > self.max_regressions:
            return dict(delta, accept=False, verdict="rejected_regressions")
        if candidate["successes"] > champion["successes"]:
            return dict(delta, accept=True, verdict="promoted")
        if (candidate["successes"] == champion["successes"]
                and candidate["progress"] > champion["progress"] + self.progress_eps):
            return dict(delta, accept=True, verdict="promoted_on_progress")
        return dict(delta, accept=False, verdict="rejected_no_gain")


def _manifest_path(path):
    return os.path.join(os.path.dirname(os.path.abspath(path)), "FROZEN.json")


def load_frozen(path):
    """(source, entry) of a frozen program file. entry is its FROZEN.json entry plus "benchmark", "task" and
    "program"; None when the directory has no entry for the file. ValueError when the file is not the program that
    was frozen (its sha256 differs)."""
    with open(path, encoding="utf-8") as f:
        source = f.read()
    manifest = _manifest_path(path)
    if not os.path.exists(manifest):
        return source, None
    with open(manifest, encoding="utf-8") as f:
        doc = json.load(f)
    entry = (doc.get("programs") or {}).get(os.path.basename(path))
    if entry is None:
        return source, None
    if sha(source) != entry["sha256"]:
        raise ValueError(f"{path} is not the frozen program: its sha256 differs from FROZEN.json's")
    return source, dict(entry, benchmark=doc.get("benchmark"), task=doc.get("task"), program=os.path.basename(path))


def write_frozen(path, source, entry, benchmark, task):
    """Write a frozen program and its FROZEN.json entry. FileExistsError when the file or the entry exists with
    another text; ValueError when the directory's manifest belongs to another benchmark or task."""
    path = os.path.abspath(path)
    if not path.endswith(".py"):
        raise ValueError(f"a frozen program is a .py file, got {path}")
    name, manifest = os.path.basename(path), _manifest_path(path)
    doc = {"schema": FROZEN_SCHEMA, "benchmark": benchmark, "task": task, "programs": {}}
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            doc = json.load(f)
        if (doc.get("benchmark"), doc.get("task")) != (benchmark, task):
            raise ValueError(f"{manifest} is for {doc.get('benchmark')} / {doc.get('task')}, not {benchmark} / {task}")
    known = doc.setdefault("programs", {}).get(name)
    if known is not None and known["sha256"] != sha(source):
        raise FileExistsError(f"{name} is already frozen in {manifest} with another text; choose another name")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            if f.read() != source:
                raise FileExistsError(f"{path} exists with another text; a frozen file is never overwritten")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(source)
    doc["programs"][name] = dict(entry, sha256=sha(source))
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    return doc["programs"][name]


def freeze_file(path, benchmark, task, *, form="freeform", author="hand-written", seeds=None):
    """Score an existing program file on the training seeds and record it in its directory's FROZEN.json.
    benchmark: a Benchmark. Returns the entry."""
    with open(path, encoding="utf-8") as f:
        source = f.read()
    seeds = benchmark.guard.require_train(seeds if seeds is not None else benchmark.seeds("train"))
    scored = evaluate(benchmark, ProgramHost(source, form=form), task, seeds, split="train")
    entry = {"form": form, "tier": "offline", "author": author, "train_seeds": list(seeds),
             "scores": {"final": summarize(scored)}, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    return write_frozen(path, source, entry, benchmark.spec.name, task)


class EvolutionLoop:
    """Evolves one program for one task on the benchmark's training seeds.

    vlm: a client with generate(contents, system=) (x_harness/harness/vlm.py). seeds: training seeds (default:
    all of the benchmark's). start: "auto" (score the policy-alone wrapper when the benchmark has a policy
    control and a bound policy), "draft" (never) or "wrapper" (always). make_host(source, form) -> a host: what
    runs a candidate (default: ProgramHost); pass a function that wraps a fixed program in a BankedHost to evolve
    a tool bank instead. out: where the result is frozen (a .py path; None: nothing is written). context_text:
    replaces the context (for artifacts that are not programs, such as a tool bank); write_request: the paragraph
    that asks for the first draft."""

    def __init__(self, benchmark, task, vlm, *, seeds=None, rounds=ROUNDS, form="freeform", gate=None, out=None,
                 start="auto", tier="offline", make_host=None, skill_cards=None, skill_library=None, context_text=None,
                 write_request=WRITE_REQUEST, log=None, system=None, effort=None, multimodal=True,
                 max_video_frames=C.DEFAULT_VIDEO_FRAMES, video_fps=2.0, sft_writer=None):
        if start not in ("auto", "draft", "wrapper"):
            raise ValueError("start must be 'auto', 'draft' or 'wrapper'")
        if tier != "offline":
            raise ValueError("evolution scores candidates in the offline tier: the program alone, no model call")
        self.benchmark, self.task, self.vlm, self.form = benchmark, task, vlm, form
        self.seeds = benchmark.guard.require_train(seeds if seeds is not None else benchmark.seeds("train"))
        if not self.seeds:
            raise ValueError("evolution needs at least one training seed")
        self.rounds, self.gate, self.out, self.start = int(rounds), gate or SelectionGate(), out, start
        if out is not None:
            if not str(out).endswith(".py"):
                raise ValueError(f"out must end with .py, got {out!r}")
            if os.path.exists(out):
                raise FileExistsError(f"{out} exists: a frozen program is never overwritten; choose another name")
        self.make_host = make_host or (lambda source, form: ProgramHost(source, form=form))
        self.skill_cards = skill_cards if skill_cards is not None else skill_library
        self.skill_library = skill_library
        self.write_request, self.effort = write_request, effort
        self.multimodal = bool(multimodal)
        self.max_video_frames = max(1, int(max_video_frames))
        self.video_fps = float(video_fps)
        self.sft_writer = sft_writer
        self.context_text, self.log = context_text, log or (lambda text: None)
        self.system = system or "You write control programs for robots. Follow the format you are asked for."
        self._scores, self._init_media, self.history, self.notes, self.vlm_calls = {}, None, [], None, 0

    # ---- pieces
    def context(self):
        if self.context_text is None:
            extra = []
            if self.skill_library is not None:
                from x_harness.tools.skill_cards import CONTRIBUTE_TEXT
                extra.append(CONTRIBUTE_TEXT)
            self.context_text = C.build_context(self.benchmark, self.task, form=self.form,
                                                skill_cards=self.skill_cards, extra=extra or None)
        return self.context_text

    def initial_media(self):
        """Sample the first training seed once for initial camera views, scene graph, and optional demo video."""
        if not self.multimodal:
            return []
        if self._init_media is None:
            seed = self.seeds[0]
            episode = self.benchmark.make_episode(self.task, seed, split="train")
            try:
                obs = episode.observe()
                vision = self.benchmark.make_vision(self.task)
                self._init_media = C.initial_observation_parts(
                    obs, vision=vision, instruction=episode.instruction, seed=seed,
                    video_fps=self.video_fps, max_video_frames=self.max_video_frames)
            finally:
                episode.close()
        return list(self._init_media)

    def _publish_skills(self, source, evaluation):
        if self.skill_library is not None:
            self.skill_library.add_from_program(
                source, task=self.task,
                evidence={"split": "train", "successes": evaluation["successes"], "episodes": evaluation["n"]})

    def host(self, source, form=None):
        """A host for a candidate, or AuditError / ProgramError when it cannot be loaded."""
        host = self.make_host(source, form or self.form)
        host.new()                                  # a program that cannot be instantiated is refused here
        return host

    def score(self, source, form=None):
        """The evaluation of a source on the training seeds (cached by its text)."""
        key = sha(source)
        if key not in self._scores:
            self._scores[key] = evaluate(self.benchmark, self.host(source, form), self.task, self.seeds,
                                         split="train", trace=self.multimodal)
        return self._scores[key]

    def _ask_reply(self, parts):
        self.vlm_calls += 1
        kw = {"system": self.system}
        if self.effort is not None:
            kw["effort"] = self.effort
        return self.vlm.generate(parts, **kw)

    def ask(self, parts):
        return self._ask_reply(parts).text

    def _record_sft(self, parts, reply, *, round_num, verdict, accepted, before=None, after=None, candidate_sha=None):
        if self.sft_writer is None:
            return
        self.sft_writer.record_turn(
            "evolution",
            system=self.system,
            user_parts=parts,
            assistant_text=reply.text,
            split="train",
            metadata={
                "benchmark": self.benchmark.spec.name,
                "task": self.task,
                "round": int(round_num),
                "form": self.form,
                "verdict": verdict,
                "accepted": bool(accepted),
                "before": before,
                "after": after,
                "candidate_sha256": candidate_sha,
                "model": getattr(reply, "model", None) or getattr(self.vlm, "model", None),
                "input_tokens": getattr(reply, "input_tokens", 0),
                "output_tokens": getattr(reply, "output_tokens", 0),
                "thinking_tokens": getattr(reply, "thinking_tokens", 0),
            },
        )

    def wrapper_source(self):
        """The policy-alone wrapper for this benchmark in self.form, or None when it has no policy control or policy."""
        if self.start == "draft" or "policy" not in self.benchmark.spec.controls:
            return None
        bound = (getattr(self.benchmark, "policy", None) is not None
                 or getattr(self.benchmark, "policy_url", None)
                 or os.environ.get("XHARNESS_POLICY_URL"))
        if self.start == "auto" and not bound:
            return None
        steps = int((self.benchmark.max_policy_steps(self.task)
                     if hasattr(self.benchmark, "max_policy_steps") else None) or 8)
        canon = forms.canonical(self.form)
        if canon == "rekep":
            instr = self.benchmark.task_instruction(self.task) if hasattr(self.benchmark, "task_instruction") else None
            if instr is None:
                contract_mod = self.benchmark.module("contract") if hasattr(self.benchmark, "module") else None
                opt = getattr(getattr(contract_mod, "CONTRACT", None), "instruction_optional", False)
                instr = None if opt else self.task
            return FORM_WRAPPERS["rekep"] % (instr, steps)
        return FORM_WRAPPERS[canon] % steps

    def round_parts(self, champion, evaluation, last):
        failed = [r for r in evaluation["episodes"] if not r["success"]]
        parts = [self.context(),
                 f"== THE CURRENT PROGRAM (solves {evaluation['successes']} of {evaluation['n']} training episodes, "
                 f"mean task progress {evaluation['progress']:.2f}) ==\n```python\n{champion.rstrip()}\n```"]
        if failed:
            shown = sorted(failed, key=lambda r: (r.get("progress", 0.0), r["seed"]))[:C.REPORTS_PER_ROUND]
            parts.append(f"== FAILED TRAINING EPISODES ({len(shown)} of {len(failed)}) ==\n"
                         + "\n".join(C.failure_report(r) for r in shown))
            if self.multimodal:
                for row in shown:
                    parts.extend(C.failure_video_parts(row, max_frames=self.max_video_frames))
        if self.history:
            parts.append("== EARLIER ROUNDS ==\n" + "\n".join(
                f"Round {e['round']}: {verdict_text(e)}" for e in self.history if e["round"] > 0))
        if last is not None:
            e = last["entry"]
            parts.append(
                f"== THE CANDIDATE OF ROUND {e['round']} (REJECTED) ==\n{verdict_text(e)}\n"
                f"It solved training seeds {e['fixed']} that the current program fails, and failed seeds "
                f"{e['regressed']} that the current program solves. You may build on it instead of on the current "
                "program: keep what fixed those episodes and repair what it broke. What is judged is always the "
                f"comparison with the current program.\n```python\n{last['source'].rstrip()}\n```")
        if self.notes:
            parts.append("== YOUR NOTES FROM EARLIER ROUNDS ==\n" + self.notes)
        parts.append(REVISE_REQUEST % (C.NOTES_MAX_CHARS, evaluation["n"], self.gate.text()))
        return parts

    # ---- the loop
    def first_draft(self, initial_source):
        """(source, how) of the starting draft: the given source, or the model's (with one more try when the
        first cannot be loaded), or (None, why)."""
        self._draft_exchange = None
        if initial_source is not None:
            self.host(initial_source)
            return initial_source, "given"
        media = self.initial_media()
        problem = None
        for _ in range(DRAFT_ATTEMPTS):
            parts = [self.context()] + media + [self.write_request]
            if problem:
                parts.insert(len(parts) - 1, f"Your previous file was refused: {problem}")
            reply = self._ask_reply(parts)
            source = C.extract_code(reply.text)
            if source is None:
                problem = "the reply had no ```python block"
                self._record_sft(parts, reply, round_num=0, verdict="no_program", accepted=False)
                continue
            try:
                self.host(source)
                self._draft_exchange = (parts, reply)
                return source, "draft"
            except (AuditError, ProgramError) as exc:
                problem = str(exc)[:600]
                self._record_sft(parts, reply, round_num=0, verdict="refused", accepted=False, candidate_sha=sha(source))
        return None, problem

    def run(self, initial_source=None):
        """Evolve and freeze. Returns {"source", "sha256", "form", "evaluation", "history", "manifest"}."""
        draft, how = self.first_draft(initial_source)
        wrapper = self.wrapper_source()
        candidates = []
        if draft is not None:
            candidates.append(("given" if how == "given" else "draft", draft, self.form, self.score(draft)))
        if wrapper is not None:
            candidates.append(("policy_wrapper", wrapper, self.form, self.score(wrapper, self.form)))
        if not candidates:
            raise RuntimeError(f"no program to start from: {how}")
        # part 4: start from the policy-alone wrapper when the first draft solves fewer training episodes
        start, champion, form, evaluation = max(candidates, key=lambda c: (c[3]["successes"], c[0] != "policy_wrapper"))
        first = {name: summarize(ev) for name, _, _, ev in candidates}
        if getattr(self, "_draft_exchange", None) is not None and "draft" in first:
            d_parts, d_reply = self._draft_exchange
            self._record_sft(d_parts, d_reply, round_num=0, verdict=f"start:{start}", accepted=(start == "draft"),
                             after=first["draft"], candidate_sha=sha(draft))
        self.history.append({
            "round": 0, "verdict": f"start:{start}", "scores": first, "candidate_sha256": sha(champion),
            "benchmark": self.benchmark.spec.name, "task": self.task, "form": self.form,
            "rounds_target": self.rounds, "model": getattr(self.vlm, "model", None),
        })
        self._save_rounds()
        self.log(f"round 0: start from {start} ({first})")
        if evaluation["successes"] > 0:
            self._publish_skills(champion, evaluation)
        seen, last = {sha(src) for _, src, _, _ in candidates}, None
        for n in range(1, self.rounds + 1):
            if evaluation["successes"] == evaluation["n"]:
                self.log(f"round {n}: every training episode is solved; nothing to improve")
                break
            r_parts = self.round_parts(champion, evaluation, last)
            reply_obj = self._ask_reply(r_parts)
            reply = reply_obj.text
            self.notes = C.extract_notes(reply) or self.notes
            source = C.extract_code(reply)
            before_sum = summarize(evaluation)
            entry = {"round": n, "champion_sha256": sha(champion), "candidate_sha256": None, "fixed": [],
                     "regressed": [], "before": before_sum}
            accepted = False
            if source is None:
                entry["verdict"] = "no_program"
            elif sha(source) in seen:
                entry.update(verdict="identical", candidate_sha256=sha(source))
            else:
                seen.add(sha(source))
                entry["candidate_sha256"] = sha(source)
                try:
                    scored = self.score(source)
                except (AuditError, ProgramError) as exc:
                    entry.update(verdict="refused", problem=str(exc)[:600])
                else:
                    decision = self.gate.decide(evaluation, scored)
                    entry.update(verdict=decision["verdict"], fixed=decision["fixed"],
                                 regressed=decision["regressed"], after=summarize(scored))
                    if decision["accept"]:
                        accepted = True
                        champion, form, evaluation, last = source, self.form, scored, None
                        self._publish_skills(source, scored)
                    elif decision["fixed"]:       # part 3: keep a rejected candidate only when it fixed something
                        last = {"entry": entry, "source": source}
            self._record_sft(r_parts, reply_obj, round_num=n, verdict=entry["verdict"], accepted=accepted,
                             before=before_sum, after=entry.get("after"), candidate_sha=entry.get("candidate_sha256"))
            self.history.append(entry)
            self._save_rounds()
            self.log(f"round {n}: {entry['verdict']} {entry.get('after') or ''}")
        manifest = self.freeze(champion, form, evaluation, start, first)
        return {"source": champion, "sha256": sha(champion), "form": form, "evaluation": evaluation,
                "history": self.history, "manifest": manifest, "start": start}

    def _save_rounds(self):
        """Atomically persist the round history beside self.out so live monitors can track evolution."""
        if not self.out:
            return
        rounds_path = str(self.out)[:-3] + ".rounds.json"
        parent = os.path.dirname(os.path.abspath(rounds_path))
        os.makedirs(parent, exist_ok=True)
        tmp = f"{rounds_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
            f.write("\n")
        os.replace(tmp, rounds_path)

    def freeze(self, source, form, evaluation, start, first):
        """The entry of the final program; with out, also writes the file, its FROZEN.json entry and the rounds."""
        describe = getattr(self.vlm, "describe", None)
        entry = {
            "sha256": sha(source), "form": form, "tier": "offline", "multimodal": self.multimodal,
            "vlm": describe() if callable(describe) else {"model": getattr(self.vlm, "model", None)},
            "train_seeds": list(self.seeds), "start": start, "rounds_run": len(self.history) - 1,
            "verdicts": [e["verdict"] for e in self.history], "vlm_calls": self.vlm_calls,
            "scores": {"start": first, "final": summarize(evaluation)}, "gate": self.gate.describe(),
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if self.out:
            entry = write_frozen(self.out, source, entry, self.benchmark.spec.name, self.task)
            self._save_rounds()
        return dict(entry, benchmark=self.benchmark.spec.name, task=self.task)


def verdict_text(entry):
    """What the model is told about an earlier round."""
    verdict, before, after = entry["verdict"], entry.get("before"), entry.get("after")
    score = (f" Training episodes solved: {before['successes']} -> {after['successes']} of {after['n']}; task "
             f"progress {before['progress']:.2f} -> {after['progress']:.2f}.") if before and after else ""
    text = {
        "promoted": "ACCEPTED: it solved more training episodes.",
        "promoted_on_progress": "ACCEPTED: the same number solved, with higher task progress.",
        "ungated": "ACCEPTED (no comparison was made).",
        "rejected_no_gain": "REJECTED: it did not solve more training episodes.",
        "rejected_regressions": f"REJECTED: it broke {len(entry.get('regressed') or [])} training episodes that "
                                "the current program solves.",
        "identical": "SKIPPED: the same file as an earlier one.",
        "no_program": "SKIPPED: the reply had no ```python block.",
        "refused": f"REFUSED before it ran: {entry.get('problem')}",
    }.get(verdict, verdict)
    return text + score

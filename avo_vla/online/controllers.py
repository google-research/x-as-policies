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

"""Controllers of the e6 Track B arms: the trusted side of runtime mode "online" (docs/e6_online_x_as_policy_design.md,
protocol e6 registration II).

The runner drives a controller like a tracker (start_episode, set_task, get_context_summary, get_action, update_step,
then stats and close), in process and without the tracker deadline. A controller asks the model through OnlineLLM,
computes what the model is shown with its own FMVision (scene.Scene), and runs model-written or frozen programs in a
CandidateProcess with the evaluation's vision_tool.

Failures. InfrastructureError (model API attempts exhausted, FM server or transport failure) propagates: the episode
is rerun, not scored. A reply that cannot be used is asked again (action arms, MAX_REASKS times) or replaced by the
arm's default (Hybrid: continue; PDDL: S unchanged); a decision without a usable reply runs one policy chunk on the
subgoal None. A model-written program that fails its checks gets MAX_REPAIRS corrections, after which the policy acts
on the subgoal None. A model-written program that raises while running ends the episode as online_program_error (R1)
or ends the turn (REPL); a frozen program (PDDL, Hybrid) that raises ends it as candidate_error, as in tracker mode.
"""
import base64
import collections
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

from avo_vla.evolution.candidate_worker import CandidateProcess
from avo_vla.evolution.code_verifier import CodeVerifier
from avo_vla.evolution.packages import write_package
from avo_vla.harness.contracts import InfrastructureError
from avo_vla.modules.base_tracker import ExecutionAction
from avo_vla.online import ARMS, FROZEN_ARMS
from avo_vla.online import actions as A
from avo_vla.online import prompts as P
from avo_vla.online.llm import image_part, user
from avo_vla.online.scene import Scene, boxed, has_frames, png
from avo_vla.tools import loop_watchdog as W

ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_CHECK = ROOT / "avo_vla/evolution/structure_check.py"
KEEP = ("first_frame", "demo_frames")  # kept from the reset observation when a step's observation is merged in
TURN_OBS = ("front_image", "wrist_image", "robot_state", "front_depth", "front_camera_intrinsic", "front_camera_extrinsic")
EPISODE_KEYS = ("task_name", "task_goal", "episode_id", "first_frame", "demo_frames")
NO_SUMMARY = "not available (the program raised)"


def load_structure_check():
    """scripts/e5/structure_check.structure_findings, the e5 synthesis check."""
    spec = importlib.util.spec_from_file_location("e6_structure_check", STRUCTURE_CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.structure_findings


def error_text(exc, chars=2000):
    return f"{type(exc).__name__}: {exc}"[:chars]


def result_line(entry):
    times = f" (executed {entry['n']} times in a row, last outcome shown)" if entry["n"] > 1 else ""
    return (f"- {P.dumps(entry['shown'])}{times}: {entry['steps']} steps; execution "
            f"{A.compact_execution(entry['execution'])}")


class WatchedVision:
    """The evaluation's vision_tool for the Hybrid base program: counts the perception calls that returned nothing."""

    def __init__(self, vision):
        self.vision, self.empty = vision, []

    def __getattr__(self, name):
        return getattr(self.vision, name)

    def detect(self, *args, **kwargs):
        result = self.vision.detect(*args, **kwargs)
        if not result:
            self.empty.append("detect")
        return result

    def get_scene_graph(self, *args, **kwargs):
        result = self.vision.get_scene_graph(*args, **kwargs)
        if not result.get("objects"):
            self.empty.append("get_scene_graph")
        return result


class Controller:
    arm, system = None, P.ACTION_SYSTEM

    def __init__(self, llm, vision, context, phrases, caps, program_vision=None, module=None):
        """vision: the controller's FMVision (all four tools); program_vision: the evaluation's vision_tool, passed
        to the programs; module: the frozen package (tracker.py) of the PDDL and Hybrid arms."""
        self.llm, self.vision, self.context, self.caps = llm, vision, context, caps
        self.program_vision, self.module = program_vision, Path(module) if module else None
        self.task, self.scene, self.tmp, self.process = context["task"], Scene(vision, context["kinematics"], phrases), None, None

    # ---- episode lifecycle (called by the runner) ----------------------------------------------------------------
    def start_episode(self, task_name, episode_id, seed, directory=None):
        if task_name != self.task:
            raise ValueError(f"this controller was built for {self.task}, not {task_name}")
        self.llm.reset()
        self.vision.reset_stats()
        self.remove_tmp()
        if directory is None:
            self.tmp = directory = tempfile.mkdtemp(prefix="e6_online_")
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.episode, self.seed, self.goal, self.initial, self.obs, self.steps = episode_id, seed, "", {}, {}, 0
        self.calls, self.events, self.results, self.queue, self.counts = [], [], [], [], collections.Counter()
        self.demo_shown, self.last, self.groups, self.process = False, None, 0, None
        self.reset()

    def reset(self):
        pass

    def set_task(self, task_goal, initial_obs=None, vision_tool=None):
        self.goal, self.initial = task_goal, dict(initial_obs or {})
        self.obs = dict(self.initial)
        self.start()

    def start(self):
        pass

    def get_context_summary(self):
        return self.summary()

    def summary(self):
        return f"{len(self.llm.calls)} model calls; {len(self.queue)} actions queued"

    def get_action(self):
        action, group, shown = self.next_action()
        self.last = {"action": action, "group": group, "shown": shown, "state": self.obs.get("robot_state")}
        return action

    def update_step(self, step_idx, subgoal, outcome, notes="", current_obs=None, vision_tool=None):
        public = dict(outcome or {})
        self.obs.update({k: v for k, v in public.items() if k not in KEEP})
        self.steps = int(public.get("total_steps") or self.steps)
        last, execution = self.last, dict(public.get("execution") or {})
        if not (self.results and self.results[-1]["group"] == last["group"]):
            self.results.append({"group": last["group"], "shown": last["shown"], "n": 0, "steps": 0})
        entry = self.results[-1]
        entry.update(n=entry["n"] + 1, steps=entry["steps"] + int(public.get("executed_steps") or 0), execution=execution)
        if execution.get("stopped_early"):  # stop_when ended the chunk: the group's remaining chunks are dropped
            self.queue = [q for q in self.queue if q[1] != last["group"]]
        self.observed(step_idx, subgoal, public)

    def observed(self, step_idx, subgoal, public):
        pass

    def stats(self):
        return {"arm": self.arm, "llm": self.llm.stats(), "perception": self.vision.stats(),
                "counts": dict(getattr(self, "counts", {})), "events": list(getattr(self, "events", []))}

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            try:
                process.close()
            except Exception as exc:  # already closed after a program error
                self.event("close_error", error=error_text(exc, 300))
        if self.tmp is None and getattr(self, "dir", None) is not None:
            self.save()
        self.remove_tmp()

    def remove_tmp(self):
        if self.tmp is not None:
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.tmp = None

    # ---- actions ------------------------------------------------------------------------------------------------
    def next_action(self):
        """(ExecutionAction, group, what the model is shown of it): queued actions first, then refill()."""
        if not self.queue:
            self.refill()
        return self.queue.pop(0) if self.queue else self.release()

    def refill(self):
        pass

    @staticmethod
    def release():
        return A.release(), "release", A.describe(A.release())

    def enqueue(self, actions, shown):
        """Queues the ExecutionActions of one model action as one group."""
        self.groups += 1
        self.queue += [(a, f"g{self.groups}", shown) for a in actions]

    def program_action(self, action, turn=0):
        shown = A.describe(action, program=True)
        return action, f"p{turn}:{P.dumps(shown)}", shown

    # ---- what the model is shown --------------------------------------------------------------------------------
    def view(self, queries=None, demo=True):
        """(texts {images, graph, demo}, image parts, objects, free_place_xyz) for the latest observation. The
        demonstration analysis and frames come with the episode's first view that has demo=True, and only then."""
        front, wrist = self.obs.get("front_image"), self.obs.get("wrist_image")
        if front is None or wrist is None:
            raise InfrastructureError("The observation lacks the front or wrist image")
        queries = list(queries or self.scene.phrases)
        graph, objects, free = self.scene.graph(self.obs, queries)
        images, demo_text, demo_images = [png(front), png(wrist), boxed(front, objects)], "", ""
        if demo and not self.demo_shown:
            self.demo_shown, frames = True, self.initial.get("demo_frames")
            analysis, indices = self.scene.demo(self.initial)
            demo_text = (P.NO_DEMO if analysis is None else P.fill(P.DEMO_ERROR, error=analysis["error"])
                         if "error" in analysis else P.fill(P.DEMO, max_waypoints=P.MAX_WAYPOINTS, demo=P.dumps(analysis)))
            if indices:
                images += [png(frames[i]) for i in indices]
                demo_images = P.fill(P.DEMO_IMAGES, n=len(indices), total=len(frames), indices=", ".join(map(str, indices)))
        texts = {"images": P.fill(P.IMAGES, which="current", demo_images=demo_images),
                 "graph": P.fill(P.GRAPH, queries=P.dumps(queries), where="the current front image", graph=P.dumps(graph)),
                 "demo": demo_text}
        return texts, [image_part(i) for i in images], objects, free

    def state_text(self):
        tcp, gripper = self.scene.proprio(self.obs["robot_state"])
        return P.fill(P.STATE, goal=self.goal, steps=self.steps, max_steps=P.MAX_STEPS, tcp=P.dumps(tcp), gripper=gripper)

    def results_text(self):
        if not self.results:
            return P.NO_RESULTS
        return P.fill(P.RESULTS, chars=P.EXECUTION_CHARS,
                      results="\n".join(result_line(e) for e in self.results[-P.MAX_RESULTS:]))

    # ---- model calls and records --------------------------------------------------------------------------------
    def ask(self, contents, tag, sent, n_images):
        """One model call on genai contents; sent is the new text of the last user turn, kept in transcript.json."""
        reply, content = self.llm.ask(contents, self.system, tag)
        self.calls.append({"tag": tag, "steps": self.steps, "sent": sent, "images": n_images, "reply": reply})
        self.counts["model_calls"] += 1
        self.save()
        return reply, content

    def event(self, name, **fields):
        self.events.append({"event": name, "steps": self.steps, **fields})
        self.counts[name] += 1

    def save(self):
        (self.dir / "transcript.json").write_text(json.dumps(
            {"arm": self.arm, "task": self.task, "episode": self.episode, "seed": self.seed, "goal": self.goal,
             "calls": self.calls, "events": self.events}, indent=1, default=str))


# ---- R1-Ep-Code, R1-Ep-ReKep, R2-REPL-CaPX ----------------------------------------------------------------------
class CodeArm(Controller):
    """R1-Ep-Code: the e5 X-Coro request (its probe ask replaced by this episode's observation and scene graph); the
    program is written once, before the first action, and runs to the end of the episode."""
    arm, structure, intro, fallback = "R1-Ep-Code", "coro", P.LIVE_INTRO, "until the episode ends"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.system, self.request = self.context["system_code"], self.context[f"request_{self.structure}"]
        self.digest = [image_part(base64.b64decode(f)) for f in self.context["digest_frames"]]
        self.findings = load_structure_check()

    def reset(self):
        self.chat, self.started, self.failed, self.error, self.turn = [], False, False, None, 0

    def summary(self):
        if self.process is None:
            return "no program running" if self.started else "program not written yet"
        try:
            return self.process.get_context_summary()
        except InfrastructureError:
            raise
        except Exception as exc:
            return f"summary not available: {error_text(exc, 500)}"

    def live(self, prefix=""):
        """(text, image parts) of the episode's start, after the request."""
        texts, images, _, _ = self.view()
        text = prefix + P.fill(P.LIVE, intro=self.intro, goal=self.goal, images=texts["images"], graph=texts["graph"],
                               demo=texts["demo"], repairs=P.MAX_REPAIRS, fallback=self.fallback,
                               last_line=self.context["graph_last_line"])
        return text, images

    def next_action(self):
        if not self.started:
            self.started = True
            text, images = self.live()
            started = self.write([self.request, *self.digest, text, *images], text, len(self.digest) + len(images),
                                 "program", self.initial)
            if started is None:
                self.event("no_program")
                return self.release()
            self.process, first = started
            return self.program_action(first)
        if self.process is None:
            return self.release()
        if self.error is not None:
            return self.abort(self.error)
        try:
            action = self.process.get_action()
            action.validate()
        except InfrastructureError:
            raise
        except Exception as exc:
            return self.abort(error_text(exc))
        return self.program_action(action)

    def abort(self, error):
        self.event("program_error", error=error[:1000])
        reason = P.fill(P.PROGRAM_ERROR, error=error)[:2000]
        return ExecutionAction(abort_reason=reason, step_budget=0), "abort", None

    def observed(self, step_idx, subgoal, public):
        if self.process is not None and self.error is None:
            try:
                self.process.update_step(step_idx, subgoal, public, current_obs=public)
            except InfrastructureError:
                raise
            except Exception as exc:
                self.error = error_text(exc)

    def write(self, parts, sent, n_images, tag, init_obs):
        """Asks for program.py, with MAX_REPAIRS corrections after a failed check: (started process, its first
        action), or None when no version passes."""
        self.chat.append(user(parts))
        for attempt in range(P.MAX_REPAIRS + 1):
            name = f"{tag}_{attempt}"
            reply, content = self.ask(self.chat, name, sent, n_images)
            self.chat.append(content)
            code = A.extract_code(reply)
            error, started = (P.NO_CODE, None) if code is None else self.check(code, name, init_obs)
            self.event("check", tag=name, passed=started is not None, error=None if started else error[:1000])
            if started is not None:
                return started
            if attempt < P.MAX_REPAIRS:
                sent = P.NO_CODE if code is None else self.context["repair"].format(error=error, filename="program.py")
                n_images = 0
                self.chat.append(user([sent]))
        return None

    def check(self, code, name, init_obs):
        """(first failing check's message, None) or (None, (started process, its first action))."""
        findings = self.findings(code, self.structure)
        if findings:
            return P.fill(P.CHECK_STRUCTURE, findings="\n".join(findings[:10])), None
        c = self.context
        entry = write_package(self.dir / name, {"kinematics.py": c["kinematics"], "camera.py": c["camera"],
                                                "program.py": code, "tracker.py": c["interpreters"][self.structure]})
        valid, error = CodeVerifier.verify_package(entry, self.caps)
        if not valid:
            return P.fill(P.CHECK_PREFLIGHT, error=error), None
        valid, error = CodeVerifier.verify_package(entry, self.caps, timeout=180, task_goals=[self.goal])
        if not valid:
            return P.fill(P.CHECK_GOAL, error=error), None
        process = None
        try:
            process = CandidateProcess(entry, self.program_vision, self.task, self.seed)
            process.set_task(self.goal, initial_obs=init_obs)
            first = process.get_action()
            first.validate()
        except InfrastructureError:
            if process is not None:
                process.close()
            raise
        except Exception as exc:
            if process is not None:
                process.close()
            return P.fill(P.CHECK_START, error=error_text(exc)), None
        return None, (process, first)


class ReKepArm(CodeArm):
    """R1-Ep-ReKep: as R1-Ep-Code with the e5 X-ReKep request and interpreter."""
    arm, structure = "R1-Ep-ReKep", "rekep"


class ReplArm(CodeArm):
    """R2-REPL-CaPX: the X-Coro request, with program.py rewritten turn by turn from the latest observation."""
    arm, intro, fallback = "R2-REPL-CaPX", P.REPL_INTRO, "for the rest of the episode"

    def reset(self):
        super().reset()
        self.done, self.end, self.turn_first, self.turn_actions = False, None, 0, 0

    def next_action(self):
        while not (self.failed or self.done):
            if self.process is None:
                if self.turn >= P.REPL_MAX_TURNS:
                    self.done = True
                    break
                started = self.new_turn()
                if started is None:
                    self.failed = True
                    self.event("no_program", turn=self.turn)
                    break
                self.process, action = started
            else:
                if self.error is not None:
                    self.end_turn(P.fill(P.TURN_RAISED, error=self.error), NO_SUMMARY)
                    continue
                if self.turn_actions >= P.REPL_MAX_ACTIONS:
                    self.end_turn(P.fill(P.TURN_FULL, n=self.turn_actions))
                    continue
                try:
                    action = self.process.get_action()
                    action.validate()
                except InfrastructureError:
                    raise
                except Exception as exc:
                    self.end_turn(P.fill(P.TURN_RAISED, error=error_text(exc)), NO_SUMMARY)
                    continue
            try:
                summary = self.process.get_context_summary()
            except InfrastructureError:
                raise
            except Exception as exc:
                self.end_turn(P.fill(P.TURN_RAISED, error=error_text(exc)), NO_SUMMARY)
                continue
            if summary.startswith("run() finished"):  # run() returned: the padding action is not sent
                self.end_turn(P.TURN_RETURNED, summary)
                continue
            return self.program_action(action, self.turn)
        return self.release()

    def end_turn(self, reason, summary=None):
        summary = self.summary() if summary is None else summary
        self.process.close()
        self.process, self.end = None, (reason, summary)
        self.event("turn_end", turn=self.turn, reason=reason[:500], actions=self.turn_actions)

    def new_turn(self):
        if self.turn == 0:
            prefix = P.fill(P.REPL_TURNS, max_actions=P.REPL_MAX_ACTIONS, max_turns=P.REPL_MAX_TURNS) + "\n\n"
            text, images = self.live(prefix)
            parts, n_images, init = [self.request, *self.digest, text, *images], len(self.digest) + len(images), self.initial
        else:
            texts, images, _, _ = self.view(demo=False)
            reason, summary = self.end
            left = P.REPL_MAX_TURNS - self.turn - 1
            lines = [result_line(e) for e in self.results[self.turn_first:]] or ["(none)"]
            text = P.fill(P.TURN_REPORT, turn=self.turn, reason=reason, chars=P.EXECUTION_CHARS, actions="\n".join(lines),
                          summary=summary, steps=self.steps, max_steps=P.MAX_STEPS, images=texts["images"],
                          graph=texts["graph"], turns_left=P.fill(P.TURNS_LEFT, n=left) if left else P.LAST_TURN,
                          next_turn=self.turn + 1, repairs=P.MAX_REPAIRS, last_line=self.context["graph_last_line"])
            parts, n_images = [text, *images], len(images)
            init = {**{k: self.obs.get(k) for k in TURN_OBS}, **{k: self.initial.get(k) for k in EPISODE_KEYS}}
        self.started, self.turn, self.error = True, self.turn + 1, None
        self.turn_first, self.turn_actions = len(self.results), 0
        return self.write(parts, text, n_images, f"turn{self.turn}", init)

    def observed(self, step_idx, subgoal, public):
        super().observed(step_idx, subgoal, public)
        self.turn_actions += self.process is not None


# ---- action arms ------------------------------------------------------------------------------------------------
def parse_memory(value):
    memory = value.get("memory", "")
    if not isinstance(memory, str):
        raise ValueError(f"memory must be text, got {memory!r:.100}")
    return memory[:P.MAX_MEMORY]


def parse_queries(value):
    queries = value.get("queries")
    if queries is None:
        return None
    if not (isinstance(queries, list) and 1 <= len(queries) <= P.MAX_QUERIES
            and all(isinstance(q, str) and q.strip() and len(q) <= P.MAX_QUERY_CHARS for q in queries)):
        raise ValueError(f"queries must be a list of 1 to {P.MAX_QUERIES} noun phrases of at most {P.MAX_QUERY_CHARS} "
                         f"characters, got {queries!r:.200}")
    return queries


def parse_list(value, key, low, high, convert):
    """value[key] as a list of low to high items, each through convert (its ValueError names the item)."""
    items = value.get(key)
    if not (isinstance(items, list) and low <= len(items) <= high):
        raise ValueError(f'"{key}" must be a list of {low} to {high} items, got {items!r:.200}')
    out = []
    for i, item in enumerate(items):
        try:
            out.append(convert(item))
        except ValueError as exc:
            raise ValueError(f"{key}[{i}]: {exc}") from None
    return out


class ActionArm(Controller):
    """Stateless calls: every call sends the static task context, then the decision's text and images."""
    tools, fmt = "tool_text_full", P.ACTION_FORMAT

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        c = self.context
        parts = [c["policy_facts"], P.fill(P.EPISODE, max_steps=P.MAX_STEPS)]
        if self.fmt:
            parts.append(P.fill(self.fmt, default_budget=A.DEFAULT_BUDGET))
        parts += [c[self.tools], P.fill(P.PERCEPTION, detector=c["detector"]), c["perc_text"],
                  P.fill(P.UPSTREAM, prompt=c["upstream_prompt"]), c["digest_text"]]
        self.static = "\n\n".join(parts)

    def reset(self):
        self.decisions, self.memory, self.queries = 0, "", None

    def memory_text(self):
        return P.fill(P.MEMORY, memory=self.memory) if self.memory else ""

    def decide(self, ask, images, parse, tag, reasks=P.MAX_REASKS):
        """parse(reply) of the first usable reply, re-asking up to `reasks` times; None when none is usable."""
        contents, sent, n_images = [user([self.static, ask, *images])], ask, len(images)
        for attempt in range(reasks + 1):
            reply, content = self.ask(contents, tag if attempt == 0 else f"{tag}_reask{attempt}", sent, n_images)
            try:
                return parse(reply)
            except ValueError as exc:
                error = str(exc)[:1000]
                self.event("unusable_reply", tag=tag, error=error)
                sent, n_images = P.fill(P.REASK, error=error), 0
                contents += [content, user([sent])]
        return None

    def failed_decision(self):
        self.event("decision_failed", decision=self.decisions)
        self.enqueue([A.release()], A.describe(A.release()))


class FullToolArm(ActionArm):
    """R3-Online-FullTool: one action per decision, with a memory note and the next scene graph's queries."""
    arm = "R3-Online-FullTool"

    def refill(self):
        if self.decisions >= P.R3_MAX_DECISIONS:
            return
        self.decisions += 1
        texts, images, _, _ = self.view(self.queries)
        self.queries = None
        ask = P.fill(P.R3_ASK, state=self.state_text(), k=self.decisions, max=P.R3_MAX_DECISIONS,
                     memory=self.memory_text(), results=self.results_text(), images=texts["images"], graph=texts["graph"],
                     demo=texts["demo"], max_memory=P.MAX_MEMORY, max_queries=P.MAX_QUERIES)
        value = self.decide(ask, images, self.parse, f"decision{self.decisions}")
        if value is None:
            return self.failed_decision()
        actions, self.memory, self.queries = value
        self.enqueue(actions, A.describe(actions[0]))

    @staticmethod
    def parse(reply):
        value = A.parse_reply(reply)
        if "action" not in value:
            raise ValueError('the JSON object has no "action" key')
        return A.to_actions(value["action"]), parse_memory(value), parse_queries(value)


class SketchArm(ActionArm):
    """R1-Ep-Sketch: one plan of actions, made before the first action and executed without further calls."""
    arm = "R1-Ep-Sketch"

    def refill(self):
        if self.decisions:
            return
        self.decisions = 1
        texts, images, _, _ = self.view()
        ask = P.fill(P.SKETCH_ASK, state=self.state_text(), images=texts["images"], graph=texts["graph"],
                     demo=texts["demo"], max=P.SKETCH_MAX_ACTIONS)
        plan = self.decide(ask, images, self.parse, "plan")
        if plan is None:
            self.event("decision_failed", decision=1)
            return
        for actions in plan:
            self.enqueue(actions, A.describe(actions[0]))

    @staticmethod
    def parse(reply):
        return parse_list(A.parse_reply(reply), "plan", 1, P.SKETCH_MAX_ACTIONS, A.to_actions)


class MokaArm(ActionArm):
    """R2-Online-MOKA: object-referenced steps, turned into motions from the scene graph shown with the decision."""
    arm, fmt = "R2-Online-MOKA", P.MOKA_FORMAT

    def refill(self):
        if self.decisions >= P.MOKA_MAX_CALLS:
            return
        self.decisions += 1
        texts, images, objects, free = self.view()
        ask = P.fill(P.MOKA_ASK, state=self.state_text(), k=self.decisions, max=P.MOKA_MAX_CALLS,
                     memory=self.memory_text(), results=self.results_text(), images=texts["images"], graph=texts["graph"],
                     demo=texts["demo"], max_memory=P.MAX_MEMORY, max_steps=P.MOKA_MAX_STEPS)
        value = self.decide(ask, images, lambda reply: self.parse(reply, objects, free), f"decision{self.decisions}")
        if value is None:
            return self.failed_decision()
        steps, self.memory = value
        for step, actions in steps:
            self.enqueue(actions, {**step, "executed_as": A.describe(actions[0])})

    @staticmethod
    def parse(reply, objects, free):
        value = A.parse_reply(reply)
        steps = parse_list(value, "steps", 1, P.MOKA_MAX_STEPS, lambda s: (s, A.moka_actions(s, objects, free)))
        return steps, parse_memory(value)


class FrozenProgramArm(ActionArm):
    """A frozen e5 X package (the PDDL or Hybrid base program) run in a CandidateProcess, as in tracker mode; the
    model is consulted only when the package's tracker.py is the arm's interpreter (not after a synthesis fallback)."""
    interpreter_key = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.interpreter = self.module.read_text()
        self.consulting = self.interpreter == self.context["interpreters"][self.interpreter_key]
        self.program = (self.module.parent / "program.py").read_text() if self.consulting else None

    def reset(self):
        super().reset()
        self.consults, self.executed = 0, 0

    def start(self):
        self.process = CandidateProcess(self.module, self.program_vision, self.task, self.seed)
        self.process.set_task(self.goal, initial_obs=self.initial)

    def summary(self):
        return f"{self.process.get_context_summary()}; {self.consults} model answers"

    def observed(self, step_idx, subgoal, public):
        self.process.update_step(step_idx, subgoal, public, current_obs=public)
        self.executed += 1


class PddlArm(FrozenProgramArm):
    """R2-Online-PDDL: the X-PDDL k1 program under pddl_online_tracker.py; the model corrects the planner's S."""
    arm, system, tools, fmt, interpreter_key = "R2-Online-PDDL", P.PDDL_SYSTEM, "tool_text_prim", None, "pddl_online"

    def reset(self):
        super().reset()
        self.domain, self.asked_own, self.previous = None, None, None

    def start(self):
        super().start()
        if self.consulting:
            self.domain = self.process.online_hook({"op": "domain"})

    def next_action(self):
        if self.consulting and self.consults < P.PDDL_MAX_CALLS:
            info = self.process.online_hook({"op": "predicates"})
            if self.executed == 0:
                trigger = P.PDDL_START
            elif info["own"] != self.asked_own:
                trigger = P.fill(P.PDDL_CHANGED, before=P.dumps(self.asked_own), after=P.dumps(info["own"]))
            elif info["would_stall"]:
                trigger = P.fill(P.PDDL_STALLED, name=info["next"], run=info["run"])
            else:
                trigger = None
            if trigger:
                self.consult(trigger, info)
        return self.program_action(self.process.get_action())

    def consult(self, trigger, info):
        self.consults, self.asked_own = self.consults + 1, info["own"]
        texts, images, _, _ = self.view()
        d = self.domain
        ask = P.fill(P.PDDL_ASK, program=self.program, interpreter=self.interpreter, goal_atoms=P.dumps(d["goal"]),
                     operators=P.dumps(d["operators"]), vocabulary=P.dumps(d["vocabulary"]), max_calls=P.PDDL_MAX_CALLS,
                     trigger=trigger, state=self.state_text(), own=P.dumps(info["own"]),
                     effective=P.dumps(info["effective"]), operator=info["operator"], run=info["run"],
                     stalls=info["stalls"], previous="none" if self.previous is None else P.dumps(self.previous),
                     results=self.results_text(), images=texts["images"], graph=texts["graph"], demo=texts["demo"])
        listed = self.decide(ask, images, self.parse, f"pddl{self.consults}", reasks=0)
        if listed is None:
            self.event("pddl_unchanged", trigger=trigger)
            return
        self.previous = listed
        after = self.process.online_hook({"op": "correct", "true": listed})
        self.event("pddl_correction", trigger=trigger, listed=listed, correction=after["correction"],
                   effective=after["effective"])

    def parse(self, reply):
        listed = A.parse_reply(reply).get("true")
        if not (isinstance(listed, list) and all(isinstance(a, str) for a in listed)):
            raise ValueError(f'"true" must be a list of predicate strings, got {listed!r:.200}')
        vocabulary = set(self.domain["vocabulary"])
        return sorted({a for a in listed if a in vocabulary})


class HybridArm(FrozenProgramArm):
    """R2-Hybrid-Guard: the X-TR k1 program; on its triggers the model lets the next action run or overrides it."""
    arm, system, tools, interpreter_key = "R2-Hybrid-Guard", P.HYBRID_SYSTEM, "tool_text_macro", "tr"

    def reset(self):
        super().reset()
        self.since, self.progress, self.empty_seen, self.watched = 0, [], 0, None

    def start(self):
        self.watched = WatchedVision(self.program_vision)
        self.process = CandidateProcess(self.module, self.watched, self.task, self.seed)
        self.process.set_task(self.goal, initial_obs=self.initial)

    def trigger(self):
        if not self.consulting or self.consults >= P.HYBRID_MAX_CALLS or (self.consults and self.since < P.HYBRID_COOLDOWN):
            return None
        if self.executed == 0 and has_frames(self.initial.get("demo_frames")):
            return P.HYBRID_START
        if len(self.progress) >= 2 and self.progress[-1] and self.progress[-2]:
            return P.HYBRID_STALL
        if len(self.watched.empty) > self.empty_seen:
            return P.fill(P.HYBRID_EMPTY, calls=", ".join(self.watched.empty[self.empty_seen:]))
        return None

    def next_action(self):
        if self.queue:
            return self.queue.pop(0)
        proposal = self.process.get_action()
        try:
            proposal.validate()
        except ValueError:
            return proposal, "program", None  # the runner rejects it: candidate_error, as in tracker mode
        trigger = None if proposal.abort_reason or proposal.stop_override else self.trigger()
        if trigger:
            override = self.consult(trigger, proposal)
            if override:
                for actions in override:
                    self.enqueue(actions, A.describe(actions[0]))
                return self.queue.pop(0)
        return self.program_action(proposal)

    def consult(self, trigger, proposal):
        """The override's actions (lists of ExecutionActions), or [] / None to continue."""
        self.consults += 1
        self.since, self.progress, self.empty_seen = 0, [], len(self.watched.empty)
        texts, images, _, _ = self.view()
        ask = P.fill(P.HYBRID_ASK, program=self.program, interpreter=self.interpreter, max_calls=P.HYBRID_MAX_CALLS,
                     max_disp=W.MAX_DISPLACEMENT, max_grip=W.MAX_GRIPPER_RANGE, cooldown=P.HYBRID_COOLDOWN,
                     trigger=trigger, state=self.state_text(), results=self.results_text(),
                     summary=self.process.get_context_summary(), proposal=P.dumps(A.describe(proposal, program=True)),
                     images=texts["images"], graph=texts["graph"], demo=texts["demo"],
                     max_override=P.HYBRID_MAX_OVERRIDE)
        override = self.decide(ask, images, self.parse, f"guard{self.consults}", reasks=0)
        self.event("guard", trigger=trigger, decision="override" if override else "continue",
                   actions=[A.describe(a[0]) for a in override or []])
        return override

    @staticmethod
    def parse(reply):
        value = A.parse_reply(reply)
        decision = value.get("decision")
        if decision == "continue":
            return []
        if decision != "override":
            raise ValueError(f'"decision" must be "continue" or "override", got {decision!r:.100}')
        return parse_list(value, "actions", 1, P.HYBRID_MAX_OVERRIDE, A.to_actions)

    def observed(self, step_idx, subgoal, public):
        super().observed(step_idx, subgoal, public)
        self.since += 1
        action = self.last["action"]
        if not W.is_wait(action):
            self.progress.append(self.scene.no_progress(self.last["state"], public))


CLASSES = {"R1-Ep-Code": CodeArm, "R1-Ep-ReKep": ReKepArm, "R1-Ep-Sketch": SketchArm, "R2-REPL-CaPX": ReplArm,
           "R2-Online-PDDL": PddlArm, "R2-Online-MOKA": MokaArm, "R2-Hybrid-Guard": HybridArm,
           "R3-Online-FullTool": FullToolArm}
assert set(CLASSES) == set(ARMS)


def make_controller(arm, llm, vision, context, phrases, caps, program_vision=None, module=None):
    if arm not in CLASSES:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    if (module is not None) != (arm in FROZEN_ARMS):
        raise ValueError(f"{arm} {'needs' if arm in FROZEN_ARMS else 'takes no'} frozen module")
    return CLASSES[arm](llm, vision, context, phrases, caps, program_vision=program_vision, module=module)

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

"""The eight r3c arms (docs/e6c_robodojo_parity_design.md section 3 C3): the e6 Track B controllers
(avo_vla/online/controllers.py) on the R-X3 program interface.

An arm turns each decision point into one validated action. Arm.step(obs, outcome) gets the program obs of the
decision (x3_contract.program_obs) and the outcome of the previous action (None at the first decision) and returns
(action, source). Everything outside the arm goes through a host (policy.R3CPolicy's Host; a fake one in test_r3c.py):

    host.ask(session, system, parts, tag) -> reply text  one model call; parts are str or {"png": bytes}; a session
    host.drop(session)                                    keeps its history until dropped
    host.detect(image, phrases) -> candidates             the harness's detect (not the program's budget)
    host.call(fn, *args)                                  one program call under the time limits
    host.validate(action) -> normalized action            x3_contract.validate_action; raises host.ProgramError
    host.load(name, text) / host.load_path(path)          x3_contract.load_program, timed into the budget
    host.static_problems(code), host.findings(code, form) the contract's static rules, r3b's structure check
    host.event(record), host.vision                       a transcript record; the program's vision

A program error of a running program (host.ProgramError from host.call or host.validate) propagates: the policy
ends the episode as a capability failure, as for R-X3. Only the start check of a code arm and the REPL turns catch
it. Pure apart from PIL (lazily, for the images): no XPolicyLab.
"""
import base64
import copy
import io
import json
import math
import re

from . import texts as T

BOX_COLORS = ("#ff00ff", "#00ffff", "#ffff00", "#ff8000", "#ffffff", "#8000ff")  # synthesize_x3.BOX_COLORS
JSON_BLOCK = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.S)
ARM_SIDES = ("left", "right")
ANGLES = ("pitch_deg", "roll_deg", "yaw_deg")


# ---- helpers ----------------------------------------------------------------------------------------------------
def png(frame):
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(frame).save(out, format="PNG")
    return out.getvalue()


def overlay(frame, candidates):
    """PNG of the frame with each candidate's box drawn and labeled with its number; lowest score first
    (synthesize_x3.overlay)."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    for c in reversed(candidates):
        r0, c0, r1, c1 = c["box"]
        color = BOX_COLORS[c["i"] % len(BOX_COLORS)]
        draw.rectangle([c0, r0, c1, r1], outline=color, width=2)
        label = str(c["i"])
        left, top, right, bottom = draw.textbbox((c0 + 2, r0 + 1), label)
        draw.rectangle([left - 1, top - 1, right + 1, bottom + 1], fill="#000000")
        draw.text((c0 + 2, r0 + 1), label, fill=color)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def rounded(candidate, index):
    """synthesize_x3.rounded: the candidate with its number first, floats to 2 places, list floats to ints."""
    out = {"i": index}
    for key, value in candidate.items():
        if isinstance(value, float):
            value = round(value, 2)
        elif isinstance(value, (list, tuple)):
            value = [round(v) if isinstance(v, float) else v for v in value]
        out[key] = value
    return out


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text or "", re.S)
    return max(blocks, key=len).strip() + "\n" if blocks else None


def parse_reply(text):
    """The first JSON object of a reply: from a ```json block, else the first decodable one in the text."""
    text = text or ""
    for block in JSON_BLOCK.findall(text):
        try:
            value = json.loads(block)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    decoder, start = json.JSONDecoder(), text.find("{")
    while start >= 0:
        try:
            value = decoder.raw_decode(text, start)[0]
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
        start = text.find("{", start + 1)
    raise ValueError("the reply contains no JSON object")


def bundle_text(text, source, source_line):
    """r3c_context.bundle_text: the interpreter with program.py on its SOURCE line."""
    out = text.replace(source_line + "\n", f"SOURCE = {source!r}\n")
    assert out.count("\n") == text.count("\n") and text.count(source_line + "\n") == 1
    return out


def real(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def arm_states(obs):
    return {side: dict(obs[side]) for side in ARM_SIDES}


def rounded_arms(obs):
    out = {}
    for side in ARM_SIDES:
        s = obs[side]
        out[side] = {**{a: round(s[a], 4) for a in ("x", "y", "z")}, **{a: round(s[a], 1) for a in ANGLES},
                     "gripper": round(s["gripper"], 3)}
    return out


def shown_action(action):
    """A normalized action as the model is shown it: without the keys that do not apply and without an empty note."""
    return {k: v for k, v in action.items() if v is not None and not (k == "note" and v == "")}


def compact_outcome(outcome):
    """An outcome as the model is shown it: without the trajectory and the fields the action already shows."""
    arrival = outcome.get("arrival_error")
    if arrival:
        arrival = {arm: {k: round(float(v), 3) for k, v in e.items()} for arm, e in arrival.items()}
    return {"requested_steps": outcome.get("requested_steps"), "executed_steps": outcome.get("executed_steps"),
            "status": outcome.get("status"), "detail": str(outcome.get("detail") or "")[:T.DETAIL_CHARS],
            "arrival_error": arrival or None}


def no_progress(at, trajectory):
    """True when, over the trajectory, both grasp points stayed within HYBRID_MAX_DISP m of where the action started
    and each jaw value (the start included) spanned less than HYBRID_MAX_GRIP; an empty trajectory made none."""
    for side in ARM_SIDES:
        start = [at[side][a] for a in ("x", "y", "z")]
        grips = [at[side]["gripper"]]
        for entry in trajectory:
            if math.dist(start, [entry[side][a] for a in ("x", "y", "z")]) > T.HYBRID_MAX_DISP:
                return False
            grips.append(entry[side]["gripper"])
        if max(grips) - min(grips) >= T.HYBRID_MAX_GRIP:
            return False
    return True


def counted(action):
    """Hybrid's stall rule counts policy actions and moves that name a position or an angle."""
    if action["control"] == "policy":
        return True
    return action["control"] == "move" and any(not k.endswith("_gripper") for k in action["targets"])


def parse_memory(value):
    memory = value.get("memory", "")
    if not isinstance(memory, str):
        raise ValueError(f"memory must be text, got {memory!r:.100}")
    return memory[:T.MAX_MEMORY]


def parse_queries(value):
    """The next view's detector phrases; None (the first decision's phrases) when absent or an empty list."""
    queries = value.get("queries")
    if queries is None or queries == []:
        return None
    if not (isinstance(queries, list) and len(queries) <= T.MAX_QUERIES
            and all(isinstance(q, str) and q.strip() and len(q) <= T.MAX_QUERY_CHARS for q in queries)):
        raise ValueError(f"queries must be a list of up to {T.MAX_QUERIES} noun phrases of at most "
                         f"{T.MAX_QUERY_CHARS} characters, got {queries!r:.200}")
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


class WatchedVision:
    """The program's vision for the Hybrid base program: counts the detect calls that returned no candidates."""

    def __init__(self, vision):
        self.vision, self.empty = vision, 0

    def detect(self, *args, **kwargs):
        result = self.vision.detect(*args, **kwargs)
        if not result:
            self.empty += 1
        return result


# ---- the arms ---------------------------------------------------------------------------------------------------
class Arm:
    key, system = None, T.ACTION_SYSTEM

    def __init__(self, host, context, phrases):
        self.host, self.context, self.phrases = host, context, list(phrases)
        self.vision = host.vision
        self.results, self.last, self.views, self.counts = [], None, 0, {}

    @property
    def name(self):
        return T.ARMS[self.key]

    def step(self, obs, outcome):
        if outcome is not None:
            self.results.append({"action": self.last["shown"], "outcome": compact_outcome(outcome)})
            self.observed(obs, outcome)
        action, source, shown = self.next_action(obs)
        self.last = {"action": action, "source": source, "shown": shown, "at": arm_states(obs)}
        return action, source

    def observed(self, obs, outcome):
        pass

    def next_action(self, obs):
        raise NotImplementedError

    def fallback(self):
        action = self.host.validate(dict(T.FALLBACK))
        return action, "fallback", shown_action(action)

    def program_action(self, action):
        return action, "program", shown_action(action)

    def model_action(self, value):
        """A model's action, validated as a program's; ValueError if it cannot be used."""
        if not isinstance(value, dict):
            raise ValueError(f"an action must be a JSON object, got {value!r:.200}")
        try:
            return self.host.validate(value)
        except self.host.ProgramError as exc:
            raise ValueError(str(exc)) from None

    def event(self, name, **fields):
        self.counts[name] = self.counts.get(name, 0) + 1
        self.host.event({"event": name, **fields})

    def stats(self):
        return {"arm": self.name, "views": self.views, "events": dict(self.counts)}

    # ---- what the model is shown --------------------------------------------------------------------------------
    def view(self, obs, queries=None):
        """(text, 6 PNGs, candidates per camera): the harness's detect on the three current frames, numbered from 1
        across them."""
        phrases, rows, lines, n = list(queries or self.phrases), {}, [], 0
        for cam in T.CAMERAS:
            found = self.host.detect(obs["images"][cam], phrases)
            rows[cam] = [rounded(c, n + k + 1) for k, c in enumerate(found)]
            n += len(found)
            lines.append(f"{cam}: {T.dumps(rows[cam])}")
        images = [png(obs["images"][c]) for c in T.CAMERAS] + [overlay(obs["images"][c], rows[c]) for c in T.CAMERAS]
        self.views += 1
        return T.fill(T.VIEW, phrases=json.dumps(phrases), candidates="\n".join(lines)), images, rows

    def state_text(self, obs):
        return T.fill(T.STATE, env_step=obs["env_step"], step_lim=obs["step_lim"], remaining=obs["remaining_steps"],
                      arms=T.dumps(rounded_arms(obs)))

    def results_text(self):
        if not self.results:
            return T.NO_RESULTS
        return T.fill(T.RESULTS, results="\n".join("- " + T.dumps(e) for e in self.results[-T.MAX_RESULTS:]))


def image_parts(images):
    return [{"png": i} for i in images]


# ---- RD-R1-Ep-Code, RD-R1-Ep-ReKep, RD-R2-REPL-CaPX --------------------------------------------------------------
class CodeArm(Arm):
    """RD-R1-Ep-Code: the r3b R-Coro request, then this episode's observation; program.py is written once, before
    the first action, and runs to the end of the episode."""
    key, form, intro, fallback_text, session = "code", "coro", T.LIVE_INTRO, T.R1_FALLBACK, "program"

    def __init__(self, host, context, phrases):
        super().__init__(host, context, phrases)
        self.system, self.request = context["system_code"], context[f"request_{self.form}"]
        self.digest = [base64.b64decode(f) for f in context["digest_frames"]]
        self.interpreter = context["interpreters"][self.form]
        self.program, self.started, self.error, self.versions = None, False, None, 0

    def live(self, obs, prefix=""):
        view, images, _ = self.view(obs)
        text = prefix + T.fill(T.LIVE, intro=self.intro, state=self.state_text(obs), view=view, repairs=T.MAX_REPAIRS,
                               fallback=self.fallback_text, last_line=self.context["last_line"])
        return [self.request, *image_parts(self.digest), text, *image_parts(images)]

    def next_action(self, obs):
        if not self.started:
            self.started = True
            started = self.write(self.live(obs), "program", obs)
            self.host.drop(self.session)
            if started is None:
                self.event("no_program")
                return self.fallback()
            self.program, first = started
            return self.program_action(first)
        if self.program is None:
            return self.fallback()
        return self.program_action(self.host.validate(self.host.call(self.program.get_action)))

    def observed(self, obs, outcome):
        if self.program is not None:
            self.host.call(self.program.update_step, copy.deepcopy(outcome), copy.deepcopy(obs), self.vision)

    def write(self, parts, tag, obs):
        """Asks for program.py, with MAX_REPAIRS corrections after a failed check: (running program, its first
        action), or None when no version passes."""
        for attempt in range(T.MAX_REPAIRS + 1):
            name = f"{tag}_{attempt}"
            reply = self.host.ask(self.session, self.system, parts, name)
            code = extract_code(reply)
            self.versions += code is not None
            error, started = (T.NO_CODE, None) if code is None else self.check(code, name, obs)
            self.event("check", tag=name, passed=started is not None, error=None if started else error[:1000])
            if started is not None:
                return started
            parts = [T.NO_CODE if code is None else self.context["repair"].format(error=error)]
        return None

    def check(self, code, name, obs):
        """(first failing check's message, None) or (None, (running program, its first action))."""
        problems = self.host.static_problems(code)
        if problems:
            return T.fill(T.CHECK_STATIC, problems="; ".join(problems[:10])), None
        findings = self.host.findings(code, self.form)
        if findings:
            return T.fill(T.CHECK_STRUCTURE, findings="\n".join(findings[:10])), None
        where = "Program()"
        try:
            program = self.host.load(name, bundle_text(self.interpreter, code, self.context["source_line"]))
            where = "set_task"
            self.host.call(program.set_task, obs["instruction"], copy.deepcopy(obs), self.vision)
            where = "get_action"
            action = self.host.call(program.get_action)
            where = "the returned action"
            action = self.host.validate(action)
        except self.host.ProgramError as exc:
            return T.fill(T.CHECK_START, where=where, error=str(exc)[:2000]), None
        return None, (program, action)

    def stats(self):
        return {**super().stats(), "versions": self.versions, "running": self.program is not None}


class ReKepArm(CodeArm):
    """RD-R1-Ep-ReKep: as RD-R1-Ep-Code with the r3b R-ReKep request and interpreter."""
    key, form = "rekep", "rekep"


class ReplArm(CodeArm):
    """RD-R2-REPL-CaPX: the R-Coro request, with program.py rewritten turn by turn from the latest observation."""
    key, intro, fallback_text, session = "repl", T.REPL_INTRO, T.REPL_FALLBACK, "repl"

    def __init__(self, host, context, phrases):
        super().__init__(host, context, phrases)
        self.turn, self.done, self.failed, self.end, self.turn_first, self.turn_actions = 0, False, False, None, 0, 0
        self.closed = False

    def next_action(self, obs):
        while not (self.failed or self.done):
            if self.program is None:
                if self.turn >= T.REPL_MAX_TURNS:
                    self.done = True
                    break
                started = self.new_turn(obs)
                if started is None:
                    self.failed = True
                    self.event("no_program", turn=self.turn)
                    break
                self.program, action = started
            else:
                if self.error is not None:
                    self.end_turn(T.fill(T.TURN_RAISED, where="update_step", error=self.error))
                    continue
                if self.turn_actions >= T.REPL_MAX_ACTIONS:
                    self.end_turn(T.fill(T.TURN_FULL, n=self.turn_actions))
                    continue
                where = "get_action"
                try:
                    action = self.host.call(self.program.get_action)
                    where = "the returned action"
                    action = self.host.validate(action)
                except self.host.ProgramError as exc:
                    self.end_turn(T.fill(T.TURN_RAISED, where=where, error=str(exc)[:2000]))
                    continue
            if getattr(self.program, "finished", False):  # run() returned: the interpreter's idle action is not sent
                self.end_turn(T.TURN_RETURNED)
                continue
            return self.program_action(action)
        if not self.closed:
            self.closed = True
            self.host.drop(self.session)
        return self.fallback()

    def end_turn(self, reason):
        self.program, self.end = None, reason
        self.event("turn_end", turn=self.turn, reason=reason[:500], actions=self.turn_actions)

    def new_turn(self, obs):
        if self.turn == 0:
            prefix = T.fill(T.REPL_TURNS, max_actions=T.REPL_MAX_ACTIONS, max_turns=T.REPL_MAX_TURNS) + "\n\n"
            parts = self.live(obs, prefix)
        else:
            view, images, _ = self.view(obs)
            left = T.REPL_MAX_TURNS - self.turn - 1
            lines = ["- " + T.dumps(e) for e in self.results[self.turn_first:]] or ["(none)"]
            text = T.fill(T.TURN_REPORT, turn=self.turn, reason=self.end, actions="\n".join(lines),
                          state=self.state_text(obs), view=view,
                          turns_left=T.fill(T.TURNS_LEFT, n=left) if left else T.LAST_TURN, next_turn=self.turn + 1,
                          repairs=T.MAX_REPAIRS, last_line=self.context["last_line"])
            parts = [text, *image_parts(images)]
        self.turn, self.error, self.turn_first, self.turn_actions = self.turn + 1, None, len(self.results), 0
        return self.write(parts, f"turn{self.turn}", obs)

    def observed(self, obs, outcome):
        if self.program is not None and self.error is None:
            try:
                super().observed(obs, outcome)
            except self.host.ProgramError as exc:
                self.error = str(exc)[:2000]
        self.turn_actions += self.program is not None

    def stats(self):
        return {**super().stats(), "turns": self.turn, "failed": self.failed}


# ---- action arms ------------------------------------------------------------------------------------------------
class ActionArm(Arm):
    """Stateless calls: each decision is a session of its own, the static task context then the decision's text
    and images, with up to MAX_REASKS re-asks after an unusable reply."""
    fmt = "actions"

    def __init__(self, host, context, phrases):
        super().__init__(host, context, phrases)
        c, p = context, context["pieces"]
        blocks = [T.fill(T.EPISODE, task=c["task"], instruction=c["instruction"], step_lim=c["step_lim"],
                         hz=f"{c['control_hz']:g}"),
                  T.fill(T.RECIPE, recipe=p["recipe"]), T.fill(T.ROBOT, notes=p["notes"])]
        if self.fmt == "actions":
            blocks.append(T.fill(T.ACTIONS, control_lines=p["control_lines"]))
        elif self.fmt == "program":
            blocks.append(T.fill(T.PROGRAM_ACTIONS, control_lines=p["control_lines"]))
        else:
            blocks.append(T.fill(T.MOKA_FORMAT, max_offset=T.MOKA_MAX_OFFSET, control_lines=p["control_lines"]))
        blocks += [T.fill(T.OUTCOME, status_line=p["status_line"], detail_line=p["detail_line"],
                          arrival_line=p["arrival_line"]),
                   T.fill(T.ARM_STATE, state_line=p["state_line"]), T.fill(T.PERCEPTION, detect_par=p["detect_par"]),
                   p["digest_par"]]
        self.static = "\n\n".join(blocks)
        self.queue, self.decisions, self.memory, self.queries = [], 0, "", None

    def next_action(self, obs):
        if not self.queue:
            self.refill(obs)
        return self.queue.pop(0) if self.queue else self.fallback()

    def refill(self, obs):
        pass

    def memory_text(self):
        return T.fill(T.MEMORY, memory=self.memory) if self.memory else ""

    def decide(self, ask, images, parse, tag, reasks=T.MAX_REASKS):
        """parse(reply) of the first usable reply, re-asking up to `reasks` times; None when none is usable."""
        parts = [self.static, ask, *image_parts(images)]
        try:
            for attempt in range(reasks + 1):
                reply = self.host.ask(tag, self.system, parts, tag if attempt == 0 else f"{tag}_reask{attempt}")
                try:
                    return parse(reply)
                except ValueError as exc:
                    error = str(exc)[:1000]
                    self.event("unusable_reply", tag=tag, error=error)
                    parts = [T.fill(T.REASK, error=error)]
            return None
        finally:
            self.host.drop(tag)

    def failed_decision(self):
        self.event("decision_failed", decision=self.decisions)
        action = self.host.validate(dict(T.FAILED_DECISION))
        self.queue.append((action, "failed", shown_action(action)))

    def stats(self):
        return {**super().stats(), "decisions": self.decisions}


class FullToolArm(ActionArm):
    """RD-R3-Online-FullTool: one action per decision, with a memory note and the next view's detector phrases."""
    key = "fulltool"

    def refill(self, obs):
        if self.decisions >= T.R3_MAX_DECISIONS:
            return
        self.decisions += 1
        view, images, _ = self.view(obs, self.queries)
        self.queries = None
        ask = T.fill(T.R3_ASK, state=self.state_text(obs), k=self.decisions, max=T.R3_MAX_DECISIONS,
                     memory=self.memory_text(), results=self.results_text(), view=view, max_memory=T.MAX_MEMORY,
                     max_queries=T.MAX_QUERIES)
        value = self.decide(ask, images, self.parse, f"decision{self.decisions}")
        if value is None:
            return self.failed_decision()
        action, self.memory, self.queries = value
        self.queue.append((action, "model", shown_action(action)))

    def parse(self, reply):
        value = parse_reply(reply)
        if "action" not in value:
            raise ValueError('the JSON object has no "action" key')
        return self.model_action(value["action"]), parse_memory(value), parse_queries(value)


class SketchArm(ActionArm):
    """RD-R1-Ep-Sketch: one plan of actions, made before the first action and executed without further calls."""
    key = "sketch"

    def refill(self, obs):
        if self.decisions:
            return
        self.decisions = 1
        view, images, _ = self.view(obs)
        ask = T.fill(T.SKETCH_ASK, state=self.state_text(obs), view=view, max=T.SKETCH_MAX_ACTIONS)
        plan = self.decide(ask, images, self.parse, "plan")
        if plan is None:
            self.event("decision_failed", decision=1)
            return
        self.queue += [(a, "model", shown_action(a)) for a in plan]

    def parse(self, reply):
        return parse_list(parse_reply(reply), "plan", 1, T.SKETCH_MAX_ACTIONS, self.model_action)


class MokaArm(ActionArm):
    """RD-R2-Online-MOKA: steps given as offsets from the grasp points at the decision, about numbered candidates."""
    key, fmt = "moka", "moka"
    MOVE_NEEDS, MOVE_MAY = {"op", "arm", "offset", "object"}, {"gripper", *ANGLES}

    def refill(self, obs):
        if self.decisions >= T.MOKA_MAX_CALLS:
            return
        self.decisions += 1
        view, images, rows = self.view(obs)
        at, n = arm_states(obs), sum(len(r) for r in rows.values())
        ask = T.fill(T.MOKA_ASK, state=self.state_text(obs), k=self.decisions, max=T.MOKA_MAX_CALLS,
                     memory=self.memory_text(), results=self.results_text(), view=view, max_memory=T.MAX_MEMORY,
                     max_steps=T.MOKA_MAX_STEPS)
        value = self.decide(ask, images, lambda reply: self.parse(reply, at, n), f"decision{self.decisions}")
        if value is None:
            return self.failed_decision()
        steps, self.memory = value
        self.queue += [(action, "model", {**step, "executed_as": shown_action(action)}) for step, action in steps]

    def parse(self, reply, at, n):
        value = parse_reply(reply)
        steps = parse_list(value, "steps", 1, T.MOKA_MAX_STEPS, lambda s: (s, self.step_action(s, at, n)))
        return steps, parse_memory(value)

    def step_action(self, step, at, n):
        if not isinstance(step, dict):
            raise ValueError(f"a step must be a JSON object, got {step!r:.200}")
        op, keys = step.get("op"), set(step)
        if op in ("policy", "hold"):
            if keys != {"op", "steps"}:
                raise ValueError(f'a {op} step has exactly the keys "op" and "steps", got {sorted(keys)}')
            return self.model_action({"control": op, "steps": step["steps"]})
        if op not in ("move", "gripper"):
            raise ValueError(f'"op" must be "move", "gripper", "policy" or "hold", got {op!r:.100}')
        arm = step.get("arm")
        if arm not in ARM_SIDES:
            raise ValueError(f'"arm" must be "left" or "right", got {arm!r:.100}')
        if op == "gripper":
            if keys != {"op", "arm", "value"}:
                raise ValueError(f'a gripper step has exactly the keys "op", "arm" and "value", got {sorted(keys)}')
            if not (real(step["value"]) and 0 <= step["value"] <= 1):
                raise ValueError(f'"value" must be a number from 0 to 1, got {step["value"]!r:.100}')
            return self.model_action({"control": "move", "targets": {f"{arm}_gripper": step["value"]}})
        if not self.MOVE_NEEDS <= keys <= self.MOVE_NEEDS | self.MOVE_MAY:
            raise ValueError(f'a move step has the keys "op", "arm", "offset", "object" and optionally "gripper", '
                             f'"pitch_deg", "roll_deg", "yaw_deg"; got {sorted(keys)}')
        offset, obj = step["offset"], step["object"]
        if not (isinstance(offset, list) and len(offset) == 3
                and all(real(d) and abs(d) <= T.MOKA_MAX_OFFSET for d in offset)):
            raise ValueError(f'"offset" must be [dx, dy, dz], each a number within +-{T.MOKA_MAX_OFFSET}, '
                             f'got {offset!r:.200}')
        if obj is not None and not (type(obj) is int and 1 <= obj <= n):
            raise ValueError(f'"object" must be a candidate number from the view (1 to {n}) or null, got {obj!r:.100}')
        targets = {f"{arm}_{a}": round(at[arm][a] + d, 4) for a, d in zip(("x", "y", "z"), offset)}
        targets.update({f"{arm}_{k}": step[k] for k in sorted(self.MOVE_MAY) if k in step})
        return self.model_action({"control": "move", "targets": targets})


class FrozenArm(ActionArm):
    """A frozen r3b k1 program (the PDDL or Hybrid base) run like an R-X3 program; the model is consulted only when
    its interpreter is the arm's (not after a synthesis fallback)."""
    interpreter_key = None

    def __init__(self, host, context, phrases, base):
        """base: {"program": program.py text, "path": the interpreter.py to load, "consulting": bool}."""
        super().__init__(host, context, phrases)
        self.program_text, self.path, self.consulting = base["program"], base["path"], bool(base["consulting"])
        self.interpreter = context["interpreters"][self.interpreter_key]
        self.program_vision, self.program, self.consults, self.executed = self.vision, None, 0, 0

    def start(self, obs):
        self.program = self.host.load_path(self.path)
        self.host.call(self.program.set_task, obs["instruction"], copy.deepcopy(obs), self.program_vision)

    def observed(self, obs, outcome):
        self.host.call(self.program.update_step, copy.deepcopy(outcome), copy.deepcopy(obs), self.program_vision)
        self.executed += 1

    def stats(self):
        return {**super().stats(), "consulting": self.consulting, "consults": self.consults}


class PddlArm(FrozenArm):
    """RD-R2-Online-PDDL: the R-PDDL k1 program under pddl_online.py; the model corrects the planner's S."""
    key, system, fmt, interpreter_key = "pddl", T.PDDL_SYSTEM, "program", "pddl_online"

    def __init__(self, *args):
        super().__init__(*args)
        self.domain, self.asked_own, self.previous = None, None, None

    def next_action(self, obs):
        if self.program is None:
            self.start(obs)
            if self.consulting:
                self.domain = self.host.call(self.program.online_hook, {"op": "domain"})
        if self.consulting and self.consults < T.PDDL_MAX_CALLS:
            info = self.host.call(self.program.online_hook, {"op": "predicates"})
            if self.executed == 0:
                trigger = T.PDDL_START
            elif info["own"] != self.asked_own:
                trigger = T.fill(T.PDDL_CHANGED, before=T.dumps(self.asked_own), after=T.dumps(info["own"]))
            elif info["would_stall"]:
                trigger = T.fill(T.PDDL_STALLED, name=info["next"], run=info["run"])
            else:
                trigger = None
            if trigger:
                self.consult(obs, trigger, info)
        return self.program_action(self.host.validate(self.host.call(self.program.get_action)))

    def consult(self, obs, trigger, info):
        self.consults, self.asked_own = self.consults + 1, info["own"]
        view, images, _ = self.view(obs)
        d = self.domain
        ask = T.fill(T.PDDL_ASK, program=self.program_text, interpreter=self.interpreter,
                     goal_atoms=T.dumps(d["goal"]), operators=T.dumps(d["operators"]),
                     vocabulary=T.dumps(d["vocabulary"]), max_calls=T.PDDL_MAX_CALLS, trigger=trigger,
                     state=self.state_text(obs), own=T.dumps(info["own"]), effective=T.dumps(info["effective"]),
                     operator=info["operator"] or "none", run=info["run"], stalls=info["stalls"],
                     previous="none" if self.previous is None else T.dumps(self.previous),
                     results=self.results_text(), view=view)
        listed = self.decide(ask, images, self.parse, f"pddl{self.consults}", reasks=0)
        if listed is None:
            self.event("pddl_unchanged", trigger=trigger[:300])
            return
        self.previous = listed
        after = self.host.call(self.program.online_hook, {"op": "correct", "true": listed})
        self.event("pddl_correction", trigger=trigger[:300], listed=listed, correction=after["correction"],
                   effective=after["effective"])

    def parse(self, reply):
        listed = parse_reply(reply).get("true")
        if not (isinstance(listed, list) and all(isinstance(a, str) for a in listed)):
            raise ValueError(f'"true" must be a list of predicate strings, got {listed!r:.200}')
        vocabulary = set(self.domain["vocabulary"])
        return sorted({a for a in listed if a in vocabulary})


class HybridArm(FrozenArm):
    """RD-R2-Hybrid-Guard: the R-TR k1 program; on its triggers the model lets the next action run or overrides it."""
    key, system, interpreter_key = "hybrid", T.HYBRID_SYSTEM, "tr"

    def __init__(self, *args):
        super().__init__(*args)
        self.program_vision = WatchedVision(self.vision)
        self.since, self.progress, self.empty_seen, self.refused, self.overrides = 0, [], 0, None, 0

    def trigger(self):
        if not self.consulting or self.consults >= T.HYBRID_MAX_CALLS or (self.consults and self.since < T.HYBRID_COOLDOWN):
            return None
        if self.refused:
            return T.fill(T.HYBRID_REFUSED, status=self.refused[0], detail=self.refused[1])
        if len(self.progress) >= 2 and self.progress[-1] and self.progress[-2]:
            return T.HYBRID_STALL
        if self.program_vision.empty > self.empty_seen:
            return T.fill(T.HYBRID_EMPTY, n=self.program_vision.empty - self.empty_seen)
        return None

    def next_action(self, obs):
        if self.program is None:
            self.start(obs)
        if self.queue:
            return self.queue.pop(0)
        proposal = self.host.validate(self.host.call(self.program.get_action))
        trigger = self.trigger()
        if trigger:
            override = self.consult(obs, trigger, proposal)
            if override:
                self.overrides += 1
                self.queue = [(a, "override", shown_action(a)) for a in override]
                return self.queue.pop(0)
        return self.program_action(proposal)

    def consult(self, obs, trigger, proposal):
        """The override's actions, or [] / None to continue."""
        self.consults += 1
        self.since, self.progress, self.empty_seen = 0, [], self.program_vision.empty
        view, images, _ = self.view(obs)
        ask = T.fill(T.HYBRID_ASK, program=self.program_text, interpreter=self.interpreter,
                     max_calls=T.HYBRID_MAX_CALLS, max_disp=T.HYBRID_MAX_DISP, max_grip=T.HYBRID_MAX_GRIP,
                     cooldown=T.HYBRID_COOLDOWN, trigger=trigger, state=self.state_text(obs),
                     results=self.results_text(), rule=T.dumps(self.program.last), run=self.program.run,
                     timeouts=self.program.timeouts, proposal=T.dumps(shown_action(proposal)), view=view,
                     max_override=T.HYBRID_MAX_OVERRIDE)
        override = self.decide(ask, images, self.parse, f"guard{self.consults}", reasks=0)
        self.event("guard", trigger=trigger[:300], decision="override" if override else "continue",
                   actions=[shown_action(a) for a in override or []])
        return override

    def parse(self, reply):
        value = parse_reply(reply)
        decision = value.get("decision")
        if decision == "continue":
            return []
        if decision != "override":
            raise ValueError(f'"decision" must be "continue" or "override", got {decision!r:.100}')
        return parse_list(value, "actions", 1, T.HYBRID_MAX_OVERRIDE, self.model_action)

    def observed(self, obs, outcome):
        action, self.refused = self.last["action"], None
        if outcome["status"] in ("unreachable", "invalid"):
            self.refused = (outcome["status"], str(outcome.get("detail") or "")[:T.DETAIL_CHARS])
        elif counted(action):
            self.progress.append(no_progress(self.last["at"], outcome["trajectory"]))
        super().observed(obs, outcome)
        self.since += 1

    def stats(self):
        return {**super().stats(), "overrides": self.overrides, "empty_detects": self.program_vision.empty}


CLASSES = {"code": CodeArm, "rekep": ReKepArm, "sketch": SketchArm, "repl": ReplArm, "pddl": PddlArm,
           "moka": MokaArm, "hybrid": HybridArm, "fulltool": FullToolArm}
assert set(CLASSES) == set(T.ARMS) and all(c.key == k for k, c in CLASSES.items())


def make_arm(key, host, context, phrases, base=None):
    if key not in CLASSES:
        raise ValueError(f"arm must be one of {sorted(CLASSES)}, got {key!r}")
    if (base is not None) != (key in T.BASE_ARMS):
        raise ValueError(f"{key} {'needs' if key in T.BASE_ARMS else 'takes no'} base program")
    if base is not None:
        return CLASSES[key](host, context, phrases, base)
    return CLASSES[key](host, context, phrases)

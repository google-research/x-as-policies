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
"""What a model is told before it writes or revises policy code, and how its reply is read.

build_context(...) assembles one text: the program contract (or the rules of a structured form), the benchmark's
facts about the robot and its actions, the vision tools, optional skill cards, and the task. extract_code(reply)
takes the program out of a reply; failure_report(row) turns one failed training episode into a few lines.
"""
import json
import re

from x_harness.program import forms
from x_harness.program.contract import CONTRACT_TEXT
from x_harness.program.host import DEFAULT_IMPORTS

REPORTS_PER_ROUND = 3           # failed training episodes shown in one evolution round
NOTES_MAX_CHARS = 3000          # the notes a model carries from round to round
REPORT_ACTIONS = 6              # the last actions of an episode shown in its report
_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
_NOTES = re.compile(r"^NOTES:[ \t]*\n(.*?)(?=^```|\Z)", re.S | re.M)


def build_context(benchmark, task, *, form="freeform", episode=None, vision=None, skill_cards=None, extra=None):
    """The text a model reads before writing policy code for one task. episode: a live training episode, for
    benchmarks whose facts depend on the scene; skill_cards: text from x_harness.tools.skill_cards; extra: any
    further sections (strings)."""
    form = forms.canonical(form)
    parts = ["== THE PROGRAM CONTRACT ==\n" + CONTRACT_TEXT]
    if form != "freeform":
        parts.append(f"== THE FORM TO WRITE: {form} (it replaces the class above) ==\n" + forms.GUIDE[form])
    parts.append("Allowed imports: " + ", ".join(DEFAULT_IMPORTS) + ".")
    facts = episode.describe() if episode is not None and hasattr(episode, "describe") else benchmark.describe(task)
    parts.append("== THE ROBOT AND ITS ACTIONS ==\n" + facts)
    vision = vision if vision is not None else benchmark.make_vision(task)
    if hasattr(vision, "describe"):
        parts.append("== VISION AND TOOLS ==\n" + vision.describe())
    if skill_cards is not None:
        cards_text = skill_cards.prompt_text(task) if hasattr(skill_cards, "prompt_text") else str(skill_cards)
        cards_text = cards_text.strip()
        if cards_text:
            if cards_text.startswith("== SKILL CARDS"):
                parts.append(cards_text)
            else:
                parts.append("== SKILL CARDS (helpers and lessons from other tasks) ==\n" + cards_text)
    parts += list(extra or [])
    instruction = episode.instruction if episode is not None else (
        benchmark.task_instruction(task) if hasattr(benchmark, "task_instruction") else None)
    parts.append(f"== THE TASK ==\nTask: {task}." + (f" Instruction: {instruction}" if instruction else ""))
    return "\n\n".join(parts)


def extract_code(reply):
    """The program in a model's reply: the last ```python block, or the whole reply when it has no block and looks
    like a module. None when there is no program."""
    blocks = _BLOCK.findall(reply or "")
    if blocks:
        return blocks[-1].strip("\n") + "\n"
    text = (reply or "").strip()
    return text + "\n" if text.startswith(("class Program", "import ", "from ", "def ", '"""')) else None


def extract_notes(reply):
    """The notes a reply wants kept for later rounds (a "NOTES:" section before the code), cut to NOTES_MAX_CHARS."""
    found = _NOTES.search(reply or "")
    return found.group(1).strip()[:NOTES_MAX_CHARS] if found else None


def _short(value, limit=160):
    text = json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def failure_report(row):
    """A failed training episode as a few lines: how it ended, the program's error if any, task progress, and its
    last actions with their outcomes (from the benchmark's diagnostics, training split only)."""
    lines = [f"Seed {row.get('seed')}: {row.get('status')} after {row.get('steps')} of {row.get('budget')} steps"
             + (f", task progress {row['progress']:.2f}" if row.get("progress") is not None else "") + "."]
    if row.get("program_error"):
        lines.append(f"  Program error: {row['program_error'][:400]}")
    diag = row.get("diagnostics") if isinstance(row.get("diagnostics"), dict) else {}
    skip = ("actions", "task", "seed", "success", "steps", "budget", "progress")
    facts = {k: v for k, v in diag.items() if k not in skip and (
        not isinstance(v, (list, dict)) or (isinstance(v, list) and len(v) <= 4))}
    if facts:
        lines.append("  At the end: " + _short(facts, 400))
    for entry in list(diag.get("actions") or [])[-REPORT_ACTIONS:]:
        outcome = entry.get("outcome") or entry.get("report") or {}
        lines.append(f"  step {entry.get('start_step')}: {_short(entry.get('action'))} -> "
                     + _short({k: outcome.get(k) for k in ("status", "steps", "success", "holding", "tcp_xyz")
                               if k in outcome}))
    return "\n".join(lines)

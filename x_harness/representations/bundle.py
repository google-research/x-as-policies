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

"""E8: the fixed interpreters and how a program.py is bundled into the file the runtime loads.

A port of scripts/e7/ms3agent/bundle.py (itself a port of scripts/robodojo/r3/r3b_bundle.py). interpreter_text(form) is
the interpreter shown to the writing model: interp/prelude.py with the cell name and the tag filled in, then the
form's body, with the cell name filled in for its R-CELL markers. The coro and tr bodies are interp/<form>.py (they only
pass actions through); the rekep body is the track's own, scripts/e8/tracks/<track>/sim/interp/rekep.py, since it
states the track's action bounds and stage modes. bundle(form, source) is the same text with its SOURCE = None line
replaced by SOURCE = <repr of program.py> on one line, so line numbers in tracebacks match the text the model saw. The
bundle is written as interpreter.py and is what runtime.load_program loads (a plain program file: a module-level class
Program with set_task / get_action / update_step). Stdlib only.
"""
import hashlib
import json
from pathlib import Path

from e8agent.track import INTERP_TAG, TRACK, cell

HERE = Path(__file__).resolve().parent
INTERP = HERE / "interp"
TRACK_INTERP = HERE.parent / "tracks" / TRACK / "sim" / "interp"
FORMS = {"coro": cell("Coro"), "tr": cell("TR"), "rekep": cell("ReKep")}
SOURCE_LINE = "SOURCE = None  # the bundler sets this to the text of program.py, unchanged"


def body_path(form):
    return TRACK_INTERP / f"{form}.py" if form == "rekep" else INTERP / f"{form}.py"


def interpreter_text(form):
    prelude = (INTERP / "prelude.py").read_text()
    assert prelude.count("R-FORM") == 1 and prelude.count("R-TAG") == 1, "prelude markers"
    assert prelude.count(SOURCE_LINE + "\n") == 1, "prelude markers"
    body = body_path(form).read_text()
    assert "R-FORM" not in body and "R-TAG" not in body and SOURCE_LINE not in body, f"{form}.py markers"
    assert body.startswith("# ---- R-CELL: "), f"{form}.py header"
    prelude = prelude.replace("R-FORM", FORMS[form]).replace("R-TAG", INTERP_TAG)
    return prelude.rstrip("\n") + "\n\n\n" + body.replace("R-CELL", FORMS[form]).strip("\n") + "\n"


def bundle(form, source):
    text = interpreter_text(form)
    out = text.replace(SOURCE_LINE + "\n", f"SOURCE = {source!r}\n")
    assert out.count("\n") == text.count("\n"), "bundle keeps line numbers"
    return out


def interp_sha256():
    """One digest over every interpreter file this track uses and this module."""
    files = [INTERP / "prelude.py", *(body_path(f) for f in FORMS), Path(__file__).resolve()]
    return hashlib.sha256(json.dumps([[f.name, f.read_text()] for f in files]).encode()).hexdigest()

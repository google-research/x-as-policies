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

"""Malformed-turn recovery and context compaction middleware for online agent loops.

Compacts conversation history on empty or malformed tool replies and falls back to bounded
1-step hold cells so transient model formatting errors do not abort closed-loop episodes.
"""
import importlib.util
import os
import sys
from pathlib import Path

import types as _types

VERSION = "v7_3_turn_recovery 1"
_BASE_TR_SRC = '"""X-Harness v7.2 /turn recovery (U3, v7.1\'s unchanged) for the REPL sidecars: install(S, client) wraps the frozen\nv6 sidecar module S\'s Turns (xhv6_rc/v6_rc_llm_server.py or xhv6_rd/v6_rd_llm_server.py, never edited) from outside.\nA turn whose v6 attempts end in a recoverable failure (empty replies, which is how a MALFORMED_FUNCTION_CALL finish\narrives, or an error naming MALFORMED_FUNCTION_CALL) gets:\n  1. a recovery request: the chat compacted to its first user turn (the system text stays the session\'s) and the latest\n     KEEP_EXCHANGES exchanges with the current report (the images the v6 rules keep), RECOVERY_NOTE appended to that\n     report; at most RECOVERY_TRIES attempts, none starting RECOVERY_START_S after the recovery began, and only when\n     the failed turn took less than RECOVERY_START_S;\n  2. when that fails too, FALLBACK_REPLY: one cell that holds the arms for 1 env step, marked FALLBACK_MARK, at most\n     FALLBACK_CAP per session (one session is one episode\'s chat); past the cap the v6 error is returned unchanged\n     (infrastructure, as in v6).\nA recovered or fallback reply is a successful turn for v6\'s turn(): it enters the chat after the report it answers\n(the recovery note is not kept), the session log line carries "recovery" ({"kind": "compact" | "fallback", "error",\n"latency_sec", "tries"}), and the agent runs it as any reply, so the episode is not an infrastructure failure. Other\nfailures are v6\'s. GET /stats returns the counts (turns, recovered, fallbacks, capped, per-session fallbacks) and\n/turn_config carries CONFIG under "recovery". Standard library only (google.genai is imported where it runs).\n"""\nimport random\nimport threading\nimport time\n\nFALLBACK_MARK = "# [v7_2 malformed-turn fallback]"\nFALLBACK_REPLY = ("```python\\n" + FALLBACK_MARK + "\\n"\n                  \'act({"control": "hold", "steps": 1, "note": "v7_2 malformed-turn fallback"})\\n```\')\nRECOVERY_NOTE = ("[Your replies to this report could not be read (no text, or a malformed function call); the earlier "\n                 "turns are left out of this request. Reply in text with the next cell: one ```python block of plain "\n                 "Python. Do not call functions or tools.]")\nKEEP_EXCHANGES = 2          # model reply + report pairs kept after the first user turn\nRECOVERY_TRIES = 2\nRECOVERY_START_S = 600.0\nFALLBACK_CAP = 3            # fallback cells per session\nCONFIG = {"keep_exchanges": KEEP_EXCHANGES, "tries": RECOVERY_TRIES, "start_s": RECOVERY_START_S,\n          "fallback_cap": FALLBACK_CAP, "fallback_mark": FALLBACK_MARK, "note": RECOVERY_NOTE}\n_CUR = threading.local()\n\n\ndef recoverable(error):\n    error = str(error or "")\n    return error.startswith("empty reply") or "MALFORMED_FUNCTION_CALL" in error\n\n\ndef compact(contents):\n    """The first content and the last 2 * KEEP_EXCHANGES ones (a model reply first), when the chat is longer and its\n    roles alternate user, model, ..., user; else contents unchanged."""\n    roles = [getattr(c, "role", None) for c in contents]\n    n = 2 * KEEP_EXCHANGES\n    ok = len(contents) % 2 == 1 and all(r == ("user" if i % 2 == 0 else "model") for i, r in enumerate(roles))\n    if not ok or len(contents) <= n + 1:\n        return list(contents)\n    return [contents[0]] + list(contents[-n:])\n\n\ndef _text(response):\n    try:\n        return response.text\n    except Exception:   # noqa: BLE001 - no text part: an empty reply\n        return None\n\n\ndef recover(self, S, contents, system, client):\n    """(reply dict as v6\'s _generate returns it, or None, [tries]) of the recovery request."""\n    from google.genai import types\n    config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=S.TURN_MAX_TOKENS,\n                                         thinking_config=types.ThinkingConfig(thinking_level=S.TURN_THINKING))\n    short = compact(contents)\n    short = short[:-1] + [types.Content(role="user", parts=list(short[-1].parts) + [\n        types.Part.from_text(text=RECOVERY_NOTE)])]\n    t0, tries = time.monotonic(), []\n    cl = client(self)\n    for k in range(1, RECOVERY_TRIES + 1):\n        if k > 1:\n            if time.monotonic() - t0 > RECOVERY_START_S:\n                break\n            self.sleep(min(60.0, 2.0 ** k) * random.uniform(0.5, 1.5))\n        start = time.monotonic()\n        try:\n            response = cl.models.generate_content(model=self.model, contents=short, config=config)\n            text = _text(response)\n            cand = response.candidates[0].content if response.candidates else None\n            info = S.reply_info(response)\n            if isinstance(text, str) and text.strip() and cand is not None:\n                tries.append({"s": round(time.monotonic() - start, 1), "r": "ok", **info})\n                usage = getattr(response, "usage_metadata", None)\n                return ({"text": text, "content": types.Content(role="model", parts=[types.Part.from_text(text=text)]),\n                         "tokens": {key: getattr(usage, key, None) for key in S.TOKEN_KEYS},\n                         "contents": len(short)}, tries)\n            tries.append({"s": round(time.monotonic() - start, 1), "r": "empty", **info})\n        except Exception as exc:   # noqa: BLE001 - recorded; the fallback follows\n            tries.append({"s": round(time.monotonic() - start, 1), "r": "error",\n                          "error": f"{type(exc).__name__}: {str(exc)[:200]}"})\n    return None, tries\n\n\ndef stats_of(turns):\n    with turns.lock:\n        st = getattr(turns, "v72_stats", None)\n        if st is None:\n            st = turns.v72_stats = {"turns": 0, "failed": 0, "recovered": 0, "fallbacks": 0, "capped": 0,\n                                    "sessions": {}}\n        return st\n\n\ndef install(S, client):\n    """Wraps S.Turns (turn, _generate) and S.make_server (GET /stats, /turn_config\'s "recovery"); client(turns) makes\n    the recovery request\'s client as the sidecar\'s /turn does. Idempotent."""\n    if getattr(S.Turns, "v72_recovery", False):\n        return S\n    v6_turn, v6_generate, v6_make_server = S.Turns.turn, S.Turns._generate, S.make_server\n\n    def turn(self, request):\n        st = stats_of(self)\n        with self.lock:\n            st["turns"] += 1\n        _CUR.session = request.get("session") if isinstance(request, dict) else None\n        try:\n            return v6_turn(self, request)\n        finally:\n            _CUR.session = None\n\n    def _generate(self, contents, system):\n        got = v6_generate(self, contents, system)\n        if "error" not in got or not recoverable(got["error"]):\n            return got\n        st, session = stats_of(self), str(getattr(_CUR, "session", None))\n        t0 = time.monotonic()\n        rec, tries = (None, [])\n        if got.get("latency_sec", 0) < RECOVERY_START_S:\n            rec, tries = recover(self, S, contents, system, client)\n        base = {"error": got["error"], "v6_attempts": got.get("attempts"), "tries": tries,\n                "latency_sec": round(time.monotonic() - t0, 3)}\n        attempts = got.get("attempts", 0) + len(tries)\n        total = round(got.get("latency_sec", 0) + time.monotonic() - t0, 3)\n        if rec is not None:\n            with self.lock:\n                st["recovered"] += 1\n            return {"text": rec["text"], "content": rec["content"], "attempts": attempts, "nudged": False,\n                    "tries": got.get("tries", []), "latency_sec": total,\n                    "wait_s": round(total - (tries[-1]["s"] if tries else 0), 3), "tokens": rec["tokens"],\n                    "recovery": dict(base, kind="compact", contents=rec["contents"])}\n        with self.lock:\n            used = st["sessions"].get(session, 0)\n            if used >= FALLBACK_CAP:\n                st["capped"] += 1\n                st["failed"] += 1\n                capped = True\n            else:\n                st["sessions"][session] = used + 1\n                st["fallbacks"] += 1\n                capped = False\n        if capped:\n            return dict(got, attempts=attempts, recovery=dict(base, kind="capped", fallbacks=used))\n        from google.genai import types\n        return {"text": FALLBACK_REPLY,\n                "content": types.Content(role="model", parts=[types.Part.from_text(text=FALLBACK_REPLY)]),\n                "attempts": attempts, "nudged": False, "tries": got.get("tries", []), "latency_sec": total,\n                "wait_s": total, "tokens": {key: None for key in S.TOKEN_KEYS},\n                "recovery": dict(base, kind="fallback", fallbacks=used + 1)}\n\n    def make_server(*a, **k):\n        server = v6_make_server(*a, **k)\n        handler = server.RequestHandlerClass\n\n        class Handler(handler):\n            def do_GET(self):\n                if self.path == "/stats":\n                    st = stats_of(server.turns)\n                    with server.turns.lock:\n                        return self.reply(dict(st, sessions=dict(st["sessions"])))\n                return handler.do_GET(self)\n\n        server.RequestHandlerClass = Handler\n        return server\n\n    S.Turns.turn, S.Turns._generate, S.make_server = turn, _generate, make_server\n    S.Turns.v72_recovery = True\n    S.TURN_CONFIG["recovery"] = dict(CONFIG)\n    return S\n'


def _load72():
    mod = _types.ModuleType("_base_turn_recovery")
    mod.__file__ = __file__
    exec(compile(_BASE_TR_SRC, "<base_turn_recovery>", "exec"), mod.__dict__)
    return mod


TR72 = _load72()
FALLBACK_MARK, FALLBACK_REPLY, RECOVERY_NOTE = TR72.FALLBACK_MARK, TR72.FALLBACK_REPLY, TR72.RECOVERY_NOTE
KEEP_EXCHANGES, RECOVERY_TRIES, RECOVERY_START_S = TR72.KEEP_EXCHANGES, TR72.RECOVERY_TRIES, TR72.RECOVERY_START_S
FALLBACK_CAP, CONFIG = TR72.FALLBACK_CAP, TR72.CONFIG
recoverable, compact, recover, stats_of = TR72.recoverable, TR72.compact, TR72.recover, TR72.stats_of


def install(S, client):
    TR72.install(S, client)
    rec = S.TURN_CONFIG.get("recovery")
    if not isinstance(rec, dict):
        rec = S.TURN_CONFIG["recovery"] = dict(CONFIG)
    rec["v7_3"] = VERSION
    return S


def selftest():
    bad, n = [], [0]

    def ck(name, cond):
        n[0] += 1
        if not cond:
            bad.append(name)
            print("FAIL", name)

    class Turns:
        def turn(self, request):
            return {"reply": "x"}

        def _generate(self, contents, system):
            return {"text": "x"}

    def make_server(*a, **k):
        return None

    S = type(sys)("stub_sidecar")
    S.Turns, S.make_server, S.TURN_CONFIG = Turns, make_server, {"model": "m"}
    t0, g0 = Turns.turn, Turns._generate
    ck("install returns S", install(S, None) is S)
    ck("v7.2 wrapped", S.Turns.v72_recovery is True and S.Turns.turn is not t0 and S.Turns._generate is not g0)
    ck("config tagged", S.TURN_CONFIG["recovery"] == dict(CONFIG, v7_3=VERSION) and S.TURN_CONFIG["model"] == "m")
    ck("CONFIG untouched", "v7_3" not in CONFIG)
    t1 = S.Turns.turn
    ck("idempotent", install(S, None) is S and S.Turns.turn is t1 and S.TURN_CONFIG["recovery"]["v7_3"] == VERSION)
    ck("re-exports", FALLBACK_MARK == "# [v7_2 malformed-turn fallback]" and recoverable("empty reply 1") and
       not recoverable("ValueError") and compact([1]) == [1] and FALLBACK_CAP == 3)
    print(f"{n[0]} checks, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(selftest())

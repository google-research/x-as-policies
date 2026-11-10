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

"""Development-only tournament selection, promotion gates, and strict test-split leakage guards.

Implements candidate ranking across offline compiled residuals and supervised online runs,
commit-gate AST checks (`has_v73_gates`), and `dev_guard` preventing test-split reads during evolution.
"""
import ast
import importlib.util
import os
import sys
from fractions import Fraction
from pathlib import Path

import types as _types

_BASE_RULES_SRC = '"""X-Harness v7.2 shared rules, standard library only: the Dev-only path guard, the routing of a finished cell (RD: a\n(v6, v7) cell pair of xhrd_v7; RC: a finished xhrc_v7_1 cell), the Full Online Dev promotion key, U10\'s branch count and\nFAST tournament key, the bridge_v6_tools pick, the cross-model final selection and the test plans. RC (xhv7_2_rc) and\nRD (xhv7_2_rd) load this file by path; every decision here reads Dev facts only (the callers read them through\ndev_read_ok).\n\ndev_read_ok(path) / dev_guard(path)\n    False / Refused for any path with a component starting with "unbl", sel/test/**, sel/*done.json, test_plan.json,\n    test_done.json or full_online_test/ (checked on the absolute path and on its resolved target), in every generation\'s\n    tree (v6, v7, v7_1, v7_2): which cells v7.2 re-evolves or re-tests comes from Dev rows only. A formal test part reads\n    its own cell\'s test records through the benchmark\'s own_cell (GUARD["own"]), never through these functions.\ns2_route(f, bench)   bench "rd" | "rc"; tau_s2(bench): TAU_S2_RD 9/10 (18/20), TAU_S2_RC 17/20 (34/40).\n  "rd" (from xhrd_v7; v7.1\'s facts and bands): f = {dev_n, v7_skip, v6_sha, v6_off [s, n], v7_off [s, n] | None,\n      v7_full [s, n] | None, v7_selected {sha, tools_sha} | None} (Dev only: v7\'s gate.json and summary.json). First match:\n      S3_skip      v7_skip, or v7_ran_test and v7_full_sr >= TAU_S2_RD: no evolution, no test run (imports v6\'s test\n                   tiers when v7_skip, else v7\'s)\n      S2_unlock    not v7_ran_test and v7_full_sr >= TAU_S2_RD: v7\'s bundle (or the bridge) runs the three test tiers\n      S1_warm_mm   best_off_sr > TAU_ZERO: lanes from the strongest Dev incumbent\n      S0_clean_mm  otherwise: per lane model a native synthesis r0, then its rounds\n    v7_ran_test = not v7_skip and not v6_same(v7_selected, v6_sha); best_off_sr = max(v6 offline, v7 offline).\n  "rc" (from xhrc_v7_1): f = {dev_n, g71_band, g71_test_import (G71\'s route: v6 | v7 | None), g71_best_off_sr (G71\'s\n      route, a fraction text), g71_full [s, n] | None, g71_off [s, n] | None, g71_selected {name, model, sha, tools_sha,\n      shared_sha, origin} | None} (Dev only: G71\'s route.json and summary.json). First match:\n      S3_skip      G71 was S3_skip (its import: v6\'s or v7\'s tiers), or G71\'s selected bundle has Full Online Dev\n                   >= TAU_S2_RC (G71 ran or imported test tiers for every active cell): v7_1\'s effective test tiers\n                   are imported at unblind, no evolution, no test run\n      S1_warm_mm   otherwise: every lane warm-starts from base_v7_1 (G71\'s selected bundle, byte-exact)\n    RC has no S2_unlock (every active G71 cell has test tiers) and no S0_clean_mm (the user\'s v7.2 RC design warm-starts\n    every evolving cell from base_v7_1); best_off_sr = max(G71\'s best offline, G71\'s selected offline) is recorded.\n  Lanes (models_s2, lane_rounds): both benchmarks run claude-opus-4-20250514, gpt-4.1 and gemini-2.5-pro; opus and gpt\n  R_WARM_MM (warm) / R_CLEAN_MM (clean) rounds, gemini-2.5-pro R_GEM rounds in every band (multimodal trace + REPL).\ns2_key(full_row, off_row)   (full successes, full mean score, offline successes, offline mean score)\ns2_promote(cand_full, cand_off, inc_full, inc_off, dev_n)   both candidate rows complete and s2_key strictly greater\nfast_pass(cand, inc, slack)   cand >= max(0, inc - slack) (offline FAST slack 2, Full Online FAST slack 1)\npublish_ok(full_succ, off_succ, floor)   either at least max(1, floor)\nbranch_k(full_succ, dev_n)   U10: optimizer branches of a lane round from the incumbent\'s Full Online Dev successes:\n                         sr = full_succ / dev_n; sr <= 1/10: 3; 1/10 < sr < 1/2: 2; sr >= 1/2: 1\nfast_rank_key(br)        U10\'s FAST tournament key of a valid branch record {b, off_fast {successes, score}, full_fast\n                         {successes, score} | None} (the greatest wins): (has full_fast, its successes, its score,\n                         offline successes, offline score, -b)\nbridge_pick(cands)   checked candidates with a non-empty agent_tools.py: the highest Dev row by (successes, mean score),\n                     then the earliest round, then the key; None when there is none\nbridge_applicable(origin, pick)   the start bundle is v6\'s unwired program (v6_fallback | v6_r00) and bridge_pick found one\ns2_select(pool, dev_n)   the complete bundle with the largest s2_key; ties by bundle name in TIE_ORDER: base_v7,\n                         base_v7_1, claude-opus-4-20250514, gpt-4.1, gemini-2.5-pro, bridge_v6_tools\ns2_test_plan(band, v7_skip, v7_ran_test, selected, base)   RD: run False only for S3_skip, or for base_v7 byte-identical\n                         (program, agent_tools, shared_skills, model gemini-2.5-pro) with v7_ran_test\ns2_test_plan_v71(band, selected, base)   RC: run False only for S3_skip, or for base_v7_1 byte-identical (program,\n                         agent_tools, shared_skills, model) to G71\'s selected bundle; both import v7_1\'s tiers\n"""\nimport hashlib\nimport os\nfrom fractions import Fraction\nfrom pathlib import PurePosixPath\n\nTAU_ZERO = Fraction(1, 10)\nTAU_S2_RD = Fraction(9, 10)\nTAU_S2_RC = Fraction(17, 20)\nBRANCH_LO, BRANCH_HI = Fraction(1, 10), Fraction(1, 2)\nK_MAX = 3\nBASE_MODEL = "gemini-2.5-pro"\nOPUS, GPT = "claude-opus-4-20250514", "gpt-4.1"\nMODELS_RC_S2 = (OPUS, GPT, BASE_MODEL)\nMODELS_RD_S2 = (OPUS, GPT, BASE_MODEL)\nBENCHES = ("rc", "rd")\nSHORT = {BASE_MODEL: "gem", OPUS: "opus", GPT: "gpt"}\nR_WARM_MM = 2\nR_CLEAN_MM = 3\nR_GEM_RD = 2\nR_GEM_RC = 2\nBANDS = ("S3_skip", "S2_unlock", "S1_warm_mm", "S0_clean_mm")\nACTIVE = ("S2_unlock", "S1_warm_mm", "S0_clean_mm")\nBANDS_RC = ("S3_skip", "S1_warm_mm")\nBASE, BASE71, BRIDGE = "base_v7", "base_v7_1", "bridge_v6_tools"\nTIE_ORDER = (BASE, BASE71, OPUS, GPT, BASE_MODEL, BRIDGE)\nV6_ORIGINS = ("v6_fallback", "v6_r00")\nOFF_SLACK, FULL_SLACK = 2, 1\nEMPTY_SHA = hashlib.sha256(b"").hexdigest()\nFORBIDDEN_NAMES = ("test_plan.json", "test_done.json", "full_online_test")\nGENERATIONS = ("v6", "v7", "v7_1", "v7_2")\n\n\nclass Refused(Exception):\n    pass\n\n\n# ---- the Dev-only path guard ----\ndef forbidden_part(path):\n    """The rule a path breaks (a short text), or None."""\n    parts = PurePosixPath(str(path).replace(os.sep, "/")).parts\n    for i, c in enumerate(parts):\n        if c.startswith("unbl"):\n            return f"unbl*: {c}"\n        if c in FORBIDDEN_NAMES:\n            return c\n        if c == "sel" and i + 1 < len(parts):\n            nxt = parts[i + 1]\n            if nxt == "test":\n                return "sel/test/**"\n            if nxt.endswith("done.json") and i + 2 == len(parts):\n                return f"sel/{nxt}"\n    return None\n\n\ndef dev_read_ok(path):\n    """True iff neither the absolute path nor its resolved target is a test or unblinding record."""\n    return forbidden_part(os.path.abspath(str(path))) is None and forbidden_part(os.path.realpath(str(path))) is None\n\n\ndef dev_guard(path):\n    """path, or Refused when dev_read_ok refuses it."""\n    for p in (os.path.abspath(str(path)), os.path.realpath(str(path))):\n        f = forbidden_part(p)\n        if f is not None:\n            raise Refused(f"{path}: {f} (v7.2 reads Dev records only)")\n    return path\n\n\n# ---- routing ----\ndef frac(row, dev_n):\n    """Fraction(successes, dev_n) of a complete [s, n] Dev row."""\n    s, n = int(row[0]), int(row[1])\n    if n != int(dev_n) or not 0 <= s <= n:\n        raise Refused(f"Dev row {s}/{n} is not a complete row of {dev_n}")\n    return Fraction(s, n)\n\n\ndef v6_same(sel, v6_sha):\n    """v7\'s selected bundle is v6\'s program unchanged with an empty agent_tools.py (v7.0\'s v6_same)."""\n    return sel["sha"] == v6_sha and sel["tools_sha"] == EMPTY_SHA\n\n\ndef tau_s2(bench):\n    if bench == "rd":\n        return TAU_S2_RD\n    if bench == "rc":\n        return TAU_S2_RC\n    raise Refused(f"benchmark {bench!r} (one of {BENCHES})")\n\n\ndef models_s2(bench):\n    """The lane models of a benchmark."""\n    if bench == "rc":\n        return MODELS_RC_S2\n    if bench == "rd":\n        return MODELS_RD_S2\n    raise Refused(f"benchmark {bench!r} (one of {BENCHES})")\n\n\ndef lane_rounds(bench, model, mode):\n    """The rounds of a lane: R_GEM_RD / R_GEM_RC for gemini-2.5-pro, else R_WARM_MM (warm) / R_CLEAN_MM (clean)."""\n    if model not in models_s2(bench):\n        raise Refused(f"{model!r} is not a lane model of {bench}")\n    if model == BASE_MODEL:\n        return R_GEM_RD if bench == "rd" else R_GEM_RC\n    return {"warm": R_WARM_MM, "clean": R_CLEAN_MM}[mode]\n\n\ndef lanes_of(band, bench):\n    """[(model, mode, rounds)] of the multi-model lanes of a band on a benchmark."""\n    mode = {"S1_warm_mm": "warm", "S0_clean_mm": "clean"}.get(band)\n    if bench == "rc" and band not in BANDS_RC:\n        raise Refused(f"band {band!r} does not occur on rc (one of {BANDS_RC})")\n    ms = models_s2(bench)\n    return [(m, mode, lane_rounds(bench, m, mode)) for m in ms] if mode else []\n\n\ndef _route_v7(f):\n    """RD: the band of a finished (v6, v7) cell pair (v7.1\'s rule, TAU_S2_RD)."""\n    tau = TAU_S2_RD\n    dev_n = int(f["dev_n"])\n    v6_off = frac(f["v6_off"], dev_n)\n    out = {"bench": "rd", "source": "v7", "dev_n": dev_n, "v7_skip": bool(f["v7_skip"]), "v6_off": list(f["v6_off"]),\n           "tau_zero": str(TAU_ZERO), "tau_s2": str(tau)}\n    if f["v7_skip"]:\n        out.update(band="S3_skip", v7_ran_test=False, v7_full_sr=None, best_off_sr=str(v6_off), test_import="v6",\n                   reason=f"v7 skip (v6 Dev {f[\'v6_off\'][0]}/{dev_n}): v6\'s test tiers")\n        return out\n    full = frac(f["v7_full"], dev_n)\n    off = max(v6_off, frac(f["v7_off"], dev_n)) if f.get("v7_off") is not None else v6_off\n    ran = not v6_same(f["v7_selected"], f["v6_sha"])\n    out.update(v7_ran_test=ran, v7_full_sr=str(full), best_off_sr=str(off), v7_full=list(f["v7_full"]),\n               v7_off=None if f.get("v7_off") is None else list(f["v7_off"]))\n    fs = f"v7 Full Online Dev {f[\'v7_full\'][0]}/{dev_n}"\n    if ran and full >= tau:\n        out.update(band="S3_skip", test_import="v7", reason=f"{fs} >= {tau} and v7 ran its test tiers")\n    elif full >= tau:\n        out.update(band="S2_unlock", test_import=None, reason=f"{fs} >= {tau}, stranded by v6_same: the test tiers run")\n    elif off > TAU_ZERO:\n        out.update(band="S1_warm_mm", test_import=None, reason=f"{fs} < {tau}, best offline Dev {off} > {TAU_ZERO}")\n    else:\n        out.update(band="S0_clean_mm", test_import=None, reason=f"{fs} < {tau}, best offline Dev {off} <= {TAU_ZERO}")\n    return out\n\n\ndef _route_v71(f):\n    """RC: the band of a finished xhrc_v7_1 cell (G71)."""\n    tau = TAU_S2_RC\n    dev_n = int(f["dev_n"])\n    band71 = f["g71_band"]\n    if band71 not in BANDS:\n        raise Refused(f"G71 band {band71!r}")\n    out = {"bench": "rc", "source": "v7_1", "dev_n": dev_n, "g71_band": band71, "tau_zero": str(TAU_ZERO),\n           "tau_s2": str(tau)}\n    if band71 == "S3_skip":\n        imp = f.get("g71_test_import")\n        if imp not in ("v6", "v7"):\n            raise Refused(f"G71 S3_skip imports {imp!r} (v6 | v7)")\n        out.update(band="S3_skip", g71_full_sr=None, best_off_sr=None, test_import="v7_1", g71_test_import=imp,\n                   reason=f"G71 S3_skip ({imp}\'s test tiers): v7_1\'s effective test tiers")\n        return out\n    sel = f.get("g71_selected")\n    if not sel or not all(sel.get(k) for k in ("name", "model", "sha", "tools_sha", "shared_sha")):\n        raise Refused(f"G71 {band71}: no selected bundle")\n    full, off = frac(f["g71_full"], dev_n), frac(f["g71_off"], dev_n)\n    best = max(Fraction(str(f["g71_best_off_sr"])), off)\n    out.update(g71_full_sr=str(full), g71_full=list(f["g71_full"]), g71_off=list(f["g71_off"]), best_off_sr=str(best),\n               g71_selected={k: sel.get(k) for k in ("name", "model", "sha", "tools_sha", "shared_sha", "origin")},\n               g71_test_import=None)\n    fs = f"G71 selected {sel[\'name\']} ({sel[\'model\']}) Full Online Dev {f[\'g71_full\'][0]}/{dev_n}"\n    if full >= tau:\n        out.update(band="S3_skip", test_import="v7_1",\n                   reason=f"{fs} >= {tau}: v7_1\'s effective test tiers (run or imported by G71)")\n    else:\n        out.update(band="S1_warm_mm", test_import=None, reason=f"{fs} < {tau}: the lanes warm-start from {BASE71}")\n    return out\n\n\ndef s2_route(f, bench):\n    if bench == "rd":\n        if "v6_off" not in f or "g71_band" in f:\n            raise Refused("rd routes a (v6, v7) cell pair (v6_off, v7_*)")\n        out = _route_v7(f)\n    elif bench == "rc":\n        if "g71_band" not in f or "v6_off" in f:\n            raise Refused("rc routes a finished xhrc_v7_1 cell (g71_*)")\n        out = _route_v71(f)\n    else:\n        raise Refused(f"benchmark {bench!r} (one of {BENCHES})")\n    out["lanes"] = [list(x) for x in lanes_of(out["band"], bench)]\n    out["evolve"] = bool(out["lanes"])\n    return out\n\n\n# ---- promotion ----\ndef s2_key(full_row, off_row):\n    return (int(full_row["successes"]), round(float(full_row["mean_score"]), 6),\n            int(off_row["successes"]), round(float(off_row["mean_score"]), 6))\n\n\ndef complete(row, dev_n):\n    return row is not None and int(row["n"]) == int(dev_n) and not row.get("stopped_after")\n\n\ndef s2_promote(cand_full, cand_off, inc_full, inc_off, dev_n):\n    return (complete(cand_full, dev_n) and complete(cand_off, dev_n) and\n            s2_key(cand_full, cand_off) > s2_key(inc_full, inc_off))\n\n\ndef fast_pass(cand, inc, slack):\n    return int(cand) >= max(0, int(inc) - int(slack))\n\n\ndef publish_ok(full_succ, off_succ, floor):\n    need = max(1, int(floor))\n    return int(full_succ) >= need or int(off_succ) >= need\n\n\n# ---- U10: branches per round and the FAST tournament ----\ndef branch_k(full_succ, dev_n):\n    """The optimizer branches of a lane round from the incumbent\'s Full Online Dev successes (full_succ of dev_n)."""\n    s, n = int(full_succ), int(dev_n)\n    if n <= 0 or not 0 <= s <= n:\n        raise Refused(f"branch_k: {s}/{n} is not a Dev row")\n    sr = Fraction(s, n)\n    return 3 if sr <= BRANCH_LO else 2 if sr < BRANCH_HI else 1\n\n\ndef fast_rank_key(br):\n    """The tournament key of a valid branch record (the greatest wins)."""\n    ff, of = br.get("full_fast"), br["off_fast"]\n    return (ff is not None, int(ff["successes"]) if ff else -1, round(float(ff["score"]), 6) if ff else -1.0,\n            int(of["successes"]), round(float(of["score"]), 6), -int(br["b"]))\n\n\n# ---- bridge_v6_tools ----\ndef bridge_pick(cands):\n    """cands: [{key, round, tools_sha, row {successes, n, mean_score}}] of checked candidates."""\n    ok = [c for c in cands if c.get("tools_sha") and c["tools_sha"] != EMPTY_SHA and c.get("row") and\n          int(c["row"]["n"]) > 0]\n    if not ok:\n        return None\n    return sorted(ok, key=lambda c: (-int(c["row"]["successes"]), -round(float(c["row"]["mean_score"]), 6),\n                                     int(c["round"]), c["key"]))[0]\n\n\ndef bridge_applicable(origin, pick):\n    return origin in V6_ORIGINS and pick is not None\n\n\n# ---- final selection and test plans ----\ndef tie_rank(b):\n    """The bundle\'s place in TIE_ORDER, by its name (the bridge and the gemini lane share their model)."""\n    if b["name"] not in TIE_ORDER:\n        raise Refused(f"bundle name {b[\'name\']!r} is not in TIE_ORDER")\n    return TIE_ORDER.index(b["name"])\n\n\ndef s2_select(pool, dev_n):\n    """(chosen bundle, reason) over the complete bundles of pool: [{name, model, full, off, ...}]."""\n    ok = [b for b in pool if complete(b.get("full"), dev_n) and complete(b.get("off"), dev_n)]\n    if not ok:\n        raise Refused("no complete Dev bundle to select from")\n    names = [b["name"] for b in ok]\n    if len(set(names)) != len(names):\n        raise Refused(f"duplicate bundle names {names}")\n    if BASE in names and BASE71 in names:\n        raise Refused(f"one start bundle per pool ({BASE} or {BASE71})")\n    best = sorted(ok, key=lambda b: (tuple(-x for x in s2_key(b["full"], b["off"])), tie_rank(b)))[0]\n    tied = [b["name"] for b in ok if s2_key(b["full"], b["off"]) == s2_key(best["full"], best["off"])]\n    why = f"{best[\'name\']} ({best[\'model\']}) s2_key {s2_key(best[\'full\'], best[\'off\'])}"\n    if len(tied) > 1:\n        why += f", tied with {[n for n in tied if n != best[\'name\']]} (tie order {list(TIE_ORDER)})"\n    return best, why\n\n\ndef same_files(a, b):\n    return all(a.get(k) == b.get(k) for k in ("sha", "tools_sha", "shared_sha")) and a.get("model") == b.get("model")\n\n\ndef s2_test_plan(band, v7_skip, v7_ran_test, selected, base):\n    """RD: {run, import (v6 | v7 | None), reason}."""\n    if band == "S3_skip":\n        imp = "v6" if v7_skip else "v7"\n        return {"run": False, "import": imp, "reason": f"S3_skip: {imp}\'s test tiers, imported at unblind"}\n    if band not in ACTIVE:\n        raise Refused(f"band {band!r}")\n    if selected is None:\n        raise Refused(f"{band}: no selected bundle")\n    if selected["name"] == BASE71:\n        raise Refused(f"{band}: {BASE71} is RC\'s start bundle")\n    if (selected["name"] == BASE and selected["model"] == BASE_MODEL and base is not None and\n            same_files(selected, base) and v7_ran_test):\n        return {"run": False, "import": "v7", "reason": f"{band}: base_v7 byte-identical and v7 ran its test tiers"}\n    return {"run": True, "import": None,\n            "reason": f"{band}: {selected[\'name\']} ({selected[\'model\']}) runs the three test tiers"}\n\n\ndef s2_test_plan_v71(band, selected, base):\n    """RC: {run, import (v7_1 | None), reason}; base is base_v7_1\'s record (G71\'s selected bundle)."""\n    if band == "S3_skip":\n        return {"run": False, "import": "v7_1", "reason": "S3_skip: v7_1\'s effective test tiers, imported at unblind"}\n    if band not in BANDS_RC:\n        raise Refused(f"band {band!r} (rc: one of {BANDS_RC})")\n    if selected is None:\n        raise Refused(f"{band}: no selected bundle")\n    if selected["name"] == BASE:\n        raise Refused(f"{band}: {BASE} is RD\'s start bundle")\n    if selected["name"] == BASE71 and base is not None and same_files(selected, base):\n        return {"run": False, "import": "v7_1",\n                "reason": f"{band}: {BASE71} byte-identical (files and model): v7_1\'s effective test tiers"}\n    return {"run": True, "import": None,\n            "reason": f"{band}: {selected[\'name\']} ({selected[\'model\']}) runs the three test tiers"}\n'


def _load72():
    mod = _types.ModuleType("_base_tournament_rules")
    mod.__file__ = __file__
    exec(compile(_BASE_RULES_SRC, "<base_tournament_rules>", "exec"), mod.__dict__)
    return mod


R72 = _load72()
Refused, forbidden_part, frac, complete, s2_key = R72.Refused, R72.forbidden_part, R72.frac, R72.complete, R72.s2_key
s2_promote, fast_pass, publish_ok, branch_k = R72.s2_promote, R72.fast_pass, R72.publish_ok, R72.branch_k
fast_rank_key, bridge_pick, same_files, EMPTY_SHA = R72.fast_rank_key, R72.bridge_pick, R72.same_files, R72.EMPTY_SHA
OPUS, GPT, BASE_MODEL, SHORT, BENCHES = R72.OPUS, R72.GPT, R72.BASE_MODEL, R72.SHORT, R72.BENCHES
R_WARM_MM, R_CLEAN_MM, R_GEM_RD, R_GEM_RC = R72.R_WARM_MM, R72.R_CLEAN_MM, R72.R_GEM_RD, R72.R_GEM_RC
OFF_SLACK, FULL_SLACK, FORBIDDEN_NAMES = R72.OFF_SLACK, R72.FULL_SLACK, R72.FORBIDDEN_NAMES
fast_rank_key_u11 = R72.fast_rank_key

TAU_ZERO = Fraction(1, 10)
TAU_S2_RD_V73 = Fraction(17, 20)
TAU_S2_RC_V73 = Fraction(17, 20)
BANDS_V73 = ("S3_skip", "S1_warm_mm", "S0_clean_mm")
ACTIVE_V73 = ("S1_warm_mm", "S0_clean_mm")
MODELS_V73 = (OPUS, GPT, BASE_MODEL)
BASE72, BRIDGE72 = "base_v7_2", "bridge_v7_2_tools"
TIE_ORDER_V73 = (BASE72, OPUS, GPT, BASE_MODEL, BRIDGE72)
GENERATIONS = ("v6", "v7", "v7_1", "v7_2", "v7_3")
GATES = ("validated", "unvalidated", "invalid")
GATE_CALLS = ("finish_or_yield", "commit_gate")


def has_v73_gates(src):
    """True iff src (a program.py source) parses and calls both finish_or_yield and commit_gate."""
    try:
        tree = ast.parse(src.decode("utf-8") if isinstance(src, bytes) else str(src))
    except (SyntaxError, ValueError, UnicodeDecodeError):
        return False
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if name in GATE_CALLS:
                seen.add(name)
    return seen == set(GATE_CALLS)


def dev_read_ok(path):
    return R72.dev_read_ok(path)


def dev_guard(path):
    """path, or Refused when dev_read_ok refuses it."""
    for p in (os.path.abspath(str(path)), os.path.realpath(str(path))):
        f = forbidden_part(p)
        if f is not None:
            raise Refused(f"{path}: {f} (v7.3 reads Dev records only)")
    return path


# ---- routing ----
def tau_s2_v73(bench):
    if bench == "rd":
        return TAU_S2_RD_V73
    if bench == "rc":
        return TAU_S2_RC_V73
    raise Refused(f"benchmark {bench!r} (one of {BENCHES})")


def lanes_v73(band, bench):
    tau_s2_v73(bench)
    if band not in BANDS_V73:
        raise Refused(f"band {band!r} (one of {BANDS_V73})")
    if band == "S3_skip":
        return []
    mode, r = ("warm", R_WARM_MM) if band == "S1_warm_mm" else ("clean", R_CLEAN_MM)
    gem = R_GEM_RD if bench == "rd" else R_GEM_RC
    return [(OPUS, mode, r), (GPT, mode, r), (BASE_MODEL, mode, gem)]


def _row(f, k, dev_n):
    v = f.get(k)
    return None if v is None else (list(v), frac(v, dev_n))


def s2_route_v73(f, bench):
    tau = tau_s2_v73(bench)
    if "g72_band" not in f or "dev_n" not in f:
        raise Refused(f"{bench} routes a finished v7.2 cell (dev_n, g72_*)")
    dev_n, band72 = int(f["dev_n"]), f["g72_band"]
    if band72 not in R72.BANDS:
        raise Refused(f"G72 band {band72!r}")
    out = {"bench": bench, "source": "v7_2", "dev_n": dev_n, "g72_band": band72, "tau_zero": str(TAU_ZERO),
           "tau_s2": str(tau), "g72_full": None, "g72_off": None, "g72_full_sr": None, "g72_selected": None,
           "best_off_sr": None}
    if band72 == "S3_skip":
        out.update(band="S3_skip", test_import="v7_2", reason="G72 S3_skip: v7_2's effective test tiers")
    else:
        sel = f.get("g72_selected")
        if not sel or not all(sel.get(k) for k in ("name", "model", "sha", "tools_sha", "shared_sha")):
            raise Refused(f"G72 {band72}: no selected bundle")
        full, off = _row(f, "g72_full", dev_n), _row(f, "g72_off", dev_n)
        if full is None:
            raise Refused(f"G72 {band72}: selected bundle without a Full Online Dev row")
        offs = [x for x in (None if f.get("g72_best_off_sr") is None else Fraction(str(f["g72_best_off_sr"])),
                            off and off[1]) if x is not None]
        best = max(offs) if offs else None
        out.update(g72_full=full[0], g72_off=off and off[0], g72_full_sr=str(full[1]),
                   g72_selected={k: sel.get(k) for k in ("name", "model", "sha", "tools_sha", "shared_sha", "origin")},
                   best_off_sr=None if best is None else str(best))
        fs = f"G72 selected {sel['name']} ({sel['model']}) Full Online Dev {full[0][0]}/{dev_n}"
        if full[1] >= tau:
            out.update(band="S3_skip", test_import="v7_2",
                       reason=f"{fs} >= {tau}: v7_2's effective test tiers (run or imported by G72)")
        elif best is None or best <= TAU_ZERO:
            out.update(band="S0_clean_mm", test_import=None,
                       reason=f"{fs} < {tau}, best offline Dev {best} <= {TAU_ZERO}: clean synthesis lanes")
        else:
            out.update(band="S1_warm_mm", test_import=None,
                       reason=f"{fs} < {tau}, best offline Dev {best} > {TAU_ZERO}: lanes warm-start from {BASE72}")
    out["lanes"] = [list(x) for x in lanes_v73(out["band"], bench)]
    out["evolve"] = bool(out["lanes"])
    return out


def bridge_applicable_v73(base, pick):
    return base is not None and base.get("tools_sha") == EMPTY_SHA and pick is not None


# ---- U11 as a subordinate tie-breaker ----
def _yes(v):
    return bool(v[0]) if isinstance(v, tuple) else bool(v)


def u11_winner(names, pair):
    names = list(names)
    if len(names) < 2:
        return names[0] if names else None
    wins = [a for a in names if all(_yes(pair(a, b)) for b in names if b != a)]
    return wins[0] if len(wins) == 1 else None


def tournament_v73(valid, bench, u11=None):
    if not valid:
        raise Refused("tournament: no valid branch")
    tau_s2_v73(bench)
    bs = [int(br["b"]) for br in valid]
    if len(set(bs)) != len(bs):
        raise Refused(f"tournament: duplicate branch indices {bs}")
    top = max(fast_rank_key(br)[:-1] for br in valid)
    tied = sorted((br for br in valid if fast_rank_key(br)[:-1] == top), key=lambda br: int(br["b"]))
    why = f"fast key {top}"
    if len(tied) > 1:
        tb = [int(br["b"]) for br in tied]
        if bench == "rd" and u11:
            w = u11_winner(tb, u11["pair"])
            if w is not None:
                return next(br for br in tied if int(br["b"]) == w), f"{why}, branches {tb} tied: U11 ({u11['gate']}) picked b={w}"
            return tied[0], f"{why}, branches {tb} tied: U11 ({u11['gate']}) no unique winner, lowest b"
        return tied[0], f"{why}, branches {tb} tied: lowest b"
    return tied[0], why


def _tie_rank(b):
    if b["name"] not in TIE_ORDER_V73:
        raise Refused(f"bundle name {b['name']!r} is not in TIE_ORDER_V73")
    return TIE_ORDER_V73.index(b["name"])


# ---- Upgrade 4: the selection key per benchmark ----
def s2_key_v73(full_row, off_row, bench):
    tau_s2_v73(bench)
    k = s2_key(full_row, off_row)
    return k if bench == "rd" else (k[0], k[2], k[1], k[3])


def s2_promote_v73(cand_full, cand_off, inc_full, inc_off, dev_n, bench):
    return (complete(cand_full, dev_n) and complete(cand_off, dev_n) and
            s2_key_v73(cand_full, cand_off, bench) > s2_key_v73(inc_full, inc_off, bench))


def s2_select_v73(pool, dev_n, bench, u11=None):
    tau_s2_v73(bench)
    names = [b["name"] for b in pool]
    if len(set(names)) != len(names):
        raise Refused(f"duplicate bundle names {names}")
    for b in pool:
        _tie_rank(b)
    ok = [b for b in pool if complete(b.get("full"), dev_n) and complete(b.get("off"), dev_n)]
    if not ok:
        raise Refused("no complete Dev bundle to select from")
    key = max(s2_key_v73(b["full"], b["off"], bench) for b in ok)
    tied = sorted((b for b in ok if s2_key_v73(b["full"], b["off"], bench) == key), key=_tie_rank)
    by_order = tied[0]
    why = f"s2_key {key}"
    if len(tied) == 1:
        return by_order, f"{by_order['name']} ({by_order['model']}) {why}"
    tn = [b["name"] for b in tied]
    why += f", tied {tn}"
    if bench == "rd" and u11:
        gate = u11.get("gate")
        w = u11_winner(tn, u11["pair"])
        plateau = int(by_order["full"]["successes"]) == 0 and int(by_order["off"]["successes"]) == 0
        if w is None:
            why += f": U11 ({gate}) no unique winner, tie order decided"
        elif BASE72 in tn and w != BASE72 and not (gate == "validated" or plateau):
            why += f": U11 ({gate}) preferred {w}, base protection kept {BASE72} (tie order decided)"
        else:
            b = next(x for x in tied if x["name"] == w)
            return b, f"{b['name']} ({b['model']}) {why}: U11 ({gate}) decided"
    else:
        why += f": tie order {list(TIE_ORDER_V73)} decided"
    return by_order, f"{by_order['name']} ({by_order['model']}) {why}"


# ---- the test plan ----
def s2_test_plan_v72(band, selected, base):
    if band == "S3_skip":
        return {"run": False, "import": "v7_2", "reason": "S3_skip: v7_2's effective test tiers, imported at unblind"}
    if band not in ACTIVE_V73:
        raise Refused(f"band {band!r} (one of {BANDS_V73})")
    if selected is None:
        raise Refused(f"{band}: no selected bundle")
    if selected["name"] in (R72.BASE, R72.BASE71):
        raise Refused(f"{band}: {selected['name']} is not a v7.3 bundle")
    if selected["name"] == BASE72 and base is not None and same_files(selected, base):
        return {"run": False, "import": "v7_2",
                "reason": f"{band}: {BASE72} byte-identical (files and model): v7_2's effective test tiers"}
    return {"run": True, "import": None,
            "reason": f"{band}: {selected['name']} ({selected['model']}) runs the three test tiers"}


# ---- selftest ----
def selftest():
    bad, n = [], [0]

    def ck(name, cond):
        n[0] += 1
        if not cond:
            bad.append(name)
            print("FAIL", name)

    def refuses(fn):
        try:
            fn()
        except Refused:
            return True
        return False

    sel = {"name": BASE72, "model": BASE_MODEL, "sha": "a", "tools_sha": EMPTY_SHA, "shared_sha": "s", "origin": "x"}
    for bench, dn in (("rd", 20), ("rc", 40)):
        f = {"dev_n": dn, "g72_band": "S1_warm_mm", "g72_best_off_sr": "0", "g72_full": [17 * dn // 20, dn],
             "g72_off": [0, dn], "g72_selected": sel}
        r = s2_route_v73(f, bench)
        ck(f"{bench} full>=tau S3", r["band"] == "S3_skip" and r["test_import"] == "v7_2" and not r["evolve"]
           and r["lanes"] == [])
        r = s2_route_v73(dict(f, g72_full=[17 * dn // 20 - 1, dn]), bench)
        ck(f"{bench} 0 off -> S0", r["band"] == "S0_clean_mm" and r["lanes"] == [[OPUS, "clean", 3], [GPT, "clean", 3],
                                                                                 [BASE_MODEL, "clean", 2]])
        r = s2_route_v73(dict(f, g72_full=[1, dn], g72_off=[dn // 10, dn]), bench)
        ck(f"{bench} off == tau_zero -> S0", r["band"] == "S0_clean_mm" and r["best_off_sr"] == "1/10")
        r = s2_route_v73(dict(f, g72_full=[1, dn], g72_off=[dn // 10 + 1, dn]), bench)
        ck(f"{bench} off > tau_zero -> S1", r["band"] == "S1_warm_mm" and r["evolve"] and
           r["lanes"] == [[OPUS, "warm", 2], [GPT, "warm", 2], [BASE_MODEL, "warm", 2]] and r["test_import"] is None)
        r = s2_route_v73(dict(f, g72_full=[1, dn], g72_off=None, g72_best_off_sr="1/2"), bench)
        ck(f"{bench} best_off from route", r["band"] == "S1_warm_mm" and r["best_off_sr"] == "1/2")
        r = s2_route_v73(dict(f, g72_full=[0, dn], g72_off=None, g72_best_off_sr=None), bench)
        ck(f"{bench} no off facts -> S0", r["band"] == "S0_clean_mm" and r["best_off_sr"] is None)
        r = s2_route_v73({"dev_n": dn, "g72_band": "S3_skip", "g72_selected": None}, bench)
        ck(f"{bench} G72 S3", r["band"] == "S3_skip" and r["test_import"] == "v7_2" and r["source"] == "v7_2")
        ck(f"{bench} refuse incomplete", refuses(lambda: s2_route_v73(dict(f, g72_full=[3, dn - 1]), bench)))
        ck(f"{bench} refuse band", refuses(lambda: s2_route_v73(dict(f, g72_band="S9"), bench)))
        ck(f"{bench} refuse no sel", refuses(lambda: s2_route_v73(dict(f, g72_selected=None), bench)))
        ck(f"{bench} S2_unlock G72 routes", s2_route_v73(dict(f, g72_band="S2_unlock", g72_full=[0, dn]),
                                                         bench)["band"] == "S0_clean_mm")
    ck("refuse bench", refuses(lambda: s2_route_v73({"dev_n": 20, "g72_band": "S3_skip"}, "xx")))
    ck("taus", TAU_S2_RD_V73 * 20 == 17 and TAU_S2_RC_V73 * 40 == 34)
    # guard
    ck("guard forbids", not dev_read_ok("/r/v7_3/c/sel/test/x.json") and not dev_read_ok("/r/unblind/a") and
       dev_read_ok("/r/v7_2/c/summary.json"))
    ck("guard refuses v7.3", refuses(lambda: dev_guard("/r/x/test_plan.json")))
    # bridge
    pick = bridge_pick([{"key": "k", "round": 1, "tools_sha": "t", "row": {"successes": 1, "n": 20, "mean_score": 0}}])
    ck("bridge yes", bridge_applicable_v73(sel, pick))
    ck("bridge no tools/pick", not bridge_applicable_v73(dict(sel, tools_sha="t"), pick) and
       not bridge_applicable_v73(sel, None))
    # u11_winner
    order = {"a": 3, "b": 2, "c": 1}
    ck("u11 winner", u11_winner(["c", "a", "b"], lambda x, y: order[x] > order[y]) == "a")
    ck("u11 tuple", u11_winner(["a", "b"], lambda x, y: (order[x] > order[y], "r")) == "a")
    ck("u11 none", u11_winner(["a", "b"], lambda x, y: (False, "invalid")) is None)
    # tournament
    def br(b, fs, os_):
        return {"b": b, "off_fast": {"successes": os_, "score": 0.0},
                "full_fast": None if fs is None else {"successes": fs, "score": 0.0}}
    vs = [br(1, 0, 0), br(2, 0, 0), br(3, None, 5)]
    pr = {"pair": lambda a, b: a == 2, "gate": "validated"}
    ck("tour lowest b", tournament_v73(vs, "rd")[0]["b"] == 1)
    ck("tour u11 rd", tournament_v73(vs, "rd", pr)[0]["b"] == 2)
    ck("tour u11 not rc", tournament_v73(vs, "rc", pr)[0]["b"] == 1)
    ck("tour key first", tournament_v73([br(1, 0, 0), br(2, 1, 0)], "rd", pr)[0]["b"] == 2)
    ck("tour alias", fast_rank_key_u11 is R72.fast_rank_key)
    # selection
    def bd(name, fs, os_, model=OPUS, dn=20):
        return {"name": name, "model": model, "full": {"successes": fs, "n": dn, "mean_score": 0.0},
                "off": {"successes": os_, "n": dn, "mean_score": 0.0}}
    pool = [bd(OPUS, 2, 3), bd(BASE72, 2, 3, BASE_MODEL), bd(GPT, 1, 9)]
    prefer = lambda g: {"gate": g, "pair": lambda a, b: a == OPUS}  # noqa: E731
    ck("sel tie order", s2_select_v73(pool, 20, "rd")[0]["name"] == BASE72)
    ck("sel u11 validated", s2_select_v73(pool, 20, "rd", prefer("validated"))[0]["name"] == OPUS)
    c, why = s2_select_v73(pool, 20, "rd", prefer("unvalidated"))
    ck("sel base protection", c["name"] == BASE72 and "base protection" in why)
    zero = [bd(OPUS, 0, 0), bd(BASE72, 0, 0, BASE_MODEL)]
    ck("sel 0/0 plateau", s2_select_v73(zero, 20, "rd", prefer("unvalidated"))[0]["name"] == OPUS)
    ck("sel invalid", s2_select_v73(zero, 20, "rd", {"gate": "invalid", "pair": lambda a, b: (False, "invalid")})[0]
       ["name"] == BASE72)
    ck("sel no u11 rc", s2_select_v73(zero, 20, "rc", prefer("validated"))[0]["name"] == BASE72)
    nb = [bd(OPUS, 2, 3), bd(GPT, 2, 3)]
    ck("sel u11 without base", s2_select_v73(nb, 20, "rd", {"gate": "unvalidated",
                                                            "pair": lambda a, b: a == GPT})[0]["name"] == GPT)
    ck("sel key wins", s2_select_v73([bd(GPT, 3, 0), bd(BASE72, 2, 9)], 20, "rd")[0]["name"] == GPT)
    ck("sel skip incomplete", s2_select_v73([bd(GPT, 9, 9, dn=19), bd(OPUS, 0, 0)], 20, "rd")[0]["name"] == OPUS)
    ck("sel rc 40", s2_select_v73([bd(GPT, 9, 9, dn=40)], 40, "rc")[0]["name"] == GPT)
    ck("sel refuse dup", refuses(lambda: s2_select_v73([bd(OPUS, 0, 0), bd(OPUS, 1, 0)], 20, "rd")))
    ck("sel refuse name", refuses(lambda: s2_select_v73([bd("base_v7_1", 0, 0)], 20, "rd")))
    ck("sel refuse empty", refuses(lambda: s2_select_v73([bd(OPUS, 0, 0, dn=19)], 20, "rd")))
    # Upgrade 4: the per-benchmark key
    def rows(fs, os_, fm, om, dn=40):
        return ({"successes": fs, "n": dn, "mean_score": fm}, {"successes": os_, "n": dn, "mean_score": om})
    a, b = rows(5, 9, 0.5, 0.6), rows(5, 7, 0.9, 0.9)
    ck("key rd order", s2_key_v73(*a, "rd") == s2_key(*a) == (5, 0.5, 9, 0.6))
    ck("key rc order", s2_key_v73(*a, "rc") == (5, 9, 0.5, 0.6))
    ck("key rc off before mean", s2_key_v73(*a, "rc") > s2_key_v73(*b, "rc") and
       s2_key_v73(*a, "rd") < s2_key_v73(*b, "rd"))
    ck("key full first rc", s2_key_v73(*rows(6, 0, 0.0, 0.0), "rc") > s2_key_v73(*a, "rc"))
    ck("key refuse bench", refuses(lambda: s2_key_v73(*a, "xx")))
    ck("promote rc", s2_promote_v73(*a, *b, 40, "rc") and not s2_promote_v73(*b, *a, 40, "rc"))
    ck("promote rd", s2_promote_v73(*b, *a, 40, "rd") and not s2_promote_v73(*a, *b, 40, "rd"))
    ck("promote equal no", not s2_promote_v73(*a, *a, 40, "rc"))
    ck("promote incomplete no", not s2_promote_v73(*rows(9, 9, 1.0, 1.0, dn=39), *a, 40, "rc"))
    def bdm(name, r, model=OPUS):
        return {"name": name, "model": model, "full": r[0], "off": r[1]}
    rc_pool = [bdm(BASE72, b, BASE_MODEL), bdm(GPT, a, GPT)]
    ck("sel rc off before mean", s2_select_v73(rc_pool, 40, "rc")[0]["name"] == GPT)
    ck("sel rd mean before off", s2_select_v73(rc_pool, 40, "rd")[0]["name"] == BASE72)
    # Upgrade 1: the gate detector
    g = "def run(ctx):\n    ctx.commit_gate([1])\n    return (yield from ctx.finish_or_yield(ok=True))\n"
    ck("gates both", has_v73_gates(g) and has_v73_gates(g.encode()))
    ck("gates names", has_v73_gates("from x import commit_gate, finish_or_yield\ncommit_gate(1)\nfinish_or_yield(1)\n"))
    ck("gates one missing", not has_v73_gates("def run(ctx):\n    ctx.commit_gate([1])\n"))
    ck("gates mention only", not has_v73_gates("# ctx.commit_gate ctx.finish_or_yield\nx = 'commit_gate(finish_or_yield)'\n"))
    ck("gates no call", not has_v73_gates("f = ctx.finish_or_yield\ng = ctx.commit_gate\n"))
    ck("gates syntax", not has_v73_gates(g + "def (:\n") and not has_v73_gates(b"\xff\xfe") and not has_v73_gates(""))
    # test plan
    ck("plan S3", s2_test_plan_v72("S3_skip", None, None) == {"run": False, "import": "v7_2", "reason":
                                                              "S3_skip: v7_2's effective test tiers, imported at unblind"})
    ck("plan base same", not s2_test_plan_v72("S1_warm_mm", sel, dict(sel))["run"])
    ck("plan base changed", s2_test_plan_v72("S0_clean_mm", sel, dict(sel, sha="b"))["run"])
    ck("plan lane", s2_test_plan_v72("S1_warm_mm", dict(sel, name=OPUS, model=OPUS), sel)["run"])
    ck("plan refuse", refuses(lambda: s2_test_plan_v72("S2_unlock", sel, sel)) and
       refuses(lambda: s2_test_plan_v72("S1_warm_mm", dict(sel, name="base_v7_1"), sel)) and
       refuses(lambda: s2_test_plan_v72("S1_warm_mm", None, sel)))
    print(f"{n[0]} checks, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(selftest())

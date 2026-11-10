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

"""e6 Track B: the inputs of the online arms (docs/e6_online_x_as_policy_design.md, protocol e6 registration II).

context: <out>/<Task>.json for main.py --runtime_mode online --online_context <out>, one per non-stick task of the
digest, read by avo_vla/online/controllers.py. Every text comes from scripts/synthesize_trackers.py.
- The code arms (R1-Ep-Code and R2-REPL-CaPX: X-Coro; R1-Ep-ReKep: X-ReKep) get the e5 request, checked against the
  request_sha256 of every e5 package of that cell, changed only where an online episode differs from offline
  synthesis: the probe ask at its end is removed (the arm's LIVE text follows, with this episode's observation and
  scene graph); the e5-T tool blocks the program can reach under the e6full adapter follow the motion text (Coro:
  macro, perc, wd, with the macro copy of base_tracker.py; ReKep, whose interpreter emits only move, press and policy
  actions: perc, wd); and the five mentions of the offline replay check are removed.
- The action arms and the guards get the same pieces on their own: the policy facts and training goals, the digest
  (without its first frames), the upstream prompt, and the tool blocks without their replay bullets, each block
  checked against the request_sha256 of every e5 package of its T cell.

phrases: <out>/phrases_<tag>.json, each task's noun phrases from the probe of F2a-norm k1 (k2, then k3, when k1 read
none), with phrases_<tag>.sources.json.

bases: the frozen packages of R2-Online-PDDL (the X-PDDL k1 package with pddl_online_tracker.py as tracker.py) and
R2-Hybrid-Guard (the X-TR k1 package, unchanged), as <out>/PDDLon_<tag>/<Task>/ and <out>/TRbase_<tag>/<Task>/ with
source.json, and manifest.json per arm. A synthesis fallback is copied as it is; the arm then never asks the model.

  python avo_vla/online/build_context.py context --e5_pkgs runs/e5/runs/e5/pkgs --out runs/e6b/context
  python avo_vla/online/build_context.py phrases --tag gemini-3-flash-preview --pkgs runs/e4/runs/e4/pkgs --out runs/e6b/context
  python avo_vla/online/build_context.py bases --tag gemini-3-flash-preview --pkgs runs/e5/runs/e5/pkgs --out runs/e6b/pkgs
Nothing is overwritten with different content.
"""
import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import synthesize_trackers as S  # noqa: E402
from demo_digest import H5_DIR, first_frame, render  # noqa: E402

DIGEST = ROOT / "runs/w1/demo_digest.json"
PDDL_ONLINE = ROOT / "avo_vla/representations/pddl_online_tracker.py"
# structure: (e5 cell, tool blocks after the motion text, embeds the macro copy of base_tracker.py)
CODE = {"coro": ("Coro", ("macro", "perc", "wd"), True), "rekep": ("ReKep", ("perc", "wd"), False)}
T_E5 = {"macro": "TMacro", "perc": "TPerc", "wd": "TWd"}
FRAMES = " The first execution frame of each demonstration follows, in the same order."
RULES_REPLAY = (", and a replay of training demonstrations calls it with the real observations and perception models; "
                "it must not raise on either.", "; it must not raise.")
CTX_REPLAY = (", primitive_steps), empty in the replay check; and vision_tool.", ", primitive_steps); and vision_tool.")
BULLETS = {"prim": "\n- The replay check below does not run the planner: for any action it advances the recorded "
                   "demonstration by step_budget steps, and its outcomes carry no execution field.",
           "macro": "\n- The replay check below runs neither the macros nor stop_when: it advances the recorded "
                    "demonstration by step_budget steps.",
           "wd": "\n- The replay check below does not run the watchdog."}
BASES = {"PDDLon": ("PDDL", "pddl"), "TRbase": ("TR", "tr")}


def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def once(text, old, new):
    assert text.count(old) == 1, old[:160]
    return text.replace(old, new)


def tasks_of(digests):
    return [t for t in digests if t not in S.STICK_TASKS]


def write_new(path, data):
    """Writes data (bytes) to path unless path already holds other bytes."""
    path = Path(path)
    if path.exists() and path.read_bytes() != data:
        raise SystemExit(f"{path} exists with other content")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def e5_requests(e5_pkgs, cell, task):
    """request_sha256 of every e5 package of cell (k1 to k3, both models) on task; a contract-review fallback records
    the request of its third draw as draw3_request_sha256."""
    records = [json.loads(p.read_text()) for p in Path(e5_pkgs).glob(f"{cell}_*/{task}/synthesis.json")]
    found = {r["request_sha256"] if "request_sha256" in r else r["draw3_request_sha256"] for r in records}
    if not found:
        raise SystemExit(f"no e5 {cell} package of {task} under {e5_pkgs}")
    return found


def code_request(task, digests, goals, fm, structure):
    """The online request of a code arm and the sha256 of the e5 request it is made from."""
    _, blocks, macros = CODE[structure]
    text = S.build_request(task, digests, goals, "fm-probe", fm, primitives=True, structure=structure)
    base = sha(text)
    assert text.endswith(S.PROBE_ASK) and text.count(S.PROBE_ASK) == 1
    text = text[:-len(S.PROBE_ASK)].rstrip()
    if macros:
        text = once(text, S.base_tracker_text(True).strip(), S.macro_base_tracker().strip())
    motion, structure_block = S.prim_tools(), S.x_block(structure)
    text = once(text, motion + "\n\n" + structure_block,
                "\n\n".join([motion, *(S.t_block(b, fm) for b in blocks), structure_block]))
    for old, new in S.T_PERC_EDITS * ("perc" in blocks):
        text = once(text, old, new)
    for old, new in [RULES_REPLAY, CTX_REPLAY] + [(BULLETS[k], "") for k in ("prim", *blocks) if k in BULLETS]:
        text = once(text, old, new)
    assert "replay" not in text.lower(), task
    return text, base


def check_t_blocks(task, digests, goals, fm, e5_pkgs):
    """Each tool block renders as in the e5 T cell's request."""
    for block, cell in T_E5.items():
        text = S.build_request(task, digests, goals, "fm-probe", fm, primitives=True, e4="N", t_cell=block)
        if e5_requests(e5_pkgs, cell, task) != {sha(text)}:
            raise SystemExit(f"{task}: the {cell} request differs from the e5 packages' request_sha256")


def pieces(task, digests, goals):
    """(policy facts with the training goals, digest text) from REQUEST, as build_request fills them."""
    paragraphs = S.REQUEST.split("\n\n")
    grounded = [s["grounded"] for d in digests for s in d["segments"]]
    example = next((g for g in grounded if S.POINT.search(g)), None)
    facts = paragraphs[0] if example else once(paragraphs[0], *S.NO_POINT)
    facts = facts.format(example=example or grounded[0])
    [goal_par] = [p for p in paragraphs if p.startswith("Task goals in the training set")]
    note, shown = S.goal_block(goals)
    [digest_par] = [p for p in paragraphs if p.startswith("Below are digests")]
    digest = once(digest_par, FRAMES, "").format(n=len(digests)) + "\n\n" + render(digests)
    return facts + "\n\n" + goal_par.format(goal_note=note, goals=shown), digest


def fm_config(e5_pkgs):
    configs = {json.dumps(json.loads(p.read_text())["fm_server"], sort_keys=True)
               for p in Path(e5_pkgs).glob("*/meta.json") if "fm_server" in json.loads(p.read_text())}
    if len(configs) != 1:
        raise SystemExit(f"the e5 packages under {e5_pkgs} do not share one fm_server: {sorted(configs)}")
    return json.loads(configs.pop())


def build_contexts(args):
    digest_bytes = Path(args.digest).read_bytes()
    digests, fm = json.loads(digest_bytes), fm_config(args.e5_pkgs)
    digest_sha = {json.loads(p.read_text()).get("digest_sha256") for p in Path(args.e5_pkgs).glob("*/meta.json")}
    if digest_sha != {sha(digest_bytes)}:
        raise SystemExit(f"{args.digest} is not the digest the e5 packages were written from")
    interpreters = {s: S.X_TRACKERS[s].read_text() for s in ("coro", "rekep", "tr")}
    interpreters["pddl_online"] = PDDL_ONLINE.read_text()
    prim = once(S.prim_tools(), BULLETS["prim"], "")
    macro, wd = (once(S.t_block(b), BULLETS[b], "") for b in ("macro", "wd"))
    common = {"fm_server": fm, "camera": S.CAMERA.read_text(), "system_code": S.system_text("fm-probe", True),
              "repair": S.REPAIR, "interpreters": interpreters, "graph_last_line": S.GRAPH_LAST_LINE,
              "tool_text_prim": prim, "tool_text_macro": prim + "\n\n" + macro,
              "tool_text_full": prim + "\n\n" + macro + "\n\n" + wd, "perc_text": S.t_block("perc", fm),
              "detector": fm["detector"]}
    sources = {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in
               [Path(S.__file__), ROOT / "scripts/demo_digest.py", PDDL_ONLINE, S.CAMERA, S.STRUCTURE_CHECK,
                S.BASE_TRACKER, S.PRIMITIVES, *(S.X_TRACKERS[s] for s in ("coro", "rekep", "tr"))]}
    for task in tasks_of(digests):
        d, goals = digests[task], S.train_goals(task, args.h5_dir)
        check_t_blocks(task, d, goals, fm, args.e5_pkgs)
        requests = {s: code_request(task, d, goals, fm, s) for s in CODE}
        for s, (_, base) in requests.items():
            if e5_requests(args.e5_pkgs, CODE[s][0], task) != {base}:
                raise SystemExit(f"{task}: the {CODE[s][0]} request differs from the e5 packages' request_sha256")
        facts, digest_text = pieces(task, d, goals)
        frames = [base64.b64encode(S.png(first_frame(task, e["episode"], args.h5_dir))).decode() for e in d]
        context = {"task": task, **common, "kinematics": S.kinematics_source(task),
                   **{f"request_{s}": text for s, (text, _) in requests.items()}, "digest_frames": frames,
                   "policy_facts": facts, "digest_text": digest_text,
                   "upstream_prompt": S.load_prompts().prompt_dict_grounded[task].strip(),
                   "provenance": {"digest_sha256": sha(digest_bytes), "prompts_hash": S.prompts_hash(), "sources": sources,
                                  "train_goals": len(goals), "digest_episodes": [e["episode"] for e in d],
                                  "e5_request_sha256": {s: base for s, (_, base) in requests.items()},
                                  "request_sha256": {s: sha(text) for s, (text, _) in requests.items()}}}
        write_new(Path(args.out) / f"{task}.json", json.dumps(context, indent=1).encode())
        print(task, {s: sha(t)[:8] for s, (t, _) in requests.items()}, "frames", len(frames), "goals", len(goals), flush=True)


def build_phrases(args):
    found, sources = {}, {}
    for task in tasks_of(json.loads(Path(args.digest).read_text())):
        for k in ("", "_k2", "_k3"):
            path = Path(args.pkgs) / f"F2a-norm_{args.tag}{k}" / task / "synthesis.json"
            probe = json.loads(path.read_text()).get("probe") or {}
            if probe.get("phrases"):
                found[task] = probe["phrases"]
                sources[task] = {"synthesis": str(path.resolve()), "probe_status": probe.get("status"),
                                 "synthesis_sha256": sha(path.read_bytes())}
                break
        else:
            raise SystemExit(f"{task}: no F2a-norm probe of {args.tag} read any phrases")
        print(task, sources[task]["synthesis"].split("/")[-3], len(found[task]), flush=True)
    write_new(Path(args.out) / f"phrases_{args.tag}.json", json.dumps(found, indent=1).encode())
    write_new(Path(args.out) / f"phrases_{args.tag}.sources.json", json.dumps(sources, indent=1).encode())


def build_bases(args):
    from avo_vla.evolution.packages import package_hash, read_package, write_package
    for name, (cell, structure) in BASES.items():
        target, manifest = Path(args.out) / f"{name}_{args.tag}", {}
        for task in tasks_of(json.loads(Path(args.digest).read_text())):
            src = Path(args.pkgs) / f"{cell}_{args.tag}" / task
            record = json.loads((src / "synthesis.json").read_text())
            files, entry, _ = read_package(src / "tracker.py")
            if entry != "tracker.py" or package_hash(files) != record["package_hash"]:
                raise SystemExit(f"{src} does not hold the package its synthesis.json records")
            consults = files["tracker.py"] == S.X_TRACKERS[structure].read_text()
            if not (consults or files == {"tracker.py": S.FALLBACK}) or consults != (record["status"] == "ok"):
                raise SystemExit(f"{src}: tracker.py is neither the {structure} interpreter nor the fallback as recorded")
            new = {**files, "tracker.py": PDDL_ONLINE.read_text()} if name == "PDDLon" and consults else dict(files)
            bundle = target / task / "bundle.json"
            if bundle.exists() and json.loads(bundle.read_text())["package_hash"] != package_hash(new):
                raise SystemExit(f"{target / task} exists with another package")
            write_package(target / task, new)
            manifest[task] = {"source": str(src.resolve()), "source_package_hash": record["package_hash"],
                              "status": record["status"], "consults_model": consults, "package_hash": package_hash(new)}
            write_new(target / task / "source.json", json.dumps(manifest[task], indent=1).encode())
            print(name, args.tag, task, record["status"], package_hash(new)[:8], flush=True)
        write_new(target / "manifest.json", json.dumps(manifest, indent=1).encode())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--digest", default=str(DIGEST))
    common.add_argument("--out", required=True)
    c = sub.add_parser("context", parents=[common])
    c.add_argument("--e5_pkgs", required=True, help="the e5 package root (request_sha256 and fm_server checks)")
    c.add_argument("--h5_dir", default=str(H5_DIR))
    for name in ("phrases", "bases"):
        s = sub.add_parser(name, parents=[common])
        s.add_argument("--tag", required=True, help="model tag of the package names, e.g. claude-opus-4-20250514-high")
        s.add_argument("--pkgs", required=True, help="package root holding F2a-norm_<tag>* (phrases) or PDDL_/TR_<tag> (bases)")
    args = p.parse_args()
    {"context": build_contexts, "phrases": build_phrases, "bases": build_bases}[args.command](args)


if __name__ == "__main__":
    main()

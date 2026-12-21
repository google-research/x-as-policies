#!/usr/bin/env python3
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
"""Convert released X-Harness policies from a local Hugging Face dataset checkout into `x_harness.sft.v1` JSONL.

    python scripts/export_hf_sft.py --local-dir ./x-as-policies --out hf_sft.jsonl \\
      --benchmark libero --role evolved_final --min-sr 0.8

Defaults to runnable shipped adapters (`--runnable-only` on by default, skipping `robodojo` and unadapted archival
`robomme` tasks with explicit skip counts). Context prompts are built with an explicit `Vision(backend=None)` so
ambient `XHARNESS_PERCEPTION_URL` never alters exported examples, and LIBERO contexts preserve `condition`.
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import replay_released_policy as RP  # noqa: E402
from x_harness.benchmarks import make_benchmark  # noqa: E402
from x_harness.harness import context as C  # noqa: E402
from x_harness.harness.evolution import WRITE_REQUEST  # noqa: E402
from x_harness.harness.sft import SFTWriter  # noqa: E402
from x_harness.tools.vision import Vision  # noqa: E402

SYSTEM_PROMPT = "You write control programs for robots. Follow the format you are asked for."


def build_parser():
    p = argparse.ArgumentParser(
        prog="export_hf_sft.py",
        description="Export released HF archive policy programs to x_harness.sft.v1 JSONL.",
    )
    p.add_argument("--local-dir", required=True, help="Local downloaded/staged HF dataset directory.")
    p.add_argument("--out", required=True, help="Output JSONL path (overwritten cleanly if existing).")
    p.add_argument("--benchmark", help="Filter by benchmark name (e.g., libero, robocasa, simpler).")
    p.add_argument("--task", help="Filter by canonical task name.")
    p.add_argument("--condition", help="Filter by LIBERO-PRO condition (std, object, swap, lan, task).")
    p.add_argument("--role", help="Filter by manifest role (e.g., evolved_final).")
    p.add_argument("--setting", help="Filter by study setting (e.g., offline_evolved_8rounds).")
    p.add_argument("--model", help="Filter by VLM model name.")
    p.add_argument("--vla", help="Filter by base VLA policy.")
    p.add_argument("--min-sr", type=float, default=None,
                   help="Keep only programs whose resolved reported_sr >= min_sr (0.0..1.0).")
    p.add_argument("--audit", action="store_true",
                   help="Run ProgramHost AST/form audit and skip programs that fail.")
    p.add_argument("--include-non-runnable", action="store_true",
                   help="Attempt non-runnable entries too (default: runnable shipped adapters only).")
    p.add_argument("--limit", type=int, default=0, help="Maximum exported examples (0 = all).")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    local_dir = Path(args.local_dir)
    programs = RP.load_program_manifest(str(local_dir), None)
    matches = RP.filter_programs(
        programs, benchmark=args.benchmark, task=args.task, model=args.model,
        condition=args.condition, role=args.role, setting=args.setting, vla=args.vla,
        runnable_only=False,
    )
    cells_index = RP.load_cells_sr_index(str(local_dir))
    lookup = RP._known_tasks_cache()

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()
    writer = SFTWriter(out_path, include_images=False, allow_test=False)

    bench_cache = {}
    ctx_cache = {}
    det_vision = Vision(backend=None)
    skipped = Counter()
    exported = 0

    try:
        for entry in matches:
            if args.limit > 0 and exported >= args.limit:
                break
            bm = str(entry.get("benchmark") or "").strip().lower()
            task = str(entry.get("task") or "").strip()
            cond = str(entry.get("condition") or "std").strip().lower() if bm == "libero" else ""

            ok, reason = RP.classify_runnable(entry, lookup)
            if not ok and not args.include_non_runnable:
                skipped[f"non_runnable:{bm}:{reason.split(':', 1)[0]}"] += 1
                continue
            if bm == "robodojo":
                skipped["non_runnable:robodojo:spec_only"] += 1
                continue

            sr, from_cells = RP.resolve_entry_sr(entry, cells_index)
            if args.min_sr is not None and (sr is None or sr < args.min_sr):
                skipped["below_min_sr"] += 1
                continue

            rel_path = entry.get("rel_path") or ""
            prog_path = local_dir / rel_path
            if not prog_path.is_file():
                skipped["missing_file"] += 1
                continue
            source = prog_path.read_text(encoding="utf-8")
            form = RP.infer_form(entry)
            if args.audit:
                try:
                    a_ok, _ = RP.check_program_source(source, form=form)
                except SyntaxError:
                    a_ok = False
                if not a_ok:
                    skipped["audit_failed"] += 1
                    continue

            bkey = (bm, cond)
            if bkey not in bench_cache:
                bkw = {"condition": cond} if (bm == "libero" and cond) else {}
                bench_cache[bkey] = make_benchmark(bm, **bkw)
            bench = bench_cache[bkey]

            ckey = (bm, cond, task, form)
            if ckey not in ctx_cache:
                try:
                    ctx_cache[ckey] = C.build_context(bench, task, form=form, vision=det_vision)
                except (KeyError, NotImplementedError, ValueError) as exc:
                    skipped[f"context_error:{bm}:{type(exc).__name__}"] += 1
                    continue

            user_prompt = ctx_cache[ckey] + "\n\n" + WRITE_REQUEST
            assistant_text = f"```python\n{source.rstrip()}\n```"
            writer.record_turn(
                "hf_archive",
                system=SYSTEM_PROMPT,
                user_parts=user_prompt,
                assistant_text=assistant_text,
                split="archive",
                metadata={
                    "program_id": entry.get("program_id"),
                    "sha256": entry.get("sha256"),
                    "benchmark": bm,
                    "task": task,
                    "condition": cond or None,
                    "form": form,
                    "role": entry.get("role"),
                    "round": entry.get("round"),
                    "setting": entry.get("setting"),
                    "study": entry.get("study"),
                    "vlm_model": entry.get("vlm_model") or entry.get("model"),
                    "vla_policy": entry.get("vla_policy"),
                    "reported_sr": sr,
                    "reported_sr_source": ("cells_summary" if from_cells else ("manifest" if sr is not None else None)),
                    "rel_path": rel_path,
                },
            )
            exported += 1
    finally:
        for b in bench_cache.values():
            b.close()

    print(f"Exported {exported} SFT examples to {out_path}")
    if skipped:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(skipped.items()))
        print(f"Skipped {sum(skipped.values())} entries ({summary})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

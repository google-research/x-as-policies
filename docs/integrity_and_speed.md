# Evaluation Integrity & Execution Speed

Robot-use agent evaluations face two recurring failure modes: **evaluation leakage** (inflated test numbers from
blurred train/test splits, swallowed infrastructure crashes, or simulator-state shortcuts) and **test-time latency**
(calling a large VLM inside every control step). X-Harness enforces structural guards for both in code.

## 1. Three Execution Tiers & Test-Time Cost

Rather than committing every task to an in-loop VLM agent, X-Harness separates **offline policy-code synthesis** from
**online control** behind one `Program` contract ([`x_harness/harness/runner.py`](../x_harness/harness/runner.py)):

| Tier | How it runs at test time | Control cadence | Test-time VLM calls | Best regime (T3 & T7) |
|---|---|---|---|---|
| **Offline** (`--tier offline`) | Frozen, audited `Program` orchestrating VLA + perception + 3D primitives | **16.7–25 Hz** on CPU | **0** | Default when training seeds are available and offline SR is already strong |
| **Semi-online** (`--tier semi_online`) | Frozen `Program` by default; `Rescue` takes over only on watchdog faults (`stagnation`, `empty_jaw`, `drop`, `predone_reject`, `program_error`) | **16.7–25 Hz** nominal; bounded multi-turn rescue on fault | **0** on nominal episodes; bounded (`<= 24` turns) on rescue | Distribution shifts, unexpected physical faults, or residual failure modes |
| **Full-online** (`--tier full_online`) | VLM chooses one action JSON per turn from step 0 | Turn-bound (VLM round-trip per action) | Every action turn | Cold-start exploration with zero training episodes |

Inside `Rescue.turn_prompt()`, X-Harness places the episode-invariant instructions, robot schema, and tool help at the
front of the prompt and appends volatile turn state (`Steps used`, `Turn N of M`, `Current TCP`, `Earlier turns`) at
the end so providers can reuse KV-cache prefixes across consecutive rescue turns.

## 2. Hard-Enforced Split & State Integrity

Every benchmark adapter inherits the same invariants (enforced by `tests/test_split_guard.py`, `tests/test_runner.py`,
and `tests/test_release_hygiene.py`):

- **Disjoint seeds & `SplitGuard` (`x_harness/core/split_guard.py`):** All 7 shipped simulator adapters carry 10
  verified training seeds (`1000..1009`) and 20 held-out test seeds (`0..19`). Opening any test episode without
  `allow_test=True` (`--allow-test`) raises `SplitViolation`, and every authorized test episode is appended to
  `test_access.jsonl`.
- **Zero test-time leakage:** `Episode.diagnostics()` raises on test episodes; `EvolutionLoop` refuses test seeds;
  `xharness serve-mcp`'s `evaluate_program` is hard-locked to `split="train"`; and `SFTWriter` (`--export-sft`) raises
  `SplitViolation` on `split="test"` unless explicitly overridden.
- **No simulator state in `obs`:** Policy code and tools receive RGB, depth, camera calibration, robot state, and a
  deterministic monotonic `snapshot_id` (`s<step>_<seq>`)—never ground-truth object poses, masks, or success flags.
- **Strict error separation (`ProgramError` vs `InfrastructureError`):** Bugs or invalid actions in policy code score
  as `program_error` (or trigger rescue). Simulator crashes, unreachable perception/policy servers, and VLM endpoint
  outages raise `InfrastructureError` and halt loudly—never silently scoring `0%`.
- **Immutable SHA-256 artifacts:** `write_frozen()` writes a program once and records its SHA-256 digest, form, seeds,
  and training scores in `FROZEN.json` without overwriting existing entries.

## 3. Statistical Rigor & Open Verification

- **Paired significance testing (`x_harness/core/stats.py`):** Comparing two arms on matched seeds uses paired
  bootstrap confidence intervals, exact paired sign/permutation tests, and Holm–Bonferroni multiple-comparison
  corrections (`paired_table`, `pair_stats`, `holm`) across 20 held-out test seeds per task.
- **Publicly verifiable archive:** All **1,454,642 deduplicated episodes**, **4,025 cell summaries**, and **15,489
  SHA-256-verified policy programs** are published on Hugging Face
  ([`yuxianglai117/x-as-policies`](https://huggingface.co/datasets/yuxianglai117/x-as-policies)). Run
  `python scripts/verify_released_logs.py --local-dir ./x-as-policies --check-integrity --summary --verify-tables` on
  CPU to audit checksums and independently recompute 28 mapped Table 2 cells from `logs/cells_summary.json` (see
  [docs/released_artifacts.md](released_artifacts.md)).

## 4. Physical Robot Safety Gates (`real_yam`)

For physical deployment on the two-arm YAM robot (`x_harness/benchmarks/real_yam/`), X-Harness enforces dry-run by
default, `--execute-motion` plus interactive operator confirmation, localhost-only ZMQ bridging, server-profile
metadata pinning, whole-chunk validation prior to sending the first target, 30 Hz pacing, `hold()` in `finally`, and
non-replay command-timeout protection (`BridgeRobot.command_uncertain` refuses further `send_action()` calls after a
motion timeout until a confirmed `hold()` succeeds).

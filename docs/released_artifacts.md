# Released Policies & Rollout Logs

The companion Hugging Face Dataset **[yuxianglai117/x-as-policies](https://huggingface.co/datasets/yuxianglai117/x-as-policies)** (`https://huggingface.co/datasets/yuxianglai117/x-as-policies`) releases the evolved policy programs and per-episode simulation rollout logs backing our technical report (470,000+ core study rollouts across 8 simulation benchmarks, 4,025 cell-level configurations, Study 1–7 summary tables, and SHA-256 checksum manifests). **Count reconciliation:** the report's 470,000+ headline summarizes the **489,380** conservative Table 5 core study rollouts, while `verify_released_logs.py --summary` reports **1,454,642** total deduplicated episode records across the full archive (including training/evolution rounds and extended validation suites). Across the **15,489** released programs, **13,432 (86.7%)** are tagged `harness_program_v1` and **7,935 (51.2%)** pass standalone `ProgramHost(..., form=...).new()` out of the box across the 7 shipped adapters (**6,353** freeform + **1,582** Study-4 structured forms `coro`/`rules`/`bt`/`pddl`/`rekep`, auto-detected from `setting` or overridden via `--form`).

This repository (`google-research/x-as-policies`) provides the harness runtime, benchmark adapters, and two CPU-ready CLI scripts to verify logs offline and replay released policies:

- [`scripts/verify_released_logs.py`](../scripts/verify_released_logs.py): verify `SHA256SUMS.txt` / `MANIFEST.json`, reconcile totals against [`results/paper_tables.json`](../results/paper_tables.json), and query cell summaries or per-episode rollout logs on CPU (no simulator needed).
- [`scripts/replay_released_policy.py`](../scripts/replay_released_policy.py): browse `programs/manifest.json`, verify per-file SHA-256 integrity, dry-run preflight checks on CPU, and execute live replays with HTML replay export.

Both scripts work with a local downloaded dataset directory (`--local-dir ./x-as-policies`, pure stdlib + NumPy for JSON/JSONL.gz and policy replay; optional `pyarrow` for scanning Parquet shards directly) or directly against Hugging Face Hub (`--hf-repo yuxianglai117/x-as-policies` or `XHARNESS_HF_REPO=yuxianglai117/x-as-policies`, lazily importing optional `huggingface_hub`). Install both optional packages at once with `pip install -e ".[artifacts]"`.

---

## Quickstart

### 1. Download & verify rollout logs on CPU (30 seconds, zero simulator)

```bash
# Optional extra for Parquet row scanning and direct HF Hub downloads:
# pip install -e ".[artifacts]"

# Download from https://huggingface.co/datasets/yuxianglai117/x-as-policies
hf download yuxianglai117/x-as-policies --repo-type dataset \
  --local-dir ./x-as-policies

# Verify SHA-256 checksums, reconcile counts, and check mapped Table 2 cells from cells_summary.json
python scripts/verify_released_logs.py --local-dir ./x-as-policies \
  --check-integrity --summary --verify-tables

# Query cell summaries and sample episodes for a benchmark, task, or VLM
python scripts/verify_released_logs.py --local-dir ./x-as-policies \
  --query --benchmark libero --task libero_10_t1 \
  --model claude-opus-5.5 --limit 10
```

Without `pyarrow`, `--summary` prints `Recon match: SKIPPED` instead of claiming a direct Parquet row count, while `--verify-tables` still recomputes 28 mapped Table 2 cells directly from `logs/cells_summary.json` (pure stdlib) and lists the 7 unmapped rows whose aggregates live in `logs/study_tables/*.parquet`.

### 2. Browse and dry-run a released policy on CPU (zero simulator)

```bash
# List runnable evolved policies (filter by --role, --round, --setting, --vla; add --audit to verify ProgramHost AST)
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --list --benchmark libero --role evolved_final --model claude-opus-5.5 \
  --runnable-only --audit --limit 20

# Verify SHA-256, full ProgramHost AST/form audit, and print runnable commands
# (auto-detects Study-4 structured forms from `setting`, or override with --form {freeform,coro,rules,bt,pddl,rekep})
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <program_id> --dry-run
```

When `programs/manifest.json` leaves `success_rate=null` and `--local-dir` contains `logs/cells_summary.json`, `replay_released_policy.py` joins `reported_sr` on an exact unique `(benchmark, task, condition, vlm_model, vla_policy, setting)` match (marked with `*` and footnote `*from logs/cells_summary.json`; ambiguous or unmatched rows remain `n/a`). Pass `--form {freeform,coro,rules,bt,pddl,rekep}` to override the auto-detected code form on either `--dry-run` or live replay. If you prefer fetching on demand from Hugging Face Hub without downloading the full dataset first, replace `--local-dir ./x-as-policies` with `--hf-repo yuxianglai117/x-as-policies` (or `export XHARNESS_HF_REPO=yuxianglai117/x-as-policies`).

### 3. Run a live simulator replay

Once the target simulator, perception server, and base policy server are running:

```bash
# Training split (default, Offline execution)
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <program_id> --split train --seeds 1000,1001,1002 \
  --html-replay replay_train.html

# Held-out test split (requires --allow-test; preserves split-guard logging)
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <program_id> --split test --allow-test --seeds 0,1,2 \
  --test-log test_access.jsonl --html-replay replay_test.html

# Semi-online watchdog rescue on top of a released policy (pass VLM options)
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <program_id> --exec-tier semi_online \
  --vlm-model <model-id> --rescue-mode full_watchdog --cache replies.jsonl \
  --split train --seeds 1000,1001
```

At completion, the script prints the live measured success rate alongside `reported_sr` (from `programs/manifest.json`, or from `logs/cells_summary.json` marked with `*` on an exact unique cell match; otherwise `n/a`).

---

## Per-Benchmark Replay Recipes

Every adapted benchmark below has its task table, action contract, scene-graph filter, and prompt facts shipped in `x_harness/benchmarks/<name>/`. See [docs/benchmarks.md#full-environment-setup](benchmarks.md#full-environment-setup) for simulator installation details and [docs/policies_and_tools.md](policies_and_tools.md) for the 15 base-policy checkpoints and transports.

| Benchmark | Tasks shipped / paper | Required env vars | Base policy server | Perception server | Replay notes |
|---|---|---|---|---|---|
| `robomme` | 14 / 16 | `ROBOMME_POLICY_ROOT`, `XHARNESS_POLICY_URL`, `XHARNESS_PERCEPTION_URL` | MME-VLA sub-goal WebSocket server (`ws://127.0.0.1:8000`; set `XHARNESS_ROBOMME_ALLOW_ANY_SERVER=1` for custom checkpoints) | `python scripts/serve_perception.py --port 8765` | 14 Panda gripper tasks adapted; the 2 stick tasks (`PatternLock`, `RouteStick`) are archival only |
| `libero` | 40 / 40 | `XHARNESS_POLICY_URL`, `XHARNESS_PERCEPTION_URL` | OpenPI `pi05_libero` WebSocket server (`ws://127.0.0.1:8000`; WebSocket only) | `python scripts/serve_perception.py --port 8765` | Pass `--condition std \| object \| swap \| lan \| task` for LIBERO-PRO shifts |
| `maniskill` | 14 / 14 | `XHARNESS_PERCEPTION_URL` | None (primitives only) | `python scripts/serve_perception.py --port 8765` | No policy server required; runs purely with perception tools and motion primitives |
| `robotwin` | 50 / 50 | `ROBOTWIN_ROOT`, `XHARNESS_POLICY_URL`, `XHARNESS_PERCEPTION_URL` | `python -m x_harness.benchmarks.robotwin.vla_server --checkpoint <ckpt> --tokenizer <tok> --port 8000` (or custom HTTP `POST /act`) | `python scripts/serve_perception.py --port 8765` | Two-arm `aloha-agilex`; CuRobo + RoboTwin assets required under `ROBOTWIN_ROOT` |
| `robocasa` | 50 / 50 | `XHARNESS_POLICY_URL`, `XHARNESS_PERCEPTION_URL` | `python -m x_harness.benchmarks.robocasa.vla_server --checkpoint <ckpt> --tokenizer <tok> --port 8000` (or custom HTTP `POST /act`) | `python scripts/serve_perception.py --port 8765` | All 37 fixed-base + 13 mobile-base tasks indexed; mobile base fixed by default (`--option allow_mobile_base=true` opt-in in `xharness run`) |
| `simpler` | 6 / 6 | `XHARNESS_POLICY_URL`, `XHARNESS_PERCEPTION_URL` | `python -m x_harness.benchmarks.simpler.vla_server --callable <module:fn> --port 8000` (or `--policy mock` for wire smoke test) | `python scripts/serve_perception.py --port 8765` | 4 WidowX Bridge tasks + 2 Google-robot tasks |
| `vlabench` | 50 / 49 | `VLABENCH_ROOT`, `XHARNESS_POLICY_URL`, `XHARNESS_PERCEPTION_URL` | `python -m x_harness.benchmarks.vlabench.vla_server --callable <module:fn> --port 8000` (or `--policy mock` for wire smoke test) | `python scripts/serve_perception.py --port 8765` | 5 tracks x 10 tasks (49 scored in Table 2 plus `t2_insert_flower`) |
| `robodojo` | 0 / 42 (`STATUS_SPEC`) | External Isaac Sim stack | External stack (`pi0.5`, `DM0.5`, `Awomo-0.5I`, `WALL-OSS-1.0-lite`) | External stack | Not runnable directly from `x_harness`; bind `ProgramHost` inside your RoboDojo stack (see [docs/benchmarks.md#robodojo](benchmarks.md#robodojo)) |

### Example per-benchmark commands

```bash
# Shared perception server (one terminal, GPU; default port 8765)
python scripts/serve_perception.py --host 127.0.0.1 --port 8765
export XHARNESS_PERCEPTION_URL=http://127.0.0.1:8765

# For generic/mock Python policies over HTTP (use serve_policy_http(fn) in Python)
python scripts/serve_policy.py --policy mock --host 127.0.0.1 --port 8000

# 1. RoboMME (requires ROBOMME_POLICY_ROOT and MME-VLA sub-goal WebSocket server)
export ROBOMME_POLICY_ROOT=/path/to/robomme_policy_learning
export XHARNESS_POLICY_URL=ws://127.0.0.1:8000
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <robomme_program_id> --split test --allow-test --seeds 0,1,2

# 2. LIBERO / LIBERO-PRO (OpenPI WebSocket server; choose shift via --condition)
export XHARNESS_POLICY_URL=ws://127.0.0.1:8000
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <libero_program_id> --condition swap \
  --split test --allow-test --seeds 0,1,2

# 3. ManiSkill3 (primitives only — no policy server needed)
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <maniskill_program_id> --split test --allow-test --seeds 0,1,2

# 4. RoboTwin 2.0 (ROBOTWIN_ROOT + CuRobo + robotwin/vla_server.py on port 8000)
export ROBOTWIN_ROOT=/path/to/RoboTwin
export XHARNESS_POLICY_URL=http://127.0.0.1:8000
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <robotwin_program_id> --split test --allow-test --seeds 0,1,2

# 5. RoboCasa365 (fixed-base adapter; robocasa/vla_server.py on port 8000)
export XHARNESS_POLICY_URL=http://127.0.0.1:8000
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <robocasa_program_id> --split test --allow-test --seeds 0,1,2

# 6. SimplerEnv (HTTP POST /act server matching simpler/vla.py)
export XHARNESS_POLICY_URL=http://127.0.0.1:8000
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <simpler_program_id> --split test --allow-test --seeds 0,1,2

# 7. VLABench (VLABENCH_ROOT + HTTP POST /act matching vlabench/primitives.py)
export VLABENCH_ROOT=/path/to/VLABench
export XHARNESS_POLICY_URL=http://127.0.0.1:8000
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <vlabench_program_id> --split test --allow-test --seeds 0,1,2
```

### 4. Export released policies as `x_harness.sft.v1` JSONL

Convert runnable released policies from a local dataset checkout into chat-format SFT JSONL (rebuilding canonical
benchmark/condition context deterministically with `Vision(backend=None)` and skipping unadapted archival entries by
default):

```bash
python scripts/export_hf_sft.py --local-dir ./x-as-policies \
  --benchmark libero --role evolved_final --min-sr 0.8 \
  --audit --out libero_sft.jsonl
```

---

## Compatibility & Scope Notes

- **Runnable vs. archival program interfaces (`interface_version` & `ProgramHost` audit):**
  - `harness_program_v1` (**13,432 / 15,489 = 86.7%**): unified `class Program` files and Study-4 structured-form templates. Across the 7 shipped simulator adapters, **`7,935 / 15,489` (51.2%)** pass standalone `ProgramHost(..., form=...).new()` out of the box (**6,353** freeform + **1,582** Study-4 structured forms `coro`/`rules`/`bt`/`pddl`/`rekep`, auto-detected from `setting` or overridden via `--form`).
  - `scripts/replay_released_policy.py --runnable-only` excludes non-standalone / archival groups up front (**9,631** candidate entries across the 7 adapters) and runs the real `ProgramHost(..., form=...).new()` audit inside `--dry-run`, so any remaining historical audit mismatches (such as RoboCasa `runtime_tiers_pool` scripts importing `cv2`/`skills`, or legacy `time`/`getattr`/relative-import usages) fail loudly at dry-run (`exit 3`) rather than false-passing.
  - **Archival / extended-runtime categories (preserved for full study transparency):**
    - `robodojo` (`STATUS_SPEC`): external Isaac Sim evaluation stack (`3,244` `harness_program_v1` programs + `945` `skill_program_v1` programs; see [docs/benchmarks.md#robodojo](benchmarks.md#robodojo)).
    - `skill_program_v1` (`1,421`): RoboCasa365 / RoboDojo multi-VLM skill-pool candidates subclassing `SkillProgram` (require the external skill-pool runtime).
    - `legacy_robomme_tracker` (`635`): early RoboMME perception-tracker studies with inline compatibility shims.
    - `robomme` `context_rehearsal` (`420`): archival state-graph (`GRAPH`) programs rather than `ProgramHost`'s 3-method interface.
    - `tool_bank_evolution` (`123`): composed tool-bank hook wrappers (require `BankedHost` / external composition rather than standalone single-file `ProgramHost`).
    - Unadapted RoboMME stick tasks (`14`: `PatternLock`, `RouteStick`) and `python_script_v1` (`1` standalone helper).
  - `scripts/replay_released_policy.py` checks both manifest eligibility and `ProgramHost` audit before execution and exits cleanly (`exit 3`) with an explicit explanation for archival or non-auditing entries.
- **RoboMME stick tasks:** `PatternLock` and `RouteStick` use `panda_stick` without a gripper and are not adapted in `x_harness/benchmarks/robomme/env.py`; their released programs and logs remain verifiable via `verify_released_logs.py` and inspectable as source code.
- **RoboCasa365 mobile-base tasks:** All 50 tasks are registered in `x_harness/benchmarks/robocasa/tasks.py` (37 fixed-base + 13 marked `mobile_base=True`). The shipped RoboCasa365 adapter keeps the mobile base fixed; replaying the 13 mobile-base tasks to full paper performance requires enabling mobile-base navigation controls in the simulator runtime.
- **RoboDojo:** Remains a contract and seed-protocol specification (`STATUS_SPEC`). Its 42 tasks' evolved programs and rollout logs are included in the Hugging Face dataset for inspection and external-stack integration; see [docs/benchmarks.md#robodojo](benchmarks.md#robodojo) and `x_harness/benchmarks/robodojo/env.py`.
- **Simulation-only dataset scope:** The Hugging Face release covers the 8 simulation benchmarks only. Raw physical YAM robot recordings, hardware bridge configs, and checkpoints are excluded from the public dataset; offline replay of held-out Real YAM recordings is documented separately in [docs/benchmarks.md#real-yam](benchmarks.md#real-yam).
- **Safety boundary:** Released model-written programs are verified by SHA-256 and audited by `ProgramHost`, which catches accidental/buggy code but is not an OS sandbox. Run untrusted or modified programs inside an isolated container.

---
name: xharness-verify-hf
description: Offline CPU verification, table reconciliation, policy AST audit, dry-run inspection, and SFT JSONL export for the companion Hugging Face dataset (yuxianglai117/x-as-policies). Use when verifying SHA-256 manifests, reconciling paper Table 2 cells (--verify-tables), listing or dry-running released policies, or running scripts/export_hf_sft.py. Don't use for local CPU mock onboarding (use xharness-quickstart) or live VLM evolution/rescue runs (use xharness-evolve-and-rescue).
---

# Verifying & Replaying Hugging Face Artifacts

Follow this workflow when inspecting, auditing, or exporting data from `yuxianglai117/x-as-policies`. Read [docs/released_artifacts.md](../../../docs/released_artifacts.md) for the full CLI flag reference.

## 1. State download size & optional extras before fetching

- Full local download of `yuxianglai117/x-as-policies` is approximately **370 MB** (15,489 released programs + 1,454,642 deduplicated rollout records + checksum manifests). Always tell the user the approximate download size before running `hf download`.
- Core JSON/JSONL.gz verification and `--verify-tables` run on CPU without extra packages. Direct Hugging Face Hub access (`--hf-repo`) and Parquet shard row-count scanning need `pip install -e ".[artifacts]"` (`huggingface_hub` + `pyarrow`).
- **Be honest about `SKIPPED` checks:** When `pyarrow` is not installed, `verify_released_logs.py --summary` prints `Recon match: SKIPPED` for direct Parquet shard counts while `--verify-tables` still recomputes 28 mapped Table 2 cells from `logs/cells_summary.json` (the remaining 7 rows live in `logs/study_tables/*.parquet`). Never claim Parquet shards were reconciled when `pyarrow` was absent.

## 2. Download & verify offline on CPU

```bash
# Download locally (~370 MB) — confirm with the user first if not already present
hf download yuxianglai117/x-as-policies --repo-type dataset --local-dir ./x-as-policies

# Verify SHA-256 manifests, summary counts, and 28 mapped Table 2 cells
python scripts/verify_released_logs.py --local-dir ./x-as-policies \
  --check-integrity --summary --verify-tables
```

Query specific cells or sample episodes:

```bash
python scripts/verify_released_logs.py --local-dir ./x-as-policies \
  --query --benchmark libero --task libero_10_t1 --model claude-opus-5.5 --limit 10
```

## 3. Browse, audit, and dry-run released policies on CPU

```bash
# Filter evolved final policies and run ProgramHost AST/form audit
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --list --benchmark libero --role evolved_final --runnable-only --audit --limit 20

# Dry-run one program on CPU (verifies SHA-256, form detection, and prints live command)
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <program_id> --dry-run
```

- Always run `--dry-run` before attempting a live simulator replay.
- Live replay on held-out test seeds requires `--split test --allow-test --test-log test_access.jsonl` and an isolated simulator + localhost perception/policy servers ([docs/benchmarks.md#full-environment-setup](../../../docs/benchmarks.md#full-environment-setup)).

## 4. Export `x_harness.sft.v1` JSONL from the archive

```bash
python scripts/export_hf_sft.py --local-dir ./x-as-policies \
  --benchmark libero --role evolved_final --limit 20 --out sft_libero.jsonl
```

Archive rows are stamped `split="archive"` with benchmark metadata (including LIBERO-PRO `condition`). Never mix held-out test-split live trajectories into SFT training exports.

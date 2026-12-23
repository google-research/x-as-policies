---
name: xharness-evolve-and-rescue
description: Multimodal pre-test policy evolution (EvolutionLoop, SelectionGate), local open-weight VLMs (vLLM/SGLang/Ollama on :8080), OpenRouter/cloud VLM backends, Semi-online Rescue, and --export-sft trajectory logging in X-Harness. Use when configuring VLM providers, evolving and freezing policy code on training seeds, or running semi_online/full_online tiers. Don't use for CPU-only mock onboarding (use xharness-quickstart), HF archive verification (use xharness-verify-hf), or adding new benchmarks/hardware bridges (use xharness-extend).
---

# Evolving Policy Code & Running Semi-Online Rescue

Follow this workflow whenever running `xharness evolve`, configuring cloud or local VLMs, or enabling test-time `Rescue`. Read [AGENTS.md](../../../AGENTS.md), [docs/open_models.md](../../../docs/open_models.md), and [docs/integrity_and_speed.md](../../../docs/integrity_and_speed.md) first.

## 1. Mandatory cost, download, and split-guard gates

- **Ask before spending money or pulling large weights:** Before launching any paid cloud VLM run (`openai`, `openrouter`, `anthropic`, `gemini`, `vertex`) or downloading multi-GB local model weights, state the model, number of rounds/seeds, approximate scope, and reply cache path (`--cache replies.jsonl`), and wait for explicit confirmation.
- **Zero test-seed leakage (`SplitGuard`):** Evolution, prompt tuning, rescue threshold tuning, and `--export-sft` use **training seeds only** (`1000..1009`). Never pass test seeds (`0..19`) to `evolve`, never disable `SplitGuard`, and always report held-out test success separately from training success.
- **Frozen artifacts are immutable:** Never overwrite an existing frozen `.py` file or edit past `FROZEN.json` entries — freeze a new filename instead.
- **Keep error classes clean:** `ProgramError` scores as failure (or triggers rescue); `InfrastructureError` (down perception/policy server, bad endpoint) must propagate and be fixed before continuing.

## 2. Configure a VLM backend (local `:8080`, OpenRouter, or cloud)

OpenAI, OpenRouter, local OpenAI-compatible servers (`vLLM`, `SGLang`, `Ollama`), Anthropic, and Gemini need zero extra packages (add `pip install -e ".[vertex]"` only for Vertex AI). Note that `x_harness` does **not** auto-load `.env` files — export variables in the shell or run `set -a; source .env; set +a`.

```bash
# Local open-weight VLM (vLLM / SGLang / Ollama, default http://127.0.0.1:8080/v1)
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
xharness evolve --benchmark mock --task button_unmask_swap \
  --vlm-provider local --vlm-model Qwen/Qwen3-VL-32B-Instruct \
  --form bt --rounds 4 --cache replies.jsonl --out programs/mock/button_unmask_swap/local_bt.py

# OpenRouter or cloud provider (pass --vlm-max-tokens / --vlm-base-url as needed)
export OPENROUTER_API_KEY="<your-key>"
xharness evolve --benchmark mock --task button_unmask_swap \
  --vlm-provider openrouter --vlm-model anthropic/claude-sonnet-4.5 \
  --rounds 4 --cache replies.jsonl --out programs/mock/button_unmask_swap/evolved.py
```

Use `--form bt` or `coro` for lighter/open-weight VLMs (Takeaway T4) and `--form freeform` for frontier VLMs. Pass `--text-only` only when reproducing the Study 2 text-only ablation; pass `--skill-library skills.json` to reuse cross-task skill cards; pass `--export-sft evolve_sft.jsonl` (`--sft-no-images` for compact text-only logs) to log training rounds.

## 3. Monitor evolution & evaluate on held-out test seeds

`EvolutionLoop` writes incremental `<stem>.rounds.json` after each round so `xharness monitor . --port 8770` renders live learning curves. Only after a program is frozen on training seeds:

```bash
# Offline frozen evaluation on held-out test seeds (0 in-loop VLM calls, 16.7-25 Hz)
xharness run --program programs/mock/button_unmask_swap/evolved.py \
  --split test --allow-test --test-log test_access.jsonl \
  --out test_report.json --replay test_replay.html

# Semi-online triggered watchdog rescue (nominal offline Hz + bounded rescue turns on fault)
xharness run --program programs/mock/button_unmask_swap/evolved.py \
  --tier semi_online --vlm-model <model-id> --rescue-max-turns 12 \
  --cache rescue_cache.jsonl --out semi_report.json --replay semi_replay.html
```

Verify any new or edited code with `pytest -q` and `python scripts/render_tables.py --check`.

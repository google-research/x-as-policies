# Local & Open-Weight VLMs Cookbook

X-Harness works with any OpenAI-compatible local inference server (**vLLM**, **SGLang**, **Ollama**, **llama.cpp**) as
well as **OpenRouter** (`--vlm-provider openrouter`) with zero extra Python packages.

## 1. Why Structured Policy Code Helps Open-Weight Models (T4 + T6 + T7)

Our empirical study (see [docs/results.md](results.md)) surfaces three design rules that are especially impactful when
running open-weight or smaller VLMs:

1. **Use a structured code form (`--form rules`, `bt`, `coro`, `pddl`, or `rekep`) for lighter coders (Takeaway T4).**
   Constrained forms eliminate boilerplate control-flow mistakes while keeping the same audited `ProgramHost` contract.
   (Frontier coders generally perform best with `--form freeform`.)
2. **Evolve offline under `SelectionGate`, then deploy frozen (Takeaways T3 & T6).**
   Running 4–8 gated evolution rounds on training seeds produces a frozen Python program that runs at **16.7–25 Hz**
   with **zero VLM calls at test time**—eliminating per-step model latency during robot execution.
3. **Add `Rescue` only when physical faults occur (Takeaway T7).**
   Pair frozen policy code with `--tier semi_online` so the local VLM is invoked only when the task-neutral watchdog
   detects stagnation, empty-jaw grasps, drops, or premature `done`.

## 2. Connecting Local Servers (vLLM / SGLang / Ollama)

X-Harness's `local` provider defaults to `http://127.0.0.1:8080/v1` (intentionally avoiding port `8000`, which base
policy servers use by default). Point at your local server via `OPENAI_BASE_URL` or `--vlm-base-url`:

```bash
# Example: serve an open-weight VLM locally with vLLM on port 8080
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port 8080

# Evolve structured policy code (`rules` form) on CPU mock, caching replies & exporting SFT JSONL
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
xharness evolve \
  --benchmark mock --task button_unmask_swap \
  --vlm-provider local --vlm-model Qwen/Qwen2.5-VL-7B-Instruct \
  --form rules --rounds 4 --vlm-max-tokens 4096 \
  --skill-library skills.json --cache replies.jsonl \
  --export-sft evo_sft.jsonl \
  --out programs/mock/button_unmask_swap/local_rules.py
```

For **Ollama** (`http://127.0.0.1:11434/v1`) or **SGLang** (`http://127.0.0.1:30000/v1`), override the URL per command:

```bash
xharness run \
  --benchmark mock --task pick_cube \
  --program programs/mock/pick_cube/reference.py \
  --tier semi_online --rescue-mode full_watchdog \
  --vlm-provider local --vlm-model qwen2.5vl:7b \
  --vlm-base-url http://127.0.0.1:11434/v1 \
  --rescue-max-turns 12 --rescue-episode-s 120 \
  --replay replay_local.html
```

## 3. Connecting OpenRouter (Multi-Model Hosting)

When using [OpenRouter](https://openrouter.ai/) to test open-weight or frontier models behind one key, pass
`--vlm-provider openrouter` (or set `OPENROUTER_API_KEY`; X-Harness automatically preserves `provider/model` prefixes
like `openai/...` or `qwen/...`):

```bash
export OPENROUTER_API_KEY=sk-or-...
xharness evolve \
  --benchmark mock --task pick_cube \
  --vlm-provider openrouter --vlm-model qwen/qwen3-vl-32b-instruct \
  --form coro --rounds 4 --cache openrouter_cache.jsonl \
  --out programs/mock/pick_cube/openrouter_coro.py
```

## 4. Text-Only vs. Multimodal Ablation & Live Monitoring

- **Multimodal by default:** `EvolutionLoop` sends initial camera views, scene graph, demo video frames (when present),
  and failed-episode rollout frames (Takeaway T2). If your local server is text-only, pass `--text-only` (and
  `--sft-no-images` when exporting SFT data).
- **Watch evolution live:** In a second terminal, run `xharness monitor programs/ --port 8770` to inspect incremental
  `*.rounds.json` curves, `SelectionGate` accept/reject verdicts, and HTML replays in real time.
- **Reply caching:** Always pass `--cache replies.jsonl` during development; repeated prompts hit disk with zero
  server calls and make interrupted evolution runs resumable.

See [docs/policies_and_tools.md](policies_and_tools.md) for all VLM provider environment variables and
[docs/HUMAN_GUIDE.md](HUMAN_GUIDE.md) for the 15-minute end-to-end walkthrough.

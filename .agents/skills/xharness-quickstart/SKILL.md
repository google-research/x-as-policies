---
name: xharness-quickstart
description: Guided setup, preflight check, recipe selection, CPU quickstart, and HTML replay inspection for X-Harness (google-research/x-as-policies). Use when helping a developer or coding agent install X-Harness, pick a harness recipe, run mock or benchmark episodes, or extend tools, policies, and benchmarks.
---

# X-Harness Quickstart Skill

Follow this workflow when onboarding a user or setting up an X-Harness experiment.

## 1. Read invariants before changing code

- Read [AGENTS.md](../../../AGENTS.md) for the 11 architectural invariants (single `Program` contract, `(row, col)` pixel coordinates, int16 millimetre depth, `+1` open / `-1` closed gripper sign, train/test split discipline, `ProgramError` vs `InfrastructureError` separation, lightweight core imports).
- Use [docs/AGENT_HANDOFF.md](../../../docs/AGENT_HANDOFF.md) for exact symbol signatures and extension playbooks.
- Use [docs/HUMAN_GUIDE.md](../../../docs/HUMAN_GUIDE.md) for the 15-minute CPU walkthrough, [docs/open_models.md](../../../docs/open_models.md) for local/open-weight VLMs, and [docs/integrity_and_speed.md](../../../docs/integrity_and_speed.md) for runtime-tier speed & split integrity.
- Use [docs/benchmarks.md#full-environment-setup](../../../docs/benchmarks.md#full-environment-setup) for isolated per-simulator + localhost server setup, and [docs/released_artifacts.md](../../../docs/released_artifacts.md) for the Hugging Face released policies and rollout logs.

## 2. Install and run preflight

```bash
pip install -e .
xharness doctor
xharness list
```

- `mock` is always ready on CPU with NumPy alone.
- External simulators report their exact missing packages and setup instructions via `xharness doctor <benchmark>`.

## 3. Pick a harness recipe with the wizard

Run the interactive setup wizard (or pass flags directly for scripting):

```bash
xharness wizard
# Non-interactive example:
xharness wizard --non-interactive --benchmark mock \
  --task button_unmask_swap --vla shift --vlm frontier --tier semi_online
```

The wizard runs preflight checks, maps the user's robot regime through `x_harness.recommend_tier(...)`, and prints ready-to-run `xharness run` and `xharness evolve` commands.

## 4. Run and visually inspect an episode

```bash
xharness run --program programs/mock/button_unmask_swap/policy_alone.py \
  --seeds 1000
xharness run --program programs/mock/button_unmask_swap/reference.py \
  --seeds 1000 --replay replay.html
# Compares Offline vs. triggered Semi-online rescue
python examples/01_quickstart.py
```

Opening `replay.html` in a browser renders camera frames, TCP and gripper state, actions, outcomes, errors, and triggered rescue steps without requiring a server or extra packages. Pass `--tier semi_online --vlm-model <model-id>` to `xharness run` to enable live triggered rescue.

## 5. Full benchmark environment setup (simulators + localhost servers)

Install each real simulator (`robomme`, `libero`, `maniskill`, `robotwin`, `robocasa`, `simpler`, `vlabench`) in its own isolated conda/venv environment, and run the 3D perception server (`python scripts/serve_perception.py --port 8765`) and base policy server as local `127.0.0.1` processes in separate terminals/envs (`XHARNESS_PERCEPTION_URL`, `XHARNESS_POLICY_URL`). Confirm readiness with `xharness doctor <benchmark>`. See [docs/benchmarks.md#full-environment-setup](../../../docs/benchmarks.md#full-environment-setup).

## 6. Verify & replay released policies and rollout logs

Download the companion Hugging Face dataset (`yuxianglai117/x-as-policies`) or pass `--hf-repo yuxianglai117/x-as-policies` (install `pip install -e ".[artifacts]"` for `huggingface_hub` + `pyarrow`) to verify rollout logs offline on CPU and dry-run/replay released evolved policies:

```bash
hf download yuxianglai117/x-as-policies --repo-type dataset \
  --local-dir ./x-as-policies
python scripts/verify_released_logs.py --local-dir ./x-as-policies \
  --check-integrity --summary --verify-tables
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --list --benchmark libero --role evolved_final --runnable-only --audit
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <program_id> --dry-run
```

For live evolution and rescue, `x_harness` supports OpenAI, OpenRouter (`--vlm-provider openrouter`), local OpenAI-compatible servers (default `http://127.0.0.1:8080/v1`), Anthropic, Gemini, and Vertex AI (`--vlm-max-tokens`, `--vlm-base-url`, `--text-only`, `--skill-library`, `--export-sft`, `--rescue-max-turns`, `--rescue-episode-s`; live replay supports `--exec-tier offline|semi_online`). Use `xharness monitor . --port 8770` to watch evolution curves and replays live, and `xharness serve-mcp` to expose X-Harness's 7 stateless read/audit/train-eval tools to coding agents over MCP (`stdio` or `--transport http`). See [docs/released_artifacts.md](../../../docs/released_artifacts.md) for full CLI flags and live simulator replay usage.

## 7. Verify before finishing any repo edit

```bash
pytest -q
python scripts/render_tables.py --check
```

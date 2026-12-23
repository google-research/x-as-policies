---
name: xharness-quickstart
description: Goal-first routing, 60-second CPU quickstart, guided setup wizard, HTML replay export, and local web monitor for X-Harness (google-research/x-as-policies). Use when explaining what X-Harness does, checking what runs on CPU vs GPU, running xharness doctor/list/wizard/monitor, or executing a first mock episode. Don't use for verifying/replaying Hugging Face artifacts (use xharness-verify-hf), running live VLM evolution/rescue (use xharness-evolve-and-rescue), or adding new policies/tools/benchmarks/hardware bridges (use xharness-extend).
---

# X-Harness Quickstart & Task Router

Follow this workflow when onboarding a user, explaining the repository, or running a first CPU check.

## 1. Ask or route by goal first (and never re-clone)

- If you are already inside the `x-as-policies` checkout (even when the user pasted `"Set up https://github.com/google-research/x-as-policies..."`), **do not clone the repository a second time** — work in the current checkout.
- If the user asks *"What is X-Harness?"* or *"What can I run on a laptop without a GPU?"*, answer directly without installing packages or running heavy commands.
- Route specialized goals to the matching sibling skill:
  - Offline verification, policy dry-run, or SFT export from `yuxianglai117/x-as-policies` → [xharness-verify-hf](../xharness-verify-hf/SKILL.md)
  - Live VLM evolution (`EvolutionLoop`), local `:8080` / OpenRouter / cloud VLMs, or Semi-online `Rescue` → [xharness-evolve-and-rescue](../xharness-evolve-and-rescue/SKILL.md)
  - Adding a base policy, `@register_tool`, simulator benchmark, code form, or physical robot bridge (`real_yam`) → [xharness-extend](../xharness-extend/SKILL.md)
- Read [AGENTS.md](../../../AGENTS.md) for the 11 architectural invariants and [docs/mcp.md](../../../docs/mcp.md) if the user wants to connect an MCP client (`xharness serve-mcp`).

## 2. Be honest about CPU vs GPU capabilities

- **Runs immediately on CPU (zero GPU, zero API keys):** core harness runtime (`numpy>=1.24`), `mock` benchmark (3 tasks, 6 frozen reference programs), `xharness wizard`, `xharness doctor`, `xharness monitor`, `xharness serve-mcp`, single-file HTML replay (`--replay`), all 5 CPU examples (`examples/01..05*.py`), the full pytest suite, and offline Hugging Face log/table verification.
- **Requires isolated external GPU environments + localhost servers:** real simulation adapters (`robomme`, `libero`, `maniskill`, `robotwin`, `robocasa`, `simpler`, `vlabench`) each need their own conda/venv simulator install plus a localhost 3D perception server (`python scripts/serve_perception.py --port 8765`) and base policy server (`XHARNESS_POLICY_URL`, except `maniskill`). See [docs/benchmarks.md#requirements-and-resource-matrix](../../../docs/benchmarks.md#requirements-and-resource-matrix).
- **Not runnable as a standalone sim here:** `robodojo` is a specification only (no simulator adapter ships); `real_yam` ships client code only (no hardware bridge, checkpoints, or recordings; paper tables evaluate offline recording replays + qualitative live Bean Scooping).

## 3. 60-second CPU quickstart & preflight

```bash
pip install -e .
python -m x_harness list
xharness doctor
```

Run the guided wizard and export a self-contained HTML replay:

```bash
xharness wizard --non-interactive --write-starter starter.py
xharness run --benchmark mock --task pick_cube --program starter.py --seeds 1000 --replay replay.html
```

Or compare the shipped `mock` baseline (0/10) against frozen stateful policy code (10/10) and inspect results in the local SSE web monitor:

```bash
xharness run --program programs/mock/button_unmask_swap/policy_alone.py
xharness run --program programs/mock/button_unmask_swap/reference.py \
  --out run_report.json --replay replay.html
xharness monitor . --port 8770
```

## 4. Benchmark setup preflight

When asked to prepare a real simulation benchmark (e.g., `libero`, `robomme`, `robotwin`, `vlabench`), run `xharness doctor <benchmark>` first and surface the exact missing packages, environment variables, and `fix:` commands from [docs/benchmarks.md#full-environment-setup](../../../docs/benchmarks.md#full-environment-setup) before installing anything large.

## 5. References

- [docs/HUMAN_GUIDE.md](../../../docs/HUMAN_GUIDE.md) — 15-minute hands-on CPU walkthrough
- [docs/QUICKSTART.zh-CN.md](../../../docs/QUICKSTART.zh-CN.md) — Chinese quickstart
- [docs/integrity_and_speed.md](../../../docs/integrity_and_speed.md) — runtime tiers, `SplitGuard`, and fault isolation
- [docs/benchmarks.md](../../../docs/benchmarks.md) — resource matrix and isolated simulator setup

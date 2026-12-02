---
name: xharness-quickstart
description: Guided setup, preflight check, recipe selection, CPU quickstart, and HTML replay inspection for X-Harness (google-research/x-as-policies). Use when helping a developer or coding agent install X-Harness, pick a harness recipe, run mock or benchmark episodes, or extend tools, policies, and benchmarks.
---

# X-Harness Quickstart Skill

Follow this workflow when onboarding a user or setting up an X-Harness experiment.

## 1. Read invariants before changing code

- Read [AGENTS.md](../../../AGENTS.md) for the 11 architectural invariants (single `Program` contract, `(row, col)` pixel coordinates, int16 millimetre depth, `+1` open / `-1` closed gripper sign, train/test split discipline, `ProgramError` vs `InfrastructureError` separation, NumPy-only core).
- Use [docs/AGENT_HANDOFF.md](../../../docs/AGENT_HANDOFF.md) for exact symbol signatures and extension playbooks.
- Use [docs/HUMAN_GUIDE.md](../../../docs/HUMAN_GUIDE.md) for the 15-minute CPU walkthrough.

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
xharness wizard --non-interactive --benchmark mock --task button_unmask_swap --vla shift --vlm frontier --tier semi_online
```

The wizard runs preflight checks, maps the user's robot regime through `x_harness.recommend_tier(...)`, and prints ready-to-run `xharness run` and `xharness evolve` commands.

## 4. Run and visually inspect an episode

```bash
xharness run --program programs/mock/button_unmask_swap/policy_alone.py --seeds 1000
xharness run --program programs/mock/button_unmask_swap/reference.py --seeds 1000 --replay replay.html
python examples/01_quickstart.py   # compares Offline vs. triggered Semi-online rescue
```

Opening `replay.html` in a browser renders camera frames, TCP and gripper state, actions, outcomes, errors, and triggered rescue steps without requiring a server or extra packages. Pass `--tier semi_online --vlm-model <model-id>` to `xharness run` to enable live triggered rescue.

## 5. Verify before finishing any repo edit

```bash
pytest -q
python scripts/render_tables.py --check
```

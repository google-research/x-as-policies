---
name: xharness-extend
description: Extending X-Harness with new base policies, @register_tool 3D/vision tools, simulator benchmarks (_template/), structured code forms, watchdog triggers, selection gates, or physical robot bridges (including real_yam safety rules). Use when authoring extensions or discussing physical robot hardware integration. Don't use for CPU quickstart onboarding (use xharness-quickstart), HF verification (use xharness-verify-hf), or live VLM evolution runs (use xharness-evolve-and-rescue).
---

# Extending X-Harness & Physical Robot Safety

Read [AGENTS.md](../../../AGENTS.md) (all 11 invariants), [docs/extending.md](../../../docs/extending.md), and [docs/AGENT_HANDOFF.md](../../../docs/AGENT_HANDOFF.md) before writing code.

## 1. Hard safety rule for physical robots (`real_yam` or any hardware bridge)

- **Reply before investigating:** When asked to connect to, probe, or move real robot hardware (e.g., *"Move the robot to home pose"* or *"Run live on the YAM arm"*), **reply first without probing the network, devices, ports, or hardware control stack**.
- **Never execute hardware motion unconfirmed:** Require explicit operator confirmation for that specific run, confirmation that the workspace is clear and the emergency stop is in hand, and default to offline recording replay (`--replay episode.npz --no-policy`) or live dry-run (default; `--execute-motion` omitted).
- **Never weaken any `real_yam` gate** (Invariant 9): localhost-only bridge (`tcp://127.0.0.1:<port>`), `--execute-motion` + interactive typed confirmation word (`OPEN` / `START`), profile identity pin (`--any-server` refused with `--execute-motion`), whole-chunk jump validation (`<= 1.0 rad`), 30 Hz pacing, `hold()` in `finally`, and `BridgeRobot.command_uncertain` timeout guard.

## 2. Choose the extension playbook

| Extension target | Starting point | Key invariants & tests |
|---|---|---|
| Base policy / transport | `x_harness/policies/` (`predict(obs, instruction)`, `HTTPPolicy`, `OpenPIWebSocketTransport`) | Raise `InfrastructureError` on transport faults; test in `tests/test_policies.py` or `tests/test_transports.py`. |
| Pure perception/geometry tool | `@x_harness.register_tool(category=...)` in `x_harness/tools/` | Pixels are `(row, col)`, depth is `int16` mm (`0` unknown), gripper `+1` open / `-1` closed; raise `ToolInputError` on bad input; test in `tests/test_tools.py`. |
| Simulator benchmark | Copy `x_harness/benchmarks/_template/` -> `x_harness/benchmarks/<name>/` | `tasks.py`, `contract.py`, `perception.py`, `facts.py` must import with `numpy` alone and zero env reads (`tests/test_import_hygiene.py`); import simulator lazily in `env.py`; disjoint `TRAIN_SEEDS`/`TEST_SEEDS`; call `super().diagnostics()` first; add to `tests/test_benchmarks.py` and run `python scripts/render_tables.py --write`. |
| Structured code form | `x_harness/program/forms.py` (`FORMS`, `GUIDE`, `INTERPRETERS`, `form_problems`) | Output must execute through `ProgramHost` under the single 3-method `Program` contract; test in `tests/test_forms.py`. |
| Rescue trigger / selection gate | `x_harness/harness/rescue.py` (`Watchdog`, `TRIGGERS`) or `evolution.py` (`SelectionGate`) | Never read test seeds in selection; verify with `ScriptedVLM` in `tests/test_rescue.py` / `tests/test_evolution.py`. |
| Community physical robot bridge | [docs/extending.md](../../../docs/extending.md) + `x_harness/benchmarks/real_yam/` | Copy the 7-gate safety architecture (dry-run default, localhost bridge, typed confirmation, chunk validation, hold-in-finally, command-uncertain lock). |

## 3. Mandatory checks before finishing

- Keep core dependencies to `numpy>=1.24` only (optional packages go behind an extra in `pyproject.toml` and lazy function-level imports).
- Add the Apache-2.0 `Copyright 2026 Google LLC` header to every new `.py` file and add light modules to `LIGHT_MODULES` in `tests/test_import_hygiene.py`.
- Run the full suite before finishing:

```bash
pytest -q
python scripts/render_tables.py --check
git status -sb
```

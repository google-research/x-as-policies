# Agent handoff: schemas, symbols, playbooks

For a coding agent that has to change this repository. [AGENTS.md](../AGENTS.md) has the invariants; this file has
the exact shapes and seven step-by-step playbooks. For task-routed skills see `.claude/skills/`, for MCP client setup see
[mcp.md](mcp.md), and for agent verification prompts see [agent-acceptance.md](agent-acceptance.md). Every path is
relative to the repository root.

| Task skill | When to load |
|---|---|
| [`.claude/skills/xharness-quickstart/SKILL.md`](../.claude/skills/xharness-quickstart/SKILL.md) | Goal-first routing, CPU quickstart, `wizard`, `doctor`, `monitor` |
| [`.claude/skills/xharness-verify-hf/SKILL.md`](../.claude/skills/xharness-verify-hf/SKILL.md) | Offline HF verification (`--verify-tables`), policy dry-run, archive SFT export |
| [`.claude/skills/xharness-evolve-and-rescue/SKILL.md`](../.claude/skills/xharness-evolve-and-rescue/SKILL.md) | Multimodal `EvolutionLoop`, local/cloud VLMs, Semi-online `Rescue`, `SplitGuard` |
| [`.claude/skills/xharness-extend/SKILL.md`](../.claude/skills/xharness-extend/SKILL.md) | Adding policies, tools, benchmarks, code forms, or `real_yam` hardware safety |

## 1. Schemas

### Program (policy code)

```python
class Program:                                        # built without arguments, one instance per episode
    def set_task(self, instruction, obs, vision): ... # once
    def get_action(self) -> dict: ...                 # the next action
    def update_step(self, outcome, obs, vision): ...  # after every action
```

Source: `x_harness/program/contract.py` (`METHODS`, `CONTROLS`, `CONTRACT_TEXT`, `check_action_shape`).

### obs

Built by the benchmark's `Episode.observe()`. Common keys:

| Key | Value |
|---|---|
| `cameras` | `{name: {"rgb": uint8 (H, W, 3), "depth": int16 (H, W) millimetres, 0 unknown, or None, "K": 3x3, "T_w2c": 3x4 or 4x4}}` |
| `tcp` | `{"xyz": [x, y, z], "gripper_opening_m", "holding", "gripper_command", angles...}`; two-arm robots: per arm |
| `controls` | the control names this robot accepts |
| `xyz_bounds` | `[[x0, x1], [y0, y1], [z0, z1]]` of positions in actions |
| `remaining_steps`, `env_step` | ints |
| `snapshot_id` | deterministic per-episode observation id (`"s<step>_<seq>"`) stamped by `runner.py` |
| `demo_frames` | list of uint8 `(H, W, 3)` RGB frames (RoboMME video-demo tasks only) |

Real YAM differs (no depth, no calibration): `images`, `state`, `left`, `right`, `valid_prompts`, `phase_hint`
(`x_harness/benchmarks/real_yam/env.py: program_obs`).

### Action

`{"control": name, ...fields, "note"?: str}`. The union over benchmarks:

| Control | Fields | Notes |
|---|---|---|
| `move` | `xyz`, `yaw_deg`?, `pitch_deg`?, `roll_deg`?, `gripper`? | angles relative to a top-down gripper |
| `pick`, `place` | `xyz`, angles? | macros: approach, descend, close or open, lift |
| `push` | `xyz`, `xyz_end`, angles?, `gripper`? | |
| `gripper` | `value` in [-1, 1] | +1 open, -1 closed |
| `hold` | `steps` | |
| `policy` | `instruction`, `steps` | the base policy drives; RoboMME allows `instruction: None` |
| `done` | | the program says the task is complete |
| `move_both` | `left: {...}`, `right: {...}` | RoboTwin only; arm controls there also need `"arm"` |
| `abort` | | Real YAM only: refuse the episode |

Each benchmark's subset, bounds and caps: `x_harness/benchmarks/<name>/contract.py`. The check is shared:
`x_harness/benchmarks/base.py: ActionContract.validate`.

### Outcome

A dict with at least `control` and `status`. Mock: `status` in `reached`, `unreachable`, `done`; plus `steps`,
`env_step`, `success`, `tcp_xyz`, `holding`. Simulator packages add their own keys (each `facts.py` lists them in
`OUTCOME_TEXT`).

### Episode result (`run_episode`, one row of `evaluate`)

`status` (`success`, `done`, `failed`, `step_limit`, `program_error`, `rescue_done`, `rescue_exhausted`, `aborted`),
`success`, `steps`, `budget`, `actions`, `program_error`, `vlm_calls`, `rescue` (summary or None), `latency`,
`vision`, `tier`, `program_sha256`; in `evaluate` also `seed`, `progress`, optionally `trace` (when `trace=True`,
public camera frames, TCP/gripper state, actions, outcomes, rescue triggers — never `diagnostics`), and on the train
split `diagnostics`.

### Rescue record

`{"kind", "rescue_mode", "trigger", "turn", "outcome", "env_step", ...}` with `kind` in `trigger`, `turn`,
`handback`, `exhausted`, `predone_check`, `progress_check`, `layer1_end`. `rescue.check_records(records, mode)`
returns the problems of an episode's records.

### FROZEN.json

See [programs/README.md](../programs/README.md). Read with `evolution.load_frozen(path)`, write with
`evolution.write_frozen` / `freeze_file` / `EvolutionLoop(out=...)`.

### BenchmarkSpec

`name`, `display_name`, `robot`, `engine`, `cameras`, `depth`, `controls`, `train_seeds`, `test_seeds`,
`shipped_tasks`, `paper_tasks`, `status`, `requires`, `setup`, `policies`, `example_tasks`, `notes`
(`x_harness/benchmarks/base.py`). `status` is one of four strings (`STATUSES`).

### Errors

| Class | Meaning | Handling |
|---|---|---|
| `ProgramError` | the policy code is at fault | the episode fails (or a rescue takes over) |
| `AuditError` (a `ValueError`) | a program source the audit refuses | before anything runs |
| `InfrastructureError` | simulator, server, network, model endpoint | propagates; never scored |
| `ToolInputError` (a `ValueError`) | a tool call with bad arguments | inside the program: the program's fault |
| `SplitViolation` | a seed used outside its split, or test access without permission | propagates |

## 2. Symbols by task

| I need to... | Use |
|---|---|
| build a benchmark | `x_harness.make_benchmark(name, policy=..., allow_test=..., **options)` |
| run guided setup & preflight | `xharness wizard` (or `xharness wizard --non-interactive --json`) |
| run a program over seeds | `x_harness.evaluate(benchmark, source, task, seeds, split=, tier=, vlm=, trace=)` |
| run one episode | `x_harness.run_episode(host, episode, vision, rescue=None, trace=None)` |
| export browser HTML replay | `x_harness.export_replay(episodes, path, benchmark=, task=)` or `xharness run ... --out report.json --replay out.html` |
| monitor runs & evolution live | `xharness monitor [root_dir] --port 8770` (`x_harness.harness.monitor.serve`, SSE live refresh, `--token` for non-loopback) |
| connect coding agents via MCP | `xharness serve-mcp [--transport stdio\|http --port 8780]` (`x_harness.harness.mcp`: 7 stateless tools, train-only eval) |
| export SFT JSONL trajectories | `x_harness.harness.sft.SFTWriter` (`--export-sft` / `--sft-no-images` on `evolve` & `run`; `scripts/export_hf_sft.py` for HF archive) |
| load and audit a program | `x_harness.ProgramHost(source, form=)`; `audit_source(source)` for the problems only |
| get the model's prompt | `x_harness.harness.context.build_context(benchmark, task, form=)` |
| call a model | `x_harness.make_vlm(provider, model=, effort=, max_tokens=, base_url=)`; providers: `openai`, `openrouter`, `local` (default `:8080/v1`), `anthropic`, `gemini`, `vertex`, `auto`; `.generate(...)` -> `.text`, `.thinking_tokens` |
| script a model in a test | `x_harness.ScriptedVLM([reply, ...])` or `ScriptedVLM(lambda contents, system: reply)` |
| evolve | `x_harness.EvolutionLoop(benchmark, task, vlm, rounds=, out=, effort=, multimodal=True, skill_library=).run()` (CLI: `--text-only`, `--skill-library`, `--vlm-max-tokens`) |
| rescue | `x_harness.Rescue(vlm, mode=, thresholds=, effort=, vision=)` passed to `run_episode` (CLI: `--rescue-max-turns`, `--rescue-episode-s`) |
| register a tool | `@x_harness.register_tool(category=)` |
| register a benchmark | `x_harness.register_benchmark(name, factory, spec)` |
| compare two arms statistically | `x_harness.core.stats.paired_table`, `pair_stats`, `holm` |
| verify released rollout logs | `python scripts/verify_released_logs.py --local-dir ./x-as-policies --check-integrity --summary --verify-tables` |
| replay or dry-run a released policy | `python scripts/replay_released_policy.py --local-dir ./x-as-policies --list --role evolved_final --runnable-only --audit` / `--program-id <id> --dry-run` (live `--exec-tier offline\|semi_online`) |
| start localhost 3D perception server | `python scripts/serve_perception.py --port 8765 --depth` (or `xharness serve-perception`) |

## 3. Playbooks

Each ends with the same check: `pytest -q` passes and `git status` shows only the files you meant to change.

### 3.1 Add a benchmark

1. `cp -r x_harness/benchmarks/_template x_harness/benchmarks/<name>`.
2. `tasks.py`: the task table, `TRAIN_SEEDS`, `TEST_SEEDS` (disjoint). Standard library only.
3. `contract.py`: an `ActionContract` with your controls, bounds and caps; `validate_action(action, robot)`.
4. `env.py`: an `Episode` subclass: `observe`, `execute` (validate first; raise `InfrastructureError` for faults of
   the simulator), `over`, `success`, `diagnostics` (call `super().diagnostics()` first). Import the simulator
   here, not in `tasks.py` or `contract.py`.
5. `__init__.py`: a `BenchmarkSpec` with an honest `status`, and `make(**options)`.
6. Register it in `x_harness/benchmarks/__init__.py` (`BUILT_IN`), or call `register_benchmark` from your code.
7. Tests: a contract test (accepted and refused actions), and an episode test if it runs on a CPU. Add the name
   to the lists in `tests/test_benchmarks.py` and `tests/test_import_hygiene.py` that it belongs to.
8. `python scripts/render_tables.py --write` updates the rendered tables in `README.md`, `docs/benchmarks.md`, and `docs/results.md`.

### 3.2 Add a policy server

1. In-process policy: any object with `predict(obs, instruction)` (and optionally `reset(seed)`), or a function.
   Pass it as `make_benchmark("mock", policy=...)`.
2. Over HTTP: `x_harness.policies.transports.serve_policy_http(policy, port=...)` serves `POST /act`; the client
   side is `HTTPPolicy(url)` or the address as `policy=`.
3. An OpenPI websocket server: `OpenPIWebSocketTransport(url)`; needs the `ws` extra.
4. For a simulator benchmark the observation is built by that package's `primitives.py` (`VLAClient`); the address
   comes from `make_benchmark(name, policy="ws://...")` or `XHARNESS_POLICY_URL`. To serve another checkpoint, write
   a server that answers that package's request format (documented in its `primitives.py` or `vla_server.py`).
5. Every transport fault must raise `InfrastructureError`.

### 3.3 Add a tool

1. Write a pure function in `x_harness/tools/` (or your own module) and decorate it with
   `@register_tool(category=...)`. The first paragraph of its docstring is what the model reads.
2. Inputs: plain arrays and the camera dict of `obs`. Pixels are (row, col). Raise `ToolInputError` for bad input.
3. No simulator state, no file or network access unless that is the tool's purpose (then say so).
4. Test it on synthetic data with a known answer (`tests/test_tools.py`).

### 3.4 Add a code form

1. In `x_harness/program/forms.py`: add the name to `FORMS`, a `GUIDE[name]` text for the model, and an
   interpreter class with `set_task`, `get_action`, `update_step` built from the program's namespace.
2. Add it to `INTERPRETERS`; give `form_problems` a static check if the form has rules a parser can check.
3. One runnable test in `tests/test_forms.py`: a small program in the form, driven through `ProgramHost`.

### 3.5 Add a rescue trigger

1. A physical trigger: subclass `Watchdog` (or pass `arms_of=` and a `Thresholds`) in
   `x_harness/harness/rescue.py`; return the trigger's name from `observe`.
2. Add the name to `TRIGGERS`. If it should be gated by a question, add it to `PROGRESS_TRIGGERS` and ask in
   `Rescue.after_step`.
3. Extend `check_records` so a finished episode's records can be verified.
4. Tests in `tests/test_rescue.py`: the trigger fires on synthetic outcomes, does not fire on healthy ones, and an
   end-to-end episode with `ScriptedVLM`.

### 3.6 Change the selection gate

1. `SelectionGate(max_regressions=..., ungated=...)` covers the paper's variants. For another rule, subclass and
   override `decide(champion, candidate) -> {"accept", "verdict", "fixed", "regressed"}`.
2. Add the verdict's sentence to `verdict_text` (the model reads it in the next round).
3. Test the rule alone on stand-in evaluations and once in the loop (`tests/test_evolution.py`).
4. Never let a gate read test episodes: `EvolutionLoop` only has training seeds, keep it that way.

### 3.7 Reproduce one cell of the results table

This needs what the repository does not ship: the simulator, the checkpoint behind a policy server, a perception
server, and a model endpoint. You can also inspect, dry-run, or replay the paper's frozen evolved policies directly
from Hugging Face (`yuxianglai117/x-as-policies`) using `scripts/replay_released_policy.py` and verify the released
rollout logs offline on CPU with `scripts/verify_released_logs.py` (see [released_artifacts.md](released_artifacts.md)).

1. Follow [Full environment setup](benchmarks.md#full-environment-setup) to install the target simulator in an isolated
   conda/venv environment, then run `xharness doctor <benchmark>` and install anything missing.
2. Start the local `127.0.0.1` perception server (`python scripts/serve_perception.py --port 8765 --depth` /
   `xharness serve-perception`) and base policy server in separate terminals/envs as described in
   [Full environment setup](benchmarks.md#full-environment-setup); set `XHARNESS_PERCEPTION_URL` and
   `XHARNESS_POLICY_URL`.
3. Baseline first: run the policy-alone wrapper on the training seeds of one task
   (`EvolutionLoop.wrapper_source()` gives the program). If this fails with `InfrastructureError`, fix the setup
   before anything else.
4. `xharness evolve --benchmark <name> --task <task> --vlm-model <id> --cache replies.jsonl --out programs/<name>/<task>/<model>.py`.
5. `xharness run --program programs/<name>/<task>/<model>.py --split test --allow-test` (or replay a released frozen
   policy via `python scripts/replay_released_policy.py --local-dir ./x-as-policies --program-id <id> --split test --allow-test`).
6. Compare with the paper using the same task set and seeds: full task tables ship here for `libero` (40/40),
   `maniskill` (14/14), `robocasa` (50/50), `robotwin` (50/50), `simpler` (6/6), and `vlabench` (50/49); only
   `robomme` (14/16, 2 stick tasks unadapted) and `robodojo` (0/42, external specification) remain partial (see
   [benchmarks.md](benchmarks.md)).

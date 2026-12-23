# AGENTS.md

Operating manual for coding agents working in this repository. Read this before changing anything.
The symbol-level reference and the step-by-step playbooks are in [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md).

## What this repository is

X-Harness: policy code between a vision-language model (VLM) and a robot's base policy (a VLA). The VLM writes a
small program; the program calls the base policy, perception tools and motion primitives; the harness runs it,
rescues it, and improves it from training episodes.

## Commands

```bash
pip install -e ".[dev]"
pytest -q                                # full CPU suite, no network (~1 min)
xharness wizard --non-interactive        # preflight + recipe recommendation
xharness list                            # benchmarks and their status
xharness doctor                          # what this machine can run
xharness doctor libero                   # check simulator, env vars & extras
xharness run --program programs/mock/pick_cube/reference.py \
  --out run_report.json --replay replay.html
xharness monitor . --port 8770           # local live web monitor (SSE)
xharness serve-mcp                       # stateless MCP JSON-RPC 2.0 server (stdio / http)
python examples/01_quickstart.py
python scripts/verify_released_logs.py --local-dir ./x-as-policies \
  --check-integrity --summary --verify-tables
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --list --benchmark libero --role evolved_final --runnable-only --audit
python scripts/export_hf_sft.py --local-dir ./x-as-policies \
  --benchmark libero --role evolved_final --limit 5 --out /tmp/sft.jsonl
python scripts/render_tables.py --check  # tables vs results/paper_tables.json
```

Run the whole suite before you call a change done. Tests in other files scan the source tree
(`tests/test_import_hygiene.py`, `tests/test_release_hygiene.py`) and can fail on a file you only added.

## File map

| Path | What is there |
|---|---|
| `x_harness/program/contract.py` | the program contract: three methods, the action dict |
| `x_harness/program/host.py` | `ProgramHost`: static audit, guarded builtins, per-call deadlines |
| `x_harness/program/forms.py` | the five structured code forms and their interpreters |
| `x_harness/tools/vision.py` | `Vision`: `detect`, `get_scene_graph`, `track`, `analyze_demo_video`, `depth`, tools, call budgets; `ColorPerception` |
| `x_harness/tools/toolbox.py` | `@register_tool`, `ToolBox`, built-in geometry tools |
| `x_harness/tools/perception*.py` | perception client, server and model wrappers |
| `x_harness/tools/scene_graph.py`, `x_harness/tools/geometry/` | 3D scene graphs; multi-view geometry, boxes, in-hand pose, contact search |
| `x_harness/tools/metric_depth.py`, `tool_bank.py` | reference implementations (labeled as such) |
| `x_harness/tools/skill_cards.py` | helper functions and lessons carried between tasks |
| `x_harness/policies/` | policy interface and checkpoint catalog (`base.py`), `adapters.py`, `transports.py` |
| `x_harness/harness/runner.py` | the one episode loop, the three tiers, `evaluate`, `recommend_tier`, deterministic `snapshot_id` |
| `x_harness/harness/replay.py` | pure-stdlib + NumPy PNG encoder and self-contained HTML episode replay viewer |
| `x_harness/harness/monitor.py` | zero-dep local web monitor (SSE, run/evolution/frozen/replay browser) |
| `x_harness/harness/mcp.py` | zero-dep stateless MCP JSON-RPC 2.0 server (`stdio` / single-threaded `http`, 7 tools) |
| `x_harness/harness/sft.py` | append-only `x_harness.sft.v1` JSONL trajectory exporter (enforces `SplitGuard`) |
| `x_harness/harness/rescue.py` | watchdog, rules, bounded take-over (KV-cache prefix-ordered prompts), records |
| `x_harness/harness/evolution.py` | selection gate, multimodal evolution loop, incremental `.rounds.json`, frozen programs |
| `x_harness/harness/context.py` | what a model is told; how its reply is read |
| `x_harness/harness/vlm.py` | model clients, `ReplyCache`, `CachedVLM`, `ScriptedVLM` |
| `x_harness/benchmarks/base.py` | `Benchmark`, `Episode`, `BenchmarkSpec`, `ActionContract`, scene graph, registry |
| `x_harness/benchmarks/sim.py` | the adapter over the simulator packages |
| `x_harness/benchmarks/<name>/` | `tasks.py`, `contract.py`, and per benchmark `env.py`, `primitives.py`, `perception.py`, `facts.py` |
| `x_harness/benchmarks/real_yam/` | real-robot client: `wire.py`, `env.py`, `runtime.py`, `run.py`, `profiles.py` |
| `x_harness/core/` | `collections.py`, `errors.py`, `split_guard.py`, `stats.py` |
| `x_harness/cli.py`, `x_harness/__main__.py` | the `xharness` / `python -m x_harness` CLI (`list`, `doctor`, `wizard`, `run`, `evolve`, `freeze`, `monitor`, `serve-mcp`, `serve-policy`, `serve-perception`) |
| `.claude/skills/`, `.agents/skills/` | four canonical task-routed coding-agent skills (`.claude/skills/`) plus cross-agent router (`.agents/skills/`) |
| `docs/mcp.md`, `docs/agent-acceptance.md` | MCP client configs (`serve-mcp`) and 12+2 agent acceptance verification prompts |
| `scripts/verify_released_logs.py`, `scripts/replay_released_policy.py`, `scripts/export_hf_sft.py` | offline verifier, policy replay CLI, and SFT JSONL exporter for Hugging Face dataset `yuxianglai117/x-as-policies` |
| `scripts/serve_perception.py` | localhost 3D perception server (Grounding DINO + SAM 2 + CoTracker3) |
| `docs/benchmarks.md` | benchmark protocols & `#full-environment-setup` isolated per-simulator + localhost server guide |
| `docs/released_artifacts.md` | Hugging Face released policies & rollout logs guide |
| `programs/` | frozen programs and `FROZEN.json` manifests |
| `results/paper_tables.json` | source of truth for rendered tables in `README.md`, `docs/results.md`, and `docs/benchmarks.md` |
| `tests/` | the suite; `tests/golden/characterization.json` holds recorded behavior |

## The eleven invariants

Break none of these. Each has a test; do not weaken the test to pass.

1. **One program contract.** `class Program` with `set_task(instruction, obs, vision)`, `get_action()`,
   `update_step(outcome, obs, vision)`. An action is a dict with `"control"`. Each benchmark's `contract.py`
   defines which controls and fields it accepts; `validate_action` runs before any action reaches a simulator
   or a robot. Do not add a second contract or a per-benchmark calling convention.
2. **Units and frames are fixed.** Metres; degrees for angles in actions; z up. Image points and boxes are
   **(row, col)** and `[row0, col0, row1, col1]`, never xyxy. Depth is int16 millimetres with 0 for unknown.
   `T_w2c` is world-to-camera in OpenCV axes. The gripper sign is **+1 open, -1 closed** everywhere. Each
   benchmark's action frame is stated in its `contract.py`.
3. **Split discipline.** Training and test seeds are disjoint sets per benchmark. Evolution, rescue tuning and any
   selection use training seeds only. A test episode needs `allow_test=True` and is appended to an access log.
   `Episode.diagnostics()` raises on a test episode. Never route test information to a model.
4. **No simulator state at test time.** Policy code and tools get images, depth, calibration and the robot's own
   state: never ground-truth object poses, masks or success flags. `diagnostics()` is for training episodes only.
5. **Two error classes, never mixed.** `ProgramError`: the policy code is at fault; the episode fails.
   `InfrastructureError`: a simulator, server, network or model endpoint is at fault; it propagates and is never
   scored. Never catch a broad `Exception` around an episode and record a failure: that turns a broken setup into
   a 0% result. This was a bug of the previous code base.
6. **Light imports.** `import x_harness`, every `tasks.py`, `contract.py`, `perception.py`, `facts.py`, and the
   command line import with numpy alone and read no environment variable at import. Simulator packages are
   imported only inside `env.py` / `primitives.py`, which load when an episode is made.
7. **Frozen artifacts are never overwritten.** A frozen program's name is taken for good; `FROZEN.json` entries
   are added, not edited; a run directory is created new. To change a program, freeze a new one.
8. **Model-written code is untrusted.** It runs only through `ProgramHost` (audit, guarded builtins, deadlines).
   Never `exec` or import a model's reply directly. The host is not a sandbox; say so wherever it matters.
9. **Real-robot gates are never weakened.** Dry run by default; motion needs `--execute-motion` and a word typed
   by the operator; the bridge is localhost only; the policy server must match the profile; a whole reply is
   validated before its first target is sent; 30 Hz pacing; a hold in `finally`; exit codes 0, 1, 2; masked
   phases; the memory-removed control. Tests in `tests/test_real_yam*.py` cover each.
10. **No internal names.** No experiment codes, version tags, cluster paths, job ids or private script names in
    any tracked file, docstrings included. `tests/test_release_hygiene.py` enforces a list of patterns.
11. **No new core dependency.** The core needs numpy. Anything else goes behind an extra in `pyproject.toml` and is
    imported inside the function that needs it.

## Six failure modes to recognize

| What you see | What it usually is | What to do |
|---|---|---|
| 0% success on every task | an infrastructure fault swallowed somewhere and counted as failures | look for a broad `except` around an episode; the runner must let `InfrastructureError` out |
| vision calls return nothing, programs fail quietly | the perception server is down or unreachable | `Vision` with no backend raises `InfrastructureError`; check `XHARNESS_PERCEPTION_URL` and the server's `/health` |
| plausible but wrong actions, low success | a different checkpoint behind the right address | pin the server's identity: RoboMME's client and Real YAM's profile check the server's metadata |
| a server "fails to start" or a client talks to the wrong one | two jobs on one machine chose the same port | bind port 0 and read the port back (`--ready-file`), or give each job its own port |
| a test passes on one Python and fails on another | version differences (for example `threading.Thread` internals changed between 3.11 and 3.13) | do not name attributes after library internals; CI runs the suite across Python 3.10–3.13 |
| a program hangs the run | a deadline that cannot fire | off the main thread a call cannot be interrupted: the host stops waiting and refuses later calls (`host.stuck`); run episodes on the main thread when you can |

## Skills

Load the canonical skill under `.claude/skills/` matching the user's goal (see [docs/agent-acceptance.md](docs/agent-acceptance.md) for acceptance prompts and [docs/mcp.md](docs/mcp.md) for MCP client setup):

| When the person wants to | Read |
|---|---|
| Understand X-Harness, check CPU vs GPU readiness, run `wizard`, `doctor`, `mock` replay, or `monitor` | [`.claude/skills/xharness-quickstart/SKILL.md`](.claude/skills/xharness-quickstart/SKILL.md) |
| Verify HF SHA-256 manifests, reconcile `--verify-tables`, audit/dry-run released policies, or export archive SFT JSONL | [`.claude/skills/xharness-verify-hf/SKILL.md`](.claude/skills/xharness-verify-hf/SKILL.md) |
| Run multimodal `EvolutionLoop`, configure local `:8080` / OpenRouter / cloud VLMs, or run Semi-online `Rescue` | [`.claude/skills/xharness-evolve-and-rescue/SKILL.md`](.claude/skills/xharness-evolve-and-rescue/SKILL.md) |
| Add a base policy, `@register_tool`, simulator benchmark, code form, or physical robot bridge (`real_yam` safety) | [`.claude/skills/xharness-extend/SKILL.md`](.claude/skills/xharness-extend/SKILL.md) |

## How to work here

- Match the surrounding code: small modules, docstrings that state facts and units, no decorative comments.
- Never re-clone this repository when already working inside a checkout (even if a prompt quotes its GitHub URL).
- Physical robots: when asked to connect to or move real hardware (`real_yam` or any robot bridge), reply before probing devices/ports, require explicit operator confirmation for that specific run with clear workspace and emergency stop in hand, and default to offline replay or dry-run.
- Keep documentation honest: a status of "Adapter ready (needs external sim)" means not run here. Do not write
  that something is verified unless a test in this repository runs it.
- Numbers in `README.md`, `docs/results.md`, and `docs/benchmarks.md` come from `results/paper_tables.json` and benchmark specs through `scripts/render_tables.py --write`. Never type a result into a document.
- When you add a module, add its test, then run the whole suite.
- Before you finish: `pytest -q`, `python scripts/render_tables.py --check`, and `git status` shows no stray files.

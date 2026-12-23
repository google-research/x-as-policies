# Benchmarks

Ten benchmarks behind one interface (`x_harness/benchmarks/base.py`):

```python
benchmark = xh.make_benchmark(
    "libero", policy="ws://127.0.0.1:8000", condition="swap"
)
episode = benchmark.make_episode(task, seed, split="train")
obs = episode.observe()
outcome = episode.execute({"control": "pick", "xyz": [0.5, 0.0, 0.05]})
```

`xharness list` prints the table below; `xharness doctor <name>` says what a benchmark needs on your machine.

<!-- benchmarks:begin -->
| Benchmark | Robot | Simulator | Tasks here / in the paper | Train / test seeds | Status |
|---|---|---|---|---|---|
| `mock` Mock tabletop (built in) | point gripper | pure numpy | 3 / – | 10 / 20 | Verified (CPU) |
| `robomme` RoboMME | Franka Panda | SAPIEN (ManiSkill) | 14 / 16 | 10 / 20 | Adapter ready (needs external sim) |
| `libero` LIBERO / LIBERO-PRO | Franka Panda | robosuite + MuJoCo | 40 / 40 | 10 / 20 | Adapter ready (needs external sim) |
| `maniskill` ManiSkill3 | Franka Panda | SAPIEN 3 | 14 / 14 | 10 / 20 | Adapter ready (needs external sim) |
| `robotwin` RoboTwin 2.0 | two-arm aloha-agilex | SAPIEN 3 | 50 / 50 | 10 / 20 | Adapter ready (needs external sim) |
| `robocasa` RoboCasa365 | mobile Panda (PandaOmron) | robosuite + MuJoCo | 50 / 50 | 10 / 20 | Adapter ready (needs external sim) |
| `robodojo` RoboDojo | two-arm ARX-X5 | Isaac Sim 5.1 | 0 / 42 | 20 / 20 | Specification / external checkout |
| `simpler` SimplerEnv | WidowX 250 / Google robot | SAPIEN 2 (ManiSkill2_real2sim) | 6 / 6 | 10 / 20 | Adapter ready (needs external sim) |
| `vlabench` VLABench | Franka Panda | dm_control + MuJoCo | 50 / 49 | 10 / 20 | Adapter ready (needs external sim) |
| `real_yam` Real YAM (two-arm robot) | two-arm YAM, 14 joint encoders | real robot / recorded episodes | 2 / – | by recording | Replay + live client |
<!-- benchmarks:end -->

## Status

| Status | What it means here |
|---|---|
| Verified (CPU) | runs here; the tests run it end to end |
| Adapter ready (needs external sim) | the code is here; the parts that import the simulator are not run by this repository's tests |
| Replay + live client | the client side of a real robot; tested with stand-ins |
| Specification / external checkout | contract and protocol only; no simulator code |

## Seeds and splits

Every benchmark declares training seeds and test seeds (disjoint). The paper's protocol: training seeds 1000 and
up (10 per task by default), test seeds 0 to 19; LIBERO uses initial states 30 to 39 for training and 10 to 29
for test; RoboDojo uses its own training layouts (seeds 100 and up) and tests on layouts 0 to 19 of its official
seed. All seven shipped simulator adapters (`libero`, `maniskill`, `robocasa`, `robomme`, `robotwin`, `simpler`,
`vlabench`) and `mock` carry 10 verified training seeds (`1000..1009`) alongside 20 test seeds (`0..19`), and
`robodojo` specifies 20 training layouts (`100..119`) and 20 test layouts (`0..19`).

A test episode needs `allow_test=True` (`--allow-test`) and is appended to a log. Evolution refuses test seeds.

## The seven simulator packages

Each package `x_harness/benchmarks/<name>/` has the same modules:

| Module | Content | Imports the simulator |
|---|---|---|
| `tasks.py` | task table, instructions, seed maps | no |
| `contract.py` | action bounds, controls, caps | no |
| `perception.py` | scene graph with the workspace filter | no |
| `facts.py` | what a model is told about robot, frame, cameras, controls, outcome | no |
| `primitives.py` | motion segments and the policy client | yes |
| `env.py` | `make_env`, `Episode` | yes |

`x_harness/benchmarks/sim.py` turns a package into a `Benchmark`. On CPU, this repository tests every action contract,
every scene graph against golden baselines, every prompt facts text, and the adapter bridge with a stand-in package.
`env.py` and `primitives.py` require the external simulator and policy server; always verify one task with the
policy-alone wrapper on your simulator machine before launching a larger run.

| Benchmark | Tasks here | In the paper | Robots and controls | Notes |
|---|---|---|---|---|
| `robomme` | 14 | 16 | `panda_wristcam`: move, pick, place, push, gripper, hold, policy, done | the two stick tasks are not adapted; needs `ROBOMME_POLICY_ROOT`; video-demo tasks expose `obs["demo_frames"]`; strict MME-VLA sub-goal metadata check by default (set `XHARNESS_ROBOMME_ALLOW_ANY_SERVER=1` or `strict=False` for custom checkpoints) |
| `libero` | 40 | 40 | `panda`: all eight controls | `condition="std" \| "object" \| "swap" \| "lan" \| "task"` selects a LIBERO-PRO shift |
| `maniskill` | 14 | 14 | `panda`, `panda_wristcam`: no `policy`; `panda_stick`: move, push, hold, done | primitives only |
| `robotwin` | 50 | 50 | `aloha_agilex`: arm controls take `"arm"`, plus `move_both` | needs `ROBOTWIN_ROOT` |
| `robocasa` | 50 | 50 | `panda_omron`: all eight controls | all 37 fixed-base + 13 mobile-base tasks; mobile base stays fixed by default (`--option allow_mobile_base=true` / `allow_mobile_base=True` forwards base/torso/mode policy actions; opt-in, not verified by CPU CI) |
| `simpler` | 6 | 6 | `widowx`, `widowx_sink_camera_setup`, `google_robot_static` | bounds follow the robot's family |
| `vlabench` | 50 | 49 | `franka`: all eight controls | 5 tracks x 10 tasks; `VLABENCH_ROOT` |

Environment variables read at run time (never at import): `XHARNESS_POLICY_URL`, `XHARNESS_PERCEPTION_URL`,
`ROBOMME_POLICY_ROOT`, `ROBOTWIN_ROOT`, `VLABENCH_ROOT`, `XHARNESS_ROBOMME_ALLOW_ANY_SERVER`.

## mock

Three tasks in pure numpy (`x_harness/benchmarks/mock/`): `pick_cube`, `push_to_goal`, and `button_unmask_swap`,
a memory task. Controls: `move`, `gripper`, `policy`, `hold`, `done`. Budget 24 steps. Perception is
`ColorPerception`, a stand-in that finds color words (`"red cube"` finds red pixels); it is not a detector. The
mock policy is a scripted reacher in the role of a VLA: it follows what is visible, and an instruction that
contains `[x, y, z]` makes it reach for that point. It is a toy for tests, examples and development, not one of
the paper's benchmarks.

## RoboDojo

A specification (`x_harness/benchmarks/robodojo/`): the 42-task count by skill axis, the seed protocol, and the
action contract (`policy`, `move` with end-effector targets, `hold`). RoboDojo runs inside its own evaluation
stack; connecting the harness means writing a policy class inside that stack that builds `obs`, calls a
`ProgramHost`, validates the action and maps it to the stack's own calls. `env.py` describes the steps. No
simulator or policy-lab code is included, and none was reconstructed.

## Real YAM

Client-side code for a two-arm YAM robot driven only through its base policy's prompts
(`x_harness/benchmarks/real_yam/`). Two tasks: `two_bin` (Two-Bin Object Memory) and `bean_scoop` (LED-Counted
Bean Scooping).

**What ships:** the wire client, the live and replay environments, the action contract, the runner. **What does
not:** the hardware bridge, the policy servers, the checkpoints, the recordings, and any server profile.

**What the paper's real-robot section is:** quantitative tables evaluate policy code on held-out *recordings* replayed
offline (with perturbations, safety controls and a memory-removed control) plus live integration with unmodified
adapted-$\pi_{0.5}$ servers on held-out replays, alongside qualitative live physical Bean Scooping rollouts
(`assets/fig_real_yam.jpg`). This repository holds no record of physical multi-trial success-rate trials and claims none.

### The action contract

```python
# n in 1..30; prompt must be one of obs["valid_prompts"]
{"control": "policy", "steps": n, "subgoal": prompt}
{"control": "hold", "steps": n}
{"control": "done"}
{"control": "abort"}   # refuse the episode
```

Policy code cannot send a joint or Cartesian target. `obs` has three RGB images and 14 encoder values: no depth,
no calibration.

### Running

> [!CAUTION]
> **Dry run is the default.** Live hardware motion is disabled unless you pass `--execute-motion` **and** type the interactive confirmation word (`OPEN` or `START`). The hardware bridge is restricted strictly to `tcp://127.0.0.1:<port>`.

```bash
# 1. Replay a held-out recording offline (--no-policy skips the policy server)
python -m x_harness.benchmarks.real_yam.run --task bean_scoop \
  --program p.py --profile bean_scoop.json --replay episode.npz --no-policy

# 2. Live dry run (default): reads sensors, validates one reply, sends zero motion
python -m x_harness.benchmarks.real_yam.run --task two_bin \
  --program p.py --profile two_bin.json

# 3. Live with motion: requires typing the confirmation word first
python -m x_harness.benchmarks.real_yam.run --task two_bin \
  --program p.py --profile two_bin.json --execute-motion
```

A recording is an `.npz` with `top`, `left_wrist`, `right_wrist` (uint8 `(T, H, W, 3)`), `state` and optionally
`actions` (float32 `(T, 14)`), and JSON strings under `meta_*` (`env.ArrayEpisode.load_npz`).

### The gates, and where each lives

| Gate | Where |
|---|---|
| Dry run unless `--execute-motion` | `env.YamLiveEnv(motion=False)`, `run.py` |
| A word typed by the operator before motion (`OPEN`, `START`) | `run.py: motion_gate`, `tasks.py: confirm` |
| The bridge must be `tcp://127.0.0.1:<port>` | `wire.BridgeRobot` |
| The policy server must match the profile (checkpoint, normalization hash, prompts, wire constants) | `wire.check_metadata`, `profiles.py`; `--any-server` is refused with `--execute-motion` |
| A reply is validated whole (finite, in limits, no jump over 1.0 rad) before its first target is sent; arm joints are never clipped | `wire.check_chunk` |
| 30 Hz pacing | `env.YamLiveEnv._pace` |
| The robot is told to hold in `finally`, also on Ctrl-C | `run.py: main` |
| Exit codes 0 (ran), 1 (error), 2 (refused) | `runtime.EXIT` |
| Masked phases: no instruction, no query, no policy until the covers are verified | `runtime.Episode._masked_phase` |
| Memory-removed control: must refuse with zero inferences | `runtime.Episode`, `wire.ClosedPolicy` |
| Program audit with literal limits (no memorized tables) | `contract.AUDIT_LIMITS`, `runtime.host` |

A server profile is a JSON file you write once for your server (`profiles.py`). Pin at least the checkpoint, the
hash of its normalization statistics and the prompts.

The bridge protocol pickles Python objects (pyzmq's `send_pyobj`). That is only safe between processes you run
yourself on one machine, which is why the client refuses any other endpoint.

## Requirements and resource matrix

Use this matrix before installing anything. Only the core runtime, `mock`, and offline Hugging Face verification run on a CPU laptop; every real simulation benchmark belongs in its **own isolated conda/venv environment** on Linux with an NVIDIA GPU.

| Benchmark / Workflow | Python | GPU | Est. downloads / checkouts | Accounts & local services |
|---|---|---|---|---|
| Core harness, `mock`, `wizard`, `monitor`, `serve-mcp`, `pytest` | 3.10–3.13 | None (CPU) | ~5 MB (`numpy>=1.24`; add `.[dev]` for tests) | None (zero API keys) |
| Offline HF artifact verification & SFT export (`yuxianglai117/x-as-policies`) | 3.10–3.13 | None (CPU) | ~370 MB dataset (optional `.[artifacts]` for Parquet/Hub) | None for public download (`HF_TOKEN` optional) |
| 3D perception server (`scripts/serve_perception.py`) | 3.10–3.12 | NVIDIA GPU (12+ GB VRAM) | ~4–6 GB (`torch`, Grounding DINO, SAM 2; optional Depth Anything V2 & CoTracker3) | Local HTTP `127.0.0.1:8765` (`XHARNESS_PERCEPTION_URL`) |
| `libero` (LIBERO + LIBERO-PRO) | 3.10–3.11 | NVIDIA GPU | LIBERO / LIBERO-PRO checkout + `robosuite 1.4.1` + `mujoco` + OpenPI $\pi_{0.5}$ weights | `.[ws]` extra + local OpenPI WebSocket (`ws://127.0.0.1:8000`) + perception server |
| `robomme` | 3.10–3.12 | NVIDIA GPU | ManiSkill3 + `mplib` + RoboMME benchmark & policy-learning checkout (`ROBOMME_POLICY_ROOT`) + MME-VLA weights | `.[ws]` extra + local MME-VLA WebSocket + perception server |
| `maniskill` | 3.10–3.12 | NVIDIA GPU | ManiSkill3 (`mani_skill`, `mplib`, `gymnasium`) + SAPIEN assets | Perception server only (no base policy server needed) |
| `robotwin` (RoboTwin 2.0) | 3.10–3.11 | NVIDIA GPU | RoboTwin 2.0 checkout (`ROBOTWIN_ROOT`) + assets + CuRobo + SAPIEN + LeRobot `0.6.1` checkpoint | Local HTTP `POST /act` (`vla_server.py`) + perception server |
| `robocasa` (RoboCasa365) | 3.10–3.11 | NVIDIA GPU | `robocasa` + multi-GB kitchen assets + `robosuite` + `mujoco` + LeRobot `0.6.1` checkpoint | Local HTTP `POST /act` (`vla_server.py`) + perception server |
| `simpler` (SimplerEnv) | 3.10 | NVIDIA GPU | SimplerEnv + `ManiSkill2_real2sim` (SAPIEN 2) + $\pi_0$ checkpoint | Local HTTP `POST /act` (`simpler/vla_server.py`) + perception server |
| `vlabench` | 3.10–3.11 | NVIDIA GPU | VLABench checkout (`VLABENCH_ROOT`) + assets + `dm_control` + `mujoco` + $\pi_{0.5}$/$\pi_0$ checkpoint | Local HTTP `POST /act` (`vlabench/vla_server.py`) + perception server |
| `robodojo` | External | NVIDIA GPU (RTX) | External RoboDojo + Isaac Sim 5.1 stack (specification only here) | Integrated inside RoboDojo's own evaluation stack |
| `real_yam` | 3.10–3.13 | None for client (GPU on policy server) | `pip install -e ".[yam]"` + user-supplied bridge, profile & `.npz` recordings | Localhost `tcp://127.0.0.1:<port>` bridge + matching policy server; dry-run by default |
| Live VLM evolution / Semi-online rescue | 3.10–3.13 | None for cloud APIs; GPU for local vLLM/SGLang/Ollama | Zero extra deps for OpenAI/OpenRouter/local/Anthropic/Gemini (`.[vertex]` for Vertex AI) | Provider API key or local `http://127.0.0.1:8080/v1` server |

## Full environment setup

Only the core harness runtime and the built-in `mock` benchmark run with minimal dependencies on CPU. Running any real simulation benchmark requires three components—the **target simulator environment**, the **3D perception server**, and (except on `maniskill`) a **base policy server**—plus VLM credentials when evolving or running Semi-online/Full-online tiers.

**Use one isolated conda/venv environment per simulator.** MuJoCo + `robosuite`, SAPIEN 2 (`ManiSkill2_real2sim`), SAPIEN 3 / ManiSkill3, `dm_control`, and Isaac Sim pin incompatible native libraries. Because X-Harness talks to the perception server and base policy server over clean HTTP/WebSocket endpoints (`XHARNESS_PERCEPTION_URL`, `XHARNESS_POLICY_URL`), the simulator client, 3D perception server, and VLA/WAM policy server can run in separate virtual environments or even on separate GPUs.

### Step 1 — Install harness extras & configure VLM credentials

Install the extras you need inside your harness/simulator environment and copy `.env.example` to `.env`:

```bash
# Pick only the extras needed in each environment (ws, perception, vertex, yam, artifacts)
# OpenAI/Anthropic/Gemini/OpenRouter/local VLMs need zero extras; add 'vertex' only for Vertex AI
pip install -e ".[ws]"
# Copy template, set XHARNESS_VLM_MODEL + provider key (or Vertex ADC), then load it into your shell
cp .env.example .env
set -a; source .env; set +a
```

`x_harness` reads standard shell environment variables and does **not** auto-load `.env` files at runtime: after editing `.env`, load it with `set -a; source .env; set +a` (or `export` only the variables you need directly in your shell). For Offline evaluation of frozen or released policies (`--tier offline`), no VLM key is required at test time. See [docs/policies_and_tools.md](policies_and_tools.md) for all VLM provider variables (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `OPENAI_BASE_URL`, `XHARNESS_VLM_MAX_TOKENS`).

### Step 2 — Start the 3D perception server

Run the perception server in a GPU environment with the `perception` extra (can be isolated from the simulator env):

```bash
pip install -e ".[perception]"
# Or: xharness serve-perception --port 8765 --depth
python scripts/serve_perception.py --port 8765 --depth
export XHARNESS_PERCEPTION_URL=http://127.0.0.1:8765
```

[CoTracker3](https://github.com/facebookresearch/co-tracker) is optional: if not installed, the server starts with Grounding DINO + SAM 2 (plus optional Depth Anything V2) and returns HTTP 503 on `/track` until you clone CoTracker3 and set `XHARNESS_COTRACKER_PATH`. Set `XHARNESS_PERCEPTION_TOKEN` whenever binding beyond localhost.

### Step 3 — Install your target simulator & start its base policy server

Install the simulator packages into an isolated environment and serve the matching base policy checkpoint behind `XHARNESS_POLICY_URL`:

| Benchmark | Upstream repository & packages | Required env vars | Base policy server & notes |
|---|---|---|---|
| `robomme` | [RoboMME](https://robomme.github.io/) ([benchmark](https://github.com/RoboMME/robomme_benchmark), [policy learning](https://github.com/RoboMME/robomme_policy_learning)), `mani_skill`, `mplib`, `gymnasium` | `ROBOMME_POLICY_ROOT`, `XHARNESS_POLICY_URL` | MME-VLA sub-goal WebSocket server (`ws://...`; strict metadata handshake by default, set `XHARNESS_ROBOMME_ALLOW_ANY_SERVER=1` or `strict=False` for custom checkpoints; see [policies_and_tools.md](policies_and_tools.md)) |
| `libero` | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (plus [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) for shifted suites), `robosuite` 1.4.1, `mujoco` | `XHARNESS_POLICY_URL` | Serve $\pi_{0.5}$ via [OpenPI](https://github.com/Physical-Intelligence/openpi) WebSocket (`ws://127.0.0.1:8000`; requires `.[ws]` extra) |
| `maniskill` | [ManiSkill3](https://github.com/haosulab/ManiSkill) (`mani_skill`), `mplib`, `gymnasium` | *(none beyond perception)* | 3D motion primitives only — no base policy server required |
| `robotwin` | [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) checkout + assets + CuRobo, `sapien`, `pyyaml` | `ROBOTWIN_ROOT`, `XHARNESS_POLICY_URL` | Run `x_harness/benchmarks/robotwin/vla_server.py` (needs [LeRobot](https://github.com/huggingface/lerobot), tested with `0.6.1`) or an HTTP `POST /act` server |
| `robocasa` | [RoboCasa365](https://github.com/robocasa/robocasa) (`robocasa` + kitchen assets), `robosuite`, `mujoco` | `XHARNESS_POLICY_URL` | Run `x_harness/benchmarks/robocasa/vla_server.py` (needs [LeRobot](https://github.com/huggingface/lerobot), tested with `0.6.1`) or an HTTP `POST /act` server; pass `--option allow_mobile_base=true` to forward base/torso/mode actions (opt-in, not verified by CPU CI) |
| `simpler` | [SimplerEnv](https://github.com/simpler-env/SimplerEnv) (`ManiSkill2_real2sim`, `allenzren` fork), `sapien` (SAPIEN 2) | `XHARNESS_POLICY_URL` | Serve $\pi_0$ (INT-ACT Bridge / open-pi-zero Fractal) behind HTTP `POST /act` via `python -m x_harness.benchmarks.simpler.vla_server --callable <module:fn> --port 8000` (or `--policy mock` for wire smoke testing) |
| `vlabench` | [VLABench](https://github.com/OpenMOSS/VLABench) + assets, `dm_control`, `mujoco` | `VLABENCH_ROOT`, `XHARNESS_POLICY_URL` | Serve $\pi_{0.5}$ or $\pi_0$ for VLABench behind HTTP `POST /act` via `python -m x_harness.benchmarks.vlabench.vla_server --callable <module:fn> --port 8000` (or `--policy mock` for wire smoke testing) |
| `robodojo` | [RoboDojo](https://robodojo-benchmark.com) + Isaac Sim 5.1 stack | *(external stack)* | Specification only here — integrate `ProgramHost` inside RoboDojo's evaluation stack (see `x_harness/benchmarks/robodojo/env.py`) |

For RoboCasa365 and RoboTwin 2.0, launch the bundled [LeRobot](https://github.com/huggingface/lerobot)-backed (`0.6.1`) HTTP server explicitly with `--port 8000` (the default `--port 0` binds an ephemeral port; pair with `--ready-file` for scripted orchestration). For SimplerEnv and VLABench, plug your model inference callable into the minimal stdlib+NumPy reference `vla_server.py` wrapper:

```bash
# RoboCasa365 (or swap robocasa -> robotwin for RoboTwin 2.0)
python -m x_harness.benchmarks.robocasa.vla_server \
  --checkpoint /path/to/pi05_robocasa \
  --tokenizer /path/to/paligemma_tokenizer \
  --port 8000

# SimplerEnv / VLABench reference HTTP wrapper (--policy mock for wire smoke testing)
python -m x_harness.benchmarks.simpler.vla_server \
  --callable my_pkg.my_mod:predict --port 8000
export XHARNESS_POLICY_URL=http://127.0.0.1:8000
```

See [docs/policies_and_tools.md](policies_and_tools.md) for the full transport protocols (`OpenPIWebSocketTransport`, `HTTPPolicyTransport`), RoboMME's WebSocket metadata handshake, and the 15-checkpoint catalog.

### Step 4 — Preflight & single-task sanity check

Before launching a multi-task run or replaying released policies, confirm the environment with `xharness doctor` and dry-run a released policy on CPU:

```bash
# 1. Verify simulator imports, checkout env vars, and optional extras
xharness doctor libero

# 2. Pick a runnable released program_id, then dry-run its SHA-256 & contract
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --list --benchmark libero --task libero_10_t1 --runnable-only
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <program_id> --dry-run
```

## Adding a benchmark

Copy `x_harness/benchmarks/_template/` and follow playbook 3.1 in [AGENT_HANDOFF.md](AGENT_HANDOFF.md), or read
`examples/05_new_benchmark_demo.py` for a complete one-file benchmark.

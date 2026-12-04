# Benchmarks

Ten benchmarks behind one interface (`x_harness/benchmarks/base.py`):

```python
benchmark = xh.make_benchmark("libero", policy="ws://127.0.0.1:8000", condition="swap")
episode = benchmark.make_episode(task, seed, split="train")
obs = episode.observe()
outcome = episode.execute({"control": "pick", "xyz": [0.5, 0.0, 0.05]})
```

`xharness list` prints the table below; `xharness doctor <name>` says what a benchmark needs on your machine.

<!-- benchmarks:begin -->
| Benchmark | Robot | Simulator | Tasks here / in the paper | Train / test seeds | Status |
|---|---|---|---|---|---|
| `mock` Mock tabletop (built in) | point gripper | pure numpy | 3 / – | 10 / 20 | Verified (CPU) |
| `robomme` RoboMME | Franka Panda | SAPIEN (ManiSkill) | 14 / 16 | 5 / 20 | Adapter ready (needs external sim) |
| `libero` LIBERO / LIBERO-PRO | Franka Panda | robosuite + MuJoCo | 40 / 40 | 5 / 20 | Adapter ready (needs external sim) |
| `maniskill` ManiSkill3 | Franka Panda | SAPIEN 3 | 14 / 14 | 5 / 20 | Adapter ready (needs external sim) |
| `robotwin` RoboTwin 2.0 | two-arm aloha-agilex | SAPIEN 3 | 50 / 50 | 5 / 20 | Adapter ready (needs external sim) |
| `robocasa` RoboCasa365 | mobile Panda (PandaOmron) | robosuite + MuJoCo | 50 / 50 | 5 / 20 | Adapter ready (needs external sim) |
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
seed. The seed tables in this repository carry 5 training seeds for libero, maniskill, robocasa, robomme and
robotwin, 10 for simpler, vlabench and mock, and 20 for robodojo.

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
| `robomme` | 14 | 16 | `panda_wristcam`: move, pick, place, push, gripper, hold, policy, done | the two stick tasks are not adapted; needs `ROBOMME_POLICY_ROOT`; video-demo tasks expose `obs["demo_frames"]`; the policy client only accepts the MME-VLA sub-goal server |
| `libero` | 40 | 40 | `panda`: all eight controls | `condition="std" \| "object" \| "swap" \| "lan" \| "task"` selects a LIBERO-PRO shift |
| `maniskill` | 14 | 14 | `panda`, `panda_wristcam`: no `policy`; `panda_stick`: move, push, hold, done | primitives only |
| `robotwin` | 50 | 50 | `aloha_agilex`: arm controls take `"arm"`, plus `move_both` | needs `ROBOTWIN_ROOT` |
| `robocasa` | 50 | 50 | `panda_omron`: all eight controls | all 37 fixed-base + 13 mobile-base tasks; the mobile base stays fixed in this adapter |
| `simpler` | 6 | 6 | `widowx`, `widowx_sink_camera_setup`, `google_robot_static` | bounds follow the robot's family |
| `vlabench` | 50 | 49 | `franka`: all eight controls | 5 tracks x 10 tasks; `VLABENCH_ROOT` |

Environment variables read at run time (never at import): `XHARNESS_POLICY_URL`, `XHARNESS_PERCEPTION_URL`,
`ROBOMME_POLICY_ROOT`, `ROBOTWIN_ROOT`, `VLABENCH_ROOT`.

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
{"control": "policy", "steps": n, "subgoal": prompt}   # n in 1..30; prompt must be one of obs["valid_prompts"]
{"control": "hold", "steps": n}
{"control": "done"}
{"control": "abort"}                                   # refuse the episode
```

Policy code cannot send a joint or Cartesian target. `obs` has three RGB images and 14 encoder values: no depth,
no calibration.

### Running

> [!CAUTION]
> **Dry run is the default.** Live hardware motion is disabled unless you pass `--execute-motion` **and** type the interactive confirmation word (`OPEN` or `START`). The hardware bridge is restricted strictly to `tcp://127.0.0.1:<port>`.

```bash
# 1. Replay a held-out recording offline (no robot); --no-policy skips the policy server too
python -m x_harness.benchmarks.real_yam.run --task bean_scoop --program p.py --profile bean_scoop.json \
    --replay episode.npz --no-policy

# 2. Live dry run (default): reads sensors, validates one policy reply, sends zero motion
python -m x_harness.benchmarks.real_yam.run --task two_bin --program p.py --profile two_bin.json

# 3. Live with motion: requires typing the confirmation word before the first command
python -m x_harness.benchmarks.real_yam.run --task two_bin --program p.py --profile two_bin.json --execute-motion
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

## Adding a benchmark

Copy `x_harness/benchmarks/_template/` and follow playbook 3.1 in [AGENT_HANDOFF.md](AGENT_HANDOFF.md), or read
`examples/05_new_benchmark_demo.py` for a complete one-file benchmark.

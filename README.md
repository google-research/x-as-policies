<div align="center">

# X-Harness

### Policy code between a vision-language model and a robot's base policy

*Official code accompanying the technical report*<br/>
**Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents**

**Yuxiang Lai**<sup>1,2</sup> · **Jike Zhong**<sup>3</sup> · **Yu-Jhe Li**<sup>1</sup> · **Lan Wang**<sup>1</sup> · **Chengzhi Liu**<sup>1,6</sup> · **Youbao Tang**<sup>1</sup><br/>
**Ming Li**<sup>4</sup> · **Xi Xiao**<sup>8</sup> · **Xiaofeng Yang**<sup>2,5</sup> · **Liang Zhao**<sup>2</sup> · **Zheda Mai**<sup>7†</sup> · **Ruixi Fan**<sup>1†</sup>

<sup>1</sup>Google · <sup>2</sup>Emory University · <sup>3</sup>University of Southern California · <sup>4</sup>University of Florida · <sup>5</sup>University of Chicago · <sup>6</sup>University of California, Santa Barbara · <sup>7</sup>Ohio State University · <sup>8</sup>University of Alabama at Birmingham

[![Project Page](https://img.shields.io/badge/project-page-0D9488?style=flat-square)](https://google-research.github.io/x-as-policies/)
[![Docs](https://img.shields.io/badge/docs-web%20portal-0969DA?style=flat-square)](https://google-research.github.io/x-as-policies/docs/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.34778-B31B1B?style=flat-square)](https://arxiv.org/abs/2611.34778)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#3-install)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-2EA043?style=flat-square)](LICENSE)
[![Core: NumPy only](https://img.shields.io/badge/core-numpy%20only-013243?style=flat-square&logo=numpy&logoColor=white)](#3-install)
[![Scale: 470K+ Rollouts](https://img.shields.io/badge/study-470K%2B%20rollouts%20%C2%B7%20267%20tasks-6F42C1?style=flat-square)](#7-results-of-the-paper)
[![Human Guide](https://img.shields.io/badge/docs-Human%20Guide-0969DA?style=flat-square)](docs/HUMAN_GUIDE.md)
[![AI Agents](https://img.shields.io/badge/agents-AGENTS.md-D29922?style=flat-square)](AGENTS.md)

[Five-minute start](#2-what-runs-in-five-minutes-without-a-gpu) · [Install](#3-install) · [Program contract](#4-the-harness-and-the-program-contract) · [Run-time tiers](#5-the-three-run-time-tiers) · [Benchmarks](#6-benchmarks-and-their-status) · [Results](#7-results-of-the-paper) · [Takeaways](#8-the-seven-takeaways) · [Extend](#9-how-to-extend) · [Limitations](#10-limitations) · [Cite](#11-citation)

</div>

<br/>

| Start here if you are... | Recommended entry point |
|---|---|
| **A researcher or developer** exploring agentic robotics | Run `xharness wizard` or read [docs/HUMAN_GUIDE.md](docs/HUMAN_GUIDE.md) ([searchable Web Docs](https://google-research.github.io/x-as-policies/docs/)) — 15-minute hands-on walkthrough on CPU |
| **Connecting your own simulator, policy, or tool** | [docs/benchmarks.md](docs/benchmarks.md) · [docs/policies_and_tools.md](docs/policies_and_tools.md) · [docs/extending.md](docs/extending.md) |
| **An AI coding agent** modifying or extending this repo | [AGENTS.md](AGENTS.md) (11 invariants), [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md), and [`.agents/skills/xharness-quickstart/SKILL.md`](.agents/skills/xharness-quickstart/SKILL.md) |

---

## 1. What this is

A vision-language model (**VLM**) understands scenes, memory, and multi-step logic, but struggles to output precise low-level robot motions. A vision-language-action model (**VLA**) executes low-level skills smoothly in distribution, yet breaks on memory, reasoning, and task shifts.

A **policy harness** bridges the two: the VLM writes **policy code**—a compact, auditable Python program that calls the base VLA, perception tools, and 3D motion primitives—and that program drives the robot in closed loop. **X-Harness** is the clean reference implementation of the harness components varied across the report's seven controlled studies: context & perception, code forms, capability-aware routing, gated pre-test evolution, and triggered run-time rescue.

<p align="center">
  <img src="assets/fig1_overview.png" alt="Overview of the study" width="100%"/>
</p>

<p align="center">
  <b>Study scale:</b><br/>
<!-- scale:begin -->
470,000+ rollouts · 4,000+ settings · 8 simulation benchmarks · 267 tasks · 6 cloud VLMs and 2 local ones · 15 VLA / WAM checkpoints
<!-- scale:end -->
</p>

> [!NOTE]
> This repository ships the unified harness, benchmark adapters, CPU mock suite, and safety-gated Real YAM client. It does **not** include model weights, external simulators, rollout logs, or the paper's full evaluated program archive—see [Section 10](#10-limitations) for the exact scope.

---

## 2. What runs in five minutes without a GPU

> [!TIP]
> Everything in this section needs only **Python + NumPy**—no GPU, no external simulator, and no API key.

```bash
git clone https://github.com/google-research/x-as-policies.git
cd x-as-policies
pip install -e .

xharness wizard                                                              # guided setup, preflight check, and recipe
xharness list                                                                # all 10 benchmarks and their status
xharness run --program programs/mock/button_unmask_swap/policy_alone.py      # base policy alone:  0 / 10
xharness run --program programs/mock/button_unmask_swap/reference.py \
  --replay replay.html                                                       # frozen policy code: 10 / 10 + browser replay
python examples/01_quickstart.py                                             # adds Semi-online rescue (scripted model)
```

`--replay replay.html` writes a self-contained single-file HTML viewer (camera frames, TCP state, actions, outcomes, and rescue triggers—zero server or extra dependencies). Open it directly in any browser.

`mock` is a pure-NumPy tabletop environment with a calibrated RGB-D camera and a scripted reaching policy acting as a VLA. Its third task (`button_unmask_swap`) hides a cube under two identical covers and swaps them after step 1. The base policy reacts only to the current frame and fails every episode; ~30 lines of stateful policy code remember the initial position and solve 10/10:

```text
Part 1: button_unmask_swap, a memory task (5 training episodes)
  base policy alone              0/5 solved, model calls 0, a decision takes 0.012 ms
  frozen policy code, Offline    5/5 solved, model calls 0, a decision takes 0.020 ms
Part 2: pick_cube with a program that grasps too high (5 training episodes)
  Offline                        0/5 solved
  Semi-online (scripted model)   5/5 solved; trigger 'empty_jaw', 5 model turns per episode
```

### Runnable CPU examples

Every example below runs in a few seconds on CPU. Where a VLM is needed, the examples use `ScriptedVLM`; swap in `xh.make_vlm(...)` to call a live cloud or local model with zero other changes.

| Example | What you will see |
|---|---|
| [`examples/01_quickstart.py`](examples/01_quickstart.py) | Base policy alone vs. Offline frozen policy code vs. Semi-online rescue on a buggy program |
| [`examples/02_custom_policy_tool.py`](examples/02_custom_policy_tool.py) | Plugging in a custom Python/HTTP base policy (`POST /act`) and a custom `@xh.register_tool` |
| [`examples/03_evolve_and_toolbank.py`](examples/03_evolve_and_toolbank.py) | Pre-test evolution under the 4-part selection gate, a 4-hook `ToolBank`, and cross-task `SkillCardLibrary` |
| [`examples/04_benchmarks_and_cli.py`](examples/04_benchmarks_and_cli.py) | Inspecting all 10 benchmarks through one interface and checking machine readiness |
| [`examples/05_new_benchmark_demo.py`](examples/05_new_benchmark_demo.py) | Building, registering, running, and evolving a complete custom policy-only benchmark in one file |

---

## 3. Install

```bash
pip install -e .                 # core package: numpy only
pip install -e ".[dev]"          # adds pytest + wire test dependencies
pytest -q                        # full CPU regression & release-hygiene suite (no network)
```

Python **3.10+** is declared (`requires-python >= 3.10`; the test suite has been executed on Python 3.13—please open an issue if anything differs on 3.10–3.12).

### Optional extras

| Extra | Purpose | Installed packages |
|---|---|---|
| `ws` | OpenPI WebSocket policy servers | `websockets`, `msgpack` |
| `yam` | Real YAM client (hardware bridge + policy server) | `pyzmq`, `websockets`, `msgpack` |
| `vertex` | Gemini on Vertex AI with ADC credentials | `google-auth` |
| `perception` | Perception HTTP server (DINO, SAM 2, Depth Anything V2; CoTracker3 separate) | `torch`, `transformers`, `huggingface_hub`, `pillow` |

External simulators install separately—run `xharness doctor` to see exactly what is ready and what is missing on your machine. Provider keys and endpoints are configured via environment variables ([`.env.example`](.env.example)); no model ID is hardcoded.

---

## 4. The harness and the program contract

<p align="center">
  <img src="assets/fig2_harness.png" alt="The harness architecture" width="100%"/>
  <br/><sub><i>Conceptual architecture from the technical report; the concrete 3-method Python contract follows below.</i></sub>
</p>

```mermaid
flowchart LR
    VLM["VLM\n(OpenAI · Anthropic · Gemini · Local vLLM)"]
    CODE["Policy Code\nset_task() · get_action() · update_step()"]
    HOST["Audited ProgramHost\nallowlist · guarded builtins · deadlines"]
    VISION["Vision & Tools\nDINO · SAM 2 · CoTracker3 · 3D Geometry"]
    BENCH["Benchmark / Robot\n8 Sim Suites · Mock · Real YAM"]
    POLICY["Base Policy (VLA / WAM)\nOpenPI WS · HTTP /act · Python fn"]
    EVOLVE["Pre-Test Evolution\n4-Part Selection Gate (train seeds)"]
    RESCUE["Semi-Online Rescue\nWatchdog + Rules (test triggers)"]

    VLM -->|writes| CODE
    EVOLVE -.->|refines & freezes| CODE
    CODE --> HOST
    HOST -->|detect / scene graph| VISION
    HOST -->|validated action| BENCH
    BENCH <-->|low-level actions| POLICY
    RESCUE -.->|on failure trigger| VLM
```

### One uniform program contract

Every policy program is a single Python module defining one `Program` class with three methods ([`x_harness/program/contract.py`](x_harness/program/contract.py)):

```python
class Program:
    def set_task(self, instruction, obs, vision):   # called once at episode start
        ...
    def get_action(self):                           # returns the next action dict
        return {"control": "policy", "instruction": "pick up the red mug", "steps": 100}
    def update_step(self, outcome, obs, vision):    # called after every executed action
        ...
```

- **`obs`**: calibrated camera frames (`rgb`, `depth` in int16 mm, `K`, `T_w2c`), gripper/TCP state (`+1` open, `-1` closed), accepted controls, workspace bounds, and remaining step budget.
- **`vision`**: unified perception facade exposing `vision.detect(image, text)`, `vision.get_scene_graph(image, depth, K, T_w2c, queries)`, `vision.track(frames, queries)`, `vision.analyze_demo_video(...)`, `vision.depth(image)`, and every registered `@xh.register_tool` under strict call budgets (16 calls per program step, 200 per episode).
- **Actions**: `{"control": ...}` chosen from `move`, `pick`, `place`, `push`, `gripper`, `hold`, `policy` (delegating to the base VLA with a sub-goal instruction), and `done`. Every benchmark validates actions against its `ActionContract` before touching the simulator or robot.

### Example: sub-goal delegation with gripper verification

The report prints an evolved program that perceives once, constructs two sub-goals for the base VLA, runs the first until the gripper confirms a grasp (with one retry), and then executes placement. A directly runnable version on `mock` lives in [`programs/mock/pick_cube/paper_example.py`](programs/mock/pick_cube/paper_example.py):

```python
def get_action(self):
    if self.phase == "PICK":
        self.pick_actions += 1
        return {"control": "policy", "steps": 8, "instruction": self.subgoal_pick}
    elif self.phase == "PLACE":
        return {"control": "policy", "steps": 4, "instruction": self.subgoal_place}
    ...

def update_step(self, outcome, obs, vision):
    tcp = obs.get("tcp", {})
    if tcp.get("holding", False) or (0.005 <= tcp.get("gripper_opening_m", 0.08) <= 0.05):
        self.held_confirmed = True
    if self.phase == "PICK":
        if self.held_confirmed:
            self.phase = "PLACE"
        elif self.pick_actions < 2:
            pass                        # one retry before advancing
        else:
            self.phase = "PLACE"
```

> [!WARNING]
> **Policy code is untrusted.** `ProgramHost` ([`x_harness/program/host.py`](x_harness/program/host.py)) enforces a strict import allowlist, bans file/network/process calls and private/dunder attribute access, guards builtins, and applies per-call deadlines. Treat this as a safety check against buggy model output—**not** an operating-system security sandbox. Run untrusted code inside a container.

### Six runnable code forms

Free-form Python (`freeform`) is the default. Five structured representations compile onto the exact same three-method contract via built-in interpreters ([`x_harness/program/forms.py`](x_harness/program/forms.py)): coroutines (`coro`), teleo-reactive rules (`rules` / `tr`), behavior trees (`bt`), PDDL-style operators (`pddl`), and staged keypoint constraints (`rekep`). As shown in Takeaway 4, structured templates help weaker coding models while constraining stronger frontier coders.

<p align="center">
  <img src="assets/fig_forms.png" alt="Comparison of six policy code forms" width="95%"/>
</p>

---

## 5. The three run-time tiers

<p align="center">
  <img src="assets/fig_runtime.png" alt="Run-time tiers comparison" width="95%"/>
</p>

| Tier | What runs at test time | Test-time VLM calls | Python API |
|---|---|---|---|
| **Offline** | Frozen evolved policy code in closed loop | **0** | `run_episode(host, episode, vision)` |
| **Semi-online** | Frozen policy code + triggered multi-turn VLM rescue | **Only on triggers** | `run_episode(..., rescue=Rescue(vlm))` |
| **Full-online** | VLM selects every action step-by-step | **Every step** | `run_full_online(vlm, episode, vision)` |

```python
import x_harness as xh

benchmark = xh.make_benchmark("mock")
source, _ = xh.load_frozen("programs/mock/pick_cube/reference.py")

offline = xh.evaluate(benchmark, source, "pick_cube", benchmark.seeds("train"))
semi = xh.evaluate(
    benchmark, source, "pick_cube", benchmark.seeds("train"),
    tier="semi_online", vlm=xh.make_vlm("anthropic", model="<model-id>"),
)
```

### How Semi-online rescue works

Semi-online rescue ([`x_harness/harness/rescue.py`](x_harness/harness/rescue.py)) keeps control at native rate until a failure signal fires:

- **Task-neutral watchdog**: detects `blocked_moves`, `empty_jaw`, `drop`, `stagnation`, and a `no_progress` window.
- **Trigger rules**: consults the VLM on `late_incomplete`, `no_progress`, `drop`, `predone_reject`, `layer1_undone`, and `program_error`. Progress checks hand over control **only** on an explicit `"no"` from the VLM.
- **Bounded multi-turn takeover**: capped at 24 VLM turns per episode, each under a wall-clock deadline.

> [!IMPORTANT]
> **Strict error separation:** Policy-code faults raise `ProgramError` and score as episode failures (or trigger rescue). Simulator crashes, dropped servers, or endpoint outages raise `InfrastructureError`—they halt the run and are **never** silently counted as 0% policy failure.

### Before test time: gated pre-test evolution

<p align="center">
  <img src="assets/fig_improve.png" alt="Pre-test evolution curves" width="95%"/>
</p>

Policy code is refined strictly on **training seeds** and then frozen ([`x_harness/harness/evolution.py`](x_harness/harness/evolution.py)). Each round feeds the VLM the current champion, up to three failed training traces, and its own notes. The **4-part selection gate** decides whether to promote a candidate:

1. **Strict gain with bounded regressions**: accept only if training successes strictly increase and **at most 2** previously solved episodes regress.
2. **Progress tie-break**: break ties by mean training task progress.
3. **Rejected-fix feedback**: feed rejected candidates into the next round with the exact episodes they fixed and broke.
4. **Policy-alone start**: initialize from the base-policy wrapper whenever it outperforms the round-0 draft.

```bash
xharness evolve --benchmark mock --task pick_cube \
  --vlm-model <model-id> --cache replies.jsonl \
  --out programs/mock/pick_cube/<model>.py
```

Train and test seeds are strictly disjoint sets per benchmark: evolution refuses test seeds, test evaluation requires `--allow-test` (appending every run to `test_access.jsonl`), and `Episode.diagnostics()` raises on test splits.

---

## 6. Benchmarks and their status

The **Status** column reports what *this repository* runs and verifies today (distinct from the full cluster evaluation in the report).

<!-- benchmarks:begin -->
| Benchmark | Robot | Simulator | Tasks here / in the paper | Train / test seeds | Status |
|---|---|---|---|---|---|
| `mock` Mock tabletop (built in) | point gripper | pure numpy | 3 / – | 10 / 20 | Verified (CPU) |
| `robomme` RoboMME | Franka Panda | SAPIEN (ManiSkill) | 14 / 16 | 5 / 20 | Adapter ready (needs external sim) |
| `libero` LIBERO / LIBERO-PRO | Franka Panda | robosuite + MuJoCo | 8 / 40 | 5 / 20 | Adapter ready (needs external sim) |
| `maniskill` ManiSkill3 | Franka Panda | SAPIEN 3 | 8 / 14 | 5 / 20 | Adapter ready (needs external sim) |
| `robotwin` RoboTwin 2.0 | two-arm aloha-agilex | SAPIEN 3 | 8 / 50 | 5 / 20 | Adapter ready (needs external sim) |
| `robocasa` RoboCasa365 | mobile Panda (PandaOmron) | robosuite + MuJoCo | 8 / 50 | 5 / 20 | Adapter ready (needs external sim) |
| `robodojo` RoboDojo | two-arm ARX-X5 | Isaac Sim 5.1 | 0 / 42 | 20 / 20 | Specification / external checkout |
| `simpler` SimplerEnv | WidowX 250 / Google robot | SAPIEN 2 (ManiSkill2_real2sim) | 6 / 6 | 10 / 20 | Adapter ready (needs external sim) |
| `vlabench` VLABench | Franka Panda | dm_control + MuJoCo | 50 / 49 | 10 / 20 | Adapter ready (needs external sim) |
| `real_yam` Real YAM (two-arm robot) | two-arm YAM, 14 joint encoders | real robot / recorded episodes | 2 / – | by recording | Replay + live client |
<!-- benchmarks:end -->

| Status | Meaning |
|---|---|
| **Verified (CPU)** | Runs out of the box on CPU and is exercised end-to-end by `pytest`. |
| **Adapter ready (needs external sim)** | Ships task table, action contract, scene graph, prompt facts, motion primitives, and episode wrapper. Contracts, scene graphs, and facts are tested on CPU; episode execution requires installing the simulator and policy server. |
| **Replay + live client** | Client-side real-robot stack (wire client, replay & live environments, runner with all hardware safety gates), tested with fake bridges and servers. |
| **Specification / external checkout** | Task counts, seed protocol, and action contract matching the report; no simulator code shipped. |

> [!NOTE]
> Shipped task tables are compact subsets for most suites, and five benchmarks ship 5 training seeds per task (the report's default is 10). See [docs/benchmarks.md](docs/benchmarks.md) for per-benchmark setup, controls, frames, and environment variables.

---

## 7. Results of the paper

The tables below report the study's published numbers and are generated directly from [`results/paper_tables.json`](results/paper_tables.json) (`tests/test_release_hygiene.py` fails if this section drifts from the JSON source).

<!-- table2:begin -->
*Single-VLM reference recipe across all eight benchmarks (267 tasks)*

| Benchmark (tasks) | What it tests | VLA | VLA alone: Official | VLA alone: Rerun | Flash | Sonnet | Opus | Gain |
|---|---|---|---|---|---|---|---|---|
| RoboMME (16) | memory | MME-VLA† | 44.5 | 50.0 | 64.7 | 77.8 | **89.7** | +39.7 |
| LIBERO-PRO (40 x 4 shifts) | four shifts, pooled | pi0.5 | – | 58.6 | 82.2 | 89.3 | **95.4** | +36.8 |
| LIBERO, standard (40) | in-distribution | pi0.5 | – | 97.2 | 96.6 | **97.5** | 96.1 | −1.1 |
| RoboTwin 2.0 (50) | two arms | pi0.5 | 70.7 | 76.6 | 75.9 | 83.4 | **88.6** | +12.0 |
| RoboCasa365, fixed base (37) | kitchen tasks | pi0.5 | 16.9‡ | 29.1 | 31.1 | 33.4 | **37.6** | +8.5 |
| RoboCasa365, mobile base (13) | kitchen, mobile base | pi0.5 | 16.9‡ | 6.2 | 8.8 | 20.0 | **28.8** | +22.7 |
| RoboDojo (42) | five skill axes | pi0.5 | 6.9 | 9.6 | 17.1 | 18.8 | **28.1** | +18.5 |
| RoboDojo (42) | five skill axes | DM0.5 | 19.3 | 19.6 | 21.1 | 21.6 | **31.1** | +11.4 |
| VLABench (49) | language, common sense | pi0.5 | – | 25.5 | 36.3 | 52.1 | **68.3** | +42.8 |
| SimplerEnv (6) | two robot types | pi0 | – | 57.5 | 83.3 | **93.3** | 82.5 | +25.0 |
| ManiSkill3 (14) | contact skills | none§ | – | – | 69.6 | 81.8 | **89.3** | – |

*Scaling with stronger base policies and a three-VLM pool (Opus, GPT-6 Astra, Argon)*

| Setting | What it tests | VLA | VLA alone: Official | Offline | Semi-online | Full-online | Gain |
|---|---|---|---|---|---|---|---|
| RoboCasa365 (50), Argon | kitchen, both bases | Awomo-0.5I¶ | 64.4 | 65.0 | 65.7 | **75.2** | +10.8 |
| RoboCasa365 (50), pool | kitchen, both bases | Awomo-0.5I¶ | 64.4 | 65.6 | **77.3‖** | – | +12.9 |
| RoboDojo (42), Argon | five skill axes | Awomo-0.5I¶ | 29.6 | 40.0 | 43.9 | **49.2** | +19.6 |
| RoboDojo (42), pool | five skill axes | Awomo-0.5I¶ | 29.6 | 45.1 | 51.4 | **53.2** | +23.6 |
| RoboDojo (42), pool | five skill axes | WALL-OSS-1.0-lite¶ | 35.0 | 57.0 | **62.2‖** | – | +27.2 |

The takeaways compose: one reference recipe on eight benchmarks. Test success (%) of VLAs alone and in X-Harness. Official: leaderboard; Rerun: same VLA, our protocol. Top: Offline code after eight evolution rounds; Gain: Opus minus Rerun (unrounded). Bottom: the run-time tiers; pool: added tools, one training-selected candidate per task; Gain: best tier minus Official. Bold: best.

† Harness calls the sub-goal MME-VLA variant (supplement); Official, Rerun: strongest memory variant.  
‡ All 50 tasks (Rerun: 23.1; full-body interface: 26.7 alone, 36.0 Opus Offline).  
§ Primitives only.  
¶ Official leaderboard reference for matching weights (Awomo-0.5I / WALL-OSS-1.0-lite).  
‖ Multi-turn rescue stage (replaces Full-online); other rows use one-shot takeovers. WALL-OSS-1.0-lite reports five-axis macro mean (57.0, 62.4 pooled); Awomo-0.5I reports pooled success.
<!-- table2:end -->

*Models*: Flash, Sonnet, and Opus denote Gemini 3.8 Flash, Claude Sonnet 5.5, and Claude Opus 5.5. All 15 base-policy checkpoints are documented as data in [`x_harness/policies/base.py`](x_harness/policies/base.py); weights are not included.

<details>
<summary><b>Qualitative rollout gallery</b> — RoboDojo & RoboCasa365 (click to expand)</summary>
<br/>

Paired test rollouts comparing the base policy alone against X-Harness Semi-online on RoboDojo (`WALL-OSS-1.0-lite`) and RoboCasa365 (`Awomo-0.5I`):

![Qualitative rollouts on RoboDojo](assets/fig_qualitative_rd.jpg)

![Qualitative rollouts on RoboCasa365](assets/fig_qualitative_rc.jpg)

</details>

---

## 8. The seven takeaways

<!-- table1:begin -->
| | Observed problem | Tested alternatives | Conditional harness choice | Measured effect |
|---|---|---|---|---|
| | *Starting from VLMs* | | | |
| **T1** | VLM poses fail on the robot | Poses; unmarked sub-goals | Sub-goals; 3D-target code if depth is accurate | 17.3 -> 51.9 (Flash) |
| **T2** | VLMs misread the scene | Two frames; estimated depth | Full video, task note, tool outputs first, RGB-D | 30.3 -> 51.9; depth +16.4* |
| **T3** | VLM calls stall the robot | In-loop calls; per-episode code | Closed-loop policy code, no in-loop VLM call | 0.5-10 -> 16.7-25 Hz |
| **T4** | Weak VLMs' code often fails | Five symbolic templates | Templates for weak VLMs; free-form for strong | +7.6 / -5.9 / -3.0 |
| | *Starting from VLAs* | | | |
| **T5** | VLAs fail on shifted tasks | VLA alone; harness always | Delegate to strong VLAs; add logic on shifts | 23.6 -> 97.5 (Opus) |
| **T6** | Initial policy code often fails | No evolution; ungated | With training episodes: 4-8 gated rounds | 50.3 -> 88.9 -> 91.7* |
| **T7** | Residual failures after evolution | Offline; takeovers; Full-online | Semi-online: multi-turn rescue only on triggers | 65.6 -> 77.3 (pool) |

Summary of the seven studies as a conditional design guide. Effect: alternative -> our choice in success (%) or wait-adjusted step rate (Hz); T4: template gain, Flash/Sonnet/Opus; T6: rounds 0/4/8; T7: Offline -> rescue. * Significant.
<!-- table1:end -->

<p align="center">
  <img src="assets/fig_where.png" alt="Where a harness helps most" width="95%"/>
</p>

<details>
<summary><b>Additional study &amp; validation figures</b> — T1 Action, T2 Context, T3 Speed, and Unseen-Seed / Edge Validation (click to expand)</summary>
<br/>

![Study 1: Action level — direct 3D poses vs. target-marked sub-goals](assets/fig_action.png)

![Study 2: Pre-coding context and depth accuracy](assets/fig_context.png)

![Study 3: Wait-adjusted control rate — in-loop VLM vs. closed-loop policy code](assets/fig_online.png)

![Generalization to unseen seeds, local edge models, and in-loop sub-goal baselines](assets/fig_supp_validation.png)

</details>

### Where each takeaway maps in the codebase

| Takeaway | Implementation module(s) |
|---|---|
| **T1** Sub-goals over raw poses | `policy` control in every `contract.py`; `vision.get_scene_graph` for 3D-target code |
| **T2** Context & perception first | [`x_harness/harness/context.py`](x_harness/harness/context.py), [`x_harness/tools/`](x_harness/tools/) |
| **T3** Closed-loop code, zero in-loop calls | Offline tier in [`x_harness/harness/runner.py`](x_harness/harness/runner.py) |
| **T4** Code form matched to model strength | [`x_harness/program/forms.py`](x_harness/program/forms.py) (`freeform` + 5 templates) |
| **T5** Capability-aware routing | `recommend_tier` in [`x_harness/harness/runner.py`](x_harness/harness/runner.py); policy-alone evolution start |
| **T6** Gated pre-test evolution | [`x_harness/harness/evolution.py`](x_harness/harness/evolution.py), [`tool_bank.py`](x_harness/tools/tool_bank.py), [`skill_cards.py`](x_harness/tools/skill_cards.py) |
| **T7** Triggered multi-turn rescue | [`x_harness/harness/rescue.py`](x_harness/harness/rescue.py) |

---

## 9. How to extend

Every extension axis follows a small, tested pattern—see [docs/extending.md](docs/extending.md) for full recipes and [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md) for agent playbooks.

| To add... | How | Reference |
|---|---|---|
| **Base policy** | Pass a Python function, an object with `predict(obs, instruction)`, or a server URL | [`examples/02_custom_policy_tool.py`](examples/02_custom_policy_tool.py) |
| **Perception / 3D tool** | Decorate a pure function with `@xh.register_tool`; called via `vision.<name>(...)` | [`examples/02_custom_policy_tool.py`](examples/02_custom_policy_tool.py) |
| **Benchmark / robot** | Copy `x_harness/benchmarks/_template/`, edit 4 files, call `register_benchmark` | [`examples/05_new_benchmark_demo.py`](examples/05_new_benchmark_demo.py) |
| **VLM backend** | `xh.make_vlm(provider, model=...)` — OpenAI, Anthropic, Gemini, Vertex, or local vLLM | [`x_harness/harness/vlm.py`](x_harness/harness/vlm.py) |
| **Code form** | Implement a 3-method interpreter class and register it in `INTERPRETERS` | [`x_harness/program/forms.py`](x_harness/program/forms.py) |
| **Rescue trigger** | Subclass `Watchdog` or pass a `Thresholds` preset for your robot | [`x_harness/harness/rescue.py`](x_harness/harness/rescue.py) |
| **Selection gate** | Configure `SelectionGate(max_regressions=..., ungated=...)` or subclass `decide` | [`x_harness/harness/evolution.py`](x_harness/harness/evolution.py) |

```python
import x_harness as xh

@xh.register_tool(category="geometry")
def nearest_object(objects, xyz):
    "The object of a scene graph nearest to a point [x, y, z]."
    return min(objects, key=lambda o: sum((a - b) ** 2 for a, b in zip(o["xyz"], xyz)))

benchmark = xh.make_benchmark("mock", policy=lambda obs, instruction: [0.0, 0.0, -0.01, 1.0])
```

---

## 10. Limitations

- **External simulator adapters require local verification.** Only `mock` executes end-to-end inside this repository's CPU test suite. For the seven simulator adapters, action contracts, scene graphs, prompt facts, and adapter wiring are covered by tests; run one task with the policy-alone wrapper on your simulator machine before large evaluations.
- **Subset task tables & excluded archive.** Shipped task tables are subsets for most suites, and the full archive of evaluated paper programs and rollout logs is not included—reproducing full Table 2 numbers requires installing the simulators, checkpoints, and running evolution.
- **RoboDojo is a specification.** RoboDojo runs inside its own external evaluation stack; this repository ships its task counts, seed protocol, and action contract only.
- **Real YAM is the client stack only.** No hardware bridge, policy server, checkpoint, recording, or server profile ships. Quantitative tables in the report evaluate policy code on held-out *recordings* replayed offline under perturbations and controls plus live integration checks against unmodified adapted-$\pi_{0.5}$ servers on held-out replays, alongside qualitative live physical Bean Scooping rollouts shown below; this repository holds no physical multi-trial success-rate logs and claims none. Read [docs/benchmarks.md#real-yam](docs/benchmarks.md#real-yam) before enabling `--execute-motion`.
- **Reference modules.** `x_harness/tools/metric_depth.py` and `x_harness/tools/tool_bank.py` are clean standalone reference implementations aligned with the report's methodology and tested on synthetic data, not the exact experiment scripts behind the paper's numbers.
- **Safety boundary.** `ProgramHost` guards against accidental/buggy model code; it is not an OS sandbox.
- **Evolution & Python version.** Evolution requires training episodes (typically 10–40 per task) and a code-capable VLM. The test suite has been run on Python 3.13 (3.10+ declared).

<details>
<summary><b>Real YAM figure from the report</b> (click to expand)</summary>
<br/>

Offline replay of a held-out Two-Bin Object Memory recording (top) and a qualitative live physical Bean Scooping rollout driving adapted-$\pi_{0.5}$ via language sub-goals (bottom):

![Real YAM](assets/fig_real_yam.jpg)

</details>

---

## 11. Citation

```bibtex
@techreport{lai2026xharness,
  title         = {Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents},
  author        = {Lai, Yuxiang and Zhong, Jike and Li, Yu-Jhe and Wang, Lan and Liu, Chengzhi and Tang, Youbao and Li, Ming and Xiao, Xi and Yang, Xiaofeng and Zhao, Liang and Mai, Zheda and Fan, Ruixi},
  year          = {2026},
  type          = {Technical report},
  eprint        = {2611.34778},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.34778}
}
```

Third-party attributions and licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## License and disclaimer

Copyright 2026 Google LLC

All software is licensed under the Apache License, Version 2.0 (Apache 2.0);
you may not use this file except in compliance with the Apache 2.0 license.
You may obtain a copy of the Apache 2.0 license at:
https://www.apache.org/licenses/LICENSE-2.0

All other materials are licensed under the Creative Commons Attribution 4.0
International License (CC-BY). You may obtain a copy of the CC-BY license at:
https://creativecommons.org/licenses/by/4.0/legalcode

Unless required by applicable law or agreed to in writing, all software and
materials distributed here under the Apache 2.0 or CC-BY licenses are
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the licenses for the specific language governing
permissions and limitations under those licenses.

This is not an officially supported Google product.

Eligibility for the [Google Open Source Software Vulnerability Rewards
Program](https://bughunters.google.com/open-source-security) is determined by
the [Google Open Source Software Vulnerability Reward Program
Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).

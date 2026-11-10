<div align="center">

# 🤖 Designing the Policy Harness for Agentic Robots (`X-Harness`)

**Official Open-Source SDK & Multi-Benchmark Suite for Policy-Residual Compilation, 3D Embodied Tools, and Regime-Aware Runtime Routing**

**Yuxiang Lai**<sup>1,2</sup> · **Jike Zhong**<sup>3</sup> · **Yu-Jhe Li**<sup>1</sup> · **Lan Wang**<sup>1</sup> · **Chengzhi Liu**<sup>1,6</sup> · **Youbao Tang**<sup>1</sup><br/>
**Ming Li**<sup>4</sup> · **Xi Xiao**<sup>8</sup> · **Xiaofeng Yang**<sup>2,5</sup> · **Liang Zhao**<sup>2</sup> · **Zheda Mai**<sup>7†</sup> · **Ruixi Fan**<sup>1†</sup>

<sup>1</sup>Google &nbsp;·&nbsp; <sup>2</sup>Emory University &nbsp;·&nbsp; <sup>3</sup>USC &nbsp;·&nbsp; <sup>4</sup>University of Florida &nbsp;·&nbsp; <sup>5</sup>University of Chicago &nbsp;·&nbsp; <sup>6</sup>UC Santa Barbara &nbsp;·&nbsp; <sup>7</sup>Ohio State University &nbsp;·&nbsp; <sup>8</sup>UAB

[![License: Apache 2.0](https://img.shields.io/badge/Code_License-Apache_2.0-blue.svg)](LICENSE)
[![Media: CC-BY 4.0](https://img.shields.io/badge/Media_License-CC--BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-8_Suites_(500K%2B_Rollouts)-00897B.svg)](docs/benchmarks.md)
[![Real-Time Speed](https://img.shields.io/badge/Offline_0--Call-17.8_Hz_%7C_79.2%25_SR-2E7D32.svg)](#-sota-benchmark-leaderboard--rollout-gallery)
[![Full Online SOTA](https://img.shields.io/badge/6--Suite_SOTA-84.8%25_Mean_SR-D84315.svg)](#-sota-benchmark-leaderboard--rollout-gallery)
[![Human Guide](https://img.shields.io/badge/👤_For_Humans-5--Min_Guide-6A1B9A.svg)](docs/HUMAN_GUIDE.md)
[![Agent Spec](https://img.shields.io/badge/🤖_For_Coding_Agents-AGENTS.md-1565C0.svg)](AGENTS.md)

[**🔥 Highlights**](#-news--highlights) &nbsp;•&nbsp;
[**🧭 Human vs. Agent Docs**](#-choose-your-documentation-track) &nbsp;•&nbsp;
[**💡 5 Empirical Laws**](#-five-empirical-laws-of-agentic-robot-harnesses) &nbsp;•&nbsp;
[**📐 X-Harness Architecture**](#️-how-x-harness-works-4-stage-compiler--router) &nbsp;•&nbsp;
[**🏆 SOTA Leaderboard**](#-sota-benchmark-leaderboard--rollout-gallery) &nbsp;•&nbsp;
[**⚡ 60s Quickstart**](#-60-second-quickstart-no-gpu-required) &nbsp;•&nbsp;
[**🧩 15-Line Extension SDK**](#-plug-and-play-6-axis-research-sdk)

</div>

<p align="center">
  <img src="assets/fig1_teaser.png" width="100%" alt="X-Harness Overview: Policy Residual vs Policy Replacement and Six-Benchmark SOTA"/>
</p>
<p align="center">
  <sub><b>Figure 1 — Overview of the Policy-Residual Harness ($\pi(x) = \pi_{\text{VLA}}(x) \oplus \Delta_{\text{Harness}}(x)$).</b> <b>(a)</b> Keeping the pretrained VLA/WAM as the default controller and selectively adding VLM-guided tracking, memory, 3D pre-positioning, and recovery combines smooth contact control with symbolic reasoning. <b>(b)</b> Six-benchmark average test success rate and real-time control speed across X-Harness execution modes—<i>Full Online</i> (<code>84.8%</code>, <code>20 Hz</code> closed-loop subgoals), <i>Selective Online</i> (<code>83.1%</code>, <code>14.3 Hz</code>, <code>~1.4</code> calls/ep), and <i>Offline 0-Call</i> (<code>79.2%</code>, <code>17.8 Hz</code>, <code>18.4s</code>/ep, <code>0</code> VLM calls). <b>(c)</b> Consistent gains across all six manipulation suites.</sub>
</p>

---

## 🧭 Choose Your Documentation Track

This repository is engineered with **two dedicated documentation entrypoints**—one concise visual path for **human researchers** and one machine-dense specification automatically discovered by **AI coding agents**:

| Reader | Entrypoint | What's Inside |
| :--- | :--- | :--- |
| **👤 For Human Researchers** *(PIs, Students, Newcomers)* | **[`docs/HUMAN_GUIDE.md`](docs/HUMAN_GUIDE.md)** | 5-minute visual intuition, 3-command CPU hands-on tour, and a *"Where Do I Plug In My Next Paper?"* decision matrix. |
| **🤖 For AI Coding Agents** *(Gemini CLI, Codex, Cursor, Windsurf, OpenHands)* | **[`AGENTS.md`](AGENTS.md)** & **[`docs/AGENT_REFERENCE.md`](docs/AGENT_REFERENCE.md)** | Auto-loaded repository guardrails (`AGENTS.md`), zero-grep task-to-file table, exact tensor dtypes/units, OpenCV vs. world frames, per-benchmark `contract.py` bounds, RPC wire schemas, and 6 step-by-step playbooks. |

---

## 🔥 News & Highlights

- **[2026/11] 🚀 Official X-Harness SDK (`import x_harness as xh`) Released**:
  - **Training-Free Policy-Residual Compiler & Router**: Wraps frozen VLAs/WAMs across **8 manipulation suites** (`RoboMME`, `LIBERO-PRO`, `ManiSkill3`, `RoboTwin 2.0`, `RoboCasa365`, `RoboDojo`, `SimplerEnv`, `VLABench`) plus a zero-dependency 3D RGB-D CPU simulator (`MockTabletopEnv`).
  - **6 Orthogonal Plug-and-Play Research Axes**: Register custom **Base Policies ($\pi$)**, **3D Embodied Tools ($T$)**, **Policy Structures ($X$: `CoRo`, `TR`, `BT`, `PDDL`, `PDDL-Online`, `ReKep`)**, **Self-Improvement Optimizers ($\mathcal{E}$)**, **Runtime Routers ($\mathcal{G}$)**, and **Simulators ($\mathcal{B}$)** in ~15–30 lines of Python.
  - **Zero-GPU 60-Second Onboarding**: Run Native Policy vs. Compiled $X$ vs. Adaptive Router $\mathcal{G}^*$, HTTP policy serving, and offline evolutionary code synthesis with cross-task skill distillation ($\mathcal{K}_M$) on CPU in `< 5` seconds.

---

## 💡 Five Empirical Laws of Agentic Robot Harnesses

Studying **2,800+ configurations** and **500,000+ rollouts** across 6 primary benchmarks, 5 VLMs, and 5 VLAs/WAMs, we formulate the agentic harness as a **policy residual** $\pi(x) = \pi_{\text{VLA}}(x) \oplus \Delta_{\text{Harness}}(x)$ spanning four design dimensions $\mathcal{H} = (X, T, \mathcal{E}, \mathcal{G})$:

<p align="center">
  <img src="assets/fig2_taxonomy_space.png" width="100%" alt="Four Policy-Residual Harness Dimensions Around Frozen Base Policy"/>
</p>

| Empirical Finding | Key Quantitative Evidence | Design Implication in `X-Harness` |
| :--- | :--- | :--- |
| **Finding 1 — Complementary Physics & Smooth Handoffs** | Closed-loop VLAs beat open-loop 3D tools by **`+40 pp`** on contact-rich skills, while 3D + tracking tools solve occlusion/memory; settling arm velocity at tool$\to$VLA handoffs lifts **RoboTwin 2.0 from `11.9% -> 61.9%`**. | Keep $\pi_{\text{VLA}}$ as the default (`\Delta_{\text{Harness}}=0`) when it succeeds, and enforce **Stage 3 Velocity-Settle Handoff Bridges** (`x_harness/primitives/obb_motion.py`). |
| **Finding 2 — Policy Structure $X$ Scales with VLM Capability** | Priority rules (`TR`) & 3D keypoint constraints (`ReKep`) lift compact/mid-scale VLMs by **`+10.2 pp`**; stateful Python `yield` generators (`CoRo`) reach **`57.5%`** zero-shot with frontier VLMs. | Co-initialize both compact rule/constraint ($p_{\text{lean}}$) and stateful generator ($p_{\text{rich}}$) structures (`x_harness/representations/`). |
| **Finding 3 — Scale-Matched Feedback & Partial Progress ($\mathcal{J}_{\text{dev}}$)** | Ranking validation rollouts by continuous partial progress lifts 4-suite search from **`43.9% -> 81.9%`** (outperforming binary pass/fail filtering at `77.8%`). | Score candidates on $\mathcal{D}_{\text{dev}}$ using the lexicographic progress tuple $\mathcal{J}_{\text{dev}}$ (`x_harness/compiler/progress.py`). |
| **Finding 4 — Real-Time `Offline (0-Call)` vs. `Selective Online`** | Standalone **`Offline (0-Call)`** runs at **`17.8 Hz` (`18.4s`/ep)** (`3.7×` faster than `4.8 Hz` stepwise VLM loops); validation-gated **`Selective Online`** (`~1.4` calls/ep) runs at **`14.3 Hz` (`21.4s`/ep)**. | Compile zero-call policies first and gate online VLM stall recovery strictly on validation reliability (`x_harness/compiler/router.py`). |
| **Finding 5 — Execution-Mode Specialization** | **`Offline`** refinement builds self-contained contact recovery (`+15–45 pp` on screw fastening/pouring), while **`Full Online`** refinement builds collaborative visual routines (`+65–75 pp` on OCR/recipe tasks). | Compile specialized **Offline ($p^*_{\text{off}}$)** and **Full Online ($p^*_{\text{full}}$)** tracks in parallel while sharing verified physical skills via $\mathcal{K}_M$. |

---

## 🛠️ How X-Harness Works: 4-Stage Compiler & Router

Guided by Findings 1–5, **X-Harness** co-adapts the policy residual and execution mode to any `(VLM, Base Policy)` pair using only development validation trials $\mathcal{D}_{\text{dev}}$ (`dev_guard`-enforced zero test-split leakage):

<p align="center">
  <img src="assets/fig4_xharness_arch.png" width="100%" alt="X-Harness Dual-Track Policy-Residual Compilation and Regime-Aware Routing"/>
</p>

1. **Stage 1 — Base-Policy Assessment & Dual Initialization (`x_harness/core/optimizer.py`)**: Evaluates frozen base policy $B$ on $\mathcal{D}_{\text{dev}}$ to select a hybrid VLA+tracking interface (when $\text{SR}_{\text{dev}}(B) > 0$) or 3D-first pre-positioning (when $\text{SR}_{\text{dev}}(B) = 0$), and initializes $\{B, p_{\text{lean}}, p_{\text{rich}}\}$.
2. **Stage 2 — Dual-Track Compilation & Skill Library $\mathcal{K}_M$ (`x_harness/compiler/`, `x_harness/skill_bank/`)**: Refines standalone **Offline ($p^*_{\text{off}}$)** and collaborative **Full Online ($p^*_{\text{full}}$)** candidates over $N=8$ rounds using $\mathcal{J}_{\text{dev}}(p) = (\text{SR}_{\text{dev}}, \text{SR}_{\text{critic}}, S_{\text{stage}}, H_{\text{kin}})$ and distills verified helper skills (`EXPORT_SKILLS`) into $\mathcal{K}_M$.
3. **Stage 3 — Smooth Tool-to-VLA Handoff Bridge (`x_harness/primitives/`)**: Continuously updates observation history $O_t$ during 3D tool motion, applies a `0.5s` zero-velocity settle pause for sharp wrist-camera views, and verifies grasp closure (`commit_gate`).
4. **Stage 4 — Regime-Aware Runtime Router $\mathcal{G}^*$ (`x_harness/compiler/router.py`)**: Deploys untouched Base Policy $B$ ($\Delta_{\text{Harness}}=0$), real-time **Offline (`0-Call`, $p^*_{\text{off}}$)**, stall-triggered **Selective Online ($p^*_{\text{off}} + M$)**, or **Full Online ($p^*_{\text{full}} + M$)** according to validation performance and compute budget.

---

## 🏆 SOTA Benchmark Leaderboard & Rollout Gallery

Without updating any VLA or WAM weights, **X-Harness** achieves an **`84.8%`** six-benchmark average success rate in *Full Online* mode, **`83.1%` at `14.3 Hz` (`~1.4` VLM calls/ep)** in *Selective Online* mode, and **`79.2%` at real-time `17.8 Hz` (`18.4s`/ep)** in zero-call *Offline* mode:

| Method / Execution Mode | Weight-Free | Runtime VLM Calls | Control Rate / Ep. Time | RoboMME *(Memory)* | LIBERO-PRO *(Unseen OOD)* | ManiSkill3 *(3D Contact)* | RoboTwin 2.0 *(Dual-Arm)* | RoboCasa365 *(50 Kitchen)* | RoboDojo *(42 Dual-Arm)* | **6-Suite Mean** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pretrained Base Policy ($\Delta_{\text{Harness}}=0$)** | ✅ | `0` | `18.6 Hz / 27.3s` | `48.2%` | `58.6%` | `70.8%` | `76.9%` | `56.2%` | `23.9%` | `55.8%` |
| **Task-Finetuned VLA / WAM Specialists** | ❌ | `0` | `18.6 Hz` | `88.3%` | `62.3%` | `81.9%` | **`91.8%`** | `64.4%` | `35.0%` | `70.6%` |
| **Prior Multi-Turn Agentic SOTA** | ✅ | `10–100` | `4.8–9.3 Hz` | **`97.1%`** | `94.0%` | `85.7%` | `69.2%` | **`85.6%`** | **`68.9%`** | `83.4%` |
| **Ours: `X-Harness Offline (0-Call)`** | ✅ | **`0`** | **`17.8 Hz / 18.4s`** | `90.4%` | `98.1%` | `87.9%` | `89.0%` | `65.1%` | `44.9%` | **`79.2%`** |
| **Ours: `X-Harness Selective Online`** | ✅ | **`1.4`** | **`14.3 Hz / 21.4s`** | `91.8%` | **`99.4%`** | **`98.3%`** | `90.6%` | `66.9%` | `51.5%` | **`83.1%`** |
| **Ours: `X-Harness Full Online`** | ✅ | `9.1–11.9` | `20 Hz` subgoals | `91.8%` | **`99.4%`** | **`98.3%`** | `90.6%` | `76.9%` | `51.7%` | **`84.8%`** |

- **Zero-Shot Cross-Benchmark Skill Transfer ($\mathcal{K}_M$)**: Compiled skill libraries transfer **zero-shot without re-compilation** to **SimplerEnv** (`57.5% -> 93.3%`, **`+35.8 pp`**) and **VLABench** (`25.5% -> 70.6%`, **`+45.1 pp`**), and lift domain-randomized **RoboTwin 2.0** to **`80.9%`**.

<p align="center">
  <img src="assets/fig6_qualitative_rollouts.png" width="100%" alt="Qualitative Key-Action Progression vs Baseline Failure Modes"/>
</p>
<p align="center">
  <sub><b>Figure 2 — Qualitative Key-Action Progression vs. Baseline Failure Modes.</b> Initial subgoal geometry <b>(left)</b>, physical action stages under X-Harness <b>(middle)</b>, and failure modes of pretrained VLAs and open-loop 3D scripts <b>(right)</b> on <b>(a)</b> RoboDojo <i>SweaterFold</i>, <b>(b)</b> RoboDojo <i>BlockBridge</i>, and <b>(c)</b> RoboCasa365 <i>StoveShutoff</i>.</sub>
</p>

<details>
<summary><b>📈 Click to Expand: Stage-by-Stage Speed & Accuracy Ablations (1,022 Paired Configs), Stress Tests, & Design-Space Scaling</b></summary>
<br/>

### Stage-by-Stage Component & Real-Time Speed Ablation (20,440 Test Episodes / Row)

| Method / X-Harness Stage | Control Rate (`Hz`) | Episode Time (`s`) | Frontier VLM SR (`%`) | 3-VLM Pool Mean SR (`%`) |
| :--- | :---: | :---: | :---: | :---: |
| Stepwise VLM (Query Every Step) | `4.8 Hz` | `68.5s` | `55.1%` | — |
| Pretrained Base VLA ($\Delta_{\text{Harness}} = 0$) | **`18.6 Hz`** | `27.3s` | `51.6%` | `51.6%` |
| + Stage 2–3: `Offline (0-Call, fixed)` | **`17.8 Hz`** | **`18.4s`** | `76.5%` | `73.1%` |
| Ungated Online Replanning | `9.3 Hz` | `42.6s` | `77.2%` | `72.8%` |
| + Stage 4: Router $\mathcal{G}^*$ (`Selective Online`) | `14.3 Hz` | `21.4s` | `76.7%` | `74.1%` |
| + Stage 1–2: Base Check & Progress Scorer $\mathcal{J}_{\text{dev}}$ | `14.3 Hz` | `21.4s` | `80.1%` | `74.8%` |
| **X-Harness (Full Single-Task)** | `14.3 Hz` | `21.4s` | `80.8%` | `76.5%` |
| **X-Harness + Cross-Task Skill Library ($\mathcal{K}_M$)** | `14.3 Hz` | `21.4s` | **`83.8%`** | **`79.0%`** |

### Closed-Loop Deployment Stress-Tests (`S1–S4`)
- **Dynamic `5 cm` Mid-Episode Object Shifts (`S1`)**: Maintains **`92.5%`** success (`88.8%` 3-model mean) via `17.8 Hz` closed-loop tracking.
- **Reward-Free Live Video Critic (`S2`)**: Reaches **`89.4%`** test SR without ground-truth simulator reward signals (`85.3%` promotion agreement).
- **Compilation Break-Even (`S3`)**: Amortizes validation compilation cost in just **`1.0–1.6` test episodes** across `147,536` timed episodes.
- **Safety & Non-Regression (`S4`)**: Improves or preserves base-policy performance on **`96.4%`** of configurations (**`99.97%` crash-free**).

<p align="center">
  <img src="assets/fig_study_knobs.png" width="96%" alt="Policy Structure X, Tool Interface T, Validation Rollout Scaling, and Open-Weight RFT"/>
</p>

</details>

---

## ⚡ 60-Second Quickstart (No GPU Required)

Install in a Python 3.10+ virtual environment and run a closed-loop 3D RGB-D manipulation pipeline on the built-in pinhole tabletop simulator (`MockTabletopEnv`) in under 2 seconds:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -e ".[dev]"

# 1. Compare Native Policy vs. Compiled Policy Structure (X=CoRo + 3D Tools) vs. X-Adaptive Router G*
python3 examples/01_quickstart_pipeline.py

# 2. Plug in a custom BasePolicy, serve it over HTTP, and register a custom 3D perception tool
python3 examples/02_custom_policy_and_tool.py

# 3. Invent a new Policy Structure X & run offline self-improvement (E) + skill distillation (K_M)
python3 examples/03_research_new_x_and_evolve.py

# 4. Inspect simulator status across all 8 benchmarks & run all offline module self-tests
python3 examples/04_run_benchmarks.py --doctor
python3 scripts/run_xharness.py --selftest
```

---

## 🧩 Plug-and-Play 6-Axis Research SDK

Every dimension of $\mathcal{H} = (X, T, \mathcal{E}, \mathcal{G}) + \pi + \mathcal{B}$ is a single-decorator plugin in `import x_harness as xh`:

```python
import numpy as np
import x_harness as xh

@xh.register_policy("my_vla")                        # Axis 1: Base Policy (pi) — VLA, Diffusion, ACT, PyTorch
class MyVLAPolicy(xh.BasePolicy):
    action_dim = 4
    def predict(self, observation, instruction: str) -> np.ndarray:
        return np.array([0.0, 0.0, -0.02, 1.0])

@xh.register_tool(category="perception_3d")          # Axis 2: Embodied Tool (T) — auto-synced to LLM & RPC!
def find_red_object_3d(camera_frame: xh.CameraFrame) -> dict:
    '''Back-project segmented red pixels to world [x, y, z] metres.'''
    return xh.ToolBox().detect_color_blob_3d(camera_frame, (220, 40, 40))

@xh.register_representation("my_skill_graph")        # Axis 3: Policy Structure (X) — compare against CoRo/BT/ReKep
class MySkillGraph(xh.BaseRepresentation):
    paradigm = "Directed Guarded Skill Graph"
```

---

## 🌍 Supported Simulators & Benchmarks

| Benchmark Key | Suite | Robot Embodiment | Physics Engine | Quick Setup / Guide |
| :--- | :--- | :--- | :--- | :--- |
| `mock` | **Built-in 3D Tabletop** | 3-DOF + Gripper | Pure NumPy Pinhole RGB-D | Zero install ([`examples/01_quickstart_pipeline.py`](examples/01_quickstart_pipeline.py)) |
| `maniskill` | **ManiSkill3** | Franka Panda (7-DOF) | SAPIEN 3 (CPU/GPU) | `pip install mani_skill mplib` ([guide](docs/benchmarks.md#1-maniskill3-maniskill)) |
| `libero` | **LIBERO / LIBERO-PRO** | Franka Panda (OSC) | robosuite / MuJoCo | `pip install libero robosuite mujoco` ([guide](docs/benchmarks.md#2-libero--libero-pro-libero)) |
| `robomme` | **RoboMME** (16 Tasks) | Franka Panda | ManiSkill3 / SAPIEN | Episodic memory suite ([guide](docs/benchmarks.md#3-robomme-robomme)) |
| `robocasa` | **RoboCasa365** | PandaOmron Mobile | robosuite / MuJoCo | Kitchen manipulation ([guide](docs/benchmarks.md#4-robocasa-robocasa)) |
| `robotwin` | **RoboTwin 2.0** | Dual-Arm ALOHA-AgileX | SAPIEN + CuRobo/mplib | Bimanual manipulation ([guide](docs/benchmarks.md#5-robotwin-20-robotwin)) |
| `robodojo` | **RoboDojo** | Dual-Arm / Articulated | MuJoCo / RoboDojo | Bimanual & articulated ([guide](docs/benchmarks.md#6-robodojo-robodojo)) |
| `simpler` | **SimplerEnv** | WidowX & Google Robot | SAPIEN / SimplerEnv | Real-to-sim Bridge & Fractal ([guide](docs/benchmarks.md#7-simpler-simpler)) |
| `vlabench` | **VLABench** | Franka Panda (9-D) | dm_control / MuJoCo | Language manipulation ([guide](docs/benchmarks.md#8-vlabench-vlabench)) |

---

## 🗂️ Repository Architecture

```text
x-as-policies/
├── AGENTS.md                       # 🤖 Auto-loaded operating manual for AI coding agents
├── assets/                         # 📊 Paper figures: teaser, taxonomy, 4-stage architecture & rollouts
├── docs/
│   ├── HUMAN_GUIDE.md              # 👤 Door 1: 5-minute visual overview & research decision matrix
│   ├── AGENT_REFERENCE.md          # 🤖 Door 2: Exhaustive APIs, tensor shapes, contracts & playbooks
│   └── {architecture,quickstart,extending,benchmarks}.md  # Focused topic guides
├── examples/                       # ⚡ 4 self-contained CPU-runnable starter templates (01..04)
├── x_harness/                      # 🧩 Primary modular SDK: core/, compiler/, primitives/, representations/, skill_bank/, benchmarks/
├── avo_vla/                        # 🧠 RoboMME working-memory trackers, model-agnostic LLM clients & 3D FM tools
├── scripts/                        # 🖥️ Unified CLI (`run_xharness.py`), 3D FM server & policy server scripts
└── tests/                          # ✅ 680+ offline unit, AST safety, representation & SDK regression tests
```

Configure OpenAI / vLLM (`OPENAI_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), or Gemini (`GEMINI_API_KEY`) via [`.env.example`](.env.example).

---

## 📝 Citing This Work

```bibtex
@article{lai2026xharness,
  title   = {Designing the Policy Harness for Agentic Robots},
  author  = {Lai, Yuxiang and Zhong, Jike and Li, Yu-Jhe and Wang, Lan and Liu, Chengzhi and Tang, Youbao and Li, Ming and Xiao, Xi and Yang, Xiaofeng and Zhao, Liang and Mai, Zheda and Fan, Ruixi},
  year    = {2026}
}
```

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

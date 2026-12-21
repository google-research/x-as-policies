<div align="center">

<img src="assets/x-harness-mark.svg" alt="X-Harness logo" width="88" />

# Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents

<p><sub>Official codebase for <b>X-Harness</b> — a modular policy-harness framework &amp; evaluation suite for robot-use agents.</sub></p>

[![CI](https://github.com/google-research/x-as-policies/actions/workflows/ci.yml/badge.svg)](https://github.com/google-research/x-as-policies/actions/workflows/ci.yml)
&nbsp;
[![Project Page](https://img.shields.io/badge/Project_Page-0F766E?style=for-the-badge&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjEwIi8%2BPGxpbmUgeDE9IjIiIHkxPSIxMiIgeDI9IjIyIiB5Mj0iMTIiLz48cGF0aCBkPSJNMTIgMmExNS4zIDE1LjMgMCAwIDEgNCAxMCAxNS4zIDE1LjMgMCAwIDEtNCAxMCAxNS4zIDE1LjMgMCAwIDEtNC0xMCAxNS4zIDE1LjMgMCAwIDEgNC0xMHoiLz48L3N2Zz4%3D)](https://google-research.github.io/x-as-policies/)
&nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-2611.34778-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.34778)
&nbsp;
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-x--as--policies-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/datasets/yuxianglai117/x-as-policies)
&nbsp;
[![Web Docs](https://img.shields.io/badge/Web_Docs-2563EB?style=for-the-badge&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik00IDE5LjVBMi41IDIuNSAwIDAgMSA2LjUgMTdIMjAiLz48cGF0aCBkPSJNNi41IDJIMjB2MjBINi41QTIuNSAyLjUgMCAwIDEgNCAxOS41di0xNUEyLjUgMi41IDAgMCAxIDYuNSAyeiIvPjwvc3ZnPg%3D%3D)](https://google-research.github.io/x-as-policies/docs/)
&nbsp;
[![License](https://img.shields.io/badge/License-Apache_2.0-475569?style=for-the-badge)](LICENSE)
&nbsp;
[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)

<sub>🚀 [Quickstart](#-quickstart) · 🤗 [Released Logs & Policies](#-2-verify--replay-released-policies-and-logs) · 🧩 [Architecture](#-architecture--program-contract) · 📚 [Documentation](#-documentation) · 🇨🇳 [中文指南](docs/QUICKSTART.zh-CN.md) · 📝 [Citation](#-citation)</sub>

</div>

<p align="center">
  <img src="assets/fig1_overview.png" alt="Overview of the study" width="100%"/>
</p>

<p align="center">
  <b>Study scale:</b> <!-- scale:begin -->
470,000+ rollouts · 4,000+ settings · 8 simulation benchmarks · 267 tasks · 6 cloud VLMs and 2 local ones · 15 VLA / WAM checkpoints
<!-- scale:end -->
</p>

**X-Harness** is the lightweight, modular policy-harness framework studied in our technical report. A vision-language model (VLM) writes compact, auditable **policy code** that orchestrates a robot's base policy (VLA / WAM), perception tools, and 3D motion primitives in closed loop at **16.7–25 Hz** with **zero test-time VLM calls**—lifting frozen base policies up to **+42.8 points** without weight updates, with optional watchdog-triggered Semi-online rescue on faults.

> [!TIP]
> **What's new in `v0.3.0`** ([CHANGELOG.md](CHANGELOG.md)): Zero-dep local Web Monitor (`xharness monitor`), stateless MCP server for Claude Code / Codex / Gemini CLI (`xharness serve-mcp`), multimodal `EvolutionLoop` (Takeaway T2), `x_harness.sft.v1` JSONL trajectory exporter (`--export-sft` & `scripts/export_hf_sft.py`), OpenRouter & local `:8080` VLM cookbook, 10 verified training seeds across all 7 shipped simulators, and `--verify-tables` / `--audit` HF dataset checks.

> [!NOTE]
> **What ships here:** This repository ships the unified harness runtime, 7 simulator adapters, a built-in CPU `mock` suite, a safety-gated Real YAM client, and a RoboDojo protocol specification. Running real benchmarks requires setting up each simulator environment, perception server, and base policy server (see [Full Environment Setup](docs/benchmarks.md#full-environment-setup)); companion evolved policies and rollout logs live on Hugging Face at **[yuxianglai117/x-as-policies](https://huggingface.co/datasets/yuxianglai117/x-as-policies)** ([Released Policies & Rollout Logs](docs/released_artifacts.md) · [Scope & Limitations](docs/results.md#scope-and-limitations)).

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 🚀 Quickstart

### ⚡ 1. Run on CPU in 60 seconds

```bash
# Option A: 1-line install from GitHub + generate & run a starter program on CPU
pip install "git+https://github.com/google-research/x-as-policies.git"
xharness wizard --non-interactive --write-starter starter.py
xharness run --benchmark mock --task pick_cube --program starter.py --seeds 1000 --replay replay.html

# Option B: clone full repo (includes examples, mock reference programs, scripts & tests)
git clone https://github.com/google-research/x-as-policies.git && cd x-as-policies
pip install -e .

# Base policy alone (0 / 10) vs. frozen policy code (10 / 10 + JSON report + HTML replay)
xharness run --program programs/mock/button_unmask_swap/policy_alone.py
xharness run --program programs/mock/button_unmask_swap/reference.py \
  --out run_report.json --replay replay.html
# Adds Semi-online watchdog rescue on top of Offline execution
python examples/01_quickstart.py

# Live local Web Monitor & stateless MCP server for coding agents
xharness monitor . --port 8770       # browse runs, evolution curves & HTML replays
xharness serve-mcp                   # stdio MCP server (or --transport http --port 8780)
```

### 🤗 2. Verify & Replay Released Policies and Logs

Download the companion Hugging Face dataset ([`yuxianglai117/x-as-policies`](https://huggingface.co/datasets/yuxianglai117/x-as-policies)) to verify all rollout logs offline on CPU or dry-run/replay any released policy (full guide in [docs/released_artifacts.md](docs/released_artifacts.md)):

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

### 🛠️ 3. Full Benchmark Environment Setup (Simulators + Servers)

To run real simulation benchmarks, install each simulator in its own isolated conda/venv environment (MuJoCo/robosuite, SAPIEN 2/3, ManiSkill3, and Isaac Sim have distinct pinned dependencies). The 3D perception server and base policy server run as local processes on `127.0.0.1` (localhost) in separate terminals or conda environments—not remote websites—and communicate over HTTP/WebSocket:

```bash
# Terminal 1 (perception env, localhost: Grounding DINO + SAM 2; CoTracker optional)
pip install -e ".[perception]"
python scripts/serve_perception.py --port 8765

# Terminal 2 (isolated simulator env, e.g. libero)
# OpenAI/Anthropic/Gemini/OpenRouter/local VLMs need zero extras; add `vertex` only for Vertex AI
pip install -e ".[ws]"
export XHARNESS_PERCEPTION_URL=http://127.0.0.1:8765
export XHARNESS_POLICY_URL=ws://127.0.0.1:8000  # local VLA / WAM server
xharness doctor libero
```

See **[Full Environment Setup](docs/benchmarks.md#full-environment-setup)** for the 4-step workflow and per-benchmark simulator, checkout, and policy server requirements across all 8 simulation suites.

<details>
<summary>🛠️ Optional extras &amp; running the test suite</summary>

```bash
# Extras: dev (pytest), ws, perception, vertex, yam, artifacts (huggingface_hub + pyarrow)
pip install -e ".[dev]"
pytest -q                      # full CPU regression & release-hygiene suite
xharness doctor                # inspect installed adapters, servers & env
ls examples/                   # 5 runnable CPU examples (01_quickstart..05_*)
```

See [docs/policies_and_tools.md](docs/policies_and_tools.md) for optional extra details (`ws`, `perception`, `vertex`, `yam`, `artifacts`).

</details>

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 🧩 Architecture & Program Contract

<p align="center">
  <img src="assets/fig2_harness.png" alt="The harness architecture" width="95%"/>
</p>

Every policy program—free-form Python or any of the five built-in symbolic forms (`coro`, `rules`, `bt`, `pddl`, `rekep`)—implements one 3-method contract audited by `ProgramHost` ([`x_harness/program/contract.py`](x_harness/program/contract.py)):

```python
class Program:
    def set_task(self, instruction, obs, vision): ...   # episode start
    def get_action(self): ...                           # {"control": ...}
    def update_step(self, outcome, obs, vision): ...    # closed-loop feedback
```

| Pillar | Design in X-Harness |
|---|---|
| ⚡ **Runtime tiers** | **Offline** (frozen code at 16.7–25 Hz, 0 VLM calls), **Semi-online** (triggered multi-turn watchdog rescue on physical faults), and **Full-online** (VLM every step). |
| 🧬 **Pre-test evolution** | 4–8 multimodal gated rounds on training seeds only under a 4-part regression gate (`SelectionGate`), then SHA-pinned and frozen. |
| 🛡️ **Error & split discipline** | `ProgramError` scores as failure (or triggers rescue); `InfrastructureError` halts loudly. Held-out test seeds require `--allow-test` and never expose `diagnostics()`. |

| Tier | Test-time control cadence | Test-time VLM calls | When to pick |
|---|---|---|---|
| **Offline** (`--tier offline`) | **16.7–25 Hz** closed-loop Python on CPU | **0** | Default when training seeds exist and offline SR is high |
| **Semi-online** (`--tier semi_online`) | **16.7–25 Hz** nominal + bounded rescue on fault | **0** nominal · bounded (`<= 24` turns) on fault | Distribution shifts, contact/grasp faults, or residual failure modes |
| **Full-online** (`--tier full_online`) | One VLM round-trip per action | Every action turn | Cold-start tasks with zero training episodes |

### 📂 Repository layout

```text
x-as-policies/
├── x_harness/   # Unified runtime, ProgramHost, forms, tools, policies, 7 sim adapters, mock, Real YAM & RoboDojo spec
├── programs/    # Mock reference programs & FROZEN.json manifests (full evolved archive on HF)
├── scripts/     # CLI wrappers (run_xharness.py, serve_policy.py, serve_perception.py), HF verifier/replay & table renderer
├── examples/    # Five runnable CPU examples (quickstart, evolution, rescue, forms)
├── docs/        # Human guide, benchmark protocols, results, artifacts & agent docs
├── results/     # Machine-readable paper_tables.json backing rendered doc tables
└── tests/       # CPU regression, contract, split-guard, Real YAM & hygiene tests
```

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 📚 Documentation

Browse the searchable **[Web Docs Portal](https://google-research.github.io/x-as-policies/docs/)** (`Ctrl+K` instant search across all guides) or jump directly to any document in this repository:

| Category | Guide | What it covers |
|---|---|---|
| 🎓 **Get Started** | [docs/HUMAN_GUIDE.md](docs/HUMAN_GUIDE.md) · [docs/QUICKSTART.zh-CN.md](docs/QUICKSTART.zh-CN.md) | 15-minute hands-on CPU tutorial, Chinese quickstart, replay, rescue & evolution |
| 📊 **Results** | [docs/results.md](docs/results.md) | Full Table 1 & Table 2 benchmarks, 7 empirical takeaways, figures & scope |
| 🛡️ **Integrity & Speed** | [docs/integrity_and_speed.md](docs/integrity_and_speed.md) | Frozen 16.7–25 Hz tiers, `SplitGuard`, fault isolation & verifiable stats |
| 🧪 **Benchmarks** | [docs/benchmarks.md](docs/benchmarks.md) | 10 benchmark interfaces, canonical seed splits, adapter layout & status |
| 🤗 **Released Artifacts** | [docs/released_artifacts.md](docs/released_artifacts.md) | Offline CPU verification of HF rollout logs, replay CLI & SFT JSONL export |
| 🦙 **Open-Weight VLMs** | [docs/open_models.md](docs/open_models.md) | Local vLLM / SGLang / Ollama (`:8080`) & OpenRouter cookbook (T4/T6/T7) |
| 🔧 **Policies & Tools** | [docs/policies_and_tools.md](docs/policies_and_tools.md) | Base policy transports, cloud/local VLM backends & budgeted perception tools |
| 🔌 **Extend** | [docs/extending.md](docs/extending.md) | Drop-in recipes for policies, tools, simulators, forms, triggers, gates & robot bridges |
| 🤖 **AI Agents** | [AGENTS.md](AGENTS.md) · [CLAUDE.md](CLAUDE.md) · [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md) · [SKILL.md](.agents/skills/xharness-quickstart/SKILL.md) | 11 architectural invariants, exact obs/action schemas, MCP server & agent skill |

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 📝 Citation

```bibtex
@article{lai2026toward,
  title={Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents},
  author={Lai, Yuxiang and Zhong, Jike and Li, Yu-Jhe and Wang, Lan and Liu, Chengzhi and Tang, Youbao and Li, Ming and Xiao, Xi and Chao, Wei-Lun and Psounis, Konstantinos and Yang, Xiaofeng and Zhao, Liang and Mai, Zheda and Fan, Ruixi},
  journal={arXiv preprint arXiv:2611.34778},
  year={2026}
}
```

📎 Third-party attributions and licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 📄 License and disclaimer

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

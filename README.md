<div align="center">

<img src="assets/x-harness-mark.svg" alt="X-Harness logo" width="88" />

# Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents

[![Project Page](https://img.shields.io/badge/Project_Page-0F766E?style=for-the-badge&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjEwIi8%2BPGxpbmUgeDE9IjIiIHkxPSIxMiIgeDI9IjIyIiB5Mj0iMTIiLz48cGF0aCBkPSJNMTIgMmExNS4zIDE1LjMgMCAwIDEgNCAxMCAxNS4zIDE1LjMgMCAwIDEtNCAxMCAxNS4zIDE1LjMgMCAwIDEtNC0xMCAxNS4zIDE1LjMgMCAwIDEgNC0xMHoiLz48L3N2Zz4%3D)](https://google-research.github.io/x-as-policies/)
&nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-2611.34778-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.34778)
&nbsp;
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-yuxianglai117%2Fx--as--policies-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/datasets/yuxianglai117/x-as-policies)

</div>

<p align="center">
  <img src="assets/fig1_overview.png" alt="Overview of the study" width="100%"/>
</p>

<p align="center">
  <b>Study scale:</b> <!-- scale:begin -->
470,000+ rollouts · 4,000+ settings · 8 simulation benchmarks · 267 tasks · 6 cloud VLMs and 2 local ones · 15 VLA / WAM checkpoints
<!-- scale:end -->
</p>

**X-Harness** is the reference implementation of the policy harness studied in our technical report: a vision-language model (VLM) writes compact, auditable **policy code** that orchestrates a robot's base policy (VLA / WAM), perception tools, and 3D motion primitives in closed loop—lifting frozen base policies up to **+42.8 points** without weight updates.

> [!NOTE]
> This repository ships the unified harness, benchmark adapters, CPU `mock` suite, and safety-gated Real YAM client (**core depends on `numpy` only**). Model weights and external simulators are not included; companion evolved policies and rollout logs live on Hugging Face at [yuxianglai117/x-as-policies](https://huggingface.co/datasets/yuxianglai117/x-as-policies)—see [Released Policies & Rollout Logs](docs/released_artifacts.md) and [Scope & Limitations](docs/results.md#scope-and-limitations).

---

## Quickstart (60 seconds · CPU only)

```bash
git clone https://github.com/google-research/x-as-policies.git
cd x-as-policies
pip install -e .                                                             # numpy only, Python 3.10+

xharness wizard                                                              # preflight check + recipe
xharness run --program programs/mock/button_unmask_swap/policy_alone.py      # base policy alone:  0 / 10
xharness run --program programs/mock/button_unmask_swap/reference.py \
  --replay replay.html                                                       # frozen policy code: 10 / 10 + browser replay
python examples/01_quickstart.py                                             # adds Semi-online rescue
```

For optional extras (`dev`, `ws`, `perception`, `vertex`, `yam`) and local tests (`pip install -e ".[dev]" && pytest -q`), run `xharness doctor` or see [docs/policies_and_tools.md](docs/policies_and_tools.md). Five runnable CPU examples live under [`examples/`](examples/). To verify the released rollout logs on CPU or dry-run/replay released evolved policies from [yuxianglai117/x-as-policies](https://huggingface.co/datasets/yuxianglai117/x-as-policies), use [`scripts/verify_released_logs.py`](scripts/verify_released_logs.py) and [`scripts/replay_released_policy.py`](scripts/replay_released_policy.py) ([guide](docs/released_artifacts.md)).

---

## Architecture & Program Contract

<p align="center">
  <img src="assets/fig2_harness.png" alt="The harness architecture" width="95%"/>
</p>

Every policy program—free-form Python or any of the five built-in symbolic forms (`coro`, `rules`, `bt`, `pddl`, `rekep`)—implements one 3-method contract audited by `ProgramHost` ([`x_harness/program/contract.py`](x_harness/program/contract.py)):

```python
class Program:
    def set_task(self, instruction, obs, vision): ...   # called once at episode start
    def get_action(self): ...                           # returns {"control": "policy" | "move" | ...}
    def update_step(self, outcome, obs, vision): ...    # closed-loop feedback (0 in-loop VLM calls)
```

- **Three run-time tiers**: **Offline** (frozen code at 16.7–25 Hz, 0 VLM calls), **Semi-online** (triggered multi-turn watchdog rescue on physical faults), and **Full-online** (VLM every step).
- **Pre-test evolution**: 4–8 rounds on training seeds only under a 4-part regression gate (`SelectionGate`), then SHA-pinned and frozen.
- **Strict error & split discipline**: `ProgramError` scores as failure (or triggers rescue); `InfrastructureError` halts loudly. Held-out test seeds require `--allow-test` and never expose `diagnostics()`.

---

## Documentation

Browse the searchable **[Web Docs Portal](https://google-research.github.io/x-as-policies/docs/)** (`Ctrl+K` search) or jump directly to any guide in this repo:

| Topic | Guide |
|---|---|
| **15-minute hands-on tutorial (CPU)** | [docs/HUMAN_GUIDE.md](docs/HUMAN_GUIDE.md) |
| **Paper results, 7 takeaways & figures** | [docs/results.md](docs/results.md) |
| **10 benchmarks, seeds & status** | [docs/benchmarks.md](docs/benchmarks.md) |
| **Released policies & rollout logs (replay & verify)** | [docs/released_artifacts.md](docs/released_artifacts.md) |
| **Base policies, VLMs & perception tools** | [docs/policies_and_tools.md](docs/policies_and_tools.md) |
| **Extend policies, tools, sims & triggers** | [docs/extending.md](docs/extending.md) |
| **AI coding agents (invariants, playbooks & skill)** | [AGENTS.md](AGENTS.md) · [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md) · [SKILL.md](.agents/skills/xharness-quickstart/SKILL.md) |

---

## Citation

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

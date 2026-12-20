# Paper Results, Seven Takeaways & Scope

All numbers below are generated directly from [`results/paper_tables.json`](../results/paper_tables.json) via `python scripts/render_tables.py --write` (and verified by `tests/test_release_hygiene.py`). To verify the released rollout log archive offline on CPU, run [`scripts/verify_released_logs.py`](../scripts/verify_released_logs.py): `--check-integrity --summary` checks SHA-256 manifests and reconciles total cell/episode counts against `logs/reconciliation.json` (direct Parquet row counts require `pyarrow`; otherwise `Recon match` is reported as `SKIPPED`), while `--verify-tables` recomputes 28 mapped Table 2 cells directly from `logs/cells_summary.json` and reports the 7 unmapped rows whose aggregates live in `logs/study_tables/*.parquet` (see [docs/released_artifacts.md](released_artifacts.md)).

## Results across eight benchmarks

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

*Models*: Flash, Sonnet, and Opus denote Gemini 3.8 Flash, Claude Sonnet 5.5, and Claude Opus 5.5. All 15 base-policy checkpoints are documented as data in [`x_harness/policies/base.py`](../x_harness/policies/base.py); weights are not included.

<details>
<summary><b>Qualitative rollout gallery</b> — RoboDojo &amp; RoboCasa365 (click to expand)</summary>
<br/>

Paired test rollouts comparing the base policy alone against X-Harness Semi-online on RoboDojo (`WALL-OSS-1.0-lite`) and RoboCasa365 (`Awomo-0.5I`):

![Qualitative rollouts on RoboDojo](../assets/fig_qualitative_rd.jpg)

![Qualitative rollouts on RoboCasa365](../assets/fig_qualitative_rc.jpg)

</details>

---

## The seven takeaways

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
  <img src="../assets/fig_where.png" alt="Where a harness helps most" width="95%"/>
</p>

<details>
<summary><b>All controlled study figures</b> — Action, Context, Speed, Forms, Evolution, Runtime &amp; Validation (click to expand)</summary>
<br/>

![Study 1: Action level — direct 3D poses vs. target-marked sub-goals](../assets/fig_action.png)

![Study 2: Pre-coding context and depth accuracy](../assets/fig_context.png)

![Study 3: Wait-adjusted control rate — in-loop VLM vs. closed-loop policy code](../assets/fig_online.png)

![Study 4: Comparison of six policy code forms](../assets/fig_forms.png)

![Study 6: Pre-test evolution curves](../assets/fig_improve.png)

![Study 7: Run-time tiers comparison](../assets/fig_runtime.png)

![Generalization to unseen seeds, local edge models, and in-loop sub-goal baselines](../assets/fig_supp_validation.png)

</details>

### Where each takeaway maps in the codebase

| Takeaway | Implementation module(s) |
|---|---|
| **T1** Sub-goals over raw poses | `policy` control in every `contract.py`; `vision.get_scene_graph` for 3D-target code |
| **T2** Context & perception first | [`x_harness/harness/context.py`](../x_harness/harness/context.py), [`x_harness/tools/`](../x_harness/tools/) |
| **T3** Closed-loop code, zero in-loop calls | Offline tier in [`x_harness/harness/runner.py`](../x_harness/harness/runner.py) |
| **T4** Code form matched to model strength | [`x_harness/program/forms.py`](../x_harness/program/forms.py) (`freeform` + 5 templates) |
| **T5** Capability-aware routing | `recommend_tier` in [`x_harness/harness/runner.py`](../x_harness/harness/runner.py); policy-alone evolution start |
| **T6** Gated pre-test evolution | [`x_harness/harness/evolution.py`](../x_harness/harness/evolution.py), [`tool_bank.py`](../x_harness/tools/tool_bank.py), [`skill_cards.py`](../x_harness/tools/skill_cards.py) |
| **T7** Triggered multi-turn rescue | [`x_harness/harness/rescue.py`](../x_harness/harness/rescue.py) |

---

## Scope and limitations

- **External simulator adapters require local verification.** Only `mock` executes end-to-end inside this repository's CPU test suite. For the seven simulator adapters, action contracts, scene graphs, prompt facts, and adapter wiring are covered by tests; run one task with the policy-alone wrapper on your simulator machine before large evaluations.
- **Full task tables & companion artifact dataset.** Shipped task tables cover all evaluated tasks for LIBERO (40/40), ManiSkill3 (14/14), RoboTwin 2.0 (50/50), RoboCasa365 (50/50), SimplerEnv (6/6), and VLABench (50/49), plus 14/16 gripper tasks for RoboMME. The full archive of evolved programs and rollout logs is distributed in the companion Hugging Face dataset and verified/replayed via [`scripts/verify_released_logs.py`](../scripts/verify_released_logs.py) and [`scripts/replay_released_policy.py`](../scripts/replay_released_policy.py) (see [docs/released_artifacts.md](released_artifacts.md)); reproducing full Table 2 numbers live still requires installing the external simulators and base-policy checkpoints.
- **RoboDojo is a specification.** RoboDojo runs inside its own external evaluation stack; this repository ships its task counts, seed protocol, and action contract only.
- **Real YAM is the client stack only.** No hardware bridge, policy server, checkpoint, recording, or server profile ships. Quantitative tables in the report evaluate policy code on held-out *recordings* replayed offline under perturbations and controls plus live integration checks against unmodified adapted-$\pi_{0.5}$ servers on held-out replays, alongside qualitative live physical Bean Scooping rollouts shown below; this repository holds no physical multi-trial success-rate logs and claims none. Read [docs/benchmarks.md#real-yam](benchmarks.md#real-yam) before enabling `--execute-motion`.
- **Reference modules & unshipped extended study variants.** `x_harness/tools/metric_depth.py` and `x_harness/tools/tool_bank.py` are clean standalone reference implementations aligned with the report's methodology and tested on synthetic data, not the exact experiment scripts behind the paper's numbers. Likewise, extended study runtimes evaluated in parts of the report — specifically `phase_supervised` execution, one-shot takeovers, the multi-turn Python REPL `OnlineAgent`, and the `SkillProgram` pool runtime (whose archival programs remain inspectable on Hugging Face) — are not shipped in this core package; the core runtime implements Offline frozen execution, Semi-online triggered multi-turn rescue (`Rescue`), and Full-online step-by-step control (`run_full_online`) over the single `Program` contract.
- **Safety boundary.** `ProgramHost` guards against accidental/buggy model code; it is not an OS sandbox. Isolate untrusted code in a container.
- **Evolution & Python version.** Evolution requires training episodes (typically 10–40 per task) and a code-capable VLM. CI runs the test suite across Python 3.10–3.13.

<details>
<summary><b>Real YAM figure from the report</b> (click to expand)</summary>
<br/>

Offline replay of a held-out Two-Bin Object Memory recording (top) and a qualitative live physical Bean Scooping rollout driving adapted-$\pi_{0.5}$ via language sub-goals (bottom):

![Real YAM](../assets/fig_real_yam.jpg)

</details>

# Architecture & Paper-to-Code Map

> 👤 **Human Overview**: Start at [`HUMAN_GUIDE.md`](HUMAN_GUIDE.md) for a 5-minute visual tour.
> 🤖 **AI Coding Agents**: Read [`../AGENTS.md`](../AGENTS.md) and [`AGENT_REFERENCE.md`](AGENT_REFERENCE.md) for exact schemas, bounds, and RPC specs.

This guide maps every mathematical component in **X as Policy** ($\mathcal{H} = (X, T, \mathcal{E}, \mathcal{G})$) directly to the source files in this repository so researchers can navigate and modify the codebase immediately.

---

## 1. High-Level Control & Evolution Dataflow

<p align="center">
  <img src="../assets/fig4_xharness_arch.png" width="100%" alt="X-Harness 4-Stage Compiler and Runtime Router Architecture"/>
</p>

```mermaid
flowchart LR
    subgraph Offline["Offline Self-Improvement Loop (E)"]
        LLM["LLM Synthesizer"] -->|"Candidate Code (X)"| SB["AST Safety Verifier<br/>x_harness/compiler"]
        SB -->|"Rollout on Dev Seeds"| PIPE["HarnessPipeline<br/>x_harness/core/pipeline.py"]
        PIPE -->|"Episode Traces"| SC["Partial-Progress Scorer J_dev<br/>x_harness/compiler/progress.py"]
        SC -->|"Promote Winner"| SK["Cross-Task Skill Bank K_M<br/>x_harness/skill_bank/"]
        SK -->|"Reusable Skills"| LLM
    end

    subgraph Runtime["Test-Time Adaptive Execution (G*)"]
        GATE["XAdaptiveRouter<br/>x_harness/core/router.py"] -->|"SR_vla >= SR_c8"| P0["Native Policy (VLA-P0)"]
        GATE -->|"SR_c8 >= tau"| C8["Compiled Structure X (0 LLM calls)"]
        GATE -->|"SR_c8 < tau"| ON["Online VLM Supervisor (C-Online)"]
    end
```

---

## 2. Exact Paper-to-Code Directory Map

| Paper Symbol / Concept | Primary Interface (`x_harness/core/`) | Underlying Engine & Primitives |
| :--- | :--- | :--- |
| **Base Policy ($\pi$)** | `x_harness/core/policy.py` (`BasePolicy`, `@register_policy`, `serve_policy_http`) | `HTTPPolicyClient`, `WebSocketPolicyClient`, `PyTorchPolicyAdapter`, `avo_vla/tools/seeded_policy_server.py` |
| **Embodied Tools ($T$)** | `x_harness/core/tools.py` (`ToolBox`, `@register_tool`) | `x_harness/primitives/active_geometry.py`, `obb_motion.py` (`obb_3d`, `guarded_grasp`), `inhand_geometry.py`, `micro_search.py`, `runtime_ext.py` (`perceive_roi`, `commit_gate`) |
| **Policy Structure ($X$)** | `x_harness/core/representation.py` (`BaseRepresentation`, `@register_representation`) | `x_harness/representations/{coro,tr,bt,pddl,pddl_online,rekep}.py` |
| **Offline Optimizer ($\mathcal{E}$)** | `x_harness/core/optimizer.py` (`BaseOptimizer`, `EvolutionaryHarnessOptimizer`) | `x_harness/compiler/` (`sandbox`, `rules`), `avo_vla/evolution/vary_loop.py` |
| **Progress Scorer ($\mathcal{J}_{\text{dev}}$)** | `PartialProgressScorer` (`x_harness/core/optimizer.py`) | `x_harness/compiler/progress.py` (8-term progress tuple) & `progress_tiebreak.py` |
| **Skill Bank ($\mathcal{K}_M$)** | `SkillDistiller` (`x_harness/core/optimizer.py`) | `x_harness/skill_bank/{base_bank,interactive_bank,skill_bank}.py` |
| **Adaptive Router ($\mathcal{G}^*$)** | `x_harness/core/router.py` (`BaseRouter`, `XAdaptiveRouter`) | `x_harness/compiler/router.py` (`branch`, `route_manifest`) |
| **Benchmarks ($\mathcal{B}$)** | `x_harness/core/benchmarks.py` (`BaseBenchmark`, `MockTabletopEnv`) | `x_harness/benchmarks/{maniskill,libero,robomme,robocasa,robotwin,robodojo,simpler,vlabench}/` |

---

## 3. Relationship Between `x_harness/` and `avo_vla/`

The repository contains two cleanly separated Python packages:

1. **`x_harness/` (Recommended Entrypoint for All New Research)**:
   - General, embodiment-neutral framework supporting all **8 benchmarks** plus the built-in 3D `mock` simulator.
   - Provides clean ABCs, registries, typed dataclasses (`Observation`, `CameraFrame`, `PrimitiveAction`, `StepOutcome`, `CandidateBundle`, `EvalSummary`), AST sandboxing, task-neutral 3D geometry primitives, cross-task skill banking, and the 3-way adaptive router.
   - **If you are adding a new VLA policy, tool, representation $X$, evolutionary algorithm, router, or simulator, build directly on `x_harness`.**

2. **`avo_vla/` (RoboMME Episodic Working-Memory & Paper Ablation Suite)**:
   - Houses the model-agnostic LLM/VLM client transports (`avo_vla/harness/llm_clients.py` supporting OpenAI, Anthropic, Gemini, and Vertex AI), the 3D foundation-model server (`avo_vla/tools/fm_tools.py` for SAM 2 + GroundingDINO + CoTracker3), and the fine-grained RoboMME working-memory tracker ablations reported in the paper:

| Config File (`avo_vla/config/`) | Paper Ablation Role |
| :--- | :--- |
| `policy_pi05_baseline.json` | Frozen native $\pi_{0.5}$ baseline (`VLA-P0`) |
| `policy_symbolic_simple.json` | Ungrounded language subgoal decomposition |
| `policy_symbolic_grounded.json` | 2D grounded `<y, x>` subgoal modulation |
| `policy_symbolic_grounded_e2d.json` | Kinematic guard envelope (`guard_envelope.json`) |
| `policy_symbolic_grounded_e5macro.json` | Embodied macro-primitive action layer |
| `policy_symbolic_grounded_e5wd_fixb.json` | Loop watchdog + 3D scene-graph perception (`TPerc`) |
| `policy_symbolic_grounded_e6full.json` | Full online model-in-the-loop controller (`Track B`) |

---

## 4. Core Execution Contract

Across every benchmark adapter in `x_harness/benchmarks/<bench>/`, an episode exposes a uniform closed-loop protocol:

1. **Observation**: Calibrated RGB (`uint8 HxWx3`) + Depth (`int16` millimetres) + OpenCV pinhole intrinsics `K` and world-to-camera extrinsics `T_w2c`, plus robot end-effector TCP pose and gripper aperture.
2. **Embodied Primitives**:
   - `{"control": "move_ee", "xyz": [x, y, z], ...}` — Guarded motion-planned or Cartesian end-effector reach;
   - `{"control": "gripper", "value": ...}` — Discrete or continuous jaw actuation with grasp verification;
   - `{"control": "call_vla", "steps": k, "instruction": "..."}` — Closed-loop delegation to the frozen Base Policy $\pi$;
   - `{"control": "hold", "steps": k}` — Compliant pose hold;
   - `{"control": "done"}` — Explicit episode termination / supervisor commit gate.
3. **Strict Development / Test Separation**: `x_harness/compiler/rules.py` (`dev_guard`) and `HarnessPipeline.evolve` enforce that candidate synthesis, partial-progress scoring ($\mathcal{J}_{\text{dev}}$), skill distillation ($\mathcal{K}_M$), and router threshold selection ($\mathcal{G}^*$) read **development seeds only**, preventing any test-split leakage.

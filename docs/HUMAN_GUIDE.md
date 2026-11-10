# Human Researcher Guide (5-Minute High-Level Tour)

> 🤖 *Using an AI coding agent (Gemini CLI, Codex, Cursor, Windsurf, OpenHands, etc.)? Point your agent to [`../AGENTS.md`](../AGENTS.md) and [`AGENT_REFERENCE.md`](AGENT_REFERENCE.md) for exhaustive schemas and playbooks.*

This guide is written for **human researchers, PIs, and newcomers** who want to grasp the core design of **X as Policy** in 5 minutes, run a working 3D closed-loop experiment on CPU, and immediately see where to plug in their own research ideas.

---

## 1. Core Intuition in 60 Seconds

Frozen Vision-Language-Action (VLA) models ($\pi$) excel at **short-horizon, reactive visuomotor control**, yet systematically fail when tasks require:
- **Episodic working memory** across visual occlusions (e.g., containers swapping positions after hiding an object);
- **Explicit 3D geometric reasoning** (pinhole depth back-projection, oriented bounding boxes, bimanual handover);
- **Precondition verification & contact recovery** (spiral micro-search, grasp commit gates).

Instead of fine-tuning billion-parameter VLA weights for every failure mode, **X as Policy** wraps frozen $\pi$ inside a modular **Agent Policy Harness** $\mathcal{H} = (X, T, \mathcal{E}, \mathcal{G})$:

<p align="center">
  <img src="../assets/fig1_teaser.png" width="100%" alt="Policy-Residual Harness Overview"/>
</p>

```mermaid
flowchart LR
    OBS["Calibrated RGB-D + Proprio"] --> GATE{"Adaptive Router G*"}
    GATE -->|"Reactive Task<br/>(Native VLA saturates)"| P0["Frozen Base Policy pi<br/>(0 Harness Overhead)"]
    GATE -->|"Structured / Memory Task<br/>(Compiled SR >= tau)"| COMP["Compiled Policy Structure X<br/>+ 3D ToolBox T (0 Test LLM Calls)"]
    GATE -->|"Hard Unsolved Task<br/>(Compiled SR < tau)"| VLM["Online VLM Supervisor<br/>(System-2 Escalation)"]
```

- **$X$ (Executable Policy Structure)**: Stateful code residual (`CoRo`, `TR`, `BT`, `PDDL`, `ReKep`, or your own new representation) orchestrating subgoals and geometric primitives on top of $\pi$.
- **$T$ (Embodied ToolBox)**: Task-neutral 3D perception, geometry, and guarded motion primitives.
- **$\mathcal{E}$ (Offline Self-Improvement)**: Synthesizes and evolves $X$ strictly on **development seeds**, ranking candidates via a reward-free physical progress tuple $\mathcal{J}_{\text{dev}}$ and distilling reusable helpers into a **Skill Bank** $\mathcal{K}_M$.
- **$\mathcal{G}^*$ (Adaptive Router)**: Uses development-split validation rates to pick Native $\pi$, Compiled $X$, or Online VLM per task—guaranteeing zero test-split leakage.

---

## 2. Run 3 Experiments in Under 10 Seconds (No GPU Needed)

After `pip install -e ".[dev]"`, run the three self-contained starter scripts on our built-in 3D pinhole RGB-D tabletop simulator (`MockTabletopEnv`):

```bash
# 1. Watch Native Policy (100% on reactive pick_cube, 0% on occluded button_unmask_swap)
#    vs. Compiled X=CoRo (100% on both) + X-Adaptive Router!
python3 examples/01_quickstart_pipeline.py

# 2. Plug in a custom BasePolicy, serve it over HTTP, and add a custom 3D perception tool
python3 examples/02_custom_policy_and_tool.py

# 3. Invent a new Policy Structure X (`guarded_fsm`) & run offline self-improvement + skill distillation
python3 examples/03_research_new_x_and_evolve.py
```

Ready to run on a real physics simulator? Check what is installed and spin up **ManiSkill3** or **LIBERO**:
```bash
python3 examples/04_run_benchmarks.py --doctor
```
*(Full simulator setup commands: [`quickstart.md`](quickstart.md) and [`benchmarks.md`](benchmarks.md).)*

---

## 3. "Where Do I Plug In My Next Paper?" (Decision Matrix)

Every axis of $\mathcal{H} = (X, T, \mathcal{E}, \mathcal{G}) + \pi + \mathcal{B}$ is an independent 1-decorator plugin in `import x_harness as xh`:

| Your Research Idea | Class / Decorator to Subclass | Starter Template to Copy |
| :--- | :--- | :--- |
| **Evaluate or wrap a new VLA / Diffusion / ACT backbone** | `@xh.register_policy` (`xh.BasePolicy`) | [`examples/02_custom_policy_and_tool.py`](../examples/02_custom_policy_and_tool.py) |
| **Add a new 3D vision / tactile / grasp-planning tool** | `@xh.register_tool` (`xh.ToolBox`) | [`examples/02_custom_policy_and_tool.py`](../examples/02_custom_policy_and_tool.py) |
| **Propose a new Policy Structure $X$** (e.g., LTL, Skill Graph, DSL) | `@xh.register_representation` (`xh.BaseRepresentation`) | [`examples/03_research_new_x_and_evolve.py`](../examples/03_research_new_x_and_evolve.py) |
| **Study MCTS, Evolutionary Search, or RL/GRPO Code Synthesis ($\mathcal{E}$)** | `@xh.register_optimizer` (`xh.BaseOptimizer`) | [`docs/extending.md#axis-4-designing-a-new-self-improvement-algorithm-e`](extending.md) |
| **Design failure-aware or uncertainty-gated System-1/2 routing ($\mathcal{G}$)** | `@xh.register_router` (`xh.BaseRouter`) | [`docs/extending.md#axis-5-customizing-the-runtime-router-g`](extending.md) |
| **Benchmark on a new simulator (IsaacLab, RLBench) or real robot** | `@xh.register_benchmark` (`xh.BaseBenchmark`) | [`docs/extending.md#axis-6-adding-a-new-simulator-or-real-robot-embodiment-b`](extending.md) |

---

## 4. Accelerating Research with Coding Agents

Because this repository ships with root-level [`AGENTS.md`](../AGENTS.md) and [`docs/AGENT_REFERENCE.md`](AGENT_REFERENCE.md), you can delegate boilerplate integration directly to any **AI Coding Agent** (Gemini CLI, Codex, Cursor, Windsurf, OpenHands, etc.) using prompts like:

1. **Plug in a Checkpoint**:
   > *"Read `AGENTS.md` and `docs/AGENT_REFERENCE.md`. Wrap my PyTorch checkpoint at `ckpts/my_vla.pt` as `@xh.register_policy('my_vla')`, expose it via `serve_policy_http`, and add an offline unit test."*
2. **Add a New 3D Tool**:
   > *"Read `AGENTS.md`. Add a `@xh.register_tool(category='perception_3d')` function that fits a 3D plane RANSAC to `CameraFrame.depth_mm` and returns surface normal + centroid in world metres."*
3. **Prototype a New Representation $X$**:
   > *"Follow Playbook C in `docs/AGENT_REFERENCE.md` to implement a hierarchical skill-graph `BaseRepresentation` and benchmark it against `coro` and `bt` on `button_unmask_swap`."*

---

## Further Human Reading
- **[`architecture.md`](architecture.md)** — Visual map from paper equations to directory structure (`x_harness/` vs. `avo_vla/`).
- **[`quickstart.md`](quickstart.md)** — Step-by-step setup for `ManiSkill3`, `LIBERO-PRO`, VLA HTTP servers, and 3D FM servers.
- **[`extending.md`](extending.md)** — Concise 20–40 line code recipes for all 6 research axes.
- **[`benchmarks.md`](benchmarks.md)** — Overview of all 8 supported manipulation suites.

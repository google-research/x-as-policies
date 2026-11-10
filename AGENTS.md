# AGENTS.md — Operating Manual for AI Coding Agents

This repository (**X as Policy**, `x-as-policies`) implements the modular **Agent Policy Harness** $\mathcal{H} = (X, T, \mathcal{E}, \mathcal{G})$ wrapping frozen robot base policies $\pi$ across **1 built-in 3D simulator + 8 physics manipulation benchmarks**.

> **Deep Technical Spec**: Before implementing non-trivial changes, read [`docs/AGENT_REFERENCE.md`](docs/AGENT_REFERENCE.md) for exact dataclass schemas, tensor shapes/dtypes, OpenCV vs. world coordinate conventions, per-benchmark `contract.py` bounds, HTTP/WebSocket/RPC wire protocols, and step-by-step extension playbooks.
> **Human Overview**: Human-facing high-level guides live in [`README.md`](README.md) and [`docs/HUMAN_GUIDE.md`](docs/HUMAN_GUIDE.md).

---

## 1. Two-Package Mental Model

| Package | Role | When to Edit / Extend |
| :--- | :--- | :--- |
| **`x_harness/`** | **Primary embodiment-neutral research SDK** supporting `mock` + all 8 benchmarks (`maniskill`, `libero`, `robomme`, `robocasa`, `robotwin`, `robodojo`, `simpler`, `vlabench`). | **Default target for ALL new policies, tools, representations $X$, optimizers $\mathcal{E}$, routers $\mathcal{G}$, and simulators $\mathcal{B}$.** |
| **`avo_vla/`** | RoboMME 16-task episodic working-memory engine, model-agnostic LLM/VLM clients (`avo_vla/harness/llm_clients.py`), 3D foundation-model client (`avo_vla/tools/fm_tools.py`), and subprocess RPC worker (`avo_vla/evolution/candidate_worker.py`). | Edit only when modifying LLM provider transports, SAM2/GroundingDINO/CoTracker3 servers, or RoboMME-specific paper ablations. |

---

## 2. Zero-Grep Task-to-File Routing Table

Do **not** grep the entire repository blindly. Jump directly to the authoritative file:

| Goal / Extension Axis | Decorator & Base Class | Primary File | Runnable Reference Example |
| :--- | :--- | :--- | :--- |
| **Add a Base Policy ($\pi$)** (VLA, Diffusion, ACT, PyTorch, HTTP, WS) | `@xh.register_policy` / `xh.BasePolicy` | `x_harness/core/policy.py` | `examples/02_custom_policy_and_tool.py` |
| **Serve any `BasePolicy` over HTTP** (`POST /act`, `GET /health`) | `xh.serve_policy_http(...)` | `x_harness/core/policy.py` | `examples/02_custom_policy_and_tool.py` |
| **Add a 2D/3D Embodied Tool ($T$)** | `@xh.register_tool` / `xh.ToolBox` | `x_harness/core/tools.py` | `examples/02_custom_policy_and_tool.py` |
| **Low-level 3D Geometry / OBB / IK / ROI Tools** | `project`, `backproject`, `obb_3d`, `measure_inhand`, `ik_cone_reach`, `micro_search`, `perceive_roi` | `x_harness/primitives/{active_geometry,obb_motion,inhand_geometry,micro_search,runtime_ext}.py` | `scripts/run_xharness.py --selftest` |
| **Add a Policy Structure ($X$)** | `@xh.register_representation` / `xh.BaseRepresentation` | `x_harness/core/representation.py` & `x_harness/representations/` | `examples/03_research_new_x_and_evolve.py` |
| **Add an Offline Optimizer ($\mathcal{E}$)** | `@xh.register_optimizer` / `xh.BaseOptimizer` | `x_harness/core/optimizer.py` | `examples/03_research_new_x_and_evolve.py` |
| **Customize Partial-Progress Scoring ($\mathcal{J}_{\text{dev}}$)** | `PartialProgressScorer` / `tuple_of` | `x_harness/compiler/progress.py` & `progress_tiebreak.py` | `tests/test_xharness_suite.py` |
| **Add a Runtime Router ($\mathcal{G}$)** | `@xh.register_router` / `xh.BaseRouter` | `x_harness/core/router.py` & `x_harness/compiler/router.py` | `examples/01_quickstart_pipeline.py` |
| **Add or Inspect a Simulator ($\mathcal{B}$)** | `@xh.register_benchmark` / `xh.BaseBenchmark` | `x_harness/core/benchmarks.py` & `x_harness/benchmarks/<name>/` | `examples/04_run_benchmarks.py` |
| **Configure LLM / VLM Providers** (OpenAI, Anthropic, Gemini, Vertex) | `make_model_client(...)` | `avo_vla/harness/llm_clients.py` | `.env.example` |

---

## 3. Non-Negotiable Architectural Invariants & Guardrails

1. **Candidate AST Safety Rules (`x_harness/compiler/` `sandbox` module)**:
   - Synthesized `Program` code (`CandidateBundle.program_source`) is statically checked by `static_problems(source)` before execution.
   - **Allowed imports inside candidate `Program` code**: Python standard library modules + `numpy` **ONLY**.
   - **Forbidden inside candidate `Program` code**: `subprocess`, `socket`, `threading`, `_thread`, `multiprocessing`, `concurrent`, `signal`, `asyncio`, `ctypes`, relative imports (`from . import ...`), bare `except:`, and `except BaseException:` / `KeyboardInterrupt` / `SystemExit` (must catch `Exception` so `SIGALRM` wall-clock timeouts cannot be swallowed).
2. **Strict Development vs. Test Split Isolation (`dev_guard`)**:
   - Offline evolution (`HarnessPipeline.evolve`, `x_harness/compiler/rules.py`, `avo_vla/evolution/vary_loop.py`), partial-progress scoring (`J_dev`), skill distillation (`K_M`), and router calibration (`G*`) **MUST ONLY read development seeds** (e.g., `1000..1004` / `1000..1005` on real benchmarks, `100..103` in `mock` demos).
   - Never pass held-out test seed trajectories (`0..19`) or paths containing `test` into offline synthesis or selection functions; `dev_guard` raises `Refused` on test-split paths.
3. **Zero Heavy Imports at Module Top-Level**:
   - Importing `x_harness`, `x_harness.core.*`, `x_harness.benchmarks.<bench>.tasks`, or `x_harness.benchmarks.<bench>.contract` **must work in a CPU-only environment with only `numpy` installed**.
   - Keep simulator SDK imports (`mani_skill`, `libero`, `robosuite`, `mujoco`, `sapien`, `simpler_env`, `dm_control`, `torch`) lazy inside methods or `env.py` runtime entrypoints.
4. **3D Units & Camera Convention**:
   - **World coordinates (`xyz`, `tcp_xyz`)**: Always **metres (`float64`)**, right-handed with `+z` up (see per-benchmark origin in `docs/AGENT_REFERENCE.md` Section 3).
   - **Depth maps (`CameraFrame.depth_mm`)**: Always **millimetres (`int16` or `uint16`)**, where `0` = invalid/missing depth (`depth_m = depth_mm.astype(np.float64) / 1000.0`).
   - **Camera extrinsics (`T_w2c`)**: World-to-camera rigid transform `(4, 4)` or `(3, 4)` in **OpenCV pinhole convention** (`+x` right, `+y` down, `+z` forward into scene).
5. **Subprocess RPC Allowlist (`avo_vla/evolution/candidate_worker.py`)**:
   - Functions decorated with `@xh.register_tool` are automatically exported to isolated child workers via `XHARNESS_EXTRA_TOOLS`. Never pass `object`-dtype NumPy arrays across `CandidateProcess` RPC.

---

## 4. Mandatory Verification Commands

After **any** code or documentation modification, run these commands from the repository root and confirm **0 errors / 0 failures**:

```bash
# 1. Run all module self-tests (compiler, 3D geometry, OBB, in-hand pose, micro-search, skill bank & mock pipeline)
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/run_xharness.py --selftest

# 2. Run fast core SDK, extensibility, benchmark-import & example integration tests (~5s)
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q tests/test_research_extensibility.py tests/test_xharness_suite.py

# 3. Run all 4 starter scripts end-to-end
PYTHONDONTWRITEBYTECODE=1 python3 -B examples/01_quickstart_pipeline.py
PYTHONDONTWRITEBYTECODE=1 python3 -B examples/02_custom_policy_and_tool.py
PYTHONDONTWRITEBYTECODE=1 python3 -B examples/03_research_new_x_and_evolve.py
PYTHONDONTWRITEBYTECODE=1 python3 -B examples/04_run_benchmarks.py --doctor

# 4. Full regression suite (680+ tests) when modifying avo_vla/ or shared primitives
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q
```

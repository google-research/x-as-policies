# X-Harness Exhaustive Technical Reference (For AI Coding Agents)

> **Audience**: AI Coding Agents (Gemini CLI, OpenAI Codex, Cursor, Windsurf, OpenHands, etc.) and engineers implementing low-level integrations.
> **Companion File**: Read [`../AGENTS.md`](../AGENTS.md) first for high-priority guardrails and verification commands. For a concise human overview, see [`HUMAN_GUIDE.md`](HUMAN_GUIDE.md).

---

## 1. Complete Module & Public Symbol Inventory

### 1.1 `x_harness/core/` (Unified 6-Axis Research SDK — Re-exported at `import x_harness as xh`)

| Module | Public Classes, Registries & Functions |
| :--- | :--- |
| `x_harness/core/types.py` | `Registry[T]`, `CameraFrame`, `Observation`, `PrimitiveAction`, `StepOutcome`, `EpisodeRecord`, `CandidateBundle`, `EvalSummary`, `RoutingDecision` |
| `x_harness/core/policy.py` | `POLICY_REGISTRY` (`callable`, `pytorch`, `http`, `websocket`, `mock_reaching`), `BasePolicy`, `CallablePolicy`, `PyTorchPolicyAdapter`, `HTTPPolicyClient`, `WebSocketPolicyClient`, `MockReachingPolicy`, `register_policy(name, **meta)`, `make_policy(spec, **kw)`, `list_policies()`, `serve_policy_http(policy, *, host='127.0.0.1', port=8000, background=False)` |
| `x_harness/core/tools.py` | `ToolSpec`, `ToolBox`, `register_tool(name=None, *, category='general', description=None)`, `get_registered_tools(category=None) -> dict[str, ToolSpec]`, `get_registered_tool_names() -> frozenset[str]`, built-in tools: `project_world_to_pixel`, `backproject_pixel_to_3d`, `detect_color_blob_3d`, `estimate_table_height_z` |
| `x_harness/core/representation.py` | `REPRESENTATION_REGISTRY` (`coro`, `tr`, `bt`, `pddl`, `pddl_online`, `rekep`), `AGENT_REGISTRY` (`native_policy`, `compiled_program`, `online_vlm`), `BaseAgent`, `NativePolicyAgent`, `CompiledProgramAgent`, `OnlineVLMAgent`, `BaseRepresentation`, `register_representation`, `make_representation`, `list_representations`, `register_agent`, `make_agent`, `list_agents` |
| `x_harness/core/optimizer.py` | `OPTIMIZER_REGISTRY` (`evolutionary`), `SandboxVerifier`, `PartialProgressScorer`, `SkillDistiller`, `BaseOptimizer`, `EvolutionaryHarnessOptimizer`, `register_optimizer`, `make_optimizer`, `list_optimizers` |
| `x_harness/core/router.py` | `ROUTER_REGISTRY` (`x_adaptive`, `fixed`), `BaseRouter`, `XAdaptiveRouter(tau=0.90)`, `FixedModeRouter(mode='C(8)')`, `register_router`, `make_router`, `list_routers` |
| `x_harness/core/benchmarks.py` | `BENCHMARK_REGISTRY` (`mock`, `maniskill`, `libero`, `robomme`, `robocasa`, `robotwin`, `robodojo`, `simpler`, `vlabench`), `BenchmarkSpec`, `BaseBenchmark`, `MockTabletopEnv`, `MockTabletopBenchmark`, `ExternalSimulatorBenchmark`, `REAL_BENCHMARK_SPECS`, `register_benchmark`, `make_benchmark`, `list_benchmarks`, `get_benchmark_spec`, `check_benchmark_env` |
| `x_harness/core/pipeline.py` | `HarnessPipeline(benchmark='mock', policy='mock_reaching', representation='coro', toolbox=None, optimizer='evolutionary', router='x_adaptive')`, `run_episodes(...)` |

### 1.2 `x_harness/compiler/`, `primitives/`, `representations/`, `skill_bank/`

| Subpackage & File | Key Functions / Classes & Role |
| :--- | :--- |
| `x_harness/compiler/` (`sandbox` module) | `ProgramError`, `PROGRAM_CALL_TIMEOUT_S = 60.0`, `PROGRAM_SECONDS_PER_EPISODE = 900.0`, `static_problems(source) -> list[str]`, `call_program(fn, *args, timeout_s=60.0)`, `load_program(path) -> Program`, `structure_findings(source)` |
| `x_harness/compiler/progress.py` | `tuple_of(report, episodes, meta_map, bench) -> (tuple8, detail_dict)`, `gt_progress`, `grasp_lift`, `moves`, `stages` |
| `x_harness/compiler/progress_tiebreak.py` | `episode_progress`, `record_progress`, `check_dev_records`, `paired_sign`, `u11` (proprioceptive hold/lift/transport/release tie-breaker) |
| `x_harness/compiler/rules.py` | `dev_guard(path)` (blocks test-split reads), `has_v73_gates(src)`, `s2_route_v73`, `tournament_v73`, `s2_promote_v73`, `s2_select_v73` |
| `x_harness/compiler/router.py` | `TAU = 0.90`, `ARMS = ('VLA-P0', 'C(8)', 'C-Online')`, `branch(sr_vla, sr_c8, tau=0.90) -> str`, `route_manifest(cells, tau=0.90)` |
| `x_harness/primitives/active_geometry.py` | `project(cam, xyz) -> (u, v, z_m)`, `backproject(cam, (u, v), z_m) -> ndarray(3,)`, `pixel_ray`, `triangulate_rays`, `triangulate_views`, `look_at`, `SpiralInsert`, `arc_waypoints` |
| `x_harness/primitives/obb_motion.py` | `obb_3d(pts_xyz)`, `triangulate_3d`, `choose_arm`, `guarded_move_chain` (auto midline arm retraction/handover), `guarded_grasp`, `install(geo_mod, runtime_mod)` |
| `x_harness/primitives/inhand_geometry.py` | `measure_inhand(...)` (point-cloud segmentation of grasped object relative to gripper fingers, tip & axis estimation), `pose7_to_T`, `T_mul`, `T_inv` |
| `x_harness/primitives/micro_search.py` | `ik_cone_reach` (orientation-cone IK fallback), `micro_search` (guarded spiral contact search), `CommitGate`, `BudgetArbiter`, `RegionCache` |
| `x_harness/primitives/runtime_ext.py` | `perceive_roi` (cropped visual VLM verification), `commit_gate`, `finish_or_yield` (supervisor handoff), `set_supervised` |
| `x_harness/primitives/turn_recovery.py` | `install(...)` (malformed tool-call compaction & bounded 1-step hold recovery) |
| `x_harness/representations/*.py` | Standalone interpreters defining `class Program`: `coro.py`, `tr.py`, `bt.py` (`Sequence`, `Fallback`), `pddl.py`, `pddl_online.py`, `rekep.py`, `prelude.py`, `bundle.py` |
| `x_harness/skill_bank/*.py` | `base_bank.py` (`extract(src)` reading `EXPORT_SKILLS = {"fn_name": "doc"}`), `interactive_bank.py` (`tools_problems`, `validate_tools`), `skill_bank.py` (`embed73`, isolated `-I -B --validate-tools` subprocess verifier) |

### 1.3 `avo_vla/` & `scripts/`

| Path | Role & Key Symbols |
| :--- | :--- |
| `avo_vla/harness/llm_clients.py` | Model-agnostic GenAI shim: `OpenAIClient`, `AnthropicClient`, `make_model_client(model_name, provider, timeout=120)` supporting `openai` (`OPENAI_API_KEY`, `OPENAI_BASE_URL`), `anthropic` (`ANTHROPIC_API_KEY`), `gemini` (`GEMINI_API_KEY`), and `vertex` (`GOOGLE_CLOUD_PROJECT`). |
| `avo_vla/evolution/candidate_worker.py` | `CandidateProcess(entry, vision=None, task_name='', policy_seed=7)` — isolated subprocess with `RLIMIT_AS=3GB`, `sys.addaudithook` I/O lockdown, JSON-RPC over pipes, and dynamic `_allowed_vision_tools()`. |
| `avo_vla/tools/fm_tools.py` & `perc3d.py` | `FMVision` client (`detect`, `track`) + 3D scene-graph builder (`get_scene_graph`, `analyze_demo_video`). |
| `scripts/run_xharness.py` | Unified CLI (`--selftest`, `list [--json]`, `benchmarks [--json]`, `run`, `evolve`, `serve-policy`, `route`). Installed as console script `xharness`. |
| `scripts/serve_fm_tools.py` | HTTP server hosting SAM 2 + GroundingDINO + CoTracker3 (`POST /detect`, `POST /track`, `GET /health`). |
| `scripts/serve_harness_policy.py` | OpenPI WebSocket policy server wrapper (`ROBOMME_POLICY_ROOT`). |

---

## 2. Canonical Dataclass Schemas, Tensor Shapes & Units

### 2.1 `CameraFrame` (`x_harness.core.types.CameraFrame`)
```python
@dataclass
class CameraFrame:
    rgb: np.ndarray            # shape (H, W, 3), dtype uint8, RGB channel order [0..255]
    depth_mm: np.ndarray | None = None  # shape (H, W), dtype int16 or uint16, MILLIMETRES (0 = invalid!)
    intrinsics_K: np.ndarray   # shape (3, 3), dtype float64: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    extrinsics_w2c: np.ndarray # shape (4, 4) or (3, 4), dtype float64: p_cam = R_w2c @ p_world + t_w2c
    convention: str = "opencv" # Camera axes: +x right, +y down, +z forward (optical axis)
```
- **Critical unit conversion**: `active_geometry.project(cam_dict, xyz_m)` and `backproject(cam_dict, (u, v), depth_m)` take **`depth_m` in metres**, whereas `CameraFrame.depth_mm` is stored in **integer millimetres** (`depth_m = frame.depth_mm.astype(np.float64) / 1000.0`).

### 2.2 `Observation` (`x_harness.core.types.Observation`)
```python
@dataclass
class Observation:
    step: int                            # 0-indexed environment step count
    instruction: str                     # Natural-language task goal
    tcp_xyz: np.ndarray                  # shape (3,), dtype float64, world metres [x, y, z]
    gripper_open: float = 1.0            # Normalized aperture in [0.0 (closed), 1.0 (open)]
    proprio: np.ndarray                  # shape (D,), dtype float64 (e.g. [x, y, z, grip, holding, ...])
    cameras: dict[str, CameraFrame]      # Keyed by camera name (e.g. "front", "base_camera", "agentview")
    remaining_steps: int = 100
    extra: dict[str, Any]                # Benchmark metadata ("seed", "task", optional hints)
```
- Inside `CompiledProgramAgent`, `Program.start(task_goal, obs_dict)` and `Program.act(obs_dict)` receive `obs.to_dict()` augmented with `obs_dict["toolbox"] = ToolBox` and `obs_dict["last_outcome"] = dict | None`.

### 2.3 `PrimitiveAction` & `StepOutcome`
- **High-level `x_harness.core` controls** (accepted by `MockTabletopEnv` AND normalized by `ExternalSimulatorBenchmark`):
  - `{"control": "move_ee", "xyz": [x, y, z], ...}` — Cartesian end-effector target in world metres;
  - `{"control": "gripper", "value": 0.0 | 1.0}` (in `MockTabletopEnv`: `> 0.5` open, `<= 0.5` closed; in real simulator `contract.py`: `value` in `[-1.0, +1.0]` where `+1` is open and `-1` is closed; if `"open"` in `[0, 1]` is passed to `ExternalSimulatorBenchmark`, it maps `>= 0.5 -> +1.0`, `< 0.5 -> -1.0`);
  - `{"control": "call_vla", "steps": int, "instruction": str}` — Delegate `steps` steps to frozen `BasePolicy` $\pi$;
  - `{"control": "hold", "steps": int}` — Maintain current pose for `steps` steps;
  - `{"control": "done"}` — Terminate episode cleanly.
- **`StepOutcome` fields**: `status: str` (`"reached"`, `"unreachable"`, `"done"`, `"ok"`), `success: bool`, `reward: float`, `tcp_xyz: list[float]`, `grasp_verified: bool`, `steps_used: int`, `info: dict[str, Any]`.

### 2.4 `EpisodeRecord`, `CandidateBundle`, `EvalSummary` & `RoutingDecision`
- **`EpisodeRecord.to_progress_dict()`** (consumed by `x_harness.compiler.progress.tuple_of`):
  ```python
  {
      "episode_id": 0,
      "seed": 100,
      "status": "ok",
      "success": True,
      "steps": 14,
      "score": 1.0,
      "trace": [{"step": 0, "action": {"control": "move_ee", "note": "grasp"}, "report": {...}}, ...],
      "gt": {"timeline": [{"objects": {"cube": {"xyz": [0.1, 0.0, 0.02]}, "goal": {"xyz": [0.2, 0.0, 0.0]}}}, ...]},
  }
  ```
- **`CandidateBundle`**: `name: str`, `representation: str`, `program_source: str`, `tools_source: str = ""`, `model: str = "local"`, `metadata: dict[str, Any]`, property `program_sha256 -> str`.
- **`EvalSummary`**: `benchmark: str`, `task: str`, `mode: str`, `episodes: int`, `successes: int`, `success_rate: float`, `progress_tuple: tuple[float, ...]`, `records: list[EpisodeRecord]`.
- **`RoutingDecision`**: `cell_id: str`, `selected_mode: str` (`"VLA-P0"` | `"C(8)"` | `"C-Online"`), `sr_dev_policy: float | None`, `sr_dev_compiled: float`, `tau: float`, `rationale: str`.

---

## 3. Per-Benchmark `contract.py` Schemas, Coordinate Frames & Seed Splits

All 8 external simulator packages under `x_harness/benchmarks/<bench>/` expose `tasks.py`, `contract.py` (`validate_action`), `perception.py`, `primitives.py`, and `env.py` (`make_env`, `Episode`).

### 3.1 Exact Bounds, Controls & Seed Splits Table

| Benchmark Key | Embodiment Key(s) in `CONTROLS` | Low-Level `Episode.step` Controls | `XYZ_BOUNDS` `(x_min..max, y_min..max, z_min..max)` (metres) | World Frame Origin & Axes | `DEV_SEEDS` / `TEST_SEEDS` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `mock` | `cartesian_3dof` | `move_ee`, `gripper`, `call_vla`, `hold`, `done` | `x,y in [-0.45, 0.45]`, `z in [-0.02, 0.55]` | Table centre `(0,0,0)`, `+x` right, `+y` fwd, `+z` up | Dev `100..103`, Test `0..5` |
| `maniskill` | `panda`, `panda_wristcam`, `panda_stick` | `move`, `pick`, `place`, `push`, `gripper`, `hold`, `done` (`panda_stick`: `move`, `push`, `hold`, `done`) | `((-0.60, 0.50), (-0.50, 0.50), (-0.05, 0.60))` | SAPIEN scene world frame (`+z` up; arm base in `Episode.meta()["base_xyz"]`) | Dev `1000..1004` (5), Test `0..19` (20) |
| `libero` | `panda` | `move`, `pick`, `place`, `push`, `gripper`, `hold`, `policy`, `done` | `((-0.10, 0.95), (-0.60, 0.60), (-0.10, 0.90))` | `robot0_base` (`robot0_link0`), `+x` fwd over table, `+y` left, `+z` up | Dev `1000..1004` (inits `30..34`), Test `0..19` (inits `10..29`) |
| `robomme` | `panda_wristcam` | `move`, `pick`, `place`, `push`, `gripper`, `hold`, `policy`, `done` | `((-0.60, 0.50), (-0.50, 0.50), (-0.05, 0.60))` | ManiSkill3 tabletop world frame (`+z` up) | Dev `1000..1004` (5), Test `0..19` (20) |
| `robocasa` | `panda_omron` | `move`, `pick`, `place`, `push`, `gripper`, `hold`, `policy`, `done` | `((-0.40, 1.30), (-1.10, 1.10), (0.00, 2.00))` | Mobile base / kitchen world frame (`+z` up) | Dev `1000..1004` (5), Test `0..19` (20) |
| `robotwin` | `aloha_agilex` (**bimanual**) | `move`, `pick`, `place`, `push`, `gripper`, **`move_both`**, `hold`, `policy`, `done` | `((-0.75, 0.75), (-0.55, 0.45), (0.60, 1.30))` | Floor at table centreline; table top `z=0.74` (`0.64` in `place_dual_shoes`); `+x` right, `+y` fwd, `+z` up | Dev `1000..1004` (5), Test `0..19` (20) |
| `robodojo` | bimanual / articulated | `X3` / `R3C` arms & `pddl_online` / `coro` adapters | Config-driven per task YAML in `benchmarks/robodojo/` | MuJoCo tabletop world frame (`+z` up) | Dev / Test splits in `benchmarks/robodojo/` |
| `simpler` | `widowx`, `widowx_sink_camera_setup`, `google_robot_static` | `move`, `pick`, `place`, `push`, `gripper`, `hold`, `policy`, `done` | **`bridge`**: `((0.05, 0.55), (-0.35, 0.35), (-0.15, 0.35))`<br/>**`google`**: `((0.25, 0.95), (-0.45, 0.45), (0.45, 1.25))` | Robot base frame (`FAMILY_BOUNDS` in `simpler/contract.py`) | Dev `1000..1005` (6), Test `0..19` (20) |
| `vlabench` | `franka` | `move`, `pick`, `place`, `push`, `gripper`, `hold`, `policy`, `done` | `((-0.70, 0.70), (-0.60, 0.50), (0.70, 1.50))` | World frame; Franka `link0` at `(0, -0.40, 0.78)` facing `+y` | Dev `1000..1005` (6), Test `0..19` (20) |

### 3.2 Dual-Arm (`robotwin`) & Low-Level Action Field Details
- **Single-arm `contract.py` action dicts** (`maniskill`, `libero`, `robomme`, `robocasa`, `simpler`, `vlabench`):
  ```python
  {"control": "move", "xyz": [x, y, z], "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0, "gripper": 1.0}
  {"control": "pick", "xyz": [x, y, z], "yaw_deg": 0.0}
  {"control": "place", "xyz": [x, y, z]}
  {"control": "push", "xyz": [x0, y0, z0], "xyz_end": [x1, y1, z1]}
  {"control": "gripper", "value": -1.0}  # g in [-1.0, +1.0]: +1.0 open, -1.0 closed
  {"control": "hold", "steps": 10}       # steps in [1, 100]
  {"control": "policy", "instruction": "subgoal text", "steps": 20}  # steps in [1, 300], len <= 200
  {"control": "done"}
  ```
- **Dual-arm `robotwin/contract.py` additions**:
  - `move`, `pick`, `place`, `push`, and `gripper` **require `"arm": "left" | "right"`**.
  - Simultaneous bimanual motion uses `"move_both"`:
    ```python
    {"control": "move_both", "left": {"xyz": [-0.15, 0.10, 0.85]}, "right": {"xyz": [0.15, 0.10, 0.85]}}
    ```
  - `hold`, `policy`, and `done` omit `"arm"` (whole-robot controls).
- **Alias Normalization in `ExternalSimulatorBenchmark.step_primitive`**:
  - Automatically translates `"move_ee" -> "move"`, `"call_vla" -> "policy"`, and `"gripper"` `{"open": p} -> {"value": 1.0 if p >= 0.5 else -1.0}` so high-level `x_harness.core` agents interoperate seamlessly with low-level `Episode` runners.

---

## 4. Network & Subprocess Wire Protocols

### 4.1 HTTP Policy Server (`serve_policy_http` / `HTTPPolicyClient` / `vla_server.py`)
- **`GET /health`** -> `200 OK`:
  ```json
  {"status": "ok", "policy": "my_vla", "action_dim": 7}
  ```
- **`POST /reset`**:
  - Request: `{"seed": 0}` -> Response: `{"status": "reset"}`
- **`POST /act`**:
  - Request JSON:
    ```json
    {
      "images": {"front": "<base64-encoded PNG RGB>", "wrist": "<base64-encoded PNG RGB>"},
      "state": [0.12, -0.04, 0.25, 1.0, 0.0, 0.0, 0.0],
      "task": "pick up the red cube"
    }
    ```
  - Response JSON:
    ```json
    {"actions": [[0.01, -0.01, -0.02, 0.0, 0.0, 0.0, -1.0]]}
    ```
  - Shape of `"actions"`: either `(action_dim,)` or action chunk `(chunk_size, action_dim)`.
  - Environment variable: `XHARNESS_POLICY_URL="http://127.0.0.1:8000"` (legacy fallback `E8_VLA_URL` is also supported).

### 4.2 WebSocket Policy Server (`WebSocketPolicyClient` / `PolicyTransport` / `serve_harness_policy.py`)
- Binary msgpack-numpy protocol compatible with OpenPI (`ws://host:port`):
  - Client sends msgpack dict `{**obs_dict, "prompt": instruction}` -> Server returns msgpack dict `{"actions": np.ndarray}` of shape `(chunk_size, action_dim)` or `(action_dim,)`.

### 4.3 3D Foundation Model Server (`scripts/serve_fm_tools.py` / `avo_vla/tools/fm_tools.py:FMVision`)
- Payloads are JSON-serialized via `candidate_worker.encode` / `decode` (`uint8 (H, W, 3)` images; **note**: `FMVision` pixel coordinates are **`(row, col)`**, whereas `active_geometry.project`/`backproject` take **`(u, v) = (col, row)`**):
  - `POST /health`: `{}` -> server model configuration dict.
  - `POST /detect`: `{"image": ndarray(H,W,3), "text": str | list[str], "threshold": float}` -> `{"result": [{"box": [r0, c0, r1, c1], "score": float, "label": str, "centroid": [row, col], "area": int, "mask_box": [...]}, ...]}`.
  - `POST /track`: `{"frames": list[ndarray(H,W,3)], "points": [[frame_idx, row, col], ...]}` -> `{"result": {"rc": float32(T,N,2), "visible": bool(T,N)}}`.
  - Composite 3D helpers on `FMVision`: `get_scene_graph(image, depth, K, T_w2c, queries)` -> `{"objects", "relations", "free_place_xyz"}`; `analyze_demo_video(demo_rgb, ...)` -> `{"events", "waypoints", "n_frames"}`.

### 4.4 Candidate Subprocess JSON-RPC (`avo_vla/evolution/candidate_worker.py`)
- Parent spawns `[sys.executable, "-u", "-m", "avo_vla.evolution.candidate_worker", entry_path, task_name, str(policy_seed)]` with `XHARNESS_EXTRA_TOOLS` populated from `_allowed_vision_tools()`.
- Stdin/stdout protocol (1 line-delimited JSON object per message):
  - Parent -> Child call: `{"method": "set_task" | "get_action" | "update_step" | "get_context_summary", "args": [...], "kwargs": {...}}`
  - NumPy array encoding: `{"__array__": "<base64 raw bytes>", "dtype": "uint8", "shape": [256, 256, 3]}` (`object` dtype is rejected).
  - Child -> Parent vision callback: `{"vision": "<tool_name>", "args": [...], "kwargs": {...}}` -> Parent replies `{"result": ...}` or `{"error": "..."}`.
  - Child -> Parent method completion: `{"result": ...}` or `{"error": "<traceback>"}`.

---

## 5. Compiler Scoring, Skill Bank & Adaptive Router Details

1. **8-Component Partial-Progress Tuple (`x_harness/compiler/progress.py:tuple_of`)**:
   - Ranks offline candidates lexicographically on development rollouts **without dense simulator reward shaping**:
     `(successes, gt_progress, grasp_lift, close_approach, fsm_stages, valid_move_ratio, -program_errors, -mean_steps)`.
2. **Cross-Task Skill Distillation (`x_harness/skill_bank/base_bank.py:extract`)**:
   - Any top-level pure helper function `def helper_name(...):` in a promoted candidate whose module defines:
     ```python
     EXPORT_SKILLS = {"helper_name": "One-line description of reusable geometric/control helper."}
     ```
     is AST-extracted, syntax/import-validated in an isolated `-I -B` subprocess (`skill_bank.py`), and injected into subsequent synthesis prompts (`SkillDistiller.format_library_prompt()`).
3. **3-Way Development Validation Gate (`x_harness/compiler/router.py:branch`)**:
   - Given `sr_dev_policy` ($\text{SR}_{\text{dev}}(\pi)$) and `sr_dev_compiled` ($\text{SR}_{\text{dev}}(X)$) with default threshold `TAU = 0.90`:
     - If `sr_dev_policy is not None and sr_dev_policy >= sr_dev_compiled`: select **`"VLA-P0"`** (Native Policy; zero harness overhead).
     - Else if `sr_dev_compiled >= tau`: select **`"C(8)"`** (Compiled Policy Structure $X$; zero test-time LLM calls).
     - Else: select **`"C-Online"`** (Escalate to System-2 online VLM supervision).

---

## 6. Agent Implementation Playbooks

### Playbook A: Plug In a Custom Base Policy ($\pi$)
1. Subclass `xh.BasePolicy` and decorate with `@xh.register_policy("<name>")`.
2. Set `name`, `action_dim`, `chunk_size`, and implement `reset(self, seed: int = 0) -> None` and `predict(self, observation: xh.Observation | dict, instruction: str) -> np.ndarray` returning `float64` array of shape `(action_dim,)` or `(chunk_size, action_dim)`.
3. Keep heavy ML framework imports (`import torch`, `import transformers`) **inside `__init__`**, not at module top-level if placing inside `x_harness/`.
4. Test locally with `xh.HarnessPipeline(benchmark="mock", policy="<name>")` and HTTP roundtrip via `xh.serve_policy_http("<name>", port=0, background=True)`.

### Playbook B: Add a New Embodied Tool ($T$)
1. Write a pure/stateless function with explicit type annotations and a crisp 1-line first docstring sentence.
2. Decorate with `@xh.register_tool(category="<category>")`.
3. Verify:
   - `"<fn_name>" in xh.ToolBox().names()`
   - `"<fn_name>" in xh.ToolBox().describe_for_prompt()`
   - `"<fn_name>" in candidate_worker._allowed_vision_tools()`
4. Ensure depth inputs convert `depth_mm / 1000.0` before calling `active_geometry.backproject`.

### Playbook C: Invent a New Policy Structure ($X$)
1. Subclass `xh.BaseRepresentation` and decorate with `@xh.register_representation("<rep_name>")`.
2. Override:
   - `verify_static(self, source: str) -> list[str]`: **Always call `problems = super().verify_static(source)` first** so AST safety rules remain enforced, then append structural AST checks.
   - `synthesis_prompt(self, task_goal: str, toolbox_docs: str) -> str`: Provide exact grammar/skeleton instructions for the LLM synthesizer.
   - `compile(self, source: str, *, toolbox: xh.ToolBox | None = None) -> xh.BaseAgent`: Either reuse `super().compile(...)` (when candidates compile to `class Program` with `start`/`act`) or parse custom DSL text into a custom `BaseAgent` subclass.
3. Verify end-to-end with `pipe = xh.HarnessPipeline(representation="<rep_name>")` and `pipe.evolve(...)` on `dev_seeds=[100, 101, 102, 103]`.

### Playbook D: Add a New Offline Optimizer ($\mathcal{E}$) or Router ($\mathcal{G}$)
- **Optimizer**: Subclass `xh.BaseOptimizer`, decorate with `@xh.register_optimizer("<opt_name>")`, implement `optimize(...) -> tuple[CandidateBundle, EvalSummary, dict]`. Always validate every candidate via `self.verifier.verify(code, representation)` before calling `evaluate_fn(bundle)`, rank using `(summary.successes, summary.progress_tuple)`, and call `self.distiller.distill(bundle)` on promoted winners.
- **Router**: Subclass `xh.BaseRouter`, decorate with `@xh.register_router("<router_name>")`, implement `select_mode(self, cell_id, *, sr_dev_policy, sr_dev_compiled) -> xh.RoutingDecision` using **development-split metrics only**.

### Playbook E: Add a New Simulator or Real-Robot Rig ($\mathcal{B}$)
1. Subclass `xh.BaseBenchmark` and decorate with `@xh.register_benchmark("<bench_name>")`.
2. Define class attribute `spec = xh.BenchmarkSpec(...)` listing `required_packages` (checked lazily via `importlib.util.find_spec` by `check_benchmark_env` without importing GPU libraries!).
3. Implement:
   - `list_tasks(self) -> list[str]`
   - `reset(self, task: str, seed: int = 0) -> tuple[str, xh.Observation]` (populating `CameraFrame` with `uint8` RGB, `int16` `depth_mm`, OpenCV `K` & `T_w2c`)
   - `step_primitive(self, action: xh.PrimitiveAction | dict, policy: xh.BasePolicy | None = None) -> tuple[xh.Observation, xh.StepOutcome, bool]`
   - Optional `get_gt_snapshot(self) -> dict` (development-only object pose dict `{"objects": {"name": {"xyz": [x, y, z]}}}` for `J_dev` scoring).
4. Run `python3 examples/04_run_benchmarks.py --doctor` and `pytest -q tests/test_research_extensibility.py`.

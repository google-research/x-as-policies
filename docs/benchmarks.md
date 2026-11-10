# Multi-Benchmark Setup & Coordinate-Frame Reference

> 👤 **Human Overview**: High-level setup guide for all 8 manipulation benchmarks (`maniskill` .. `vlabench`).
> 🤖 **AI Coding Agents**: Exact `XYZ_BOUNDS`, `CONTROLS`, `DEV_SEEDS` / `TEST_SEEDS`, and bimanual schemas live in [`AGENT_REFERENCE.md`](AGENT_REFERENCE.md) Section 3.

X-Harness provides unified task tables, calibrated RGB-D camera adapters, and validated action contracts under `x_harness/benchmarks/` for **8 established manipulation suites** (plus the built-in zero-dependency `mock` tabletop simulator).

Run the **Environment Doctor** at any time to check which simulators are active in your current Python environment:

```bash
python3 examples/04_run_benchmarks.py --doctor
```

---

## Global Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `XHARNESS_POLICY_URL` | *(unset)* | URL of the running VLA policy server (`http://host:port` or `ws://host:port`). Also accepts legacy alias `E8_VLA_URL`. |
| `LIBERO_COND` | `"std"` | LIBERO-PRO evaluation split (`"std"`, `"swap"`, or `"task"`). Also accepts `LB_COND`. |
| `ROBOTWIN_ROOT` | `./third_party/RoboTwin` | Path to upstream RoboTwin 2.0 checkout containing assets and `configs/`. |
| `VLABENCH_ROOT` | *(auto-detected from `VLABench` pkg)* | Path to VLABench root containing `configs/evaluation/tracks/`. |
| `ROBOMME_POLICY_ROOT` | `./robomme_policy_learning` | Optional path to upstream RoboMME policy learning repo when serving checkpoints. |

---

## 1. ManiSkill3 (`maniskill`)

- **Adapter Package**: `x_harness/benchmarks/maniskill/`
- **Install**:
  ```bash
  pip install mani_skill mplib
  ```
- **Robot & Control**: Franka Emika Panda (7-DOF arm + parallel jaw gripper) planned via `mplib` (`move_ee`, `gripper`, `call_vla`, `hold`, `done`).
- **World Frame & Cameras**: Metres, `+z` up, robot base frame aligned with `Episode.meta()["base_xyz"]`; OpenCV pinhole `K` and `T_w2c` on `base_camera` and `hand_camera`.
- **Canonical Tasks**: `StackCube-v1`, `PegInsertionSide-v1`, `PlugCharger-v1`, `PushCube-v1`, `PullCubeTool-v1`.

---

## 2. LIBERO / LIBERO-PRO (`libero`)

- **Adapter Package**: `x_harness/benchmarks/libero/`
- **Install**:
  ```bash
  pip install libero robosuite mujoco
  export LIBERO_COND="std"   # "std" | "swap" (perturbed object positions) | "task" (modified goal BDDL)
  ```
- **Robot & Control**: Franka Panda (`OSC_POSE` 7-D action), 10 settling steps on reset, suite horizons `520` (`libero_10`), `220` (`libero_spatial`), `300` (`libero_goal`).
- **Seeds**: `DEV_SEEDS = (1000..1004)` (mapped to init states `30..34`), `TEST_SEEDS = (0..19)` (mapped to init states `10..29`).
- **Canonical Tasks**: `libero_10_t1`, `libero_10_t2`, `libero_10_t4`, `libero_10_t7`, `libero_spatial_t3`, `libero_spatial_t8`, `libero_goal_t3`, `libero_goal_t8`.

---

## 3. RoboMME (`robomme`)

- **Adapter Package**: `x_harness/benchmarks/robomme/` (and episodic working-memory ablation engine in `avo_vla/`)
- **Install**: Install upstream `robomme` + `mani_skill` packages.
- **Focus**: 16 long-horizon tabletop tasks specifically testing **episodic working memory** across visual occlusions, container swaps, counting, and temporal order.
- **Canonical Tasks**: `BinFill`, `PickXtimes`, `SwingXtimes`, `StopCube`, `VideoUnmask`, `VideoUnmaskSwap`, `ButtonUnmask`, `ButtonUnmaskSwap`, `PickHighlight`, `VideoRepick`, `VideoPlaceButton`, `VideoPlaceOrder`, `MoveCube`, `InsertPeg`, `PatternLock`, `RouteStick`.

---

## 4. RoboCasa (`robocasa`)

- **Adapter Package**: `x_harness/benchmarks/robocasa/` (includes standalone HTTP server wrapper `vla_server.py`)
- **Install**:
  ```bash
  pip install robocasa robosuite mujoco
  python -m robocasa.scripts.download_kitchen_assets
  ```
- **Robot & Cameras**: PandaOmron mobile manipulator across procedural kitchen scenes; `robot0_agentview_left`, `robot0_agentview_right`, and `robot0_eye_in_hand` with calibrated depth.

---

## 5. RoboTwin 2.0 (`robotwin`)

- **Adapter Package**: `x_harness/benchmarks/robotwin/` (includes `vla_server.py`)
- **Install**: Clone upstream RoboTwin 2.0 and point `ROBOTWIN_ROOT`:
  ```bash
  export ROBOTWIN_ROOT="/path/to/RoboTwin"
  ```
- **Robot & Control**: Dual-arm ALOHA-AgileX (14-DOF bimanual). Supports `choose_arm`, `guarded_move_chain` with automatic midline arm handover/retraction (`x_harness/primitives/obb_motion.py`), and `inhand_geometry`.

---

## 6. RoboDojo (`robodojo`)

- **Adapter Package**: `x_harness/benchmarks/robodojo/`
- **Robot & Focus**: Bimanual & articulated manipulation with full support for `ik_cone_reach`, `micro_search`, `measure_inhand`, `perceive_roi`, and `X-Adaptive` 3-way routing (`VLA-P0`, `C(8)`, `C-Online`).

---

## 7. SIMPLER (`simpler`)

- **Adapter Package**: `x_harness/benchmarks/simpler/`
- **Install**: Install `simpler_env` + `sapien`.
- **Embodiments**:
  - **BridgeData V2 (`interp_bridge`)**: WidowX 250S tabletop tasks (`widowx_carrot_on_plate`, `widowx_put_eggplant_in_basket`, `widowx_spoon_on_towel`, `widowx_stack_cube`);
  - **Google Robot (`interp_google`)**: Everyday Robot Fractal real-to-sim tasks (`google_robot_pick_coke_can`, `google_robot_move_near`, `google_robot_open_drawer`).

---

## 8. VLABench (`vlabench`)

- **Adapter Package**: `x_harness/benchmarks/vlabench/`
- **Install**:
  ```bash
  # Install VLABench + dm_control + mujoco, then optionally set VLABENCH_ROOT
  export VLABENCH_ROOT="/path/to/VLABench"
  ```
- **Robot & Cameras**: Franka Panda (link0 at `(0, -0.40, 0.78)` facing `+y`, 9-D joint actuators at 10 Hz); `front` (scene camera 2) and `hand` (wrist camera 3) at `256x256` RGB + `int16` depth (mm) with OpenCV `K` & `T_w2c`.

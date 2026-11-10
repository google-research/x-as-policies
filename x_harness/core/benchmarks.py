# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Axis 6 — Unified Benchmark Registry, Environment Doctor, and Built-in 3D Tabletop Simulator (B).

Provides:
  1. ``MockTabletopEnv`` (``benchmark="mock"``): A zero-dependency, pure-NumPy 3D RGB-D
     pinhole-rendered tabletop simulator with 3 canonical tasks (``pick_cube``,
     ``push_to_goal``, and ``button_unmask_swap``) so newcomers can run the full
     3D perception + Policy Structure X + Residual VLA + Self-Improvement pipeline
     in < 2 seconds on any laptop CPU!
  2. Unified metadata, task discovery, and dependency diagnostics (``check_benchmark_env``)
     for all 8 real robotics benchmarks: ManiSkill3, LIBERO-PRO, RoboMME, RoboCasa,
     RoboTwin 2.0, RoboDojo, SIMPLER, and VLABench.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import importlib.util
import os
from typing import Any, Callable

import numpy as np

from x_harness.core.policy import BasePolicy, make_policy
from x_harness.core.types import CameraFrame, Observation, PrimitiveAction, Registry, StepOutcome

BENCHMARK_REGISTRY: Registry[type["BaseBenchmark"]] = Registry("benchmark")


@dataclass(frozen=True)
class BenchmarkSpec:
    """Self-documenting specification for a robotics simulator / benchmark."""

    name: str
    display_name: str
    embodiment: str
    simulator_engine: str
    cameras: tuple[str, ...]
    required_packages: tuple[str, ...]
    install_hint: str
    env_vars: tuple[str, ...]
    example_tasks: tuple[str, ...]
    adapter_module: str
    notes: str = ""


def register_benchmark(
    name: str, **metadata: Any
) -> Callable[[type["BaseBenchmark"]], type["BaseBenchmark"]]:
    """Decorator registering a :class:`BaseBenchmark` adapter."""
    return BENCHMARK_REGISTRY.register(name, **metadata)


class BaseBenchmark(ABC):
    """Minimal interface for plugging any simulator or real-robot rig into X-Harness."""

    spec: BenchmarkSpec

    @abstractmethod
    def list_tasks(self) -> list[str]:
        """Return available task identifiers in this benchmark."""

    @abstractmethod
    def reset(self, task: str, seed: int = 0) -> tuple[ str, Observation]:
        """Reset episode for ``(task, seed)`` and return ``(instruction, initial_observation)``."""

    @abstractmethod
    def step_primitive(
        self, action: PrimitiveAction | dict[str, Any], policy: BasePolicy | None = None
    ) -> tuple[Observation, StepOutcome, bool]:
        """Execute one high-level or policy-delegated primitive and return ``(obs, outcome, done)``."""

    def get_gt_snapshot(self) -> dict[str, Any]:
        """Optional development-only ground-truth object pose snapshot for ``J_dev`` progress scoring."""
        return {}


# ---------------------------------------------------------------------------
# Built-in Zero-Dependency 3D RGB-D Tabletop Simulator (`benchmark="mock"`)
# ---------------------------------------------------------------------------


class MockTabletopEnv:
    """Pure-NumPy 3D tabletop robotics environment with calibrated pinhole RGB-D rendering.

    World frame: origin at table centre ``(0, 0, 0)``, ``+x`` right, ``+y`` forward, ``+z`` up (metres).
    Tasks:
      - ``"pick_cube"``: Grasp the red cube (RGB ``[220, 40, 40]``) and place it on the green goal pad ``[40, 195, 70]``.
      - ``"push_to_goal"``: Push the blue block (RGB ``[45, 95, 225]``) onto the green goal pad.
      - ``"button_unmask_swap"``: **Occlusion & working-memory task!** At ``step == 0``, the red target
        cube is briefly visible before two opaque yellow covers (``[230, 195, 45]``) mask both slots and
        swap their 3D positions. A memoryless policy guesses ~50% or misses, whereas a stateful Policy
        Structure ``X`` using 3D tools tracks the swap and achieves 100% success!
    """

    TASKS = ("pick_cube", "push_to_goal", "button_unmask_swap")

    def __init__(self, image_size: int = 96, max_steps: int = 24) -> None:
        self.image_size = image_size
        self.max_steps = max_steps
        fx = fy = float(image_size) * 1.15
        cx = cy = float(image_size) / 2.0
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Overhead tilted camera looking at (0, 0, 0) from (0, -0.42, 0.58)
        eye = np.array([0.0, -0.42, 0.58], dtype=np.float64)
        forward = -eye / np.linalg.norm(eye)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        down = np.cross(forward, right)
        R_w2c = np.stack([right, down, forward], axis=0)
        t_w2c = -R_w2c @ eye
        self.T_w2c = np.eye(4, dtype=np.float64)
        self.T_w2c[:3, :3] = R_w2c
        self.T_w2c[:3, 3] = t_w2c

        self.task = "pick_cube"
        self.seed = 0
        self.step_count = 0
        self.tcp_xyz = np.array([0.0, -0.05, 0.18], dtype=np.float64)
        self.gripper_open = 1.0
        self.holding_cube = False
        self.cube_xyz = np.array([-0.10, 0.04, 0.02], dtype=np.float64)
        self.goal_xyz = np.array([0.11, 0.05, 0.005], dtype=np.float64)
        self.cover_a_xyz = np.array([-0.10, 0.04, 0.03], dtype=np.float64)
        self.cover_b_xyz = np.array([0.10, -0.04, 0.03], dtype=np.float64)
        self.swapped = False
        self.instruction = ""

    def reset(self, task: str = "pick_cube", seed: int = 0) -> tuple[str, Observation]:
        if task not in self.TASKS:
            raise ValueError(f"Unknown MockTabletopEnv task {task!r}; choose from {self.TASKS}")
        rng = np.random.default_rng(seed)
        self.task = task
        self.seed = seed
        self.step_count = 0
        self.tcp_xyz = np.array([0.0, -0.06, 0.18], dtype=np.float64)
        self.gripper_open = 1.0
        self.holding_cube = False
        self.swapped = False

        side = -1.0 if (seed % 2 == 0) else 1.0
        jitter = rng.uniform(-0.02, 0.02, size=2)
        self.cube_xyz = np.array([side * 0.10 + jitter[0], 0.03 + jitter[1], 0.02], dtype=np.float64)
        self.goal_xyz = np.array([-side * 0.11, -0.02, 0.005], dtype=np.float64)
        self.cover_a_xyz = np.array([self.cube_xyz[0], self.cube_xyz[1], 0.03], dtype=np.float64)
        self.cover_b_xyz = np.array([-self.cube_xyz[0], -self.cube_xyz[1], 0.03], dtype=np.float64)

        instructions = {
            "pick_cube": "Pick up the red cube and place it onto the green goal pad.",
            "push_to_goal": "Push the blue block onto the green goal pad.",
            "button_unmask_swap": "Observe the red target cube at step 0, track its cover across the swap, and lift the cover hiding the cube.",
        }
        self.instruction = instructions[task]
        return self.instruction, self._make_obs()

    def _render_rgbd(self) -> CameraFrame:
        H = W = self.image_size
        rgb = np.full((H, W, 3), (205, 208, 214), dtype=np.uint8)
        # Ray-plane intersection with table z = 0 for accurate pinhole depth_mm!
        R = self.T_w2c[:3, :3]
        t = self.T_w2c[:3, 3]
        R_c2w = R.T
        cam_origin_w = -R_c2w @ t

        us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        dirs_c = np.stack([(us - self.K[0, 2]) / self.K[0, 0], (vs - self.K[1, 2]) / self.K[1, 1], np.ones_like(us)], axis=-1)
        dirs_w = dirs_c @ R_c2w.T
        t_hit = -cam_origin_w[2] / np.where(np.abs(dirs_w[..., 2]) < 1e-6, -1e-6, dirs_w[..., 2])
        depth_m = np.where(t_hit > 0, t_hit, 0.0)

        def _paint_sphere(center_w: np.ndarray, radius_m: float, color: tuple[int, int, int]) -> None:
            p_c = R @ center_w + t
            if p_c[2] <= 0.05:
                return
            u_c = self.K[0, 0] * (p_c[0] / p_c[2]) + self.K[0, 2]
            v_c = self.K[1, 1] * (p_c[1] / p_c[2]) + self.K[1, 2]
            r_px = max(3.0, self.K[0, 0] * radius_m / p_c[2])
            mask = (us - u_c) ** 2 + (vs - v_c) ** 2 <= r_px**2
            rgb[mask] = color
            depth_m[mask] = p_c[2]

        if self.task in ("pick_cube", "push_to_goal"):
            _paint_sphere(self.goal_xyz, 0.028, (40, 195, 70))
            obj_color = (220, 40, 40) if self.task == "pick_cube" else (45, 95, 225)
            _paint_sphere(self.cube_xyz, 0.022, obj_color)
        else:
            # Step 0: red target cube is visible; Step >= 1: opaque yellow covers hide both slots & swap!
            if self.step_count == 0:
                _paint_sphere(self.cube_xyz, 0.022, (220, 40, 40))
                _paint_sphere(self.cover_b_xyz, 0.026, (140, 145, 155))
            else:
                _paint_sphere(self.cover_a_xyz, 0.028, (230, 195, 45))
                _paint_sphere(self.cover_b_xyz, 0.028, (230, 195, 45))

        depth_mm = np.clip(np.round(depth_m * 1000.0), 0, 32000).astype(np.int16)
        return CameraFrame(rgb=rgb, depth_mm=depth_mm, intrinsics_K=self.K.copy(), extrinsics_w2c=self.T_w2c.copy())

    def _make_obs(self) -> Observation:
        cam = self._render_rgbd()
        # Reactive hint: only reveals what is CURRENTLY unoccluded in the RGB frame!
        hint_xyz: list[float] | None = None
        if self.task in ("pick_cube", "push_to_goal"):
            hint_xyz = (self.goal_xyz if self.holding_cube else self.cube_xyz).tolist()
        elif self.step_count == 0:
            hint_xyz = self.cube_xyz.tolist()
        else:
            # Memoryless policy sees two identical yellow covers and picks the distraction cover_b!
            hint_xyz = self.cover_b_xyz.tolist()

        proprio = np.concatenate([self.tcp_xyz, [self.gripper_open, float(self.holding_cube), 0.0, 0.0]])
        return Observation(
            step=self.step_count,
            instruction=self.instruction,
            tcp_xyz=self.tcp_xyz.copy(),
            gripper_open=self.gripper_open,
            proprio=proprio,
            cameras={"front": cam},
            remaining_steps=max(0, self.max_steps - self.step_count),
            extra={"seed": self.seed, "task": self.task, "policy_hint_xyz": hint_xyz, "swapped": self.swapped},
        )

    def _trigger_swap_if_needed(self) -> None:
        if self.task == "button_unmask_swap" and self.step_count == 1 and not self.swapped:
            # Swap the physical positions of cover_a (with the hidden red cube!) and cover_b!
            old_a = self.cover_a_xyz.copy()
            self.cover_a_xyz = self.cover_b_xyz.copy()
            self.cover_b_xyz = old_a
            self.cube_xyz = np.array([self.cover_a_xyz[0], self.cover_a_xyz[1], 0.02], dtype=np.float64)
            self.swapped = True

    def _check_success(self) -> bool:
        if self.task == "pick_cube":
            xy_dist = float(np.linalg.norm(self.cube_xyz[:2] - self.goal_xyz[:2]))
            return xy_dist < 0.035 and not self.holding_cube and self.cube_xyz[2] <= 0.035
        if self.task == "push_to_goal":
            return float(np.linalg.norm(self.cube_xyz[:2] - self.goal_xyz[:2])) < 0.04
        # button_unmask_swap: TCP grasps/lifts the true cover_a hiding the swapped cube!
        return (
            self.step_count >= 1
            and float(np.linalg.norm(self.tcp_xyz[:2] - self.cover_a_xyz[:2])) < 0.04
            and self.gripper_open < 0.5
        )

    def get_gt_snapshot(self) -> dict[str, Any]:
        target = self.cover_a_xyz if self.task == "button_unmask_swap" else self.goal_xyz
        return {
            "objects": {
                "cube": {"xyz": [round(float(x), 4) for x in self.cube_xyz]},
                "goal": {"xyz": [round(float(x), 4) for x in target]},
            }
        }

    def step_primitive(
        self, action: PrimitiveAction | dict[str, Any], policy: BasePolicy | None = None
    ) -> tuple[Observation, StepOutcome, bool]:
        act = PrimitiveAction.from_any(action)
        steps_used = 1
        status = "reached"

        if act.control == "move_ee":
            xyz = np.asarray(act.params["xyz"], dtype=np.float64).reshape(3)
            if np.any(np.abs(xyz[:2]) > 0.45) or xyz[2] < -0.02 or xyz[2] > 0.55:
                status = "unreachable"
            else:
                prev_xy = self.tcp_xyz[:2].copy()
                self.tcp_xyz = xyz.copy()
                if self.holding_cube:
                    self.cube_xyz = self.tcp_xyz.copy()
                elif self.task == "push_to_goal" and self.tcp_xyz[2] < 0.045:
                    if np.linalg.norm(prev_xy - self.cube_xyz[:2]) < 0.06:
                        self.cube_xyz[:2] = self.tcp_xyz[:2].copy()
            self.step_count += 1
            self._trigger_swap_if_needed()

        elif act.control == "gripper":
            val = float(act.params.get("value", act.params.get("open", 1.0)))
            self.gripper_open = 1.0 if val > 0.5 else 0.0
            if self.gripper_open < 0.5:
                if np.linalg.norm(self.tcp_xyz - self.cube_xyz) < 0.045:
                    self.holding_cube = True
            else:
                if self.holding_cube:
                    self.holding_cube = False
                    self.cube_xyz[2] = 0.02
            self.step_count += 1
            self._trigger_swap_if_needed()

        elif act.control == "call_vla":
            pol = policy or make_policy("mock_reaching")
            sub_inst = str(act.params.get("instruction") or self.instruction)
            n_sub = max(1, min(8, int(act.params.get("steps", 4))))
            steps_used = 0
            for _ in range(n_sub):
                obs_now = self._make_obs()
                vec = pol.predict_step(obs_now, sub_inst)
                self.tcp_xyz = np.clip(self.tcp_xyz + vec[:3], [-0.4, -0.4, 0.01], [0.4, 0.4, 0.45])
                if vec.size >= 4:
                    self.gripper_open = 1.0 if vec[3] > 0.5 else 0.0
                if self.gripper_open < 0.5 and np.linalg.norm(self.tcp_xyz - self.cube_xyz) < 0.04:
                    self.holding_cube = True
                elif self.gripper_open >= 0.5 and self.holding_cube:
                    self.holding_cube = False
                    self.cube_xyz[2] = 0.02
                if self.holding_cube:
                    self.cube_xyz = self.tcp_xyz.copy()
                self.step_count += 1
                steps_used += 1
                self._trigger_swap_if_needed()
                if self._check_success() or self.step_count >= self.max_steps:
                    break

        elif act.control == "hold":
            n_hold = max(1, min(10, int(act.params.get("steps", 1))))
            for _ in range(n_hold):
                self.step_count += 1
                self._trigger_swap_if_needed()
            steps_used = n_hold

        elif act.control == "done":
            status = "done"
            self.step_count += 1
        else:
            raise ValueError(f"Unsupported control primitive {act.control!r}")

        success = self._check_success()
        done = success or act.control == "done" or self.step_count >= self.max_steps
        outcome = StepOutcome(
            status=status,
            success=success,
            reward=1.0 if success else 0.0,
            tcp_xyz=[round(float(x), 4) for x in self.tcp_xyz],
            grasp_verified=bool(self.holding_cube),
            steps_used=steps_used,
        )
        return self._make_obs(), outcome, done


@register_benchmark("mock", description="Zero-install CPU 3D RGB-D tabletop simulator for instant quickstarts.")
class MockTabletopBenchmark(BaseBenchmark):
    """Registered adapter wrapping :class:`MockTabletopEnv`."""

    spec = BenchmarkSpec(
        name="mock",
        display_name="Built-in 3D Tabletop Simulator (CPU)",
        embodiment="3-DOF + Gripper Cartesian Arm",
        simulator_engine="Pure NumPy Pinhole RGB-D",
        cameras=("front",),
        required_packages=("numpy",),
        install_hint="Included out of the box (`pip install -e .`).",
        env_vars=(),
        example_tasks=MockTabletopEnv.TASKS,
        adapter_module="x_harness.core.benchmarks",
        notes="Runs deterministically in <2s without GPU or external physics engines.",
    )

    def __init__(self, **kwargs: Any) -> None:
        self.env = MockTabletopEnv(**kwargs)

    def list_tasks(self) -> list[str]:
        return list(self.env.TASKS)

    def reset(self, task: str = "pick_cube", seed: int = 0) -> tuple[str, Observation]:
        return self.env.reset(task=task, seed=seed)

    def step_primitive(
        self, action: PrimitiveAction | dict[str, Any], policy: BasePolicy | None = None
    ) -> tuple[Observation, StepOutcome, bool]:
        return self.env.step_primitive(action, policy=policy)

    def get_gt_snapshot(self) -> dict[str, Any]:
        return self.env.get_gt_snapshot()


# ---------------------------------------------------------------------------
# Metadata & Environment Doctor for all 8 Real Robotics Benchmarks
# ---------------------------------------------------------------------------

REAL_BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "maniskill": BenchmarkSpec(
        name="maniskill",
        display_name="ManiSkill3",
        embodiment="Franka Panda (7-DOF + Gripper, mplib motion planner)",
        simulator_engine="SAPIEN 3 (CPU / GPU)",
        cameras=("base_camera", "hand_camera"),
        required_packages=("mani_skill", "mplib", "gymnasium"),
        install_hint="pip install mani_skill mplib",
        env_vars=("XHARNESS_POLICY_URL",),
        example_tasks=("StackCube-v1", "PegInsertionSide-v1", "PlugCharger-v1", "PushCube-v1"),
        adapter_module="x_harness.benchmarks.maniskill",
        notes="Recommended first real physics simulator: installs via a single pip command.",
    ),
    "libero": BenchmarkSpec(
        name="libero",
        display_name="LIBERO / LIBERO-PRO",
        embodiment="Franka Panda (OSC_POSE 7-D action)",
        simulator_engine="robosuite / MuJoCo",
        cameras=("agentview", "robot0_eye_in_hand"),
        required_packages=("libero", "robosuite", "mujoco"),
        install_hint="pip install libero robosuite mujoco",
        env_vars=("LIBERO_COND", "XHARNESS_POLICY_URL"),
        example_tasks=("libero_10_t1", "libero_10_t2", "libero_spatial_t3", "libero_goal_t3"),
        adapter_module="x_harness.benchmarks.libero",
        notes="Supports LIBERO_COND in {'std', 'swap', 'task'} (defaults to 'std').",
    ),
    "robomme": BenchmarkSpec(
        name="robomme",
        display_name="RoboMME (16 Episodic Memory Tasks)",
        embodiment="Franka Panda Tabletop",
        simulator_engine="ManiSkill3 / SAPIEN",
        cameras=("front", "wrist"),
        required_packages=("mani_skill", "robomme"),
        install_hint="Install upstream RoboMME checkout and set ROBOMME_POLICY_ROOT if serving pi0.5.",
        env_vars=("ROBOMME_POLICY_ROOT", "XHARNESS_POLICY_URL"),
        example_tasks=("ButtonUnmaskSwap", "PickXtimes", "BinFill", "PatternLock", "VideoPlaceOrder"),
        adapter_module="x_harness.benchmarks.robomme",
        notes="Primary 16-task working-memory benchmark; fine-grained trackers also in `avo_vla/`.",
    ),
    "robocasa": BenchmarkSpec(
        name="robocasa",
        display_name="RoboCasa Kitchen Manipulation",
        embodiment="PandaOmron Mobile Manipulator",
        simulator_engine="robosuite / MuJoCo",
        cameras=("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"),
        required_packages=("robocasa", "robosuite", "mujoco"),
        install_hint="pip install robocasa && python -m robocasa.scripts.download_kitchen_assets",
        env_vars=("XHARNESS_POLICY_URL",),
        example_tasks=("PnPCounterToCab", "PnPCabToCounter", "TurnOnMicrowave", "CloseSingleDoor"),
        adapter_module="x_harness.benchmarks.robocasa",
    ),
    "robotwin": BenchmarkSpec(
        name="robotwin",
        display_name="RoboTwin 2.0 Bimanual Manipulation",
        embodiment="Dual-Arm ALOHA-AgileX (14-DOF bimanual)",
        simulator_engine="SAPIEN + CuRobo / mplib",
        cameras=("head_camera", "left_wrist_camera", "right_wrist_camera"),
        required_packages=("sapien", "yaml"),
        install_hint="Clone RoboTwin 2.0 and export ROBOTWIN_ROOT=/path/to/RoboTwin",
        env_vars=("ROBOTWIN_ROOT", "XHARNESS_POLICY_URL"),
        example_tasks=("block_hammer_beat", "blocks_stack_hard", "dual_bottles_pick_hard"),
        adapter_module="x_harness.benchmarks.robotwin",
    ),
    "robodojo": BenchmarkSpec(
        name="robodojo",
        display_name="RoboDojo Bimanual & Articulated Suite",
        embodiment="Dual-Arm / Articulated Tabletop Embodiment",
        simulator_engine="MuJoCo / RoboDojo",
        cameras=("head", "left_wrist", "right_wrist"),
        required_packages=("mujoco", "yaml"),
        install_hint="Install RoboDojo environment package and configure XHARNESS_POLICY_URL.",
        env_vars=("XHARNESS_POLICY_URL",),
        example_tasks=("bimanual_handover", "articulated_drawer_insert"),
        adapter_module="x_harness.benchmarks.robodojo",
    ),
    "simpler": BenchmarkSpec(
        name="simpler",
        display_name="SIMPLER Real-to-Sim Suite (WidowX + Google Robot)",
        embodiment="WidowX 250S (Bridge) & Google Everyday Robot (Fractal)",
        simulator_engine="SAPIEN / SimplerEnv",
        cameras=("overhead_camera",),
        required_packages=("simpler_env", "sapien"),
        install_hint="pip install simpler_env (from SimplerEnv repository)",
        env_vars=("XHARNESS_POLICY_URL",),
        example_tasks=("widowx_carrot_on_plate", "widowx_put_eggplant_in_basket", "google_robot_pick_coke_can"),
        adapter_module="x_harness.benchmarks.simpler",
    ),
    "vlabench": BenchmarkSpec(
        name="vlabench",
        display_name="VLABench",
        embodiment="Franka Panda (9-D joint + finger actuators)",
        simulator_engine="dm_control / MuJoCo",
        cameras=("front", "hand"),
        required_packages=("VLABench", "dm_control", "mujoco"),
        install_hint="Install VLABench and export VLABENCH_ROOT=/path/to/VLABench",
        env_vars=("VLABENCH_ROOT", "XHARNESS_POLICY_URL"),
        example_tasks=("select_toy", "insert_flower", "add_condiment"),
        adapter_module="x_harness.benchmarks.vlabench",
    ),
}


class ExternalSimulatorBenchmark(BaseBenchmark):
    """Metadata & lazy-import bridge for the 8 external physics simulators."""

    def __init__(self, spec: BenchmarkSpec) -> None:
        self.spec = spec
        self._env_handle: Any = None
        self._ep_handle: Any = None
        self._step: int = 0

    def list_tasks(self) -> list[str]:
        try:
            tasks_mod = importlib.import_module(f"{self.spec.adapter_module}.tasks")
            if hasattr(tasks_mod, "TASKS"):
                t = tasks_mod.TASKS
                return sorted(t.keys()) if isinstance(t, dict) else list(t)
        except Exception:
            pass
        return list(self.spec.example_tasks)

    def reset(self, task: str, seed: int = 0) -> tuple[str, Observation]:
        status = check_benchmark_env(self.spec.name)
        if not status["installed"]:
            raise RuntimeError(
                f"Simulator {self.spec.display_name} is not installed (missing: {status['missing_packages']}).\n"
                f"Install hint: {self.spec.install_hint}"
            )
        env_mod = importlib.import_module(f"{self.spec.adapter_module}.env")
        if self._env_handle is None:
            self._env_handle = env_mod.make_env(task)
        self._ep_handle = env_mod.Episode(self._env_handle, task, seed)
        self._step = 0
        inst = getattr(self._ep_handle, "instruction", task)
        obs = Observation(
            step=0,
            instruction=str(inst),
            tcp_xyz=np.zeros(3, dtype=np.float64),
            remaining_steps=int(getattr(self._ep_handle, "budget", 200)),
            extra={"episode": self._ep_handle, "seed": seed, "task": task},
        )
        return str(inst), obs

    def step_primitive(
        self, action: PrimitiveAction | dict[str, Any], policy: BasePolicy | None = None
    ) -> tuple[Observation, StepOutcome, bool]:
        if self._ep_handle is None:
            raise RuntimeError("Call reset(task, seed) before step_primitive()")
        act = PrimitiveAction.from_any(action)
        act_dict = act.to_dict()
        ctrl = act_dict.get("control")
        if ctrl == "move_ee":
            act_dict["control"] = "move"
        elif ctrl == "call_vla":
            act_dict["control"] = "policy"
            act_dict.setdefault("instruction", str(getattr(self._ep_handle, "instruction", "")))
            act_dict.setdefault("steps", 4)
        elif ctrl == "gripper" and "value" not in act_dict and "open" in act_dict:
            open_val = float(act_dict.pop("open"))
            act_dict["value"] = 1.0 if open_val >= 0.5 else -1.0
        report = self._ep_handle.step(act_dict)
        self._step += 1
        success = bool(report.get("success") or getattr(self._ep_handle, "success", False))
        done = bool(success or act.control == "done" or report.get("done"))
        outcome = StepOutcome(
            status=str(report.get("status", "ok")),
            success=success,
            tcp_xyz=list(report.get("tcp_xyz", [0.0, 0.0, 0.0])),
            grasp_verified=bool(report.get("grasp_verified", False)),
            info=dict(report),
        )
        obs = Observation(
            step=self._step,
            instruction=str(getattr(self._ep_handle, "instruction", "")),
            tcp_xyz=np.asarray(outcome.tcp_xyz, dtype=np.float64),
            extra={"episode": self._ep_handle},
        )
        return obs, outcome, done


def _register_real_benchmarks() -> None:
    for name, spec in REAL_BENCHMARK_SPECS.items():
        cls = type(
            f"{name.title()}BenchmarkAdapter",
            (ExternalSimulatorBenchmark,),
            {
                "spec": spec,
                "__doc__": f"{spec.display_name} ({spec.embodiment})",
                "__init__": lambda self, _s=spec: ExternalSimulatorBenchmark.__init__(self, _s),
            },
        )
        BENCHMARK_REGISTRY.register(
            name,
            description=f"{spec.display_name} — {spec.embodiment}",
            simulator=spec.simulator_engine,
            install_hint=spec.install_hint,
        )(cls)


_register_real_benchmarks()


def list_benchmarks() -> list[dict[str, Any]]:
    """Return metadata and live installation status for ``mock`` + all 8 robotics benchmarks."""
    out = []
    for name in BENCHMARK_REGISTRY.names():
        info = check_benchmark_env(name)
        out.append(info)
    return out


def get_benchmark_spec(name: str) -> BenchmarkSpec:
    cls = BENCHMARK_REGISTRY.get(name)
    return cls.spec


def check_benchmark_env(name: str) -> dict[str, Any]:
    """Environment Doctor: check Python packages & environment variables for ``name`` without importing GPU libs."""
    spec = get_benchmark_spec(name)
    missing = [pkg for pkg in spec.required_packages if importlib.util.find_spec(pkg) is None]
    env_status = {var: bool(os.environ.get(var)) for var in spec.env_vars}
    return {
        "name": spec.name,
        "display_name": spec.display_name,
        "embodiment": spec.embodiment,
        "simulator_engine": spec.simulator_engine,
        "installed": len(missing) == 0,
        "missing_packages": missing,
        "install_hint": spec.install_hint,
        "cameras": list(spec.cameras),
        "example_tasks": list(spec.example_tasks),
        "env_vars": env_status,
        "adapter_module": spec.adapter_module,
    }


def make_benchmark(benchmark: str | BaseBenchmark, **kwargs: Any) -> BaseBenchmark:
    if isinstance(benchmark, BaseBenchmark):
        return benchmark
    cls = BENCHMARK_REGISTRY.get(benchmark)
    return cls(**kwargs)

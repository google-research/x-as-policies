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

import hashlib
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np

logger = logging.getLogger("avo_vla.tools")

# Ensure robomme_policy_learning and robomme_benchmark are importable
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROBOMME_ROOT = PROJECT_ROOT / "robomme_policy_learning"
BENCHMARK_ROOT = PROJECT_ROOT / "robomme_benchmark" / "src"
for p in [str(ROBOMME_ROOT / "examples" / "robomme"), str(ROBOMME_ROOT / "src"), str(BENCHMARK_ROOT)]:
    if p not in sys.path:
        sys.path.append(p)

from avo_vla.harness.contracts import InfrastructureError
from avo_vla.harness.policy_adapter import PolicyAdapter
from avo_vla.modules.base_tracker import ExecutionAction
from avo_vla.tools.policy_transport import PolicyTransport
from avo_vla.tools.primitives import (MACROS, STICK_TASKS, PrimitiveRun, build_planner, gripper_command_from_state,
                                      is_grasping)
from avo_vla.tools import primitive_guard
from avo_vla.tools.loop_watchdog import LoopWatchdog

# e5 T-Watchdog unstick after a policy action (protocol, e5 registration): below this TCP height the
# arm first lifts UNSTICK_LIFT straight up with a move of at most UNSTICK_LIFT_BUDGET steps.
UNSTICK_NEAR_TABLE = 0.05
UNSTICK_LIFT = 0.08
UNSTICK_LIFT_BUDGET = 100

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
try:
    import imageio
except ImportError:  # pragma: no cover
    imageio = None  # type: ignore[assignment]

# Benchmark-computed subgoals; privileged, so runtime_observation() strips them unless --oracle.
ORACLE_SUBGOAL_KEYS = ("simple_subgoal_online", "grounded_subgoal_online")

_RENDER_CONTEXT = None


def hold_render_context(env) -> None:
    """Keep SAPIEN's Vulkan context alive for the life of the process.

    SAPIEN frees its render context with the last RenderSystem, so every simulator built after the
    previous one closed creates a new Vulkan instance, and on the cluster GPUs the 28th in a process
    fails with ErrorIncompatibleDriver. One extra RenderSystem on the env's device keeps a single
    context that every later env reuses."""
    global _RENDER_CONTEXT
    device = getattr(getattr(env, "unwrapped", env), "_render_device", None)
    if device is None or _RENDER_CONTEXT is not None:
        return
    import sapien
    _RENDER_CONTEXT = sapien.render.RenderSystem(device)

class FixedRolloutRecorder:
    """Records multi-camera rollouts with guaranteed uniform 512x512 resolution for video encoding."""
    def __init__(self, save_dir: Path, task_goal: str, fps: int = 30):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.task_goal = task_goal
        self.fps = fps
        self.total_images = []

    def record(self, image: np.ndarray, wrist_image: np.ndarray, state: np.ndarray,
               action: Optional[np.ndarray] = None, is_video_demo: bool = False, subgoal: Optional[str] = None):
        # Resize inputs to standard 256x256 if needed
        if image.shape[:2] != (256, 256):
            image = cv2.resize(image, (256, 256))
        if wrist_image.shape[:2] != (256, 256):
            wrist_image = cv2.resize(wrist_image, (256, 256))

        # 1. Front and wrist camera side-by-side -> shape (256, 512, 3)
        cam_canvas = np.concatenate([image, wrist_image], axis=1)
        if is_video_demo:
            cam_canvas = cv2.rectangle(cam_canvas, (0, 0), (cam_canvas.shape[1], cam_canvas.shape[0]), (255, 0, 0), 4)

        # 2. Fixed header banner (height: 256, width: 512)
        header = np.zeros((256, 512, 3), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        cv2.putText(header, f"Step: {len(self.total_images)}", (10, 25), font, 0.5, (255, 255, 255), 1)
        
        # Task Goal (up to 2 lines)
        cv2.putText(header, f"Goal: {self.task_goal[:58]}", (10, 55), font, 0.42, (0, 255, 255), 1)
        if len(self.task_goal) > 58:
            cv2.putText(header, f"      {self.task_goal[58:116]}", (10, 75), font, 0.42, (0, 255, 255), 1)

        # Subgoal from Gemini (up to 2 lines, bright green)
        sub_str = subgoal or "None"
        cv2.putText(header, f"Subgoal: {sub_str[:54]}", (10, 110), font, 0.45, (0, 255, 0), 1)
        if len(sub_str) > 54:
            cv2.putText(header, f"         {sub_str[54:110]}", (10, 130), font, 0.45, (0, 255, 0), 1)

        # State & Action (7 DoF)
        state_str = "State:  " + ", ".join([f"{s:.2f}" for s in state[:7]])
        cv2.putText(header, state_str, (10, 170), font, 0.4, (200, 200, 200), 1)
        
        act_str = "Action: " + (", ".join([f"{a:.2f}" for a in action[:7]]) if action is not None else "None")
        cv2.putText(header, act_str, (10, 195), font, 0.4, (200, 200, 200), 1)

        # Labels for camera views
        cv2.putText(header, "[Front View]", (80, 240), font, 0.4, (180, 180, 180), 1)
        cv2.putText(header, "[Wrist View]", (340, 240), font, 0.4, (180, 180, 180), 1)

        # 3. Stack header on top of cameras -> exactly (512, 512, 3)
        full_frame = np.concatenate([header, cam_canvas], axis=0)
        self.total_images.append(full_frame)

    def save_video(self, filename: str):
        if not self.total_images:
            return
        out_file = str(self.save_dir / filename)
        imageio.mimsave(out_file, self.total_images, fps=self.fps)

class RoboMMEEnvTool:
    """Atomic tool interface connecting the Frontier Agent to the RoboMME simulator and Pi-0.5."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000, video_dir: str = "runs/avo_videos", use_history: bool = True, dataset: str = "test", max_steps: int = 1200, adapter=None, request_timeout: float = 120, capture_proprio: bool = False, capture_camera: bool = False):
        self.host = host
        # capture_proprio (arm I2-agent): keep the raw obs for proprio(); upstream EnvRunner drops
        # the end-effector pose.
        self.capture_proprio = capture_proprio
        # capture_camera (arm I6-fm): build the env with the optional front depth and camera fields
        # and pass the latest ones to the tracker (CAMERA_KEYS).
        self.capture_camera = capture_camera
        self._last_obs = None
        self._last_info = None
        self.port = port
        self.video_dir = Path(video_dir)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.adapter = adapter or PolicyAdapter()
        self.use_history = use_history and self.adapter.capabilities.streaming_history_buffer
        self.request_timeout = request_timeout
        self.policy_seed = None
        self.check_budget = lambda: None
        self.dataset = dataset
        
        self.env_runner: Optional[Any] = None
        self.policy_client: Optional[Any] = None
        self.recorder: Optional[FixedRolloutRecorder] = None
        self.epstate: Optional[Any] = None
        self.task_goal: str = ""
        self.task_name: str = ""
        self.current_step: int = 0
        self.max_steps: int = max_steps

        self.current_img: Optional[np.ndarray] = None
        self.current_wrist_img: Optional[np.ndarray] = None
        self.current_state: Optional[np.ndarray] = None
        self.initial_actor_poses: Dict[str, np.ndarray] = {}
        self.last_failure_front_img: Optional[np.ndarray] = None
        self.last_failure_wrist_img: Optional[np.ndarray] = None
        self.last_failure_step: Optional[int] = None
        # control="move" / "press" (variant E2a): per-episode screw planner, built on first use, and
        # the gripper command of the last executed step, which a primitive keeps unless told otherwise.
        self._primitive_solver = None
        self._last_gripper_cmd: Optional[float] = None
        # e4 runtime guard (adapter primitive_guard=True): the envelope, loaded on first use, and the
        # subgoal of the episode's latest policy action, the fallback of a rejected motion without one.
        self._guard_envelope = None
        self._last_policy_subgoal: Optional[str] = None
        # e5 loop watchdog (adapter watchdog=True), new each episode.
        self._watchdog: Optional[LoopWatchdog] = None

    def connect_policy_server(self) -> bool:
        self.policy_client = PolicyTransport(self.host, self.port, self.request_timeout)
        server = self.policy_client.metadata
        expected = self.adapter.capabilities
        if server.get("checkpoint") != expected.checkpoint or server.get("policy_type") != expected.policy_type:
            self.policy_client.close()
            self.policy_client = None
            raise InfrastructureError("Policy checkpoint/type does not match adapter metadata")
        # numerics: which recorded kernel set the server pinned (avo_vla/tools/policy_numerics.py).
        for key in ("streaming_history_buffer", "symbolic_subgoals", "numerics"):
            if server.get(key) != getattr(expected, key):
                self.policy_client.close()
                self.policy_client = None
                raise InfrastructureError(f"Policy capability mismatch: {key}")
        return True

    def reset_env(self, task_name: str, episode_id: int = 0, policy_seed: int = 7) -> Dict[str, Any]:
        """Reset the policy RNG and history before constructing an episode."""
        from env_runner import EnvRunner
        from utils import EpisodeState, pack_buffer, TASK_WITH_VIDEO_DEMO
        if self.policy_client is None:
            raise InfrastructureError("Policy is disconnected; mock actions require an explicit fake environment")
        self.task_name = task_name
        self.current_step = 0
        self.policy_seed = policy_seed
        self.check_budget()
        self.policy_client.reset(policy_seed)
        # 2. Reset simulator environment
        self.env_runner = EnvRunner(task_name, self.video_dir, max_steps=self.max_steps, dataset=self.dataset)
        if self.capture_camera:
            # EnvRunner.make_env with the builder's optional camera observations switched on.
            runner = self.env_runner
            runner.env = runner.env_builder.make_env_for_episode(
                episode_id, include_front_depth=True, include_front_camera_extrinsic=True,
                include_front_camera_intrinsic=True)
            runner.episode_id, runner.difficulty = episode_id, runner.env.unwrapped.difficulty
        else:
            self.env_runner.make_env(episode_id)
        hold_render_context(self.env_runner.env)
        self._last_obs = self._last_info = None
        self._primitive_solver = None
        self._last_gripper_cmd = None
        self._last_policy_subgoal = None
        caps = self.adapter.capabilities
        self._watchdog = LoopWatchdog(wait_exempt=caps.watchdog_wait_exempt) if caps.watchdog else None
        if self.capture_proprio or self.capture_camera:
            self._capture_obs(self.env_runner.env)
        
        pre_traj = self.env_runner.get_init_obs()
        self.task_goal = pre_traj["task_goal"]
        
        self.recorder = FixedRolloutRecorder(self.video_dir, self.task_goal, fps=30)
        self.epstate = EpisodeState()
        self.current_step = 0
        self.last_failure_front_img = None
        self.last_failure_wrist_img = None
        self.last_failure_step = None

        # Record initial physical actor poses for generic displacement diagnostics
        self.initial_actor_poses.clear()
        if self.env_runner and self.env_runner.env:
            try:
                raw_env = getattr(self.env_runner.env, "unwrapped", self.env_runner.env)
                if hasattr(raw_env, "scene") and hasattr(raw_env.scene, "get_all_actors"):
                    for actor in raw_env.scene.get_all_actors():
                        if hasattr(actor, "pose"):
                            p = actor.pose.p
                            if hasattr(p, "detach"):
                                p = p.detach().cpu().numpy().flatten()
                            self.initial_actor_poses[actor.name] = np.array(p, dtype=float)
            except Exception as e:
                logger.debug(f"Could not record initial actor poses: {e}")

        # 3. Populate pre-trajectory demonstration frames
        num_init_frames = len(pre_traj["images"])
        for i in range(num_init_frames):
            img = pre_traj["images"][i]
            wrist_img = pre_traj["wrist_images"][i]
            state = pre_traj["states"][i]

            self.epstate.add_observation(img, wrist_img, state)
            self.recorder.record(
                image=img.copy(),
                wrist_image=wrist_img.copy(),
                state=state.copy(),
                is_video_demo=self.env_runner.env_id in TASK_WITH_VIDEO_DEMO and i < num_init_frames - 1,
                subgoal="[initialized]"
            )

        self.epstate.exec_start_idx = len(self.epstate.image_buffer) - 1

        # 4. Sync initial history buffer to policy server
        if self.policy_client is not None and self.use_history:
            self.check_budget()
            resp = self.policy_client.add_buffer(pack_buffer(
                self.epstate.image_buffer,
                self.epstate.state_buffer,
                self.epstate.exec_start_idx,
            ))
            if resp.get("add_buffer_finished") is not True:
                raise InfrastructureError("Initial history not acknowledged")
            # Clear buffer after syncing initial observation to server
            self.epstate.clear_buffers()

        self.current_img = pre_traj["images"][-1]
        self.current_wrist_img = pre_traj["wrist_images"][-1]
        self.current_state = pre_traj["states"][-1]

        return {
            "task_name": task_name,
            "task_goal": self.task_goal,
            "episode_id": episode_id,
            "first_frame": pre_traj["images"][0] if (pre_traj.get("images") and len(pre_traj["images"]) > 0) else self.current_img,
            # Every front frame before the first executable one: the demo video for
            # video-demo tasks, empty otherwise (upstream predictors see image_buffer[:-1]).
            "demo_frames": [np.asarray(f) for f in pre_traj["images"][:-1]],
            "front_image": self.current_img,
            "wrist_image": self.current_wrist_img,
            "robot_state": self.current_state,
            **self._camera(),
            **self._oracle_subgoals(),
        }

    def _capture_obs(self, env) -> None:
        """Wrap this env's reset and step to keep their latest obs and info dicts."""
        reset, step = env.reset, env.step

        def captured_reset(*args, **kwargs):
            out = reset(*args, **kwargs)
            self._last_obs, self._last_info = out[0], out[-1]
            return out

        def captured_step(*args, **kwargs):
            out = step(*args, **kwargs)
            self._last_obs, self._last_info = out[0], out[-1]
            return out

        env.reset, env.step = captured_reset, captured_step

    def _camera(self) -> Dict[str, Any]:
        """Latest front depth (int16 mm, 256x256x1), intrinsic (3x3) and world-to-camera extrinsic
        (3x4) when capture_camera is on; {} otherwise. The intrinsic is fixed per episode and comes
        with the reset info."""
        if not self.capture_camera:
            return {}
        if self._last_obs is None:
            raise InfrastructureError("No captured observation for the camera fields")

        def last(value):
            return value[-1] if isinstance(value, list) and value else value

        if isinstance(self._last_info, dict) and self._last_info.get("front_camera_intrinsic") is not None:
            self._intrinsic = np.asarray(last(self._last_info["front_camera_intrinsic"]), dtype=np.float64).reshape(3, 3)
        depth, extrinsic = last(self._last_obs.get("front_depth_list")), last(self._last_obs.get("front_camera_extrinsic_list"))
        if depth is None or extrinsic is None or getattr(self, "_intrinsic", None) is None:
            raise InfrastructureError("Environment returned no front depth or camera parameters")
        to_np = lambda v: v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        return {"front_depth": to_np(depth).astype(np.int16).reshape(256, 256, 1),
                "front_camera_intrinsic": self._intrinsic.copy(),
                "front_camera_extrinsic": to_np(extrinsic).astype(np.float64).reshape(-1, 4)[:3]}

    def proprio(self) -> Dict[str, Any]:
        """{"eef": [x, y, z, roll, pitch, yaw] (world frame), "gripper_width": sum of both finger
        positions in metres, None on the stick tasks}, from the latest obs."""
        if self._last_obs is None:
            raise InfrastructureError("No captured observation; construct with capture_proprio=True")

        def last(key):
            value = self._last_obs.get(key)
            if value is None:
                raise InfrastructureError(f"Observation has no {key}")
            value = value[-1] if isinstance(value, list) else value
            return np.asarray(value, dtype=np.float64).reshape(-1)

        eef = [round(float(v), 6) for v in last("eef_state_list")[:6]]
        gripper = None if self.task_name in ("PatternLock", "RouteStick") else round(float(last("gripper_state_list").sum()), 6)
        return {"eef": eef, "gripper_width": gripper}

    def _oracle_subgoals(self) -> Dict[str, Any]:
        # Absent keys stay absent (not None), so an oracle consumer can tell a
        # wiring fault from a benchmark step without a subgoal.
        info = getattr(self.env_runner, "info", None) or {}
        return {k: info[k] for k in ORACLE_SUBGOAL_KEYS if k in info}

    def execute_subgoal(
        self,
        prompt: Optional[str],
        num_steps: int = 16,
        action: Optional[ExecutionAction] = None,
        _internal: bool = False
    ) -> Dict[str, Any]:
        """Drive Pi-0.5 with high-level prompt instruction for num_steps in the simulator. _internal marks
        an action the env tool issues itself (watchdog unstick), which the watchdog neither checks nor records."""
        if self.env_runner is None or self.epstate is None:
            raise RuntimeError("Environment not initialized. Call reset_env() first.")

        from utils import pack_buffer
        action = action or ExecutionAction(subgoal_prompt=prompt, step_budget=num_steps)
        action.validate()
        if action.control in MACROS or action.stop_when is not None:
            if not self.adapter.capabilities.macros:
                raise ValueError("Adapter does not enable the pick/place/push macros and stop_when")
            if action.control in MACROS and self.task_name in STICK_TASKS:
                raise ValueError("pick/place/push macros are not available on the stick tasks")
        if action.control in ("move", "press"):
            if not self.adapter.capabilities.primitives:
                raise ValueError("Adapter does not enable the move/press primitives")
            if self.task_name in STICK_TASKS:
                raise ValueError("move/press primitives are not available on the stick tasks")
        elif (self.adapter.capabilities.primitives and action.control == "policy"
              and action.step_budget != self.adapter.capabilities.chunk_size):
            # E2a contract: only a motion may change step_budget; a policy action keeps one chunk.
            raise ValueError(f"A policy action keeps step_budget={self.adapter.capabilities.chunk_size} "
                             "when the move/press primitives are enabled")
        if action.intercept and not self.adapter.capabilities.primitive_guard:
            raise ValueError("intercept needs an adapter with the runtime guard (primitive_guard)")
        if self.policy_client is None:
            raise InfrastructureError("Policy disconnected")
        exempt = self._watchdog is not None and not _internal and self._watchdog.exempt(action)
        watch = self._watchdog is not None and not _internal and not exempt
        if watch:
            rule = self._watchdog.check(action)
            if rule is not None:
                return self._watchdog_unstick(action, rule)
            watch_start = (self._tcp_position(), self._gripper_opening())
        track_tcp = watch or action.stop_when is not None
        step_tcps: List[np.ndarray] = []
        step_openings: List[float] = []
        stopped_early = False
        if action.control == "policy":
            self._last_policy_subgoal = action.subgoal_prompt
        primitive = guard = None
        if action.control in ("move", "press") + MACROS:
            if self._primitive_solver is None:
                try:
                    self._primitive_solver = build_planner(self.env_runner.env)
                except Exception as exc:
                    raise InfrastructureError(f"Motion planner setup failed: {exc}") from exc
            hold = self._last_gripper_cmd
            if hold is None:
                hold = gripper_command_from_state(np.asarray(self.current_state).reshape(-1)[7])
            primitive = PrimitiveRun(self._primitive_solver, action, hold)
            if self.adapter.capabilities.primitive_guard and action.control in ("move", "press"):
                rule, violations, detail = primitive_guard.check(
                    action, primitive._tcp()[0], hold, self._guard_task_envelope(),
                    lambda: primitive_guard.preplan(primitive))
                if rule is not None:
                    return self._guard_fallback(action, rule, violations, detail)
                # An accepted motion records the passed check (detail holds R1's preplan), so a run
                # shows the guard ran on it.
                guard = dict(guard_rule=None, guard_violations=[], guard_detail=detail)
            prompt = f"[{action.control}] {action.target if action.target is not None else action.gripper}"
        executed = 0
        stop_flag = False
        outcome = "unknown"
        execution = {}
        chunk_lengths = []
        infer_count = history_updates = 0
        action_digest = hashlib.sha256()
        success_flag = "unknown"

        # Trajectory keyframe sampling for dynamic visual tracking (e.g. continuous swap animations)
        sample_interval = max(5, num_steps // 5)
        sampled_keyframes: List[np.ndarray] = []
        chunk_frames: List[np.ndarray] = []
        chunk_states: List[np.ndarray] = []
        if self.current_img is not None:
            sampled_keyframes.append(self.current_img.copy())

        while executed < num_steps and not stop_flag and self.current_step < self.max_steps:
            self.check_budget()
            chunk_steps = min(self.adapter.capabilities.chunk_size, num_steps - executed, self.max_steps - self.current_step)
            element, execution = self.adapter.prepare(self.task_goal, {
                "front_image": self.current_img, "wrist_image": self.current_wrist_img,
                "robot_state": self.current_state,
            }, action)
            if primitive is not None:
                action_chunk = primitive.next_chunk(chunk_steps)
                if action_chunk is None:
                    break
                action_chunk = self.adapter.validate_actions(action_chunk)
            elif action.control == "hold":
                action_chunk = self.adapter.hold_actions(self.current_state, chunk_steps)
            else:
                infer_count += 1
                action_chunk = self.adapter.validate_actions(self.policy_client.infer(element).get("actions", []))

            action_chunk = action_chunk[:chunk_steps]
            # Clear local buffer before recording this chunk's steps
            self.epstate.clear_buffers()

            chunk_executed = 0
            for motor_action in action_chunk:
                try:
                    obs, stop_flag, outcome = self.env_runner.step(motor_action)
                except Exception as exc:
                    raise InfrastructureError(f"Simulator step failed: {exc}") from exc
                if outcome == "error" or not isinstance(obs, (tuple, list)) or len(obs) != 3:
                    raise InfrastructureError("Simulator returned error or malformed observation")
                front, wrist, state = obs
                try:
                    valid_obs = (front is not None and wrist is not None and state is not None
                        and np.asarray(front).ndim == 3 and np.asarray(wrist).ndim == 3
                        and np.asarray(front).size > 0 and np.asarray(wrist).size > 0
                        and np.asarray(state).shape == (self.adapter.capabilities.action_dim,)
                        and np.isfinite(np.asarray(state, dtype=np.float32)).all())
                except (ValueError, TypeError):
                    valid_obs = False
                if not valid_obs:
                    raise InfrastructureError("Simulator returned missing/invalid image or state")
                self.current_step += 1
                executed += 1
                chunk_executed += 1
                action_digest.update(np.asarray(motor_action, dtype=np.float32).tobytes())
                self._last_gripper_cmd = float(motor_action[-1])
                if outcome != "unknown":
                    success_flag = outcome

                self.current_img, self.current_wrist_img, self.current_state = obs
                chunk_frames.append(np.asarray(self.current_img).copy())
                chunk_states.append(np.asarray(self.current_state).copy())
                if executed % sample_interval == 0 and self.current_img is not None:
                    sampled_keyframes.append(self.current_img.copy())

                self.epstate.add_observation(self.current_img, self.current_wrist_img, self.current_state)
                self.recorder.record(
                    image=self.current_img.copy(),
                    wrist_image=self.current_wrist_img.copy(),
                    state=self.current_state.copy(),
                    action=motor_action.copy(),
                    subgoal=prompt
                )

                if stop_flag or outcome == "fail":
                    if self.last_failure_front_img is None and self.current_img is not None:
                        self.last_failure_front_img = self.current_img.copy()
                        self.last_failure_wrist_img = self.current_wrist_img.copy() if self.current_wrist_img is not None else None
                        self.last_failure_step = self.current_step
                    break
                if track_tcp:
                    step_tcps.append(self._tcp_position())
                    step_openings.append(self._gripper_opening())
                    if action.stop_when is not None and self._stop_when_met(action.stop_when, step_tcps[-1], step_openings[-1]):
                        stopped_early = True
                        break

            chunk_lengths.append(chunk_executed)
            if stop_flag or outcome == "fail" or self.current_step >= self.max_steps:
                break

            # Sync newly executed chunk to the policy server memory buffer
            if self.use_history and self.policy_client is not None and len(self.epstate.image_buffer) > 0:
                self.check_budget()
                history_images, history_states = self.adapter.select_history(
                    self.epstate.image_buffer, self.epstate.state_buffer, action)
                resp = self.policy_client.add_buffer(pack_buffer(history_images, history_states, 0))
                if resp.get("add_buffer_finished") is not True:
                    raise InfrastructureError("History update not acknowledged")
                history_updates += 1
                self.epstate.clear_buffers()
            if stopped_early:
                break

        # Always ensure final state image is recorded in keyframes
        if self.current_img is not None and (len(sampled_keyframes) == 0 or not np.array_equal(sampled_keyframes[-1], self.current_img)):
            sampled_keyframes.append(self.current_img.copy())

        execution.update(infer_count=infer_count, chunk_lengths=chunk_lengths,
                         history_updates=history_updates, action_hash=action_digest.hexdigest())
        if primitive is not None:
            execution.update(primitive.report())
        if guard is not None:
            execution.update(guard)
        if action.stop_when is not None:
            execution.update(stopped_early=stopped_early, stopped_at_step=executed if stopped_early else None)
        if watch:
            warning = self._watchdog.record(action, watch_start[0], watch_start[1], step_tcps, step_openings)
            if warning is not None:
                execution.update(watchdog_rule=warning[0], watchdog_warning=warning[1],
                                 watchdog_detail=self._watchdog.summary())
        elif exempt:
            execution["watchdog_exempt"] = True
        diag = self.get_diagnostic_feedback()
        return {
            "executed_steps": executed,
            "total_steps": self.current_step,
            "stop_flag": stop_flag,
            "success_flag": success_flag,
            "status": success_flag,
            "active_stage": diag.get("active_stage"),
            "completed_stages": diag.get("completed_stages", []),
            "action_status": "unknown",
            "episode_status": "success" if success_flag == "success" else ("failure" if stop_flag or success_flag == "fail" else "running"),
            "execution": execution,
            "task_failed": diag.get("task_failed", False),
            "front_image": self.current_img,
            "wrist_image": self.current_wrist_img,
            "robot_state": self.current_state,
            "sampled_keyframes": sampled_keyframes,
            "chunk_frames": chunk_frames,
            "chunk_states": chunk_states,
            **self._camera(),
            **self._oracle_subgoals(),
        }

    def _guard_task_envelope(self) -> Dict[str, Any]:
        if self._guard_envelope is None:
            c = self.adapter.capabilities
            try:
                self._guard_envelope = primitive_guard.load_envelope(c.guard_envelope, c.guard_envelope_sha256)
            except (OSError, ValueError) as exc:
                raise InfrastructureError(f"Guard envelope: {exc}") from exc
        tasks = self._guard_envelope["tasks"]
        if self.task_name not in tasks:
            raise InfrastructureError(f"Guard envelope has no entry for {self.task_name}")
        return tasks[self.task_name]

    def _guard_fallback(self, action: ExecutionAction, rule: str, violations: List[str],
                        detail: Dict[str, Any]) -> Dict[str, Any]:
        """A rejected motion: one policy chunk on the motion's own subgoal_prompt, else on the subgoal
        of the episode's latest policy action, else on None (the task goal alone)."""
        if action.subgoal_prompt is not None:
            subgoal, source = action.subgoal_prompt, "action"
        elif self._last_policy_subgoal is not None:
            subgoal, source = self._last_policy_subgoal, "last_policy"
        else:
            subgoal, source = None, "none"
        n = self.adapter.capabilities.chunk_size
        step = self.execute_subgoal(subgoal, n, ExecutionAction(subgoal_prompt=subgoal, step_budget=n))
        step["execution"].update(primitive=action.control, primitive_status="rejected", guard_rule=rule,
                                 guard_violations=violations, guard_detail=detail,
                                 fallback_subgoal=subgoal, fallback_source=source)
        return step

    def _tcp_position(self) -> np.ndarray:
        """World-frame TCP position (m) of the current simulator state."""
        p = self.env_runner.env.unwrapped.agent.tcp.pose.p
        p = p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p)
        return np.asarray(p, dtype=np.float64).reshape(-1)[:3].copy()

    def _gripper_opening(self) -> float:
        """Gripper opening (m): twice the finger position in robot state dim 7, as kinematics.gripper_opening."""
        return 2.0 * float(np.asarray(self.current_state).reshape(-1)[7])

    @staticmethod
    def _stop_when_met(condition: Dict[str, Any], tcp: np.ndarray, opening: float) -> bool:
        if "is_grasping" in condition and is_grasping(opening) != condition["is_grasping"]:
            return False
        if "ee_z_above" in condition and not tcp[2] > condition["ee_z_above"]:
            return False
        if "ee_z_below" in condition and not tcp[2] < condition["ee_z_below"]:
            return False
        if "xy_within" in condition:
            x, y, radius = condition["xy_within"]
            if float(np.hypot(tcp[0] - x, tcp[1] - y)) > radius:
                return False
        return True

    def _watchdog_unstick(self, action: ExecutionAction, rule: str) -> Dict[str, Any]:
        """The action replacing one that would continue an R5 / R6 pattern: after a motion, one policy chunk
        on subgoal None; after a policy action, the same, preceded near the table (TCP z below
        UNSTICK_NEAR_TABLE) by a straight lift of UNSTICK_LIFT with the gripper command kept. Clears the
        window. The returned outcome covers every executed step."""
        detail = self._watchdog.summary()
        self._watchdog.clear()
        n = self.adapter.capabilities.chunk_size
        lift = None
        if action.control == "policy" and self.task_name not in STICK_TASKS:
            tcp = self._tcp_position()
            if tcp[2] < UNSTICK_NEAR_TABLE:
                target = [float(tcp[0]), float(tcp[1]), float(tcp[2]) + UNSTICK_LIFT]
                lift = self.execute_subgoal(None, UNSTICK_LIFT_BUDGET, ExecutionAction(
                    control="move", target=target, step_budget=UNSTICK_LIFT_BUDGET), _internal=True)
        unstick = "lift_then_chunk" if lift is not None else "chunk"
        if lift is not None and (lift.get("stop_flag") or lift.get("success_flag") in ("success", "fail")
                                 or self.current_step >= self.max_steps):
            step, unstick = lift, "lift_only"
        else:
            step = self.execute_subgoal(None, n, ExecutionAction(subgoal_prompt=None, step_budget=n), _internal=True)
            if lift is not None:
                step["executed_steps"] += lift["executed_steps"]
                for key in ("sampled_keyframes", "chunk_frames", "chunk_states"):
                    step[key] = list(lift[key]) + list(step[key])
        if lift is not None:
            step["execution"]["watchdog_lift"] = {k: lift["execution"].get(k) for k in (
                "primitive_status", "primitive_steps", "tcp_position", "target_clamped", "action_hash")}
        step["execution"].update(
            watchdog_rule=rule, watchdog_unstick=unstick, watchdog_detail=detail,
            watchdog_replaced={k: getattr(action, k) for k in ("control", "subgoal_prompt", "target", "target_end",
                                                                "gripper", "yaw")})
        return step

    def close(self, success_flag: str = "finished") -> str:
        import uuid
        video_filename = ""
        try:
            if self.recorder and self.env_runner:
                video_filename = f"{self.env_runner.env_id}_ep{self.env_runner.episode_id}_seed{self.policy_seed}_{success_flag}_{uuid.uuid4().hex[:10]}.mp4"
                self.recorder.save_video(video_filename)
                video_filename = str(self.video_dir / video_filename)
        finally:
            if self.env_runner:
                self.env_runner.close_env()
            self.env_runner = None
            self.recorder = None
        return video_filename

    def get_diagnostic_feedback(self) -> Dict[str, Any]:
        """Extract simulator-level stage progression, physical telemetry, and failure reasons."""
        diag = {
            "current_step": self.current_step,
            "max_steps": self.max_steps,
            "completed_stages": [],
            "active_stage": "unknown",
            "remaining_stages": [],
            "task_failed": False,
            "success": False,
            "failure_reason": "none",
            "robot_tcp_pos": None,
            "gripper_width": None,
            "active_target_name": "unknown",
            "active_target_pos": None,
            "distance_to_target": None,
            "displaced_objects": [],
            "failure_step": self.last_failure_step,
            "diagnostic_summary": ""
        }
        if self.env_runner and self.env_runner.env:
            raw_env = getattr(self.env_runner.env, "unwrapped", self.env_runner.env)
            tasks = getattr(raw_env, "task_list", [])
            cur_idx = getattr(raw_env, "timestep", 0)
            
            if tasks:
                diag["completed_stages"] = [t.get("name", f"task_{i}") for i, t in enumerate(tasks[:cur_idx])]
                if cur_idx < len(tasks):
                    diag["active_stage"] = tasks[cur_idx].get("name", "unknown")
                    diag["remaining_stages"] = [t.get("name", f"task_{i}") for i, t in enumerate(tasks[cur_idx:])]
                else:
                    diag["active_stage"] = "all_tasks_completed"

            ff = getattr(raw_env, "failureflag", None)
            if ff is not None:
                try:
                    diag["task_failed"] = bool(ff.item() if hasattr(ff, "item") else ff)
                except Exception:
                    diag["task_failed"] = bool(ff)

            sf = getattr(raw_env, "successflag", None)
            if sf is not None:
                try:
                    diag["success"] = bool(sf.item() if hasattr(sf, "item") else sf)
                except Exception:
                    diag["success"] = bool(sf)

            # 1. Kinematic Telemetry (TCP and Gripper Width)
            if hasattr(raw_env, "agent"):
                try:
                    if hasattr(raw_env.agent, "tcp") and hasattr(raw_env.agent.tcp, "pose"):
                        tcp_p = raw_env.agent.tcp.pose.p
                        if hasattr(tcp_p, "detach"):
                            tcp_p = tcp_p.detach().cpu().numpy().flatten()
                        diag["robot_tcp_pos"] = [round(float(x), 3) for x in tcp_p]

                    if hasattr(raw_env.agent, "robot"):
                        qpos = raw_env.agent.robot.get_qpos()
                        if hasattr(qpos, "detach"):
                            qpos = qpos.detach().cpu().numpy().flatten()
                        diag["gripper_width"] = round(float(qpos[-2] + qpos[-1]), 3)
                except Exception as e:
                    logger.debug(f"Failed to extract robot telemetry: {e}")

            # 2. Active Stage Target Object Pose & TCP-to-Target Distance
            if tasks and cur_idx < len(tasks):
                try:
                    seg = tasks[cur_idx].get("segment")
                    seg_item = seg[0] if isinstance(seg, (list, tuple)) and len(seg) > 0 else seg
                    if hasattr(seg_item, "pose"):
                        sp = seg_item.pose.p
                        if hasattr(sp, "detach"):
                            sp = sp.detach().cpu().numpy().flatten()
                        diag["active_target_pos"] = [round(float(x), 3) for x in sp]
                        diag["active_target_name"] = getattr(seg_item, "name", getattr(seg_item, "description", "target"))
                        if diag["robot_tcp_pos"] is not None:
                            d = np.linalg.norm(np.array(diag["robot_tcp_pos"]) - np.array(diag["active_target_pos"]))
                            diag["distance_to_target"] = round(float(d), 3)
                except Exception as e:
                    logger.debug(f"Failed to extract target telemetry: {e}")

            # 3. Physical Scene Introspection (Displaced / Lifted Objects)
            if hasattr(raw_env, "scene") and hasattr(raw_env.scene, "get_all_actors"):
                try:
                    for actor in raw_env.scene.get_all_actors():
                        name = getattr(actor, "name", "")
                        if "ground" in name.lower() or "table" in name.lower() or "plane" in name.lower():
                            continue
                        if name in self.initial_actor_poses and hasattr(actor, "pose"):
                            curr_p = actor.pose.p
                            if hasattr(curr_p, "detach"):
                                curr_p = curr_p.detach().cpu().numpy().flatten()
                            init_p = self.initial_actor_poses[name]
                            disp = float(np.linalg.norm(curr_p - init_p))
                            if disp > 0.02:  # Moved more than 2cm
                                diag["displaced_objects"].append({
                                    "name": name,
                                    "displacement_meters": round(disp, 3),
                                    "current_pos": [round(float(x), 3) for x in curr_p],
                                    "lifted": bool(curr_p[2] > 0.08)
                                })
                except Exception as e:
                    logger.debug(f"Failed to track displaced actors: {e}")

        notes = []
        notes.append(f"Step budget: {self.current_step}/{self.max_steps} steps executed.")
        if diag["completed_stages"]:
            notes.append(f"Simulator verified completed stages: {diag['completed_stages']}.")
        if diag["active_stage"] != "all_tasks_completed":
            notes.append(f"Simulator currently expects active stage: '{diag['active_stage']}'.")
            if diag["remaining_stages"]:
                notes.append(f"Subsequent stages pending: {diag['remaining_stages']}.")
        
        # Kinematic & Target Telemetry notes
        if diag["robot_tcp_pos"] is not None:
            grip_state = "OPEN" if (diag["gripper_width"] is not None and diag["gripper_width"] > 0.05) else "CLOSED/GRASPING"
            notes.append(f"Robot TCP: {diag['robot_tcp_pos']} (Gripper: {grip_state}, width={diag['gripper_width']}m).")

        if diag["active_target_pos"] is not None:
            notes.append(f"Active target '{diag['active_target_name']}' is at pos {diag['active_target_pos']} (TCP-to-target distance: {diag['distance_to_target']}m).")

        if diag["displaced_objects"]:
            disp_strs = [f"'{d['name']}' (moved {d['displacement_meters']}m, z={d['current_pos'][2]}m{' [LIFTED]' if d['lifted'] else ''})" for d in diag["displaced_objects"]]
            notes.append(f"Physical objects displaced from initial poses: {', '.join(disp_strs)}.")

        if diag["task_failed"]:
            diag["failure_reason"] = "fatal_action_constraint_violated"
            # Check if a non-target object was displaced while target remained untouched
            non_target_moved = [d for d in diag["displaced_objects"] if diag["active_target_name"] != "unknown" and diag["active_target_name"] not in d["name"]]
            if non_target_moved:
                bad_names = [d["name"] for d in non_target_moved]
                notes.append(f"CRITICAL FAILURE: Fatal constraint triggered! The robot displaced non-target object(s) {bad_names} instead of active target '{diag['active_target_name']}'. This indicates incorrect object selection or collision with wrong container/cube.")
            else:
                notes.append("CRITICAL FAILURE: Simulator fatal failure flag was triggered (e.g. table collision, illegal contact, or wrong entity actuation).")
        elif self.current_step >= self.max_steps:
            diag["failure_reason"] = "timeout_exceeded"
            notes.append(f"TIMEOUT: Episode reached {self.max_steps} step limit before completing '{diag['active_stage']}'.")
        elif diag["active_stage"] != "all_tasks_completed" and not diag["success"]:
            diag["failure_reason"] = "incomplete_stages"
            notes.append(f"INCOMPLETE: Episode stopped while simulator still expects active stage: '{diag['active_stage']}'.")

        diag["diagnostic_summary"] = " ".join(notes)
        return diag

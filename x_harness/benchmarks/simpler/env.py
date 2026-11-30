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

"""SimplerEnv episode runner: env, camera, executing validated actions, success, video.

The Episode interface of this package's simulator adapters on SimplerEnv's visual-matching tasks (SAPIEN 2,
ManiSkill2_real2sim allenzren fork). One SimEnv per unit (make_env); every Episode resets the unit's env
for its episode code exactly as SimplerEnv's evaluator does (build.EnvCache: build_maniskill2_env(..., obs_mode
"rgbd", the official overlay image), env.reset(options={"robot_init_options", "obj_init_options"})).

Robots: WidowX 250 (Bridge units, 5 Hz control) and the Google robot (Fractal units, 3 Hz), with the controllers of
SimplerEnv's evaluation (tasks.WIDOWX_CONTROL / GOOGLE_CONTROL). Env action: [dx, dy, dz, axis-angle (3), gripper]
in the robot's base frame (raw metres and radians, no normalization):
  WidowX  arm_pd_ee_target_delta_pose_align2: the delta acts on the controller's previous target pose (rotation
          about the end effector's current position); gripper_pd_joint_pos: absolute, -1 closed .. +1 open.
  Google  arm_pd_ee_delta_pose_align_interpolate_by_planner: the delta acts on the measured end-effector pose;
          gripper_pd_joint_target_delta_pos_interpolate_by_planner: a delta of the finger target (+ closes), clipped
          at the joint limits; |delta| < 1e-3 keeps the target.
arm_action converts a goal pose of the end effector into the delta that sends each controller's target exactly there
(no windup of the WidowX target), gripper_action a gripper command g (+1 open .. -1 closed) into the env's gripper
value (Google: the delta that moves the finger target toward closedness (1 - g) / 2).

Budget = the official step cap (tasks.TASKS[unit]["horizon"]: 60 Bridge, 120 eggplant, 80 Google). Success =
SimplerEnv's: the env's success flag at the LAST step of the episode (the evaluator reads it after the step cap). So
an episode always runs to its budget: "done" holds the robot still (gripper command kept) for the remaining steps,
and success is read at the last one. success_once (any step) and true_success_step are diagnostics for the caller.
With hide_success=True ep.success stays False. A simulator exception records sim_error and raises InfrastructureError
(never scored as a policy failure).

Action frame: the robot's base frame (the articulation's root pose, the frame of the controllers and of
obs["agent"]["eef_pos"]): x forward, y left, z up, metres. T_wa = the root pose, T_aw its inverse.

Camera: "front" = the task's overlay camera (Bridge 3rd_view_camera, Google overhead_camera) at its native size: the
RGB image is the composite the VLA sees (the real photo with the simulated robot and task objects drawn over it);
depth is the simulator's (int16 mm; 0 on unknown pixels and on the robot's own pixels, from the actor segmentation
restricted to the robot's links); K = intrinsic_cv; T_w2c = extrinsic_cv (OpenCV world-to-camera) composed with T_wa,
so 3D points come out in the action frame. One observation per env step (obs_mode "rgbd"); camera() reads the last.
The policy sees the same RGB image and eef_pos (vla.py).
"""
import contextlib
import time

import numpy as np

from x_harness.core.errors import InfrastructureError

from . import primitives as P
from .build import EnvCache
from .tasks import ALL_TASKS, SEED_MAP, TASKS, episode_spec
from .vla import EXEC_STEPS, Gripper

MAX_DEPTH_M = 5.0
INSTRUCTION_MAX_CHARS = 200
NOT_OBJECTS = ("ground", "goal_site", "", "arena")   # base_env.get_obs's list of actors that are not objects


def _mat(pose):
    return np.asarray(pose.to_transformation_matrix(), dtype=np.float64)


class SimEnv:
    """make_env's object: the unit, hide_success, the env cache and the current episode's success records."""

    def __init__(self, task, hide_success=False):
        assert task in TASKS, task
        self.task, self.hide_success = task, bool(hide_success)
        self.cache = EnvCache()
        self.true_success_step, self.n_steps = None, 0

    def reset(self, code):
        self.true_success_step, self.n_steps = None, 0
        spec = episode_spec(self.task, code)
        env, obs, info = self.cache.reset(spec)
        return spec, env, obs

    def close(self):
        self.cache.close()


def make_env(task, hide_success=False):
    return SimEnv(task, hide_success=hide_success)


def env_seed_of(task, seed):
    """The episode code of a logical seed (tasks.SEED_MAP; KeyError for any other seed)."""
    return int(SEED_MAP[task][int(seed)])


class Episode:
    def __init__(self, env, task, seed, video=False, raw_seed=False):
        """raw_seed=True (tests only): seed is the episode code itself, no mapping."""
        assert isinstance(env, SimEnv) and env.task == task, (task, getattr(env, "task", None))
        self.env, self.task, self.seed = env, task, int(seed)
        self.env_seed = self.seed if raw_seed else env_seed_of(task, self.seed)
        self.spec = ALL_TASKS[task]
        self.family = self.spec["family"]
        self.robot = self.spec["robot"]
        self.budget = int(self.spec["horizon"])
        self.episode_spec, self.genv, self.obs = env.reset(self.env_seed)
        self.raw = self.genv.unwrapped
        self.sim = self.raw
        self.agent = self.raw.agent
        self.arm_ctrl = self.agent.controller.controllers["arm"]
        self.grip_ctrl = self.agent.controller.controllers["gripper"]
        self.T_wa = _mat(self.agent.robot.pose)
        self.T_aw = np.linalg.inv(self.T_wa)
        self.robot_geoms = np.array(sorted(int(l.id) for l in self.agent.robot.get_links()), dtype=np.int64)
        self.robot_ids = self.robot_geoms
        self.cam = self.spec["camera"]
        text = self.raw.get_language_instruction()
        assert isinstance(text, str) and text.strip() and len(text) <= INSTRUCTION_MAX_CHARS, text
        self._instruction = text.strip()
        self.steps, self.success, self.success_step, self.done_called = 0, False, None, False
        self.success_once, self.success_last = False, False
        self.sim_error = None
        self.gripper_cmd = 1.0 if self.closedness() < 0.5 else -1.0
        self.vla_gripper = Gripper(self.family)
        self._refusing = False
        self.vla = None  # vla.VLAClient, made on the first policy action
        self.frames = [] if video else None
        self._frame()
        self.actions = []

    # frames ------------------------------------------------------------------------------------------------------
    def to_action(self, p_world):
        p = np.asarray(p_world, dtype=np.float64).reshape(3)
        return self.T_aw[:3, :3] @ p + self.T_aw[:3, 3]

    def rot_to_action(self, R_world):
        return self.T_aw[:3, :3] @ np.asarray(R_world, dtype=np.float64)

    def ee_pose(self):
        """(xyz, R) of the end-effector link in the action frame (the controllers' ee_pose_at_base)."""
        T = _mat(self.arm_ctrl.ee_pose_at_base)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def tcp_pose(self):
        """(xyz, R) of the TCP in the action frame; R columns = TCP axes (z approach, y finger-closing)."""
        p, R = self.ee_pose()
        return p, R @ P.EE_TO_TCP[self.family]

    def closedness(self):
        """SimplerEnv's gripper_closedness: 0 open .. 1 closed (the fingers' joint positions)."""
        return float(np.asarray(self.agent.gripper_closedness).reshape(-1)[0])

    def target_closedness(self):
        """Google: the finger target's closedness (the gripper controller's last drive target)."""
        ctrl = self.grip_ctrl
        q = getattr(ctrl, "_last_drive_qpos_targets", None)
        if q is None:
            q = ctrl._target_qpos
        upper = np.asarray(self.agent.robot.get_qlimits(), dtype=np.float64)[ctrl.joint_indices, 1]
        return float(np.mean(np.asarray(q, dtype=np.float64).reshape(-1) / upper))

    def arm_action(self, goal_p, goal_R):
        """The 6-D arm delta that sends the arm controller's target to the end-effector pose (goal_p, goal_R)."""
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = goal_R, goal_p
        if self.family == "google":   # ee_align on the measured pose: R_t = R_d R_prev, p_t = p_prev + d_p
            prev = _mat(self.arm_ctrl.ee_pose_at_base)
            return np.concatenate([G[:3, 3] - prev[:3, 3], P.rotvec(G[:3, :3] @ prev[:3, :3].T)])
        # ee_align2 on the previous target: T_t = Tc D Tc^-1 T_prev, Tc = the translation to the current ee position
        prev = _mat(self.arm_ctrl._target_pose)
        Tc = np.eye(4)
        Tc[:3, 3] = _mat(self.arm_ctrl.compute_fk(self.arm_ctrl.qpos))[:3, 3]
        D = np.linalg.inv(Tc) @ G @ np.linalg.inv(prev) @ Tc
        return np.concatenate([D[:3, 3], P.rotvec(D[:3, :3])])

    def gripper_action(self, g):
        g = float(np.clip(g, -1.0, 1.0))
        if self.family == "bridge":
            return g
        a = P.MACRO_GRIP_GAIN * ((1.0 - g) / 2.0 - self.target_closedness())
        a = float(np.clip(a, -1.0, 1.0))
        return 0.0 if abs(a) < P.GRIP_DEADBAND else a

    def tcp_row(self, tcp_xyz, R_tcp, g):
        """The env action that moves the TCP's commanded pose to (tcp_xyz, R_tcp) with gripper command g."""
        R_ee = np.asarray(R_tcp, dtype=np.float64) @ P.EE_TO_TCP[self.family].T
        return np.concatenate([self.arm_action(np.asarray(tcp_xyz, dtype=np.float64), R_ee), [self.gripper_action(g)]])

    def hold_row(self, g):
        return np.concatenate([np.zeros(6), [self.gripper_action(g)]])

    # observations --------------------------------------------------------------------------------------------
    def _images(self):
        return self.obs["image"][self.cam]

    def camera_pose(self):
        """(centre, R_wc OpenCV) of the camera in the action frame."""
        E = np.asarray(self.obs["camera_param"][self.cam]["extrinsic_cv"], dtype=np.float64).reshape(-1, 4)[:3]
        T_cw = np.eye(4)
        T_cw[:3] = E
        T_ca = T_cw @ self.T_wa
        R = T_ca[:3, :3].T
        return -R @ T_ca[:3, 3], R

    def camera(self, name="front", segmentation=False):
        """{"rgb", "depth" (int16 mm, 0 = unknown or robot), "K", "T_w2c" (3x4 OpenCV, action frame)}, copied."""
        assert name == "front", name
        im = self._images()
        rgb = np.ascontiguousarray(np.asarray(im["rgb"])[..., :3], dtype=np.uint8)
        z = np.asarray(im["depth"], dtype=np.float64).reshape(rgb.shape[:2])
        actor = np.asarray(im["Segmentation"])[..., 1].astype(np.int64)
        robot = np.isin(actor, self.robot_geoms)
        bad = ~np.isfinite(z) | (z <= 0) | (z >= MAX_DEPTH_M) | robot
        depth = np.where(bad, 0.0, np.round(z * 1000.0)).astype(np.int16)
        E = np.asarray(self.obs["camera_param"][self.cam]["extrinsic_cv"], dtype=np.float64).reshape(-1, 4)[:3]
        T_cw = np.eye(4)
        T_cw[:3] = E
        T_w2c = (T_cw @ self.T_wa)[:3].copy()
        K = np.asarray(self.obs["camera_param"][self.cam]["intrinsic_cv"], dtype=np.float64).reshape(3, 3).copy()
        out = {"rgb": rgb, "depth": depth, "K": K, "T_w2c": T_w2c}
        if segmentation:   # [5, actor id]: MuJoCo-style (object type, id) channels
            out["segmentation"] = np.stack([np.full_like(actor, 5), actor], axis=-1)
        return out

    def camera_names(self):
        return ["front"]

    def vla_observation(self):
        """The policy's inputs as the checkpoints' own evaluators build them: the overlay camera's
        RGB image (simpler_env's get_image_from_maniskill2_obs_dict) and obs["agent"]["eef_pos"]."""
        from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
        return get_image_from_maniskill2_obs_dict(self.genv, self.obs), np.asarray(self.obs["agent"]["eef_pos"])

    def tcp_state(self):
        p, R = self.tcp_pose()
        yaw, pitch, roll = P.tcp_angles(P.mat_to_quat(R))
        c = self.closedness()
        return {"xyz": [round(float(v), 4) for v in p], "yaw_deg": round(yaw, 2), "pitch_deg": round(pitch, 2),
                "roll_deg": round(roll, 2), "gripper_closedness": round(c, 4),
                "holding": P.is_grasping(self.family, c), "gripper_command": self.gripper_cmd}

    @property
    def instruction(self):
        """This episode's SimplerEnv instruction (the env's get_language_instruction() after the reset)."""
        return self._instruction

    @property
    def control_hz(self):
        return float(self.spec["control_freq"])

    @property
    def over(self):
        return self.done_called or self.steps >= self.budget or self.sim_error is not None

    def meta(self):
        p, _ = self.camera_pose()
        K = np.asarray(self.obs["camera_param"][self.cam]["intrinsic_cv"], dtype=np.float64).reshape(3, 3)
        h, w = np.asarray(self._images()["rgb"]).shape[:2]
        cams = {"front": {"xyz": [round(float(v), 4) for v in p], "fx": round(float(K[0, 0]), 3),
                          "fy": round(float(K[1, 1]), 3), "hw": [int(h), int(w)], "sim_camera": self.cam}}
        return {"robot": self.robot, "cameras": self.camera_names(), "budget": self.budget,
                "control_hz": round(self.control_hz, 6), "horizon": int(self.spec["horizon"]),
                "env_seed": self.env_seed, "env_name": self.spec["env_name"], "family": self.family,
                "kind": self.episode_spec["kind"], "instruction": self._instruction, "camera_poses": cams,
                "vla_exec_steps": EXEC_STEPS[self.family]}

    # execution -----------------------------------------------------------------------------------------------
    def _frame(self):
        if self.frames is not None:
            try:
                self.frames.append(np.asarray(self._images()["rgb"])[..., :3].astype(np.uint8).copy())
            except Exception:  # noqa: BLE001  (video only)
                pass

    @contextlib.contextmanager
    def refusing(self):
        """Every motion (contract.MOTIONS) fails as "unreachable" and the robot holds 1 env step."""
        before, self._refusing = self._refusing, True
        try:
            yield
        finally:
            self._refusing = before

    def step_env(self, row):
        """One env step with a 7-D env action; a simulator exception raises InfrastructureError."""
        row = np.asarray(row, dtype=np.float64).reshape(-1).copy()
        assert row.shape == (P.ACTION_DIM,) and np.isfinite(row).all(), row
        assert self.steps < self.budget, (self.steps, self.budget)
        try:
            self.obs, _, terminated, truncated, info = self.genv.step(row)
        except Exception as exc:  # noqa: BLE001  (simulator failure: never scored as a program failure)
            self.sim_error = f"{type(exc).__name__}: {exc}"[:300]
            raise InfrastructureError(f"simpler: simulator failed during step: {self.sim_error}") from exc
        self.steps += 1
        self.env.n_steps = self.steps
        self._frame()
        ok = bool(terminated)
        if ok:
            self.success_once = True
            if self.env.true_success_step is None:
                self.env.true_success_step = self.steps
        if self.steps >= self.budget:
            assert truncated, "the env did not truncate at its step cap"
            self.success_last = ok
            if not self.env.hide_success and ok:
                self.success, self.success_step = True, self.steps

    def _fill(self):
        """done: hold still (gripper command kept) until the budget, so success is read at the last step."""
        n = 0
        while not (self.steps >= self.budget or self.sim_error is not None):
            self.step_env(self.hold_row(self.gripper_cmd))
            n += 1
        return n

    def execute(self, action):
        """Run one validated action (contract.validate_action) to completion or budget end."""
        started, step0 = time.monotonic(), self.steps
        if action["control"] == "done":
            n = self._fill()
            self.done_called = True
            report = {"control": "done", "status": "done", "steps": n}
        else:
            run = P.PrimitiveRun(self, action, self.gripper_cmd, refused=self._refusing)
            while not self.over:
                row = run.next_row()
                if row is None:
                    break
                self.step_env(row)
            self.gripper_cmd = run.gripper_cmd
            report = run.report()
        report.update(env_step=self.steps, success=self.success, wall_s=round(time.monotonic() - started, 2))
        if self.sim_error is not None:
            report["sim_error"] = self.sim_error
        self.actions.append({"action": action, "report": report, "start_step": step0})
        return report

    def summary(self):
        return {"task": self.task, "seed": self.seed, "robot": self.robot, "success": self.success,
                "success_step": self.success_step, "steps": self.steps, "budget": self.budget,
                "done_called": self.done_called, "n_actions": len(self.actions), "env_seed": self.env_seed,
                "sim_error": self.sim_error}

    def write_video(self, path, fps=None):
        if not self.frames:
            return None
        import imageio.v2 as imageio
        imageio.mimwrite(str(path), self.frames, fps=fps or self.control_hz, macro_block_size=1)
        return str(path)

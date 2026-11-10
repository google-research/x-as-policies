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

"""Demo and per-chunk frames reach trackers as public observations; oracle labels do not."""
import sys
from types import SimpleNamespace

import numpy as np

from avo_vla.harness.contracts import runtime_observation
from avo_vla.harness.policy_adapter import PolicyAdapter
from test_harness_reliability import execution_env


def frame(value):
    return np.full((256, 256, 3), value, dtype=np.uint8)


class FakeRunner:
    render_device = None

    def __init__(self, env_id, video_dir, max_steps, dataset):
        self.env_id, self.env, self.info = env_id, None, {"grounded_subgoal_online": "pick up the cube at <1, 2>"}
    def make_env(self, episode_id):
        self.episode_id = episode_id
        if self.render_device is not None:
            self.env = SimpleNamespace(unwrapped=SimpleNamespace(_render_device=self.render_device))
    def get_init_obs(self):
        return {"images": [frame(i) for i in range(5)], "wrist_images": [frame(0)] * 5,
                "states": [np.zeros(8, dtype=np.float32)] * 5, "task_goal": "find the cube"}
    def close_env(self):
        self.env = None


class State:
    def __init__(self): self.image_buffer, self.state_buffer, self.exec_start_idx = [], [], 0
    def add_observation(self, image, wrist, state): self.image_buffer.append(image); self.state_buffer.append(state)
    def clear_buffers(self): self.image_buffer, self.state_buffer = [], []


def reset_env_tool(tmp_path, monkeypatch, runner=FakeRunner):
    from avo_vla.tools.env_tools import RoboMMEEnvTool
    monkeypatch.setitem(sys.modules, "env_runner", SimpleNamespace(EnvRunner=runner))
    monkeypatch.setitem(sys.modules, "utils", SimpleNamespace(EpisodeState=State, TASK_WITH_VIDEO_DEMO=["VideoUnmask"],
        pack_buffer=lambda images, states, start: {"images": images}))
    env = RoboMMEEnvTool(video_dir=str(tmp_path), adapter=PolicyAdapter())
    env.policy_client = SimpleNamespace(reset=lambda seed: None, add_buffer=lambda data: {"add_buffer_finished": True})
    return env


def test_reset_exposes_every_pre_execution_frame(tmp_path, monkeypatch):
    env = reset_env_tool(tmp_path, monkeypatch)
    obs = env.reset_env("VideoUnmask", 3)
    assert [int(f[0, 0, 0]) for f in obs["demo_frames"]] == [0, 1, 2, 3]
    assert int(obs["front_image"][0, 0, 0]) == 4
    public = runtime_observation(obs)
    assert len(public["demo_frames"]) == 4 and "grounded_subgoal_online" not in public


class ProprioRunner(FakeRunner):
    """Its env's reset and step return RoboMME obs dicts, which the upstream runner reduces."""
    def make_env(self, episode_id):
        super().make_env(episode_id)
        def obs(eef, fingers):
            return {"eef_state_list": [np.asarray(eef, dtype=np.float64)], "gripper_state_list": [np.asarray(fingers)]}
        self.env = SimpleNamespace(reset=lambda: (obs(np.arange(6.0), [0.01, 0.02]), {}),
                                   step=lambda action: (obs(np.arange(6.0) + 1, [0.0, 0.005]), 0, False, False, {}))
    def get_init_obs(self):
        self.env.reset()
        return super().get_init_obs()


def test_proprio_is_captured_from_the_raw_obs_when_asked(tmp_path, monkeypatch):
    import pytest
    from avo_vla.harness.contracts import InfrastructureError
    env = reset_env_tool(tmp_path, monkeypatch, ProprioRunner)
    env.reset_env("BinFill", 0)
    with pytest.raises(InfrastructureError, match="capture_proprio"):
        env.proprio()
    env.capture_proprio = True
    env.reset_env("BinFill", 0)
    assert env.proprio() == {"eef": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "gripper_width": 0.03}
    env.env_runner.env.step(None)
    assert env.proprio() == {"eef": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "gripper_width": 0.005}
    env.reset_env("RouteStick", 0)
    assert env.proprio()["gripper_width"] is None


def test_execute_returns_every_executed_frame(tmp_path, monkeypatch):
    env, _ = execution_env(tmp_path, monkeypatch, max_steps=40)
    counter = iter(range(1, 100))
    # One reused render buffer: frames must be copied, or later steps rewrite earlier ones.
    buffer = np.zeros((8, 8, 3), dtype=np.uint8)
    state = np.zeros_like(np.asarray(env.current_state, dtype=np.float32))
    def step(action):
        buffer[:] = state[:] = next(counter)
        return (buffer, env.current_wrist_img, state), False, "unknown"
    env.env_runner.step = step
    result = env.execute_subgoal("pick up the cube", 16)
    assert [int(f[0, 0, 0]) for f in result["chunk_frames"]] == list(range(1, 17))
    assert [int(s[0]) for s in result["chunk_states"]] == list(range(1, 17))
    assert len(result["sampled_keyframes"]) < 16
    public = runtime_observation(result)
    assert len(public["chunk_frames"]) == 16 and len(public["chunk_states"]) == 16


def test_one_render_context_serves_every_simulator(tmp_path, monkeypatch):
    # SAPIEN makes a new Vulkan instance for each env built after the last one closed, and the
    # 28th in a process fails on the cluster GPUs; one held RenderSystem keeps a single context.
    import avo_vla.tools.env_tools as env_tools
    made = []
    monkeypatch.setitem(sys.modules, "sapien", SimpleNamespace(render=SimpleNamespace(
        RenderSystem=lambda device: made.append(device) or object())))
    monkeypatch.setattr(env_tools, "_RENDER_CONTEXT", None)
    env_tools.hold_render_context(None)
    env_tools.hold_render_context(SimpleNamespace(unwrapped=SimpleNamespace(_render_device=None)))
    assert made == [] and env_tools._RENDER_CONTEXT is None

    class RenderingRunner(FakeRunner):
        render_device = "cuda"
    env = reset_env_tool(tmp_path, monkeypatch, RenderingRunner)
    for episode in range(3):
        env.reset_env("BinFill", episode)
        env.close()
    assert made == ["cuda"] and env_tools._RENDER_CONTEXT is not None

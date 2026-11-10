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

"""Runtime observations never implicitly contain simulator diagnostic state."""

class InfrastructureError(RuntimeError):
    """Transport/environment error; exclude from policy scores."""

class RecoverableInfrastructureError(InfrastructureError):
    """Transient failure after bounded attempts; search may continue within budget."""

class CandidateError(RuntimeError):
    """Tracker contract error."""

class ToolInputError(ValueError):
    """A tracker passed invalid input to a perception tool (arm I6-fm): raised inside the tracker as
    ValueError, never an infrastructure failure, so a tracker bug cannot drop its episode from scoring."""

OBSERVATION_KEYS = frozenset({
    "task_name", "task_goal", "episode_id", "first_frame", "demo_frames", "front_image",
    "wrist_image", "robot_state", "sampled_keyframes", "chunk_frames", "chunk_states", "executed_steps",
    "total_steps", "stop_flag", "success_flag", "status", "visual_verification",
    "action_status", "episode_status", "execution",
    # Present only when the env tool runs with capture_camera (arm I6-fm).
    "front_depth", "front_camera_intrinsic", "front_camera_extrinsic",
})

def runtime_observation(data, oracle=False):
    return dict(data) if oracle else {k: v for k, v in data.items() if k in OBSERVATION_KEYS}

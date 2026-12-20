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

"""Client of the SimplerEnv policy server and the checkpoints' gripper conventions (NumPy only).
See ``x_harness.benchmarks.simpler.vla_server`` for a minimal reference HTTP ``POST /act`` server wrapper.

The server returns chunks of 4 actions [xyz, axis-angle, raw gripper g]; the client maps g as the checkpoints' own
evaluation adapters do and runs the first EXEC_STEPS actions of each chunk:
  bridge (INT-ACT BridgeSimplerAdapter.postprocess_gripper): 2 * (g > 0.5) - 1 (absolute: -1 close, +1 open);
         action_step 4 = the whole chunk.
  google (open-pi-zero EDRSimplerAdapter.postprocess_gripper): relative = -(2g - 1); sticky: the first |relative| >
         0.5 is repeated for 15 actions, then released. The state is per episode and advances over all 4 actions of
         every chunk, executed or not, as the adapter's postprocess does; act_steps 2.
"""
import base64
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np

from x_harness.core.errors import InfrastructureError

CHUNK, ACTION_DIM = 4, 7
EXEC_STEPS = {"bridge": 4, "google": 2}
STICKY_REPEAT = 15
TIMEOUT_S = 60.0


class VLAError(InfrastructureError):
    pass


class Gripper:
    """Per-episode gripper mapping of one family."""

    def __init__(self, family):
        assert family in EXEC_STEPS, family
        self.family = family
        self.sticky_on, self.repeat, self.sticky = False, 0, 0.0

    def map(self, g):
        if self.family == "bridge":
            return 2.0 * (float(g) > 0.5) - 1.0
        rel = -(float(g) * 2 - 1)
        if abs(rel) > 0.5 and not self.sticky_on:
            self.sticky_on, self.sticky = True, rel
        if self.sticky_on:
            self.repeat += 1
            rel = self.sticky
        if self.repeat == STICKY_REPEAT:
            self.sticky_on, self.repeat, self.sticky = False, 0, 0.0
        return rel

    def env_actions(self, chunk):
        """The env actions of a server chunk (all rows mapped in order), of which the caller runs EXEC_STEPS."""
        chunk = np.asarray(chunk, dtype=np.float64).reshape(CHUNK, ACTION_DIM).copy()
        for row in chunk:
            row[6] = self.map(row[6])
        return chunk


class VLAClient:
    """POST /act {"task", "image", "eef_pos"} -> 4 x 7 chunk; errors raise error_cls (VLAError by default)."""

    def __init__(self, url=None, error_cls=VLAError):
        self.error_cls = error_cls
        self.url = (url or os.environ.get("XHARNESS_POLICY_URL") or "").rstrip("/")
        if not self.url:
            raise error_cls("XHARNESS_POLICY_URL is not set: no policy server address (docs/policies_and_tools.md)")
        self.calls, self.seconds = 0, 0.0

    def health(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=10) as resp:
                return json.loads(resp.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise self.error_cls(f"VLA server {self.url}/health failed: {exc}") from exc

    def act(self, rgb, eef_pos, task):
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        payload = {"task": str(task), "eef_pos": [float(v) for v in np.asarray(eef_pos).reshape(-1)],
                   "image": {"shape": list(rgb.shape), "data": base64.b64encode(rgb.tobytes()).decode()}}
        req = urllib.request.Request(self.url + "/act", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                out = json.loads(resp.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise self.error_cls(f"VLA server {self.url} failed: {exc}") from exc
        finally:
            self.calls += 1
            self.seconds += time.monotonic() - started
        if isinstance(out, dict) and out.get("error"):
            raise self.error_cls(f"VLA server {self.url} error: {out['error']}")
        actions = np.asarray(out.get("actions") if isinstance(out, dict) else None, dtype=np.float64)
        if actions.shape != (CHUNK, ACTION_DIM) or not np.isfinite(actions).all():
            raise self.error_cls(f"VLA server returned actions of shape {actions.shape}")
        return actions

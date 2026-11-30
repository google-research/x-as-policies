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
"""Server profiles: the identity pin between policy code and the policy server it was written for.

A profile is a JSON file:

    {"task": "two_bin",
     "metadata": {"release": "...", "checkpoint": "...", "norm_sha256": "...", "dataset": "...",
                  "prompts": ["open left bin", "open right bin", ...]}}

"metadata" lists the keys your policy server reports in its handshake and the values it must report. The runner
refuses to start when the server's metadata differs in any of them (wire.check_metadata), and policy code may only
use the prompts listed here. Pin at least the checkpoint, the hash of its normalization statistics, and the
prompts: a wrong checkpoint that still answers is the failure this exists to stop.

No profile ships with this package: the checkpoint names and hashes of a lab are its own. Write the profile of your
server once (print its metadata, copy the identifying keys) and keep it next to your programs.
"""
import json

from .tasks import TASKS

REQUIRED = ("prompts",)
RECOMMENDED = ("checkpoint", "norm_sha256")


def check_profile(profile):
    """The profile dict, checked: a known task, a metadata dict with a non-empty list of distinct prompts, and no
    key of the common wire contract overridden."""
    from .wire import COMMON_METADATA
    if not isinstance(profile, dict) or profile.get("task") not in TASKS:
        raise ValueError(f"a profile needs \"task\": one of {sorted(TASKS)}")
    meta = profile.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError("a profile needs a \"metadata\" dict: what the policy server must report")
    prompts = meta.get("prompts")
    if (not isinstance(prompts, list) or not prompts or len(set(prompts)) != len(prompts)
            or not all(isinstance(p, str) and p.strip() for p in prompts)):
        raise ValueError("profile metadata needs \"prompts\": a non-empty list of distinct non-empty strings")
    clash = sorted(k for k in meta if k in COMMON_METADATA and meta[k] != COMMON_METADATA[k])
    if clash:
        raise ValueError(f"profile metadata contradicts the wire contract in {clash}")
    return profile


def load_profile(path):
    """The checked profile of a JSON file."""
    with open(path, encoding="utf-8") as f:
        return check_profile(json.load(f))


def unpinned(profile):
    """The recommended identity keys a profile does not pin (the runner prints them as a warning)."""
    return [k for k in RECOMMENDED if k not in profile["metadata"]]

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

"""Pinned XLA kernel selection for policy servers.

When a process first compiles the policy, XLA autotunes each GPU convolution and matmul by timing
candidate kernels, and near-tied candidates win by timing noise. Every server process therefore
picked one of several numerically different kernel sets: the first action chunk of the same
(episode, seed, prompt) took at least 6 distinct values across processes while staying fixed
within a process (runs/debug/det_probe*). Loading one recorded set of autotune results makes every
process choose the same kernels at full speed. Requiring complete results turns a kernel missing
from the recording into a compile error instead of a silent fallback to fresh autotuning.
Disabling autotuning (--xla_gpu_autotune_level=0) is also deterministic but doubles inference time.

The recording is keyed by checkpoint run and holds GPU-model-specific entries; record it with
scripts/record_policy_autotune.py. The server and the client derive the same numerics id from
its bytes, so a rollout's identity changes whenever the pinned kernels do.
"""
import hashlib
import os
from pathlib import Path
import sys

AUTOTUNE_DIR = Path(__file__).resolve().parents[1] / "config" / "xla_autotune"
UNPINNED = "unpinned"


def autotune_file(policy_type, checkpoint):
    return AUTOTUNE_DIR / f"{policy_type}__{Path(checkpoint).resolve().parent.name}.textproto"


def numerics_id(path):
    return "xla_autotune:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def expected_numerics(policy_type, checkpoint):
    path = autotune_file(policy_type, checkpoint)
    return numerics_id(path) if path.is_file() else UNPINNED


def configure(policy_type, checkpoint, record=None):
    """Set XLA_FLAGS for this process and return its numerics id. Call before importing JAX."""
    if "jax" in sys.modules:
        raise RuntimeError("Configure policy numerics before JAX is imported")
    existing = os.environ.get("XLA_FLAGS", "")
    if "autotune" in existing:
        raise ValueError(f"XLA_FLAGS already controls autotuning: {existing}")
    if record:
        flags, ident = [f"--xla_gpu_dump_autotune_results_to={Path(record).resolve()}"], UNPINNED
    else:
        path = autotune_file(policy_type, checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"No pinned XLA autotune results at {path}; "
                                    "record them with scripts/record_policy_autotune.py")
        flags = [f"--xla_gpu_load_autotune_results_from={path}",
                 "--xla_gpu_require_complete_aot_autotune_results=true"]
        ident = numerics_id(path)
    os.environ["XLA_FLAGS"] = " ".join([existing, *flags]).strip()
    return ident

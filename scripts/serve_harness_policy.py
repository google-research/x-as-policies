#!/usr/bin/env python3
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

"""Serve an existing checkpoint with explicit per-episode seed acknowledgements."""
import argparse
import asyncio
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "robomme_policy_learning/src"))

def prepare_policy_directory(checkpoint):
    # Upstream history-config paths are relative to the policy repository.
    checkpoint = Path(checkpoint).resolve()
    policy_root = Path(os.environ.get("ROBOMME_POLICY_ROOT") or (ROOT / "robomme_policy_learning"))
    if policy_root.is_dir():
        os.chdir(policy_root)
    return checkpoint

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--policy_type", default="mme_vla_suite", choices=["mme_vla_suite", "pi05_baseline"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ready_file", help="Write {port, pid} here once listening; pair with --port 0")
    parser.add_argument("--record_autotune", help="Autotune freshly and write the results here instead of "
                        "loading the pinned ones; the server then reports unpinned numerics")
    args = parser.parse_args()
    from avo_vla.tools.policy_numerics import configure
    numerics = configure(args.policy_type, args.checkpoint, args.record_autotune)
    checkpoint = prepare_policy_directory(args.checkpoint)
    from mme_vla_suite.policies.policy_config import create_trained_policy
    from mme_vla_suite.training.config import get_config
    from avo_vla.tools.seeded_policy_server import serve
    policy = create_trained_policy(get_config(args.policy_type), checkpoint, seed=7)
    config = policy.config
    representation = getattr(config, "representation_type", None)
    metadata = {"checkpoint": str(checkpoint), "policy_type": args.policy_type,
                "seeded_reset": True, "representation_type": representation,
                "streaming_history_buffer": representation in ("perceptual", "recurrent"),
                "symbolic_subgoals": representation == "symbolic", "numerics": numerics}
    asyncio.run(serve(policy, metadata, args.host, args.port, args.ready_file))

if __name__ == "__main__":
    main()

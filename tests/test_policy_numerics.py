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

import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from avo_vla.harness.contracts import InfrastructureError
from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
from avo_vla.tools import policy_numerics
from avo_vla.tools.seeded_policy_server import HISTORY_CHUNKS, SeededPolicyProtocol, history_chunks

LOAD, REQUIRE, DUMP = ("--xla_gpu_load_autotune_results_from=", "--xla_gpu_require_complete_aot_autotune_results=true",
                       "--xla_gpu_dump_autotune_results_to=")


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    """A checkpoint with a recorded autotune file, in a clean XLA/JAX process state."""
    monkeypatch.setattr(policy_numerics, "AUTOTUNE_DIR", tmp_path / "tune")
    monkeypatch.setenv("XLA_FLAGS", "")
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    checkpoint = tmp_path / "grounded-run" / "79999"
    checkpoint.mkdir(parents=True)
    recording = tmp_path / "tune" / "mme_vla_suite__grounded-run.textproto"
    recording.parent.mkdir()
    recording.write_text('version: 3\nresults { hlo: "a" }\n')
    return checkpoint, recording


def test_configure_loads_the_recording_and_requires_it_complete(pinned):
    checkpoint, recording = pinned
    ident = policy_numerics.configure("mme_vla_suite", str(checkpoint))
    flags = os.environ["XLA_FLAGS"].split()
    assert flags == [f"{LOAD}{recording}", REQUIRE]
    assert ident == policy_numerics.numerics_id(recording) == policy_numerics.expected_numerics("mme_vla_suite", checkpoint)
    assert ident != policy_numerics.UNPINNED
    recording.write_text('version: 3\nresults { hlo: "b" }\n')
    assert policy_numerics.expected_numerics("mme_vla_suite", checkpoint) != ident


def test_configure_refuses_to_run_unpinned(pinned, tmp_path):
    other = tmp_path / "other-run" / "79999"
    with pytest.raises(FileNotFoundError, match="record_policy_autotune"):
        policy_numerics.configure("mme_vla_suite", str(other))
    assert os.environ["XLA_FLAGS"] == ""
    assert policy_numerics.expected_numerics("mme_vla_suite", other) == policy_numerics.UNPINNED
    assert policy_numerics.expected_numerics("pi05_baseline", pinned[0]) == policy_numerics.UNPINNED


def test_record_mode_autotunes_freshly_and_reports_unpinned(pinned, tmp_path):
    ident = policy_numerics.configure("mme_vla_suite", str(tmp_path / "new-run" / "79999"), record=tmp_path / "out.textproto")
    assert ident == policy_numerics.UNPINNED
    assert os.environ["XLA_FLAGS"].split() == [f"{DUMP}{tmp_path / 'out.textproto'}"]


def test_configure_keeps_other_flags_and_rejects_competing_autotune_settings(pinned, monkeypatch):
    checkpoint, recording = pinned
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/tmp/x")
    policy_numerics.configure("mme_vla_suite", str(checkpoint))
    assert os.environ["XLA_FLAGS"].split() == ["--xla_dump_to=/tmp/x", f"{LOAD}{recording}", REQUIRE]
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=0")
    with pytest.raises(ValueError, match="autotun"):
        policy_numerics.configure("mme_vla_suite", str(checkpoint))


def test_configure_after_jax_import_is_refused(pinned, monkeypatch):
    monkeypatch.setitem(sys.modules, "jax", ModuleType("jax"))
    with pytest.raises(RuntimeError, match="before JAX"):
        policy_numerics.configure("mme_vla_suite", str(pinned[0]))
    assert os.environ["XLA_FLAGS"] == ""


def test_server_pins_numerics_before_loading_the_policy(pinned, monkeypatch, tmp_path):
    import scripts.serve_harness_policy as server
    checkpoint, recording = pinned
    seen = {}

    def create(config, path, seed):
        seen["flags"] = os.environ["XLA_FLAGS"]
        return SimpleNamespace(config=SimpleNamespace(representation_type="symbolic"))

    async def serve(policy, metadata, host, port, ready_file=None):
        seen["metadata"] = metadata

    stubs = {"mme_vla_suite": {}, "mme_vla_suite.policies": {},
             "mme_vla_suite.policies.policy_config": {"create_trained_policy": create},
             "mme_vla_suite.training": {}, "mme_vla_suite.training.config": {"get_config": lambda name: name}}
    for name, attrs in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    import avo_vla.tools.seeded_policy_server as protocol
    monkeypatch.setattr(protocol, "serve", serve)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["serve", "--checkpoint", str(checkpoint)])
    server.main()
    assert seen["flags"].split() == [f"{LOAD}{recording}", REQUIRE]
    assert seen["metadata"]["numerics"] == policy_numerics.numerics_id(recording)


class RecordingPolicy:
    _seed = 0
    def reset(self): self.adds = []
    def add_buffer(self, obs): self.adds.append(obs)


def history(length):
    return {"add_buffer": True, "images": np.arange(length * 3).reshape(length, 1, 3), "state": np.arange(length * 8.0).reshape(length, 8),
            "exec_start_idx": 5}


def test_history_batches_split_into_the_closed_set_of_sizes():
    for length in range(0, 200):
        sizes = history_chunks(length)
        assert sum(sizes) == length and set(sizes) <= set(HISTORY_CHUNKS)
        assert sizes == sorted(sizes, reverse=True)
        assert sizes.count(8) <= 1 and sizes.count(4) <= 1 and sizes.count(2) <= 1 and sizes.count(1) <= 1
    assert history_chunks(37) == [16, 16, 4, 1]


def test_protocol_feeds_history_in_order_with_every_chunk_keeping_request_fields():
    protocol = SeededPolicyProtocol(RecordingPolicy())
    protocol.dispatch({"reset": True, "seed": 3})
    request = history(37)
    assert protocol.dispatch(request) == {"add_buffer_finished": True}
    adds = protocol.policy.adds
    assert [len(a["images"]) for a in adds] == [16, 16, 4, 1]
    assert [len(a["state"]) for a in adds] == [16, 16, 4, 1]
    assert np.array_equal(np.concatenate([a["images"] for a in adds]), request["images"])
    assert np.array_equal(np.concatenate([a["state"] for a in adds]), request["state"])
    assert all(a["exec_start_idx"] == 5 and a["add_buffer"] for a in adds)


def test_protocol_passes_empty_history_through_and_rejects_misaligned_history():
    protocol = SeededPolicyProtocol(RecordingPolicy())
    protocol.dispatch({"reset": True, "seed": 3})
    empty = history(0)
    protocol.dispatch(empty)
    assert protocol.policy.adds == [empty]
    bad = {**history(4), "state": np.zeros((3, 8))}
    with pytest.raises(ValueError, match="aligned"):
        protocol.dispatch(bad)
    assert protocol.policy.adds == [empty]


def fake_transport(monkeypatch, **metadata):
    from avo_vla.tools import env_tools
    class Transport:
        closed = False
        def __init__(self, *args): self.metadata = metadata
        def close(self): Transport.closed = True
    monkeypatch.setattr(env_tools, "PolicyTransport", Transport)
    return Transport


def test_client_refuses_a_server_with_other_numerics(tmp_path, monkeypatch):
    from avo_vla.tools.env_tools import RoboMMEEnvTool
    caps = PolicyCapabilities(checkpoint="/ckpt", numerics="xla_autotune:aaaa")
    served = {"checkpoint": "/ckpt", "policy_type": "mme_vla_suite", "streaming_history_buffer": True,
              "symbolic_subgoals": False}
    for numerics in ("xla_autotune:bbbb", "unpinned", None):
        transport = fake_transport(monkeypatch, **served, **({} if numerics is None else {"numerics": numerics}))
        env = RoboMMEEnvTool(video_dir=str(tmp_path), adapter=PolicyAdapter(caps))
        with pytest.raises(InfrastructureError, match="numerics"):
            env.connect_policy_server()
        assert env.policy_client is None and transport.closed
    fake_transport(monkeypatch, **served, numerics="xla_autotune:aaaa")
    env = RoboMMEEnvTool(video_dir=str(tmp_path), adapter=PolicyAdapter(caps))
    assert env.connect_policy_server() and env.policy_client is not None


def test_resolved_adapter_expects_the_recorded_numerics(pinned, tmp_path):
    from avo_vla.main import parse_args, resolve_adapter
    checkpoint, recording = pinned
    adapter = resolve_adapter(parse_args(["--dataset", "val", "--checkpoint", str(checkpoint)]))
    assert adapter.describe()["numerics"] == policy_numerics.numerics_id(recording)
    config = tmp_path / "adapter.json"
    config.write_text(json.dumps({"numerics": policy_numerics.numerics_id(recording)}))
    with pytest.raises(ValueError, match="identity"):
        resolve_adapter(parse_args(["--dataset", "val", "--checkpoint", str(checkpoint), "--adapter_config", str(config)]))


def test_installed_recordings_match_their_checkpoints():
    for path in sorted(policy_numerics.AUTOTUNE_DIR.glob("*.textproto")):
        policy_type, run = path.stem.split("__")
        assert policy_type in ("mme_vla_suite", "pi05_baseline")
        text = path.read_text()
        assert text.startswith("version: ") and text.count("results {") > 0
        assert policy_numerics.expected_numerics(policy_type, Path("/x") / run / "79999") == policy_numerics.numerics_id(path)

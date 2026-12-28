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
"""Tests for SFT trajectory export (`x_harness.harness.sft` and `scripts/export_hf_sft.py`)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

import _programs as P
from x_harness import cli
from x_harness.benchmarks import make_benchmark
from x_harness.core.errors import SplitViolation
from x_harness.harness.evolution import EvolutionLoop
from x_harness.harness.runner import evaluate
from x_harness.harness.sft import IMAGE_OMITTED, SCHEMA, SFTWriter
from x_harness.harness.vlm import ScriptedVLM

ROOT = Path(__file__).resolve().parents[1]


def _load_export_script():
    spec = importlib.util.spec_from_file_location("export_hf_sft", ROOT / "scripts" / "export_hf_sft.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sft_writer_enforces_split_discipline_and_image_omission(tmp_path):
    p = tmp_path / "sft.jsonl"
    writer = SFTWriter(p, include_images=True)
    with pytest.raises(SplitViolation):
        writer.record_turn("rescue", system="sys", user_parts="hi", assistant_text="ok", split="test")
    assert not p.exists()

    # With allow_test=True explicitly set, test records are permitted
    w_ok = SFTWriter(p, include_images=False, allow_test=True)
    import numpy as np
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    w_ok.record_turn("rescue", system="sys", user_parts=["look", img], assistant_text='{"control":"done"}', split="test")
    row = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    assert row["schema"] == SCHEMA and row["split"] == "test"
    assert IMAGE_OMITTED in row["messages"][1]["content"]

    # JPEG image parts preserve their MIME type (not hardcoded image/png)
    p_jpg = tmp_path / "sft_jpg.jsonl"
    SFTWriter(p_jpg, include_images=True).record_turn(
        "rescue", system="sys", user_parts=["look", {"jpeg": b"\xff\xd8\xff"}], assistant_text="ok", split="train",
    )
    jpg_row = json.loads(p_jpg.read_text(encoding="utf-8").splitlines()[0])
    img_blocks = [b for b in jpg_row["messages"][1]["content"] if b.get("type") == "image_url"]
    assert len(img_blocks) == 1 and img_blocks[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize("ending", [b"", b"\n", b"\r\n"])
def test_sft_append_preserves_the_last_record(tmp_path, ending):
    path = tmp_path / "sft.jsonl"
    first = SFTWriter(path).record_turn("evolution", system="", user_parts="café", assistant_text="one")
    complete = path.read_bytes().rstrip(b"\r\n")
    path.write_bytes(complete + ending)

    writer = SFTWriter(path)
    second = writer.record_turn("rescue", system="", user_parts="next", assistant_text="two")
    data = path.read_bytes()
    assert data.startswith(complete + (ending or b"\n"))
    assert [json.loads(line) for line in data.splitlines()] == [first, second]
    assert writer.count == 1


def test_sft_append_leaves_an_interrupted_record_on_its_own_line(tmp_path):
    path = tmp_path / "sft.jsonl"
    fragment = b'{"messages": [{"content": "\xc3'
    path.write_bytes(fragment)
    writer = SFTWriter(path)
    with pytest.raises(SplitViolation):
        writer.write({"split": "test"})
    assert path.read_bytes() == fragment and writer.count == 0

    row = writer.record_turn("rescue", system="", user_parts="next", assistant_text="ok")
    before, after = path.read_bytes().splitlines()
    assert before == fragment and json.loads(after) == row


def test_evolution_and_rescue_export_sft_and_cli_blocks_test_export(tmp_path, capsys):
    bench = make_benchmark("mock")
    sft_evo = tmp_path / "evo.jsonl"
    writer = SFTWriter(sft_evo, include_images=True)
    loop = EvolutionLoop(
        bench, "button_unmask_swap",
        ScriptedVLM([P.fenced(P.swap(track=False)), P.fenced(P.swap(track=True))]),
        seeds=[1000, 1001], rounds=1, start="draft", multimodal=True, sft_writer=writer,
    )
    loop.run()
    evo_rows = [json.loads(ln) for ln in sft_evo.read_text(encoding="utf-8").splitlines()]
    assert len(evo_rows) == 2
    assert evo_rows[0]["source"] == "evolution" and evo_rows[0]["metadata"]["round"] == 0
    assert evo_rows[1]["metadata"]["round"] == 1 and evo_rows[1]["metadata"]["accepted"] is True
    # Multimodal evolution user content includes image_url PNG data URIs
    assert isinstance(evo_rows[0]["messages"][1]["content"], list)
    assert any(b.get("type") == "image_url" for b in evo_rows[0]["messages"][1]["content"])

    # Semi-online rescue SFT export via evaluate() & CLI --export-sft
    sft_res = tmp_path / "rescue.jsonl"
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([
        "no",
        '{"control": "policy", "instruction": "pick up the red cube", "steps": 8}',
        '{"control": "done"}',
    ]), encoding="utf-8")
    weak_prog = tmp_path / "weak.py"
    weak_prog.write_text(
        "class Program:\n"
        "    def set_task(self, instruction, obs, vision): pass\n"
        "    def get_action(self): return {'control': 'done'}\n"
        "    def update_step(self, outcome, obs, vision): pass\n",
        encoding="utf-8",
    )
    code = cli.main([
        "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(weak_prog),
        "--tier", "semi_online", "--vlm-provider", "scripted", "--vlm-model", str(replies),
        "--seeds", "1000", "--export-sft", str(sft_res), "--sft-no-images",
    ])
    capsys.readouterr()
    assert code == 0
    res_rows = [json.loads(ln) for ln in sft_res.read_text(encoding="utf-8").splitlines()]
    assert len(res_rows) >= 1 and res_rows[0]["source"] == "rescue" and res_rows[0]["split"] == "train"
    assert res_rows[0]["metadata"]["seed"] == 1000 and res_rows[0]["metadata"]["episode_status"] is not None

    # CLI --export-sft on --split test fails fast with SplitViolation (exit 1)
    sft_test = tmp_path / "blocked.jsonl"
    code_bad = cli.main([
        "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(weak_prog),
        "--split", "test", "--allow-test", "--seeds", "0", "--export-sft", str(sft_test),
    ])
    err = capsys.readouterr().err
    assert code_bad == 1 and "SplitViolation" in err and not sft_test.exists()

    # evaluate() also refuses sft_writer on split="test"
    with pytest.raises(SplitViolation):
        evaluate(make_benchmark("mock", allow_test=True), P.pick(), "pick_cube", [0],
                 split="test", tier="full_online", vlm=ScriptedVLM([]), sft_writer=SFTWriter(sft_test))


def test_export_hf_sft_skips_unrunnable_preserves_libero_condition_and_is_env_independent(tmp_path, monkeypatch, capsys):
    ds = tmp_path / "hf_ds"
    (ds / "programs" / "libero").mkdir(parents=True)
    (ds / "programs" / "robodojo").mkdir(parents=True)
    (ds / "programs" / "robomme").mkdir(parents=True)
    (ds / "logs").mkdir(parents=True)

    valid_src = P.POLICY_ALONE
    sha_v = hashlib.sha256(valid_src.encode("utf-8")).hexdigest()
    (ds / "programs/libero/lb_lan.py").write_text(valid_src, encoding="utf-8")
    (ds / "programs/libero/lb_std.py").write_text(valid_src, encoding="utf-8")
    (ds / "programs/robodojo/rd.py").write_text(valid_src, encoding="utf-8")
    (ds / "programs/robomme/stick.py").write_text(valid_src, encoding="utf-8")

    manifest = {
        "programs": [
            {"program_id": "p_lb_lan", "rel_path": "programs/libero/lb_lan.py", "sha256": sha_v,
             "benchmark": "libero", "task": "libero_10_t0", "condition": "lan",
             "role": "evolved_final", "setting": "offline_evolved_8rounds",
             "vlm_model": "claude-opus-5.5", "vla_policy": "pi0.5-libero", "interface_version": "harness_program_v1"},
            {"program_id": "p_lb_std", "rel_path": "programs/libero/lb_std.py", "sha256": sha_v,
             "benchmark": "libero", "task": "libero_10_t0", "condition": "std",
             "role": "evolved_final", "setting": "offline_evolved_8rounds",
             "vlm_model": "claude-opus-5.5", "vla_policy": "pi0.5-libero", "interface_version": "harness_program_v1"},
            {"program_id": "p_rd", "rel_path": "programs/robodojo/rd.py", "sha256": sha_v,
             "benchmark": "robodojo", "task": "align_blocks", "role": "robodojo_evolved",
             "vlm_model": "claude-opus-5.5", "interface_version": "harness_program_v1"},
            {"program_id": "p_stick", "rel_path": "programs/robomme/stick.py", "sha256": sha_v,
             "benchmark": "robomme", "task": "PatternLock", "role": "evolved_final",
             "vlm_model": "claude-opus-5.5", "interface_version": "harness_program_v1"},
        ],
    }
    (ds / "programs/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    mod = _load_export_script()
    out1 = tmp_path / "out1.jsonl"
    out2 = tmp_path / "out2.jsonl"

    monkeypatch.delenv("XHARNESS_PERCEPTION_URL", raising=False)
    assert mod.main(["--local-dir", str(ds), "--out", str(out1)]) == 0
    stdout1 = capsys.readouterr().out
    assert "Exported 2 SFT examples" in stdout1 and "Skipped 2 entries" in stdout1

    # Ambient XHARNESS_PERCEPTION_URL must not alter exported prompts
    monkeypatch.setenv("XHARNESS_PERCEPTION_URL", "http://127.0.0.1:9999")
    assert mod.main(["--local-dir", str(ds), "--out", str(out2)]) == 0
    capsys.readouterr()

    rows1 = [json.loads(ln) for ln in out1.read_text(encoding="utf-8").splitlines()]
    rows2 = [json.loads(ln) for ln in out2.read_text(encoding="utf-8").splitlines()]
    assert [r["messages"] for r in rows1] == [r["messages"] for r in rows2]
    assert rows1[0]["split"] == "archive" and rows1[0]["metadata"]["condition"] == "lan"
    assert rows1[1]["metadata"]["condition"] == "std"
    # LIBERO 'lan' instruction differs from 'std' instruction
    assert rows1[0]["messages"][1]["content"] != rows1[1]["messages"][1]["content"]

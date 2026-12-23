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
"""The xharness command line, on the mock benchmark."""
import json

import pytest

import _programs as P
from x_harness import cli
from x_harness.harness.evolution import load_frozen


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_list_and_doctor(capsys):
    code, out, _ = run(capsys, "list")
    assert code == 0 and "mock       Verified (CPU)" in out and "robodojo   Specification / external checkout" in out
    assert "40 / 40" in out                                                 # LIBERO: tasks here / tasks in the paper
    code, out, _ = run(capsys, "list", "--json")
    rows = {r["name"]: r for r in json.loads(out)}
    assert len(rows) == 10 and rows["mock"]["example_tasks"] == ["pick_cube", "push_to_goal", "button_unmask_swap"]
    code, out, _ = run(capsys, "doctor", "mock", "libero")
    assert code == 0 and "mock       Verified (CPU)                       ready" in out and "needs libero" in out
    code, out, _ = run(capsys, "doctor", "--json")
    report = json.loads(out)
    assert report["benchmarks"][0] == {"name": "mock", "status": "Verified (CPU)", "ok": True, "missing": [],
                                       "setup": "Nothing to install."}
    assert set(report["environment"]) == {"XHARNESS_POLICY_URL", "XHARNESS_PERCEPTION_URL", "XHARNESS_VLM_MODEL",
                                          "XHARNESS_VLM_PROVIDER", "XHARNESS_VLM_EFFORT"}
    code, _, err = run(capsys, "doctor", "nope")
    assert code == 1 and "no benchmark 'nope'" in err
    with pytest.raises(SystemExit) as usage:
        cli.main([])
    assert usage.value.code == 2


def test_run_a_program_file_on_train_and_test_seeds(capsys, tmp_path):
    program = tmp_path / "pick.py"
    program.write_text(P.pick())
    code, out, _ = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(program),
                       "--seeds", "1000-1002")
    assert code == 0 and out.count("success  ") == 3 and "success 3/3 (100.0%)" in out
    code, out, _ = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(program),
                       "--seeds", "1000,1001", "--json")
    report = json.loads(out)
    assert report["successes"] == 2 and report["benchmark"] == "mock" and "diagnostics" not in report["episodes"][0]
    code, _, err = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(program),
                       "--split", "test")
    assert code == 1 and "SplitViolation" in err and "--allow-test" in err
    log = tmp_path / "access.jsonl"
    code, out, _ = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(program),
                       "--split", "test", "--allow-test", "--test-log", str(log), "--seeds", "0-4")
    assert code == 0 and "success 5/5" in out and len(log.read_text().splitlines()) == 5
    code, _, err = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(program),
                       "--seeds", "0")
    assert code == 1 and "is a test seed, asked for as train" in err


def test_run_reports_program_faults_and_setup_faults_differently(capsys, tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import os\n" + P.pick())
    code, _, err = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(bad))
    assert code == 1 and "AuditError" in err and "import of 'os'" in err
    alone = tmp_path / "alone.py"
    alone.write_text(P.POLICY_ALONE)
    code, _, err = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(alone),
                       "--policy", "none", "--seeds", "1000")
    assert code == 1 and "InfrastructureError" in err and "without a base policy" in err
    code, out, _ = run(capsys, "run", "--benchmark", "mock", "--task", "button_unmask_swap", "--program", str(alone),
                       "--seeds", "1000,1001")
    assert code == 0 and "success 0/2" in out and "step_limit" in out          # a failed episode is not an error
    code, _, err = run(capsys, "run", "--benchmark", "libero", "--task", "libero_10_t1", "--program", str(alone),
                       "--seeds", "1000", "--option", "condition=swap")
    assert code == 1 and "the simulator is not importable" in err
    code, _, err = run(capsys, "run", "--benchmark", "mock", "--task", "fly", "--program", str(alone))
    assert code == 1 and "has no task 'fly'" in err
    with pytest.raises(SystemExit, match="--benchmark and --task are needed"):
        cli.main(["run", "--program", str(alone)])
    code, _, err = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", "missing.py")
    assert code == 1 and "No such file" in err


def test_evolve_freezes_a_program_that_run_accepts_by_directory(capsys, tmp_path):
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([P.fenced(P.swap(track=False)), P.fenced(P.swap(track=True))]))
    frozen = tmp_path / "frozen" / "scripted.py"
    code, out, _ = run(capsys, "evolve", "--benchmark", "mock", "--task", "button_unmask_swap", "--out",
                       str(frozen), "--vlm-provider", "scripted", "--vlm-model", str(replies), "--rounds", "3",
                       "--cache", str(tmp_path / "cache.jsonl"))
    assert code == 0 and "10/10 training episodes" in out and "'promoted'" in out
    source, manifest = load_frozen(frozen)
    assert manifest["vlm"]["model"] == "replies.json" and manifest["task"] == "button_unmask_swap"
    code, out, _ = run(capsys, "run", "--program", str(frozen), "--split", "test", "--allow-test", "--test-log",
                       str(tmp_path / "log.jsonl"))                             # benchmark and task from the manifest
    assert code == 0 and "mock / button_unmask_swap, test split" in out and "success 20/20" in out
    code, _, err = run(capsys, "evolve", "--benchmark", "mock", "--task", "button_unmask_swap", "--out", str(frozen),
                       "--vlm-provider", "scripted", "--vlm-model", str(replies))
    assert code == 1 and "never overwritten" in err
    by_hand = tmp_path / "frozen" / "by_hand.py"
    by_hand.write_text(P.swap(track=True))
    code, out, _ = run(capsys, "freeze", "--benchmark", "mock", "--task", "button_unmask_swap", "--program",
                       str(by_hand), "--author", "a person")
    assert code == 0 and "10/10 training episodes" in out
    frozen.write_text(source + "\n# changed after freezing\n")
    code, _, err = run(capsys, "run", "--program", str(frozen))
    assert code == 1 and "not the frozen program" in err
    with pytest.raises(SystemExit, match="evolve needs --benchmark and --task"):
        cli.main(["evolve", "--out", str(tmp_path / "x")])


def test_seeds_and_options_parsing():
    assert cli._seeds("1000,1002-1004, 7") == [1000, 1002, 1003, 1004, 7]
    assert cli._options(["condition=swap", "image_size=64", "video=true"]) == {"condition": "swap", "image_size": 64,
                                                                               "video": True}
    with pytest.raises(SystemExit):
        cli._options(["novalue"])


def test_run_full_online_without_program_and_serve_perception_help(capsys, tmp_path):
    # Offline requires --program; full_online does not.
    with pytest.raises(SystemExit, match="needs --program"):
        cli.main(["run", "--benchmark", "mock", "--task", "pick_cube"])
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps(['{"control": "done"}']))
    code, out, _ = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--tier", "full_online",
                       "--seeds", "1000", "--vlm-provider", "scripted", "--vlm-model", str(replies))
    assert code == 0 and "full_online tier" in out and "program None" not in out

    # serve-perception forwards --help to the perception server's own parser.
    with pytest.raises(SystemExit) as helped:
        cli.main(["serve-perception", "--help"])
    assert helped.value.code == 0
    assert "--detector" in capsys.readouterr().out

    # serve-perception without torch/perception extra exits 1 with InfrastructureError (no raw ModuleNotFoundError)
    import builtins
    real_import = builtins.__import__

    def no_torch(name, *a, **k):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real_import(name, *a, **k)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(builtins, "__import__", no_torch)
    try:
        code, _, err = run(capsys, "serve-perception", "--port", "0")
    finally:
        monkeypatch.undo()
    assert code == 1 and "InfrastructureError" in err and "perception extra" in err


def test_doctor_reports_vertex_requests_and_benchmark_env_vars(capsys, monkeypatch, tmp_path):
    monkeypatch.delenv("ROBOMME_POLICY_ROOT", raising=False)
    monkeypatch.setenv("ROBOTWIN_ROOT", str(tmp_path / "does_not_exist"))
    monkeypatch.setenv("VLABENCH_ROOT", str(tmp_path))

    code, out, _ = run(capsys, "doctor", "robomme", "robotwin", "vlabench", "--json")
    assert code == 0
    report = json.loads(out)
    assert "google.auth" in report["optional"] and "requests" in report["optional"]
    by_name = {row["name"]: row for row in report["benchmarks"]}
    assert by_name["robomme"]["env"]["ROBOMME_POLICY_ROOT"] == {"set": False, "exists": False, "status": "not set"}
    assert by_name["robotwin"]["env"]["ROBOTWIN_ROOT"] == {"set": True, "exists": False, "status": "not a directory"}
    assert by_name["vlabench"]["env"]["VLABENCH_ROOT"] == {"set": True, "exists": True, "status": "ok"}

    code_txt, txt, _ = run(capsys, "doctor", "robomme", "robotwin", "vlabench")
    assert code_txt == 0
    assert "env ROBOMME_POLICY_ROOT: not set" in txt
    assert "env ROBOTWIN_ROOT: not a directory" in txt
    assert "env VLABENCH_ROOT: ok" in txt

    # Blank VAR= entries (e.g. from sourcing .env.example) must NOT be reported as set
    monkeypatch.setenv("XHARNESS_POLICY_URL", "")
    code_blank, out_blank, _ = run(capsys, "doctor", "mock", "--json")
    assert code_blank == 0
    doc_blank = json.loads(out_blank)
    assert doc_blank["environment"]["XHARNESS_POLICY_URL"] is False
    for pkg in ("PIL", "huggingface_hub", "pyarrow"):
        assert pkg in doc_blank["optional"]


def test_cli_rescue_budget_and_vlm_max_tokens_flags(capsys, tmp_path, monkeypatch):
    replies = tmp_path / "r.json"
    replies.write_text(json.dumps(['{"control": "hold", "steps": 1}', '{"control": "hold", "steps": 1}']))
    code, out, _ = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--tier", "full_online",
                       "--seeds", "1000", "--vlm-provider", "scripted", "--vlm-model", str(replies),
                       "--rescue-max-turns", "1", "--rescue-episode-s", "120", "--json")
    assert code == 0
    rep = json.loads(out)
    assert rep["episodes"][0]["status"] == "rescue_exhausted" and rep["episodes"][0]["rescue"]["turns"] == 1

    captured = {}
    import x_harness.harness.vlm as V

    def fake_make_vlm(provider="auto", model=None, **kw):
        captured.update(provider=provider, model=model, kw=kw)
        return V.ScriptedVLM(['{"control": "done"}'])

    monkeypatch.setattr(V, "make_vlm", fake_make_vlm)
    code2, _, _ = run(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--tier", "full_online",
                      "--seeds", "1000", "--vlm-provider", "openrouter", "--vlm-model", "openai/gpt-4o",
                      "--vlm-max-tokens", "2048", "--vlm-base-url", "https://custom.example/v1")
    assert code2 == 0 and captured["provider"] == "openrouter" and captured["kw"]["max_tokens"] == 2048
    assert captured["kw"]["base_url"] == "https://custom.example/v1"

    # evolve --text-only sets multimodal=False in FROZEN.json and --skill-library publishes exported helpers
    skill_path = tmp_path / "skills.json"
    exported_prog = (
        'EXPORT_SKILLS = {"double_z": "Add clearance to a z height."}\n'
        'SKILL_NOTE = "Remember frame-0 object location before covers close."\n'
        'def double_z(z):\n'
        '    return z + 0.05\n'
        + P.swap(track=True)
    )
    e_replies = tmp_path / "e_replies.json"
    e_replies.write_text(json.dumps([P.fenced(exported_prog)]))
    e_out = tmp_path / "txt_frozen" / "text_only.py"
    code3, _, _ = run(capsys, "evolve", "--benchmark", "mock", "--task", "button_unmask_swap", "--out", str(e_out),
                      "--vlm-provider", "scripted", "--vlm-model", str(e_replies), "--rounds", "1", "--text-only",
                      "--skill-library", str(skill_path))
    assert code3 == 0
    _, manifest = load_frozen(e_out)
    assert manifest is not None and manifest["multimodal"] is False
    assert skill_path.is_file()
    saved_skills = json.loads(skill_path.read_text(encoding="utf-8"))
    names = {c["name"] for c in saved_skills["cards"]}
    assert {"double_z", "note"} <= names


def test_python_m_x_harness_and_actionable_doctor_fixes(capsys, monkeypatch, tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-B", "-m", "x_harness", "list"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "mock       Verified (CPU)" in done.stdout

    # mock keeps exact 5-key dict (no "fixes" key)
    code_m, out_m, _ = run(capsys, "doctor", "mock", "--json")
    assert code_m == 0
    mock_row = json.loads(out_m)["benchmarks"][0]
    assert mock_row == {"name": "mock", "status": "Verified (CPU)", "ok": True, "missing": [],
                        "setup": "Nothing to install."}

    # Simulate missing websockets and missing real_yam deps to exercise all actionable fixes
    monkeypatch.delenv("ROBOMME_POLICY_ROOT", raising=False)
    monkeypatch.delenv("ROBOTWIN_ROOT", raising=False)
    monkeypatch.delenv("VLABENCH_ROOT", raising=False)
    real_found = cli._found
    monkeypatch.setattr(cli, "_found", lambda mod: False if mod == "websockets" else real_found(mod))

    code, out, _ = run(capsys, "doctor", "libero", "robomme", "robotwin", "robocasa", "simpler", "vlabench",
                       "maniskill", "robodojo", "real_yam", "--json")
    assert code == 0
    rows = {r["name"]: r for r in json.loads(out)["benchmarks"]}
    assert 'pip install -e ".[ws]"' in rows["libero"]["fixes"]
    assert 'pip install -e ".[ws]"' in rows["robomme"]["fixes"]
    assert "pip install mani_skill mplib" in rows["robomme"]["fixes"]
    assert "pip install mani_skill mplib" in rows["maniskill"]["fixes"]
    assert "export ROBOMME_POLICY_ROOT=/path/to/robomme_policy_learning" in rows["robomme"]["fixes"]
    assert "export ROBOTWIN_ROOT=/path/to/RoboTwin" in rows["robotwin"]["fixes"]
    assert "export VLABENCH_ROOT=/path/to/VLABench" in rows["vlabench"]["fixes"]
    assert any("docs/benchmarks.md#robodojo" in f for f in rows["robodojo"]["fixes"])
    assert "x-harness[yam]" not in rows["real_yam"]["setup"]
    assert 'pip install -e ".[yam]"' in rows["real_yam"]["setup"]
    # HTTP benchmarks must never suggest .[ws] or bogus `pip install yaml`
    for http_bm in ("robotwin", "robocasa", "simpler", "vlabench"):
        fixes = rows[http_bm].get("fixes") or []
        assert all(".[ws]" not in f and "pip install yaml" not in f for f in fixes), (http_bm, fixes)
        assert any("docs/benchmarks.md#full-environment-setup" in f for f in fixes), (http_bm, fixes)

    # real_yam missing zmq triggers `pip install -e ".[yam]"` fix
    assert cli.doctor_fixes({"name": "real_yam", "ok": False, "missing": ["zmq"]}) == ['pip install -e ".[yam]"']

    # Text mode prints indented fix: lines
    code_t, txt, _ = run(capsys, "doctor", "libero", "robomme", "robotwin", "vlabench", "real_yam")
    assert code_t == 0 and "fix: pip install -e \".[ws]\"" in txt and "fix: export ROBOTWIN_ROOT=/path/to/RoboTwin" in txt

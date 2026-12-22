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
"""Tests for the guided setup wizard, replay HTML exporter, and runner observation isolation."""
import base64
import importlib
import json
import re

import numpy as np
import pytest

import _programs as P
import x_harness as xh
from x_harness import cli
from x_harness.benchmarks import list_specs
from x_harness.harness.replay import capture_frame, rgb_to_png_data_uri
from x_harness.harness.rescue import PRESETS


def run_cli(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def _extract_replay_json(html_text):
    m = re.search(r'<script id="replay-data" type="application/json">(.*?)</script>', html_text, re.S)
    assert m is not None
    return json.loads(m.group(1))


def test_png_encoder_handles_uint8_float_and_rejects_empty():
    img = np.zeros((16, 20, 3), dtype=np.uint8)
    img[2:6, 4:10, 0] = 220
    uri = rgb_to_png_data_uri(img)
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and b"IHDR" in raw and b"IEND" in raw

    # Float [0, 1] scales to 0..255 cleanly instead of going near-black
    fimg = np.ones((8, 8, 3), dtype=np.float32) * 0.5
    assert rgb_to_png_data_uri(fimg).startswith("data:image/png;base64,")

    # 0x0 or wrong-rank images return None instead of invalid PNG header
    assert rgb_to_png_data_uri(np.zeros((0, 0, 3), dtype=np.uint8)) is None
    assert rgb_to_png_data_uri(np.zeros((8, 8), dtype=np.uint8)) is None


def test_run_with_replay_exports_clean_html_and_records_gripper(capsys, tmp_path):
    prog = tmp_path / "swap.py"
    prog.write_text(P.swap(track=True))
    replay = tmp_path / "swap_replay.html"
    code, out, _ = run_cli(capsys, "run", "--benchmark", "mock", "--task", "button_unmask_swap",
                           "--program", str(prog), "--seeds", "1000,1001", "--replay", str(replay))
    assert code == 0 and f"replay written to {replay}" in out and replay.is_file()
    html_text = replay.read_text(encoding="utf-8")
    data = _extract_replay_json(html_text)
    assert len(data) == 2 and data[0]["seed"] == 1000 and data[0]["success"] is True
    assert data[0]["frames"][0]["image"].startswith("data:image/png;base64,")
    assert data[0]["frames"][0]["gripper"] is not None
    assert "diagnostics" not in html_text

    # --json mode omits base64 trace from stdout JSON and includes replay path
    replay_json = tmp_path / "json_replay.html"
    code_j, out_j, _ = run_cli(capsys, "run", "--benchmark", "mock", "--task", "button_unmask_swap",
                               "--program", str(prog), "--seeds", "1000", "--replay", str(replay_json), "--json")
    assert code_j == 0
    doc = json.loads(out_j)
    assert doc["replay"] == str(replay_json)
    assert "trace" not in doc["episodes"][0] and "diagnostics" not in doc["episodes"][0]


def test_replay_escaping_nan_numpy_empty_and_real_yam_images(tmp_path):
    # Hostile HTML/script injection payloads, __DATA__ title collision, np.int64, NaN/Inf
    hostile = {
        "seed": np.int64(42),
        "status": "<img src=x onerror=alert(1)></script><!--",
        "success": False,
        "steps": 1,
        "budget": 10,
        "tier": "semi_online",
        "vlm_calls": 1,
        "program_error": "boom </script> <b>bad</b>",
        "diagnostics": {"secret_gt": 123},
        "trace": [
            {
                "step": 0,
                "source": "rescue",
                "trigger": "<svg onload=alert(2)>",
                "action": {"x": float("nan"), "y": float("inf"), "arr": np.array([1.0, 2.0])},
                "outcome": {"ok": np.bool_(True), "diagnostics": {"leak": 1}},
                "xyz": [0.1, 0.2, 0.3],
                "gripper": 0.04,
                "image": "javascript:alert(3)",
            }
        ],
    }
    out = xh.export_replay([hostile], tmp_path / "hostile.html", title="Test __DATA__ <Title>")
    text = out.read_text(encoding="utf-8")
    assert "<title>Test __DATA__ &lt;Title&gt;</title>" in text
    assert "</script><!--" not in text
    assert "secret_gt" not in text and "leak" not in text
    parsed = _extract_replay_json(text)
    assert parsed[0]["seed"] == 42
    assert parsed[0]["trace" if "trace" in parsed[0] else "frames"][0]["action"]["x"] is None
    assert parsed[0]["frames"][0]["action"]["y"] is None

    # Empty episode list exports cleanly without errors
    empty_out = xh.export_replay([], tmp_path / "empty.html")
    assert _extract_replay_json(empty_out.read_text(encoding="utf-8")) == []

    # Real YAM style obs["images"] + left/right arm state captured cleanly
    yam_obs = {
        "images": {"top": np.zeros((12, 16, 3), dtype=np.uint8)},
        "left": {"xyz": [0.1, 0.2, 0.3], "gripper_opening_m": 0.05},
    }
    fr = capture_frame(yam_obs, step=2, source="program")
    assert fr["image"].startswith("data:image/png;base64,") and fr["gripper"] == 0.05


def test_semi_online_and_full_online_and_test_split_replay(capsys, tmp_path):
    buggy = '''
class Program:
    def set_task(self, instruction, obs, vision):
        cam = obs["cameras"]["front"]
        graph = vision.get_scene_graph(cam["rgb"], cam["depth"], cam["K"], cam["T_w2c"], ["red cube", "green pad"])
        found = {o["label"]: o["xyz"] for o in graph["objects"]}
        cube, pad = found["red cube"], found["green pad"]
        self.plan = [{"control": "move", "xyz": [cube[0], cube[1], 0.10]},
                     {"control": "gripper", "value": -1.0},
                     {"control": "move", "xyz": [pad[0], pad[1], 0.15]},
                     {"control": "gripper", "value": 1.0}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        pass
'''
    bench = xh.make_benchmark("mock")
    replies = ["no", '{"control": "gripper", "value": 1.0}', '{"control": "move", "xyz": [0.0, 0.0, 0.02]}', '{"control": "done"}']
    report = xh.evaluate(bench, buggy, "pick_cube", [1000], tier="semi_online", vlm=xh.ScriptedVLM(replies),
                         rescue_options={"thresholds": PRESETS["mock"], "max_turns": 3}, trace=True)
    ep_res = report["episodes"][0]
    assert ep_res["trace"][0]["source"] == "init"
    assert any(f["source"] == "rescue" for f in ep_res["trace"])
    out = xh.export_replay(ep_res, tmp_path / "rescue.html", benchmark="mock", task="pick_cube")
    assert '"source": "rescue"' in out.read_text(encoding="utf-8")

    # Full-online replay via CLI with scripted VLM
    replies_file = tmp_path / "replies.json"
    replies_file.write_text(json.dumps(['{"control": "hold", "steps": 1}', '{"control": "done"}']))
    fo_replay = tmp_path / "full_online.html"
    code_fo, _, _ = run_cli(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--tier", "full_online",
                            "--vlm-provider", "scripted", "--vlm-model", str(replies_file), "--seeds", "1000",
                            "--replay", str(fo_replay))
    assert code_fo == 0 and len(_extract_replay_json(fo_replay.read_text(encoding="utf-8"))[0]["frames"]) >= 2

    # Held-out test split replay logs access and never writes diagnostics
    prog = tmp_path / "ref.py"
    prog.write_text(P.swap(track=True))
    tlog = tmp_path / "test_access.jsonl"
    treplay = tmp_path / "test_replay.html"
    code_t, _, _ = run_cli(capsys, "run", "--benchmark", "mock", "--task", "button_unmask_swap",
                           "--program", str(prog), "--split", "test", "--allow-test", "--test-log", str(tlog),
                           "--seeds", "0", "--replay", str(treplay))
    assert code_t == 0 and tlog.is_file() and "diagnostics" not in treplay.read_text(encoding="utf-8")


def test_untrusted_program_cannot_corrupt_rescue_obs_and_errors_are_traced():
    mutator = '''
class Program:
    def set_task(self, instruction, obs, vision):
        obs["cameras"].clear()
        obs["tcp"]["xyz"] = [99.0, 99.0, 99.0]
        self.n = 0

    def get_action(self):
        self.n += 1
        return {"control": "hold", "steps": 1} if self.n == 1 else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        obs["cameras"].clear()
        obs["tcp"]["gripper_opening_m"] = -999.0
'''
    seen_cams = []

    class SpyRescue(xh.Rescue):
        def after_step(self, action, outcome, obs):
            seen_cams.append((bool(obs["cameras"]), obs["tcp"]["gripper_opening_m"]))
            return None

    bench = xh.make_benchmark("mock")
    ep = bench.make_episode("pick_cube", 1000, split="train")
    vision = bench.make_vision("pick_cube")
    spy = SpyRescue(xh.ScriptedVLM(["yes"]), instruction=ep.instruction)
    trace = []
    xh.run_episode(xh.ProgramHost(mutator), ep, vision, rescue=spy, trace=trace)
    ep.close()
    assert seen_cams and seen_cams[0][0] is True and seen_cams[0][1] >= 0.0

    # ProgramError in set_task records a program_error trace frame
    crasher = '''
class Program:
    def set_task(self, instruction, obs, vision):
        raise ValueError("boom in set_task")
    def get_action(self):
        return {"control": "done"}
    def update_step(self, outcome, obs, vision):
        pass
'''
    ep2 = bench.make_episode("pick_cube", 1000, split="train")
    tr2 = []
    res2 = xh.run_episode(xh.ProgramHost(crasher), ep2, bench.make_vision("pick_cube"), trace=tr2)
    ep2.close()
    assert res2["status"] == "program_error"
    assert any(f["source"] == "program_error" and "boom in set_task" in (f.get("error") or "") for f in tr2)


def test_wizard_starters_run_and_match_all_ten_benchmark_contracts(capsys, tmp_path):
    # All three --vla regimes execute end-to-end on mock with zero ProgramError
    for vla in ("in_dist", "shift", "none"):
        starter = tmp_path / f"starter_{vla}.py"
        code, out, _ = run_cli(capsys, "wizard", "--non-interactive", "--benchmark", "mock", "--task", "pick_cube",
                               "--vla", vla, "--write-starter", str(starter), "--json")
        assert code == 0 and starter.is_file()
        plan = json.loads(out)
        if vla == "in_dist":
            assert plan["recommendation"]["tier"] == "offline"
        policy_args = ["--policy", "none"] if vla == "none" else []
        rc, rout, _ = run_cli(capsys, "run", "--benchmark", "mock", "--task", "pick_cube", "--program", str(starter),
                              "--seeds", "1000", *policy_args)
        assert rc == 0 and "program_error" not in rout

    # Validate wizard-generated starter first action against every single benchmark contract
    for spec in list_specs():
        for vla in ("shift", "none"):
            starter = tmp_path / f"contract_{spec.name}_{vla}.py"
            code, _, err = run_cli(capsys, "wizard", "--non-interactive", "--benchmark", spec.name,
                                   "--vla", vla, "--write-starter", str(starter), "--json")
            assert code == 0, (spec.name, err)
            host = xh.ProgramHost(starter.read_text(encoding="utf-8"))
            host.new()
            host.call("set_task", "test task", {"valid_prompts": ["open the box"]}, None)
            action = host.call("get_action")
            cmod = importlib.import_module(f"x_harness.benchmarks.{spec.name}.contract")
            tmod = importlib.import_module(f"x_harness.benchmarks.{spec.name}.tasks")
            tasks = getattr(tmod, "TASKS", {})
            robot = None
            if tasks:
                first = next(iter(tasks.values()))
                robot = first.get("robot") if isinstance(first, dict) else getattr(first, "robot", None)
            if spec.name == "real_yam":
                cmod.validate_action(action, valid_prompts=["open the box"])
            elif spec.name in ("mock", "robodojo"):
                cmod.validate_action(action)
            else:
                cmod.validate_action(action, robot)


def test_wizard_interactive_mixed_case_errors_and_special_benchmarks(capsys, monkeypatch, tmp_path):
    # Case-insensitive matching preserves canonical CamelCase task name (ButtonUnmaskSwap)
    answers = iter(["robomme", "buttonunmaskswap", "shift", "lighter", "offline"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    code, out, _ = run_cli(capsys, "wizard")
    assert code == 0 and "X-Harness setup plan: robomme / ButtonUnmaskSwap" in out
    assert "Code form   : bt" in out and "Runtime tier: offline" in out

    # EOFError exits cleanly via SystemExit instead of raw traceback
    monkeypatch.setattr("builtins.input", lambda _prompt="": (_ for _ in ()).throw(EOFError()))
    with pytest.raises(SystemExit):
        cli.main(["wizard"])

    # Never overwrites existing starter file
    existing = tmp_path / "exists.py"
    existing.write_text("# keep")
    code2, _, err2 = run_cli(capsys, "wizard", "--non-interactive", "--write-starter", str(existing))
    assert code2 == 1 and "already exists" in err2

    # Special benchmarks emit honest commands (no broken seeds 1000)
    code_ry, out_ry, _ = run_cli(capsys, "wizard", "--non-interactive", "--benchmark", "real_yam", "--json")
    assert code_ry == 0
    ry_plan = json.loads(out_ry)
    assert "real_yam.run" in ry_plan["commands"]["run_with_replay"] and "--seeds 1000" not in ry_plan["commands"]["run_with_replay"]

    code_rd, out_rd, _ = run_cli(capsys, "wizard", "--non-interactive", "--benchmark", "robodojo", "--json")
    assert code_rd == 0
    rd_plan = json.loads(out_rd)
    assert "external evaluation stack" in rd_plan["commands"]["run_with_replay"]

    # Inverted seed range raises clean CLI error instead of 0/0
    code_bad, _, err_bad = run_cli(capsys, "run", "--benchmark", "mock", "--task", "pick_cube",
                                   "--program", "programs/mock/pick_cube/reference.py", "--seeds", "1000-999")
    assert code_bad == 1 and "empty seed range" in err_bad


def test_audit_regressions_wizard_clone_replay_and_pyproject(capsys):
    from pathlib import Path
    from x_harness.harness.replay import _downsample_frames
    from x_harness.harness.runner import _clone_obs

    # 1. External simulator run_with_replay never puts '#' comment before CLI flags
    code, out, _ = run_cli(capsys, "wizard", "--non-interactive", "--benchmark", "libero", "--vla", "shift", "--json")
    assert code == 0
    cmd = json.loads(out)["commands"]["run_with_replay"]
    code_part = cmd.split("#", 1)[0]
    assert "--replay replay.html" in code_part and "--seeds " in code_part

    # 2. RGB-only benchmarks (real_yam, robodojo) are treated as accurate_depth=False
    for rgb_bench in ("real_yam", "robodojo"):
        rc, bout, _ = run_cli(capsys, "wizard", "--non-interactive", "--benchmark", rgb_bench, "--vla", "shift", "--json")
        assert rc == 0
        rec = json.loads(bout)["recommendation"]
        assert "3D primitives" not in rec["policy_use"]

    # 3. _clone_obs deep-isolates NumPy array buffers and two-arm nested lists
    orig = {
        "cameras": {"front": {"rgb": np.full((4, 4, 3), 7, dtype=np.uint8)}},
        "tcp": {"left": {"xyz": [0.1, 0.2, 0.3]}, "right": {"xyz": [0.4, 0.5, 0.6]}},
    }
    cloned = _clone_obs(orig)
    cloned["cameras"]["front"]["rgb"][:] = 0
    cloned["tcp"]["left"]["xyz"][0] = 999.0
    assert int(orig["cameras"]["front"]["rgb"].min()) == 7
    assert orig["tcp"]["left"]["xyz"][0] == 0.1

    # 4. _downsample_frames handles max_frames=1 by keeping frame 0
    kept, trimmed = _downsample_frames([{"step": 0}, {"step": 1}, {"step": 2}], max_frames=1)
    assert trimmed is True and kept == [{"step": 0}]

    # 5. PEP 639 pyproject.toml does not mix SPDX license expression with deprecated License classifier
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "Apache-2.0"' in pyproject and "License :: OSI Approved" not in pyproject


def test_replay_captures_sim_cameras_mapping_without_dropping_frames(tmp_path):
    from collections.abc import Mapping
    from x_harness.benchmarks.sim import _Cameras
    from x_harness.harness.rescue import camera_images

    rendered = []

    def render(name):
        rendered.append(name)
        rgb = np.full((12, 16, 3), 180, dtype=np.uint8)
        return {"rgb": rgb, "depth": np.zeros((12, 16), dtype=np.int16)}

    obs = {
        "cameras": _Cameras(["front", "wrist"], render),
        "tcp": {"xyz": [0.1, 0.2, 0.3], "gripper_opening_m": 0.04},
    }
    assert isinstance(obs["cameras"], dict)
    fr = capture_frame(obs, step=1, source="program")
    assert fr["image"] is not None and fr["image"].startswith("data:image/png;base64,")
    assert rendered == ["front"]
    out = xh.export_replay([{"seed": 1000, "status": "success", "success": True, "steps": 1,
                             "budget": 10, "trace": [fr]}], tmp_path / "sim_replay.html")
    parsed = _extract_replay_json(out.read_text(encoding="utf-8"))
    assert parsed[0]["frames"][0]["image"].startswith("data:image/png;base64,")

    # Rescue camera_images accepts both lazy _Cameras dict subclass and arbitrary Mapping wrappers
    class CustomMapping(Mapping):
        def __init__(self, data):
            self._data = data
        def __getitem__(self, k):
            return self._data[k]
        def __iter__(self):
            return iter(self._data)
        def __len__(self):
            return len(self._data)

    custom_obs = CustomMapping({"cameras": CustomMapping({"front": CustomMapping({"rgb": np.zeros((4, 4, 3), np.uint8)})})})
    assert len(camera_images(custom_obs)) == 1


def test_wizard_mock_default_emits_zero_key_runnable_first_command(capsys, tmp_path):
    import shlex
    code, out, _ = run_cli(capsys, "wizard", "--non-interactive", "--json")
    assert code == 0
    plan = json.loads(out)
    cmd1 = plan["commands"]["run_with_replay"]
    assert "--vlm-model" not in cmd1 and "--tier semi_online" not in cmd1
    assert "--tier semi_online" in plan["commands"]["run_semi_online"]
    # Execute Command 1 verbatim (redirecting --replay into tmp_path)
    argv = shlex.split(cmd1)[1:]
    argv[argv.index("--replay") + 1] = str(tmp_path / "wiz_replay.html")
    rc, rout, _ = run_cli(capsys, *argv)
    assert rc == 0 and "success 1/1" in rout and (tmp_path / "wiz_replay.html").is_file()


def test_export_replay_preserves_more_than_32_episodes(tmp_path):
    episodes = [
        {
            "seed": np.int64(1000 + i),
            "status": "success" if i % 2 == 0 else "budget",
            "success": i % 2 == 0,
            "steps": np.int64(i + 1),
            "budget": 50,
            "tier": "offline",
            "vlm_calls": 0,
            "trace": [{"step": 0, "source": "init", "action": None, "outcome": None}],
        }
        for i in range(45)
    ]
    out = xh.export_replay(episodes, tmp_path / "many_eps.html", benchmark="mock", task="pick_cube")
    parsed = _extract_replay_json(out.read_text(encoding="utf-8"))
    assert len(parsed) == 45
    assert [ep["index"] for ep in parsed] == list(range(45))
    assert [ep["seed"] for ep in parsed] == [1000 + i for i in range(45)]
    assert all(type(ep["seed"]) is int for ep in parsed)


def test_export_replay_preserves_more_than_32_frames_and_sanitizes_late_frames(tmp_path):
    frames = []
    for i in range(90):
        src = "init" if i == 0 else "program"
        action = {"control": "move", "step_idx": np.int64(i)}
        outcome = {"ok": np.bool_(True)}
        if i == 60:
            src = "rescue"
            action = {
                "control": "move",
                "vec": list(range(50)),
                "arr": np.arange(40, dtype=np.float32),
                "nan_val": float("nan"),
                "inf_val": float("inf"),
                "step_np": np.int64(60),
                "diagnostics": {"secret_action_diag": 1},
            }
            outcome = {
                "ok": np.bool_(True),
                "scores": tuple(range(45)),
                "neg_inf": float("-inf"),
                "rgb": np.zeros((4, 4, 3), dtype=np.uint8),
                "depth": np.zeros((4, 4), dtype=np.int16),
                "diagnostics": {"secret_outcome_diag": 2},
            }
        elif i == 75:
            src = "program_error"
            action = {"control": "bad", "vals": list(range(40))}
        frames.append({
            "step": np.int64(i),
            "source": src,
            "trigger": "stall" if src == "rescue" else None,
            "error": "late boom" if src == "program_error" else None,
            "action": action,
            "outcome": outcome,
            "diagnostics": {"secret_frame_diag": i},
        })
    ep = {
        "seed": np.int64(1007),
        "status": "program_error",
        "success": False,
        "steps": 90,
        "budget": 90,
        "tier": "semi_online",
        "vlm_calls": 1,
        "program_error": "late boom",
        "trace": frames,
    }

    # 1. Default max_frames=400 keeps all 90 frames with truncated=False
    html_def = xh.export_replay([ep], tmp_path / "f90_default.html").read_text(encoding="utf-8")
    assert "secret_action_diag" not in html_def and "secret_outcome_diag" not in html_def and "secret_frame_diag" not in html_def
    d_def = _extract_replay_json(html_def)[0]
    assert d_def["total_frames"] == 90 and d_def["truncated"] is False
    assert len(d_def["frames"]) == 90
    assert d_def["frames"][0]["step"] == 0 and d_def["frames"][-1]["step"] == 89

    # Verify late frame sanitization (nested lists/ndarrays capped at 32, NaN/Inf -> None, NumPy scalars -> native, diagnostics/rgb/depth stripped)
    rescue_fr = next(f for f in d_def["frames"] if f["step"] == 60)
    assert rescue_fr["source"] == "rescue" and rescue_fr["trigger"] == "stall"
    assert len(rescue_fr["action"]["vec"]) == 32 and rescue_fr["action"]["vec"] == list(range(32))
    assert rescue_fr["action"]["arr"] == "<ndarray shape=[40]>"
    assert rescue_fr["action"]["nan_val"] is None and rescue_fr["action"]["inf_val"] is None
    assert rescue_fr["action"]["step_np"] == 60 and type(rescue_fr["action"]["step_np"]) is int
    assert "diagnostics" not in rescue_fr["action"] and "diagnostics" not in rescue_fr
    assert len(rescue_fr["outcome"]["scores"]) == 32 and rescue_fr["outcome"]["neg_inf"] is None
    assert rescue_fr["outcome"]["ok"] is True
    assert "rgb" not in rescue_fr["outcome"] and "depth" not in rescue_fr["outcome"] and "diagnostics" not in rescue_fr["outcome"]

    # 2. Custom max_frames=50 preserves 50 frames incl. first, final, rescue (60), and program_error (75)
    d_50 = _extract_replay_json(
        xh.export_replay([ep], tmp_path / "f90_50.html", max_frames=50).read_text(encoding="utf-8")
    )[0]
    steps_50 = [f["step"] for f in d_50["frames"]]
    assert d_50["total_frames"] == 90 and d_50["truncated"] is True and len(steps_50) == 50
    assert steps_50[0] == 0 and steps_50[-1] == 89 and 60 in steps_50 and 75 in steps_50
    r50 = next(f for f in d_50["frames"] if f["step"] == 60)
    assert len(r50["action"]["vec"]) == 32 and r50["action"]["nan_val"] is None

    # 3. max_frames=1 keeps only frame 0 with truncated=True
    d_1 = _extract_replay_json(
        xh.export_replay([ep], tmp_path / "f90_1.html", max_frames=1).read_text(encoding="utf-8")
    )[0]
    assert d_1["total_frames"] == 90 and d_1["truncated"] is True
    assert len(d_1["frames"]) == 1 and d_1["frames"][0]["step"] == 0

    # 4. Uncapped max_frames=0 and max_frames=None keep all 90 frames with truncated=False
    for cap, fname in ((0, "f90_0.html"), (None, "f90_none.html")):
        d_uncap = _extract_replay_json(
            xh.export_replay([ep], tmp_path / fname, max_frames=cap).read_text(encoding="utf-8")
        )[0]
        assert d_uncap["total_frames"] == 90 and d_uncap["truncated"] is False and len(d_uncap["frames"]) == 90
        assert d_uncap["frames"][0]["step"] == 0 and d_uncap["frames"][-1]["step"] == 89

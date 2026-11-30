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
"""Golden regression harness for the core pure-numpy components.

`observe()` runs the built-in tabletop environment, every benchmark's action check and scene graph, and the image
helpers on fixed inputs and returns the results as JSON-able data. tests/golden/characterization.json holds the
recorded baseline; tests/test_characterization.py compares against it to catch unintended behavior drift.

    python tests/_characterize.py --write      re-record golden data when a behavior change is intended
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

GOLDEN = Path(__file__).resolve().parent / "golden" / "characterization.json"
BENCHMARKS = ("libero", "maniskill", "robocasa", "robomme", "robotwin", "simpler", "vlabench")
PATHS = {
    "contract": "x_harness.benchmarks.{bench}.contract",
    "perception": "x_harness.benchmarks.{bench}.perception",
    "image_helpers": "x_harness.tools.scene_graph",
    "mock_env": "x_harness.benchmarks.mock",
}
# The action names of the built-in environment: what this file calls them -> what the code calls them.
MOCK = {"move": "move", "policy": "policy", "open": 1.0, "closed": -1.0, "instruction_key": "instruction"}


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


# ---------------------------------------------------------------- the action check of every benchmark
def bounds_of(contract, robot=None):
    """The position bounds of a contract; of one robot where robots differ (the first robot when none is named)."""
    if hasattr(contract, "bounds_of"):
        return contract.bounds_of(robot or next(iter(contract.CONTROLS)))
    return contract.XYZ_BOUNDS


def centre(contract, robot=None):
    return [round((lo + hi) / 2, 3) for lo, hi in bounds_of(contract, robot)]


def actions(c):
    far = [c[0] + 50.0, c[1], c[2]]
    end = [c[0] + 0.05, c[1], c[2]]
    base = [
        {"control": "move", "xyz": c},
        {"control": "move", "xyz": c, "yaw_deg": 30, "gripper": -1},
        {"control": "move", "xyz": c, "yaw_deg": 30.5, "pitch_deg": -10, "roll_deg": 5, "note": "ok"},
        {"control": "move", "xyz": far},
        {"control": "move"},
        {"control": "move", "xyz": [c[0], float("nan"), c[2]]},
        {"control": "move", "xyz": c, "extra": 1},
        {"control": "move", "xyz": c[:2]},
        {"control": "pick", "xyz": c, "pitch_deg": 10},
        {"control": "pick", "xyz": c, "gripper": 1},
        {"control": "place", "xyz": c, "roll_deg": 500},
        {"control": "place", "xyz": c},
        {"control": "push", "xyz": c, "xyz_end": end},
        {"control": "push", "xyz": c},
        {"control": "gripper", "value": 1},
        {"control": "gripper", "value": -0.5},
        {"control": "gripper", "value": 2},
        {"control": "gripper"},
        {"control": "hold", "steps": 5},
        {"control": "hold", "steps": 0},
        {"control": "hold", "steps": True},
        {"control": "hold", "steps": 10 ** 6},
        {"control": "hold", "steps": 2.5},
        {"control": "policy", "instruction": "pick up the cube", "steps": 50},
        {"control": "policy", "instruction": "", "steps": 5},
        {"control": "policy", "steps": 5},
        {"control": "policy", "instruction": "x" * 1000, "steps": 5},
        {"control": "policy", "instruction": "pick up the cube", "steps": 10 ** 6},
        {"control": "done"},
        {"control": "done", "note": "n" * 1000},
        {"control": "done", "note": 3},
        {"control": "fly"},
        {},
    ]
    both = {"control": "move_both", "left": {"xyz": c}, "right": {"xyz": end}}
    armed = [dict(a, arm="left") for a in base[:19] if "control" in a] + [dict(base[0], arm="middle"), both,
                                                                         dict(both, left={"xyz": far})]
    return base + armed


def checked(contract, robot, action):
    try:
        return {"ok": contract.validate_action(action, robot)}
    except Exception as exc:  # noqa: BLE001  (the message is what is recorded)
        return {"error": f"{type(exc).__name__}: {exc}"}


def action_checks():
    out = {}
    for bench in BENCHMARKS:
        contract = importlib.import_module(PATHS["contract"].format(bench=bench))
        c = centre(contract)
        rows = {"centre": c, "controls": {r: list(v) for r, v in contract.CONTROLS.items()}, "robots": {}}
        for robot in contract.CONTROLS:
            rows["robots"][robot] = [checked(contract, robot, a) for a in actions(centre(contract, robot))]
        rows["not_a_dict"] = checked(contract, next(iter(contract.CONTROLS)), "move")
        rows["unknown_robot"] = checked(contract, "no_such_robot", {"control": "done"})
        out[bench] = rows
    return out


# ---------------------------------------------------------------- the scene graph of every benchmark
def scene(contract, perception):
    """A camera 0.9 m above a table inside the benchmark's bounds, looking straight down at three detections: a
    square block, a long block and the whole table."""
    c = centre(contract)
    min_z = getattr(perception, "MIN_Z", None)
    if min_z is None:
        min_z = getattr(perception, "FAMILY_MIN_Z", {}).get("bridge", -1e9)
    z0 = max(bounds_of(contract)[2][0], min_z) + 0.10
    eye = np.array([c[0], c[1], z0 + 0.9])
    R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ eye
    K = np.array([[110.0, 0.0, 48.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]])
    image = np.full((96, 96, 3), (150, 120, 90), np.uint8)
    depth = np.full((96, 96), 900, np.int16)
    depth[:4, :4] = 0                                   # unknown depth in one corner
    dets = []
    for label, (r0, c0, r1, c1), mm, colour in (("red block", (30, 30, 44, 44), 850, (210, 40, 40)),
                                                ("green bar", (60, 52, 68, 80), 880, (40, 190, 60))):
        mask = np.zeros((96, 96), bool)
        mask[r0:r1, c0:c1] = True
        image[mask], depth[mask] = colour, mm
        dets.append({"mask": mask, "label": label, "score": 0.9 if label == "red block" else 0.61,
                     "box": [r0, c0, r1, c1]})
    dets.append({"mask": np.ones((96, 96), bool), "label": "table", "score": 0.4, "box": [0, 0, 96, 96]})
    twin = dict(dets[0], label="red block again", score=0.3)      # the same mask once more: a duplicate
    return dets + [twin], image, depth, K, T


def scene_graphs():
    out = {}
    for bench in BENCHMARKS:
        contract = importlib.import_module(PATHS["contract"].format(bench=bench))
        perception = importlib.import_module(PATHS["perception"].format(bench=bench))
        dets, image, depth, K, T = scene(contract, perception)
        out[bench] = {"graph": perception.scene_graph(dets, image, depth, K, T),
                      "with_points": perception.scene_graph(dets[:1], image, depth, K, T[:3], n_points=5)}
    return out


# ---------------------------------------------------------------- image helpers
def image_helpers():
    H = importlib.import_module(PATHS["image_helpers"])
    mask = np.zeros((15, 15), bool)
    mask[3:12, 3:12] = True
    objects = [{"id": 0, "label": "a", "xyz": [0.0, 0.0, 0.05], "extent": [0.10, 0.10, 0.10], "z_top": 0.10},
               {"id": 1, "label": "b", "xyz": [0.01, 0.0, 0.14], "extent": [0.04, 0.04, 0.04], "z_top": 0.16},
               {"id": 2, "label": "c", "xyz": [0.30, 0.20, 0.03], "extent": [0.05, 0.05, 0.06], "z_top": 0.06}]
    colours = [(210, 40, 40), (40, 190, 60), (40, 60, 210), (240, 220, 40), (250, 250, 250), (20, 20, 20),
               (128, 128, 128), (240, 140, 30), (150, 60, 170), (120, 80, 40), (240, 150, 180), (40, 200, 200)]
    other = np.zeros((15, 15), bool)
    other[6:15, 6:15] = True
    return {"erode": H.erode(mask).astype(int).sum(axis=1), "erode_1": int(H.erode(mask, 1).sum()),
            "colours": [H.color_name(np.array(c, float)) for c in colours],
            "relations": H.relations(objects), "iou": H._iou(mask, other), "iou_self": H._iou(mask, mask)}


# ---------------------------------------------------------------- the built-in tabletop environment
def _step(episode, action):
    outcome = episode.execute(action)
    return {"status": outcome["status"], "success": bool(outcome["success"]), "done": bool(episode.over),
            "tcp": list(episode.sim.tcp_xyz), "cube": list(episode.sim.cube_xyz), "step": int(episode.steps)}


def mock_env():
    M = importlib.import_module(PATHS["mock_env"])
    move, gripper = MOCK["move"], "gripper"
    bench = M.MockBenchmark(allow_test=True)

    def start(task, seed):
        return bench.make_episode(task, seed, split="test")
    out = {}
    for seed in (0, 1, 7):
        ep = start("pick_cube", seed)
        cube, goal = ep.sim.cube_xyz.copy(), ep.sim.goal_xyz.copy()
        frame = ep.sim.render()
        rows = {"cube": list(cube), "goal": list(goal), "rgb_sum": int(np.asarray(frame["rgb"], np.int64).sum()),
                "depth_sum": int(np.asarray(frame["depth"], np.int64).sum()), "K": frame["K"],
                "T_w2c": frame["T_w2c"]}
        rows["pick"] = [_step(ep, a) for a in (
            {"control": move, "xyz": [cube[0], cube[1], 0.02]}, {"control": gripper, "value": MOCK["closed"]},
            {"control": move, "xyz": [goal[0], goal[1], 0.025]}, {"control": gripper, "value": MOCK["open"]})]
        ep = start("pick_cube", seed)
        rows["refused"] = [_step(ep, a) for a in ({"control": move, "xyz": [0.9, 0.0, 0.1]},
                                                  {"control": "hold", "steps": 3}, {"control": "done"})]
        ep = start("push_to_goal", seed)
        cube, goal = ep.sim.cube_xyz.copy(), ep.sim.goal_xyz.copy()
        rows["push"] = [_step(ep, a) for a in ({"control": move, "xyz": [cube[0], cube[1], 0.03]},
                                               {"control": move, "xyz": [goal[0], goal[1], 0.03]})]
        ep = start("button_unmask_swap", seed)
        x0, y0 = float(ep.sim.cube_xyz[0]), float(ep.sim.cube_xyz[1])
        rows["swap_tracked"] = [_step(ep, a) for a in (
            {"control": "hold", "steps": 1}, {"control": move, "xyz": [-x0, -y0, 0.025]},
            {"control": gripper, "value": MOCK["closed"]})]
        ep = start("button_unmask_swap", seed)
        rows["swap_untracked"] = [_step(ep, a) for a in (
            {"control": "hold", "steps": 1}, {"control": move, "xyz": [x0, y0, 0.025]},
            {"control": gripper, "value": MOCK["closed"]})]
        policy_rows = {}
        for task in ("pick_cube", "push_to_goal", "button_unmask_swap"):
            ep = start(task, seed)
            instruction = ep.instruction
            steps = []
            for _ in range(8):
                steps.append(_step(ep, {"control": MOCK["policy"], "steps": 4, MOCK["instruction_key"]: instruction}))
                if steps[-1]["done"]:
                    break
            policy_rows[task] = {"instruction": instruction, "calls": len(steps), "last": steps[-1]}
        rows["policy_alone"] = policy_rows
        out[str(seed)] = rows
    return out


def observe():
    return _plain({"action_checks": action_checks(), "scene_graphs": scene_graphs(), "image_helpers": image_helpers(),
                   "mock_env": mock_env()})


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    data = observe()
    if "--write" in sys.argv:
        GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        print(f"wrote {GOLDEN} ({GOLDEN.stat().st_size} bytes)")
    else:
        print(json.dumps({k: len(json.dumps(v)) for k, v in data.items()}))

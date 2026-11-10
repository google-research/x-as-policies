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

"""SimplerEnv task table (standard library only; the login node imports it).

Units: 6 SimplerEnv visual-matching tasks (drawers left out: their official protocol needs ray tracing, which renders
black on H100). Each unit's TEST episodes are the official visual-matching grid, transcribed from SimplerEnv@eddb569
scripts/octo_bridge.sh, rt1_pick_coke_can_visual_matching.sh and rt1_move_near_visual_matching.sh in the scripts'
loop order (simpler_env/evaluation/maniskill2_evaluator.py):
  bridge_spoon / bridge_carrot / bridge_stack   episode_id 0-23, widowx, bridge_table_1_v1, 60 steps
  bridge_eggplant                               episode_id 0-23, widowx_sink_camera_setup, bridge_table_1_v2, 120 steps
  google_coke     urdf_version (4) x orientation (lr_switch, upright, laid_vertically) x obj x (5) x obj y (5) = 300
  google_move_near                              urdf_version (4) x episode_id 0-59 = 240
Episode CODES: code c < the grid size is the c-th grid entry (the reproduce gate, gate.py, runs codes over the whole
grid); the harness's TEST_SEEDS 0-19 map (SEED_MAP) to a stratified 20-entry subset of the grid (test_codes), DEV_SEEDS
1000-1009 to codes 1000-1009. episode_spec(unit, code) gives the env's build kwargs and reset options; the env (env.py)
builds with simpler_env's build_maniskill2_env exactly as the evaluator does.

DEV seeds 1000-1009 are configurations that are not in the test grid (dev_specs): the env's own layout tables
(PutOnBridgeInSceneEnv._xy_configs / _quat_configs, MoveNearGoogleInSceneEnv.triplets / _xy_config_per_triplet) are
replaced on the env instance by one dev entry and the episode is reset with episode_id 0 (Bridge) or the source /
target index (move near); coke takes an explicit init_xy. Our choices:
  spoon, carrot   the 4 edge midpoints of the test square (centre (-0.16, 0), half edge 0.075), ordered pairs, the
                  task's 2 test yaws alternating
  stack           the corners of a square with half edge 0.075 (test: 0.05 and 0.1), ordered pairs
  eggplant        eggplant yaw +-pi/8 (test: 0, +-pi/4) at 5 positions in the test patch
  coke            the 4 x 4 centres of the test grid's cells, 3 orientations, urdf versions cycling
  move near       2 object triplets that are not test triplets, the 2 test xy patterns, urdf versions cycling
Each process runs ONE unit: SIM_UNIT restricts TASKS and SEED_MAP to it (as VB_UNIT in e13_vb).
"""
import math
import os

DEV_SEEDS = tuple(range(1000, 1010))
TEST_SEEDS = tuple(range(20))
URDFS = (None, "recolor_tabletop_visual_matching_1", "recolor_tabletop_visual_matching_2",
         "recolor_cabinet_visual_matching_1")
COKE_OPTIONS = ("lr_switch", "upright", "laid_vertically")
GOOGLE_CONTROL = ("arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_"
                  "interpolate_by_planner")
WIDOWX_CONTROL = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"
OVERLAY_DIR = "ManiSkill2_real2sim/data/real_inpainting"   # relative to SimplerEnv's root (env.py resolves it)


def _bridge(env_name, instruction, robot="widowx", scene="bridge_table_1_v1", overlay="bridge_real_eval_1.png",
            robot_xy=(0.147, 0.028), horizon=60):
    return dict(family="bridge", robot=robot, env_name=env_name, scene=scene, overlay=overlay, robot_xy=robot_xy,
                robot_yaw=0.0, control_mode=WIDOWX_CONTROL, control_freq=5, sim_freq=500, horizon=horizon,
                camera="3rd_view_camera", vla="intact_bridge", instruction=instruction, instruction_varies=False,
                type="atomic", n_test=24)


ALL_TASKS = {
    "bridge_spoon": _bridge("PutSpoonOnTableClothInScene-v0", "put the spoon on the towel"),
    "bridge_carrot": _bridge("PutCarrotOnPlateInScene-v0", "put carrot on plate"),
    "bridge_stack": _bridge("StackGreenCubeOnYellowCubeBakedTexInScene-v0", "stack the green block on the yellow block"),
    "bridge_eggplant": _bridge("PutEggplantInBasketScene-v0", "put eggplant into yellow basket",
                               robot="widowx_sink_camera_setup", scene="bridge_table_1_v2", overlay="bridge_sink.png",
                               robot_xy=(0.127, 0.06), horizon=120),
    "google_coke": dict(family="google", robot="google_robot_static", env_name="GraspSingleOpenedCokeCanInScene-v0",
                        scene="google_pick_coke_can_1_v4", overlay="google_coke_can_real_eval_1.png",
                        robot_xy=(0.35, 0.20), robot_yaw=0.0, control_mode=GOOGLE_CONTROL, control_freq=3,
                        sim_freq=513, horizon=80, camera="overhead_camera", vla="opz_fractal",
                        instruction="pick coke can", instruction_varies=False, type="atomic", n_test=300),
    "google_move_near": dict(family="google", robot="google_robot_static", env_name="MoveNearGoogleBakedTexInScene-v0",
                             scene="google_pick_coke_can_1_v4", overlay="google_move_near_real_eval_1.png",
                             robot_xy=(0.35, 0.21), robot_yaw=-0.09, control_mode=GOOGLE_CONTROL, control_freq=3,
                             sim_freq=513, horizon=80, camera="overhead_camera", vla="opz_fractal",
                             instruction="move the named object near the other named object", instruction_varies=True,
                             type="atomic", n_test=240),
}


def linspace(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)] if n > 1 else [a]


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def robot_quat(yaw):
    """The scripts' (Pose(q=euler2quat(0, 0, yaw)) * Pose(q=[0, 0, 0, 1])).q."""
    return quat_mul(yaw_quat(yaw), [0.0, 0.0, 0.0, 1.0])


def _test_entries(unit):
    """The grid entries in the scripts' order: (build kwargs beyond the common ones, obj_init_options)."""
    if unit.startswith("bridge_"):
        return [({}, {"episode_id": i}) for i in range(24)]
    if unit == "google_coke":
        return [({opt: True, "urdf_version": u}, {"init_xy": [x, y]})
                for u in URDFS for opt in COKE_OPTIONS
                for x in linspace(-0.35, -0.12, 5) for y in linspace(-0.02, 0.42, 5)]
    if unit == "google_move_near":
        return [({"urdf_version": u}, {"episode_id": i}) for u in URDFS for i in range(60)]
    raise KeyError(unit)


def _pairs(points):
    return [[list(a), list(b)] for i, a in enumerate(points) for j, b in enumerate(points) if i != j]


BRIDGE_CENTER = (-0.16, 0.0)
MID = [(BRIDGE_CENTER[0] + dx, BRIDGE_CENTER[1] + dy) for dx, dy in ((-0.075, 0), (0.075, 0), (0, -0.075), (0, 0.075))]
SQUARE_0075 = [(BRIDGE_CENTER[0] + sx * 0.075, BRIDGE_CENTER[1] + sy * 0.075)
               for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
IDENTITY = [1.0, 0.0, 0.0, 0.0]
TEST_YAWS = {"bridge_spoon": (0.0, math.pi / 2), "bridge_carrot": (math.pi, -math.pi / 2)}
EGGPLANT_TARGET = [-0.125, 0.025]
EGGPLANT_DEV_XY = [(-0.105, 0.206), (-0.110, 0.196), (-0.100, 0.196), (-0.110, 0.216), (-0.100, 0.216)]
MOVE_NEAR_DEV_TRIPLETS = (("baked_opened_pepsi_can", "baked_apple", "baked_opened_coke_can"),
                          ("baked_sponge", "orange", "baked_opened_redbull_can"))
MOVE_NEAR_XY = (([-0.33, 0.04], [-0.33, 0.34], [-0.13, 0.19]), ([-0.13, 0.04], [-0.33, 0.19], [-0.13, 0.34]))
MOVE_NEAR_PAIRS = [(i, j) for i in range(3) for j in range(3) if i != j]


def _r(v):
    return [round(float(x), 6) for x in v]


def dev_specs(unit):
    """10 dev entries: (build kwargs, obj_init_options, instance overrides or None)."""
    out = []
    if unit in ("bridge_spoon", "bridge_carrot"):
        pairs = _pairs(MID)
        for k in range(10):
            quats = [_r(yaw_quat(TEST_YAWS[unit][k % 2])), IDENTITY]
            out.append(({}, {"episode_id": 0}, {"_xy_configs": [_r_pair(pairs[k])], "_quat_configs": [quats]}))
    elif unit == "bridge_stack":
        pairs = _pairs(SQUARE_0075)
        for k in range(10):
            out.append(({}, {"episode_id": 0}, {"_xy_configs": [_r_pair(pairs[k])],
                                                "_quat_configs": [[IDENTITY, IDENTITY]]}))
    elif unit == "bridge_eggplant":
        for k in range(10):
            yaw = (math.pi / 8, -math.pi / 8)[k % 2]
            out.append(({}, {"episode_id": 0}, {"_xy_configs": [[_r(EGGPLANT_DEV_XY[k // 2]), EGGPLANT_TARGET]],
                                                "_quat_configs": [[_r(yaw_quat(yaw)), IDENTITY]]}))
    elif unit == "google_coke":
        xs = [(a + b) / 2 for a, b in zip(linspace(-0.35, -0.12, 5)[:-1], linspace(-0.35, -0.12, 5)[1:])]
        ys = [(a + b) / 2 for a, b in zip(linspace(-0.02, 0.42, 5)[:-1], linspace(-0.02, 0.42, 5)[1:])]
        combos = [(o, x, y) for x in xs for y in ys for o in COKE_OPTIONS]
        for k in range(10):
            o, x, y = combos[k * 5]
            out.append(({o: True, "urdf_version": URDFS[k % 4]}, {"init_xy": _r([x, y])}, None))
    elif unit == "google_move_near":
        for k in range(10):
            t = MOVE_NEAR_DEV_TRIPLETS[k % 2]
            xy = MOVE_NEAR_XY[(k // 2) % 2]
            pair = (k * 5) % 6     # all six source/target pairs over the 10 entries
            out.append(({"urdf_version": URDFS[k % 4]}, {"episode_id": pair},
                        {"triplets": [list(t)], "_xy_config_per_triplet": [[list(p) for p in xy]]}))
    else:
        raise KeyError(unit)
    return out


def _r_pair(pair):
    return [_r(p) for p in pair]


def episode_spec(unit, seed):
    """{"build": build kwargs, "reset": reset options, "override": instance attributes or None, "kind"} of an episode
    code (a grid index or a dev code); any other code is a KeyError."""
    spec = ALL_TASKS[unit]
    seed = int(seed)
    if 0 <= seed < spec["n_test"]:
        extra, obj, override, kind = *_test_entries(unit)[seed], None, "grid"
    elif seed in DEV_SEEDS:
        extra, obj, override = dev_specs(unit)[seed - DEV_SEEDS[0]]
        kind = "dev"
    else:
        raise KeyError(f"{unit}: seed {seed} is neither a grid code (0..{spec['n_test'] - 1}) nor a dev code")
    build = dict(robot=spec["robot"], scene_name=spec["scene"], control_mode=spec["control_mode"],
                 control_freq=spec["control_freq"], sim_freq=spec["sim_freq"], max_episode_steps=spec["horizon"],
                 rgb_overlay=spec["overlay"], **extra)
    reset = {"robot_init_options": {"init_xy": list(spec["robot_xy"]), "init_rot_quat": _r(robot_quat(spec["robot_yaw"]))},
             "obj_init_options": obj}
    return {"unit": unit, "seed": seed, "kind": kind, "env_name": spec["env_name"], "build": build, "reset": reset,
            "override": override}


def grid_size(unit):
    return ALL_TASKS[unit]["n_test"]


BRIDGE_DROPPED = (5, 10, 17, 22)


def test_codes(unit):
    """The 20 grid entries of the harness test seeds 0-19 (ascending; seed s -> the s-th): a stratified subset of the
    official grid, since the E8 / E9b / X2 stack runs test seeds 0-19 (check_track.check_static). Bridge: the 24
    episode ids without 5, 10, 17, 22 (one per position block of 6, alternating orientations; stack: two per cube
    size). Coke: s -> urdf s % 4, orientation s % 3, x index s % 5, y index (s % 5 + s // 5) % 5 (every urdf 5 times,
    every orientation 6-7 times, every x and every y index 4 times, no two seeds on one cell). Move near: s -> urdf
    s % 4, triplet s % 5, source / target pair s % 6, xy pattern (s // 2) % 2 (episode_id = triplet * 12 + pattern * 6
    + pair)."""
    if unit.startswith("bridge_"):
        codes = [i for i in range(24) if i not in BRIDGE_DROPPED]
    elif unit == "google_coke":
        codes = [(s % 4) * 75 + (s % 3) * 25 + (s % 5) * 5 + (s % 5 + s // 5) % 5 for s in TEST_SEEDS]
    elif unit == "google_move_near":
        codes = [(s % 4) * 60 + (s % 5) * 12 + ((s // 2) % 2) * 6 + s % 6 for s in TEST_SEEDS]
    else:
        raise KeyError(unit)
    assert len(set(codes)) == len(TEST_SEEDS) and all(0 <= c < grid_size(unit) for c in codes), (unit, codes)
    return tuple(sorted(codes))


ALL_SEED_MAP = {u: {**dict(zip(TEST_SEEDS, test_codes(u))), **{s: s for s in DEV_SEEDS}} for u in ALL_TASKS}

UNIT = os.environ.get("SIM_UNIT", "")
if UNIT:
    if UNIT not in ALL_TASKS:
        raise SystemExit(f"SIM_UNIT must be one of {sorted(ALL_TASKS)}, got {UNIT!r}")
    TASKS = {UNIT: ALL_TASKS[UNIT]}
    SEED_MAP = {UNIT: dict(ALL_SEED_MAP[UNIT])}
else:
    TASKS = dict(ALL_TASKS)
    SEED_MAP = {u: dict(m) for u, m in ALL_SEED_MAP.items()}

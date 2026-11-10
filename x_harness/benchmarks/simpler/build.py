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

"""Builds and resets SimplerEnv episodes from tasks.episode_spec exactly as SimplerEnv's evaluator does
(simpler_env/evaluation/maniskill2_evaluator.py: build_maniskill2_env(env_name, **additional_env_build_kwargs,
obs_mode="rgbd", robot, sim_freq, control_mode, control_freq, max_episode_steps, scene_name,
camera_cfgs={"add_segmentation": True}, rgb_overlay_path), then env.reset(options={"robot_init_options": {"init_xy",
"init_rot_quat"}, "obj_init_options": ...})). The overlay images are ManiSkill2_real2sim's data/real_inpainting.

EnvCache builds a new env for every reset, as the evaluator builds one per episode: reusing an env made the first
frame of a reset depend on the env's history (smoke verification-121194: google_coke, google_move_near and
bridge_eggplant failed gate.py's reset check; bridge_carrot passed). Dev specs replace layout tables on the fresh
env instance before the reset; orig keeps the env's own tables (probe.py compares the dev ones with them).
"""
import copy
import json

import numpy as np
from mani_skill2_real2sim import ASSET_DIR
from simpler_env.utils.env.env_builder import build_maniskill2_env

OVERRIDABLE = ("_xy_configs", "_quat_configs", "triplets", "_xy_config_per_triplet")


def build_kwargs(spec):
    b = dict(spec["build"])
    overlay = b.pop("rgb_overlay")
    return dict(obs_mode="rgbd", camera_cfgs={"add_segmentation": True},
                rgb_overlay_path=str(ASSET_DIR / "real_inpainting" / overlay), **b)


def _as_arrays(override):
    out = {}
    for k, v in override.items():
        assert k in OVERRIDABLE, k
        if k == "triplets":
            out[k] = [tuple(t) for t in v]
        elif k == "_xy_config_per_triplet":
            out[k] = [tuple(list(p) for p in xy) for xy in v]
        else:
            out[k] = [np.asarray(x, dtype=np.float64) for x in v]
    return out


def reset_options(spec):
    r = copy.deepcopy(spec["reset"])
    ro = r["robot_init_options"]
    ro["init_xy"] = np.asarray(ro["init_xy"], dtype=np.float64)
    ro["init_rot_quat"] = np.asarray(ro["init_rot_quat"], dtype=np.float64)
    if "init_xy" in r["obj_init_options"]:
        r["obj_init_options"]["init_xy"] = np.asarray(r["obj_init_options"]["init_xy"], dtype=np.float64)
    return r


class EnvCache:
    def __init__(self):
        self.env, self.key, self.orig = None, None, None

    def get(self, spec):
        """A new env for spec (module docstring)."""
        self.close()
        self.env = build_maniskill2_env(spec["env_name"], **build_kwargs(spec))
        self.key = (spec["env_name"], json.dumps(spec["build"], sort_keys=True))
        raw = self.env.unwrapped
        self.orig = {k: copy.deepcopy(getattr(raw, k)) for k in OVERRIDABLE if hasattr(raw, k)}
        return self.env

    def reset(self, spec):
        """Builds a new env and resets it for spec; returns (env, obs, info)."""
        env = self.get(spec)
        raw = env.unwrapped
        for k, v in self.orig.items():
            setattr(raw, k, copy.deepcopy(v))
        if spec["override"]:
            for k, v in _as_arrays(spec["override"]).items():
                assert k in self.orig, f"{spec['env_name']} has no {k}"
                setattr(raw, k, v)
        obs, info = env.reset(seed=int(spec["seed"]), options=reset_options(spec))
        return env, obs, info

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:  # noqa: BLE001  (a renderer that is already gone)
                pass
        self.env, self.key, self.orig = None, None, None

# Third-party notices

X-Harness is licensed under Apache 2.0 (see [LICENSE](LICENSE)). It contains no third-party source files, but
parts of it follow the interfaces, wire formats or evaluation protocols of other projects, and a few short
functions were adapted from them. Those projects are listed here. Nothing of theirs is installed by this
package: each is installed by you, under its own license. Check a project's license before you use it; the
licenses named below are as their repositories stated them when this was written.

## Code adapted or protocols followed

| Project | What this repository takes from it | Where |
|---|---|---|
| **OpenPI** (Physical Intelligence), Apache 2.0 | the websocket policy protocol and its msgpack encoding of numpy arrays (re-implemented, wire compatible); the LIBERO evaluation settings of its example (step limits, settling steps, image preprocessing, `quat2axisangle`) | `x_harness/policies/transports.py`, `x_harness/benchmarks/real_yam/wire.py`, `x_harness/benchmarks/libero/` |
| **robosuite**, MIT | camera intrinsics, camera pose and depth conversion functions, adapted | `x_harness/benchmarks/libero/env.py`, `x_harness/benchmarks/robocasa/env.py` |
| **SimplerEnv**, MIT | the visual-matching evaluation grids, transcribed from its evaluation scripts, and its environment build steps | `x_harness/benchmarks/simpler/tasks.py`, `x_harness/benchmarks/simpler/build.py` |
| **INT-ACT** and **open-pi-zero** | the gripper post-processing conventions of their SimplerEnv adapters for the Bridge and Fractal checkpoints | `x_harness/benchmarks/simpler/vla.py` |
| **RoboTwin 2.0** | the instruction selection of its evaluation script; its task and planner interfaces | `x_harness/benchmarks/robotwin/` |
| **RoboMME** | its environment runner and task list | `x_harness/benchmarks/robomme/` |

## Simulators and benchmarks the adapters call

LIBERO and LIBERO-PRO, ManiSkill3 (SAPIEN, mplib), RoboMME, RoboCasa365, RoboTwin 2.0 (CuRobo), RoboDojo
(specification only), SimplerEnv (ManiSkill2_real2sim), VLABench (dm_control, MuJoCo). None is included or
installed.

## Models

The perception server loads these when you start it; none is included:

- **Grounding DINO** (open-vocabulary detection) and **OWLv2** (optional alternative)
- **SAM 2** (segmentation)
- **CoTracker3** (point tracking). Its code and weights are published under a non-commercial license.
- **Depth Anything V2** (monocular depth). The Small model is the one the report uses; larger models have other
  terms.

The base-policy checkpoints listed in `x_harness/policies/base.py` (pi0, pi0.5 and its fine-tunes, MME-VLA,
RLDX-1, Xiaomi-Robotics-1, DM0.5, WALL-OSS-1.0-lite, Awomo-0.5I) and the vision-language models named in
`x_harness/harness/vlm.py` are referred to by name only. No weights, inference code or API client library of
theirs is included.

## Figures

The images in `assets/` are figures of the technical report this repository accompanies.

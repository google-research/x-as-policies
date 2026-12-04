# Third-party notices

X-Harness is licensed under Apache 2.0 (see [LICENSE](LICENSE)). It contains no third-party source files, but
parts of it follow the interfaces, wire formats or evaluation protocols of other projects, and a few short
functions were adapted from them. Those projects are listed here. Nothing of theirs is installed by this
package: each is installed by you, under its own license. Check a project's license before you use it; the
licenses named below are as their repositories stated them when this was written.

## Code adapted or protocols followed

| Project | What this repository takes from it | Where |
|---|---|---|
| **[OpenPI](https://github.com/Physical-Intelligence/openpi)** (Physical Intelligence), Apache 2.0 | the websocket policy protocol and its msgpack encoding of numpy arrays (re-implemented, wire compatible); the LIBERO evaluation settings of its example (step limits, settling steps, image preprocessing, `quat2axisangle`) | `x_harness/policies/transports.py`, `x_harness/benchmarks/real_yam/wire.py`, `x_harness/benchmarks/libero/` |
| **robosuite**, MIT | camera intrinsics, camera pose and depth conversion functions, adapted | `x_harness/benchmarks/libero/env.py`, `x_harness/benchmarks/robocasa/env.py` |
| **[SimplerEnv](https://github.com/simpler-env/SimplerEnv)**, MIT | the visual-matching evaluation grids, transcribed from its evaluation scripts, and its environment build steps | `x_harness/benchmarks/simpler/tasks.py`, `x_harness/benchmarks/simpler/build.py` |
| **INT-ACT** and **open-pi-zero** | the gripper post-processing conventions of their SimplerEnv adapters for the Bridge and Fractal checkpoints | `x_harness/benchmarks/simpler/vla.py` |
| **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)** | the instruction selection of its evaluation script; its task and planner interfaces | `x_harness/benchmarks/robotwin/` |
| **[RoboMME](https://robomme.github.io/)** ([benchmark](https://github.com/RoboMME/robomme_benchmark), [policy learning](https://github.com/RoboMME/robomme_policy_learning)) | its environment runner and task list | `x_harness/benchmarks/robomme/` |
| **[LeRobot](https://github.com/huggingface/lerobot)**, Apache 2.0 | policy-loading interface used by the optional RoboCasa365 and RoboTwin 2.0 `vla_server.py` wrappers | `x_harness/benchmarks/robocasa/vla_server.py`, `x_harness/benchmarks/robotwin/vla_server.py` |

## Simulators and benchmarks the adapters call

[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), [ManiSkill3](https://github.com/haosulab/ManiSkill) (SAPIEN, mplib), [RoboMME](https://robomme.github.io/), [RoboCasa365](https://github.com/robocasa/robocasa), [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (CuRobo), [RoboDojo](https://robodojo-benchmark.com) (specification only), [SimplerEnv](https://github.com/simpler-env/SimplerEnv) (`ManiSkill2_real2sim`), [VLABench](https://github.com/OpenMOSS/VLABench) (`dm_control`, MuJoCo). None is included or installed.

## Models

The perception server loads these when you start it; none is included:

- **Grounding DINO** (open-vocabulary detection) and **OWLv2** (optional alternative)
- **SAM 2** (segmentation)
- **[CoTracker3](https://github.com/facebookresearch/co-tracker)** (optional point tracking). Its code and weights are published under a non-commercial license.
- **Depth Anything V2** (monocular depth). The Small model is the one the report uses; larger models have other
  terms.

The base-policy checkpoints listed in `x_harness/policies/base.py` (pi0, pi0.5 and its fine-tunes, MME-VLA,
RLDX-1, Xiaomi-Robotics-1, DM0.5, WALL-OSS-1.0-lite, Awomo-0.5I) and the vision-language models named in
`x_harness/harness/vlm.py` are referred to by name only. No weights, inference code or API client library of
theirs is included.

## Figures

The images in `assets/` are figures of the technical report this repository accompanies.

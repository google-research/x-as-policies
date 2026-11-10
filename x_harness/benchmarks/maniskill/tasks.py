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

"""E7-A ManiSkill3 task table (task choice: protocol 2026-10-06 17:20).

instruction: what every arm is told. ManiSkill has no language instructions, so these are written from each env's
docstring and success check (our choice, fixed before any arm runs).
phrases: the detection queries of the tool smoke's perception check (our choice).
actors: phrase -> env attribute of the sim actor it names; only the tool smoke's scoring and the oracle-pose
scripts read it, never an arm.
"""

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
TEST_SEEDS = tuple(range(20))

TASKS = {
    "StackCube-v1": dict(
        robot="panda_wristcam",
        instruction="Pick up the red cube, stack it on top of the green cube, and let go of it so that it stays there.",
        actors={"red cube": "cubeA", "green cube": "cubeB"}),
    "PullCubeTool-v1": dict(
        robot="panda",
        instruction="The blue cube is out of the robot's reach. Grasp the L-shaped tool and use its hook to pull the "
                    "blue cube toward the robot base until it is within reach.",
        actors={"blue cube": "cube", "L-shaped tool": "l_shape_tool"}),
    "PushT-v1": dict(
        robot="panda_stick",
        instruction="Use the stick to push the red T-shaped block so that it covers the gray T-shaped target on the "
                    "table (at least 90% overlap).",
        actors={"red T-shaped block": "tee", "gray T-shaped target": "goal_tee"}),
    "PegInsertionSide-v1": dict(
        robot="panda_wristcam",
        instruction="Pick up the orange-and-white peg and insert its orange end sideways into the hole of the box, "
                    "about halfway in.",
        actors={"orange and white peg": "peg", "box with a hole": "box"}),
    "PlugCharger-v1": dict(
        robot="panda_wristcam",
        instruction="Pick up the charger and plug its two prongs into the receptacle.",
        actors={"charger": "charger", "receptacle": "receptacle"}),
    "LiftPegUpright-v1": dict(
        robot="panda",
        instruction="The red-and-blue peg is lying flat on the table. Stand it upright on the table.",
        actors={"red and blue peg": "peg"}),
    "PokeCube-v1": dict(
        robot="panda",
        instruction="Pick up the blue peg and use it to push the red cube into the red-and-white circular target, "
                    "then keep the robot still.",
        actors={"blue peg": "peg", "red cube": "cube", "red and white target": "goal_region"}),
    "PlaceSphere-v1": dict(
        robot="panda",
        instruction="Pick up the blue ball, place it in the small bin, and let go of it.",
        actors={"blue ball": "obj", "bin": "bin"}),
}

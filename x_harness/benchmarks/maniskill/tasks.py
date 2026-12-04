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

"""ManiSkill3 task table (all 14 tasks evaluated in the paper).

instruction: what every program is told. ManiSkill has no language instructions, so these are written from each env's
docstring and success check (fixed before any run).
actors: phrase -> env attribute of the sim actor it names; only perception smoke tests and oracle-pose scripts read
it, never policy code.
"""

TRAIN_SEEDS = DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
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
    "PickCube-v1": dict(
        robot="panda",
        instruction="Pick up the red cube and move it into the green sphere, which marks the goal position (the sphere "
                    "is only a marker: it has no collision), then hold the cube there and keep the robot still.",
        actors={"red cube": "cube", "green sphere": "goal_site"}),
    "PushCube-v1": dict(
        robot="panda",
        instruction="Push the blue cube along the table into the red-and-white circular target, keeping the cube on "
                    "the table.",
        actors={"blue cube": "obj", "red and white target": "goal_region"}),
    "PullCube-v1": dict(
        robot="panda",
        instruction="Pull the blue cube along the table toward the robot base into the red-and-white circular target.",
        actors={"blue cube": "obj", "red and white target": "goal_region"}),
    "RollBall-v1": dict(
        robot="panda",
        instruction="Push the blue ball so that it rolls across the table into the red-and-white circular target at "
                    "the far end of the table.",
        actors={"blue ball": "ball", "red and white target": "goal_region"}),
    "PickSingleYCB-v1": dict(
        robot="panda_wristcam",
        instruction="Pick up the object on the table and move it into the green sphere, which marks the goal position "
                    "(the sphere is only a marker: it has no collision), then hold the object there and keep the robot "
                    "still.",
        actors={"object": "obj", "green sphere": "goal_site"}),
    "StackPyramid-v1": dict(
        robot="panda_wristcam",
        instruction="Put the red cube right next to the green cube, then stack the blue cube on top of both of them so "
                    "that the three cubes form a pyramid, and let go of all three cubes.",
        actors={"red cube": "cubeA", "green cube": "cubeB", "blue cube": "cubeC"}),
}

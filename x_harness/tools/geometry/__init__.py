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
"""Task-neutral 3D geometry for policy code and tools. Nothing here knows a task, a benchmark or a robot.

  active_geometry   pinhole cameras, rays, triangulation, viewpoints, spiral insertion and hinge arcs
  obb               the oriented 3D box of one object from its mask and a depth image
  inhand_geometry   what moved with the gripper, the pose of a held object, handover and intercept geometry
  micro_search      repair of a failed arrival: orientation cone, lateral spiral, step budget

Pure functions take plain arrays and camera dicts {"K": 3x3, "T_w2c": 4x4, "convention": "opencv" | "opengl"}.

Closed-loop helpers (compliant_insert, articulated_arc, look_closer, eye_in_hand_stereo, measure_inhand,
ik_cone_reach, micro_search) are generator functions over a robot handle `ctx`: they yield action dicts, receive
each action's outcome, and return a result dict. Whatever drives them sends every yielded action to the robot:

    gen = micro_search(ctx, target_xyz, axis)
    try:
        action = next(gen)
        while True:
            action = gen.send(execute(action))
    except StopIteration as stop:
        result = stop.value

`ctx` is any object with the methods the helper uses (duck typing; the package ships none, since each robot reads
its state differently; the self-tests of inhand_geometry and micro_search each define a small one):

    ee_pos(arm=None) -> [x, y, z]                      ee_state(arm=None) -> {"xyz" or "x", "y", "z", angles}
    move_ee(xyz, arm=None, **fields)                   a generator: yields one "move" action, returns its outcome
    move_camera(eye, target, camera=None, arm=None)    a generator: returns True when the view was reached
    camera(name) -> camera dict    image(name)    depth(name)    wrist_camera(arm)    cameras()
    remaining_steps() -> int                           arms, default_arm(xyz): optional, for two-arm robots
"""

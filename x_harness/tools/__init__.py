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
"""What policy code can sense and compute with.

  vision.py             the `vision` object a program gets: detect, get_scene_graph, tools; call budgets
  toolbox.py            the tool registry (@register_tool) and the built-in geometry tools
  perception.py         client of the perception server; perception_server.py / perception_models.py: the server
  scene_graph.py        3D scene graphs from masks and depth
  geometry/             multi-view geometry, oriented boxes, in-hand pose, contact search
  skill_cards.py        helper functions and lessons carried from one task's code to another's
  metric_depth.py       metric depth from monocular inverse depth and known geometry (reference implementation)
  tool_bank.py          a four-hook tool bank around frozen policy code (reference implementation)
"""
from x_harness.tools.toolbox import ToolBox, ToolSpec, get_registered_tools, register_tool, unregister_tool
from x_harness.tools.vision import ColorPerception, Vision

__all__ = ["ColorPerception", "ToolBox", "ToolSpec", "Vision", "get_registered_tools", "register_tool",
           "unregister_tool"]

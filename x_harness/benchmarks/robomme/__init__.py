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

"""RoboMME tool layer (track mm): tasks, motion primitives and the VLA control, perception, action contract, episode
runner. The E7-A ManiSkill3 layer (scripts/e7/ms3, the same simulator and robot) on RoboMME's episodes, with E10's
policy control on RoboMME's own VLA (MME-VLA GroundSG, the checkpoint E1 ran)."""

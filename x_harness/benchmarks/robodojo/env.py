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
"""RoboDojo environment: not included. This module only explains what is needed.

RoboDojo runs inside its own evaluation stack (Isaac Sim 5.1 and the RoboDojo policy-lab checkout), which starts the
simulator, loads a policy class and calls it once per decision. Connecting the harness therefore means writing a
policy class inside that checkout that (1) builds obs from its three RGB images and the two arms' end-effector
states, (2) calls a ProgramHost (x_harness/program/host.py) for the next action, (3) checks it with
contract.validate_action using the checkout's own target labels and bounds, and (4) maps policy / move / hold to the
checkout's run-policy, move-end-effector and hold calls. That adapter depends on the checkout's internal classes and
is not shipped: this package contains no RoboDojo or policy-lab code.
"""
from x_harness.core.errors import InfrastructureError

SETUP = ("RoboDojo is a specification here (x_harness/benchmarks/robodojo): the simulator adapter is not shipped. "
         "Install RoboDojo with its policy-lab checkout and write the adapter described in "
         "x_harness/benchmarks/robodojo/env.py; docs/benchmarks.md has the steps.")


def make_env(task, **options):
    raise InfrastructureError(SETUP)


class Episode:
    def __init__(self, *args, **kwargs):
        raise InfrastructureError(SETUP)

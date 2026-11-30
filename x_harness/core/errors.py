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

"""The error classes of the package. Which one is raised decides how an episode is counted.

ProgramError         the policy code broke its contract (an exception, a timeout, an invalid action, a refused
                     source). The episode ends as a failure of that code and is scored 0.
InfrastructureError  a simulator, server, transport or installation fault. It is never scored: the runner lets it
                     propagate, so a crashed simulator cannot look like 0% success.
ToolInputError       policy code passed invalid input to a tool. It is a ValueError raised inside the policy code,
                     so a bug of the code stays the code's failure.
SplitViolation       an attempt to read test episodes where only training episodes are allowed.
"""


class ProgramError(Exception):
    """The policy code broke its contract; the episode is that code's failure."""


class InfrastructureError(RuntimeError):
    """A simulator, server, transport or installation fault; never counted as a policy failure."""


class ToolInputError(ValueError):
    """Policy code passed invalid input to a tool."""


class SplitViolation(RuntimeError):
    """Test episodes were requested where only training episodes are allowed."""

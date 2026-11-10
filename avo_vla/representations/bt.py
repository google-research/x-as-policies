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

"""Behavior-tree node constructors (e5 arm X-BT). Nodes only hold their arguments; tracker.py ticks them.

Predicates and actions are named by strings: the names of Program methods.
"""


class Sequence:
    """Ticks its children in order, from the first one, on every tick; returns the first status that is
    not SUCCESS, or SUCCESS when all succeed. Earlier children are re-checked each tick (preemptive)."""

    def __init__(self, *children):
        self.children = list(children)


class MemorySequence(Sequence):
    """Like Sequence, but while a child is RUNNING the next tick resumes at that child."""


class Fallback(Sequence):
    """Ticks its children in order; returns the first status that is not FAILURE, or FAILURE when all fail."""


class Retry:
    """Re-ticks child in the same tick after a FAILURE, up to max_attempts attempts in all."""

    def __init__(self, child, max_attempts):
        self.child, self.max_attempts = child, max_attempts


class Timeout:
    """FAILURE once child has been RUNNING for chunks consecutive ticks; otherwise child's status."""

    def __init__(self, child, chunks):
        self.child, self.chunks = child, chunks


class Condition:
    """SUCCESS when Program.<predicate>(ctx) is true, else FAILURE."""

    def __init__(self, predicate):
        self.predicate = predicate


class Action:
    """SUCCESS (no action) when done_if is true; FAILURE when fail_if is true, or after chunks consecutive
    actions without done_if; otherwise emits Program.<act>(ctx) and is RUNNING."""

    def __init__(self, act, done_if=None, fail_if=None, chunks=None):
        self.act, self.done_if, self.fail_if, self.chunks = act, done_if, fail_if, chunks

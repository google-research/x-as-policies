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
"""Shared read-only lazy dict base used for observation isolation and lazy camera rendering."""
import copy
from collections.abc import ItemsView, Mapping, ValuesView


class LazyReadOnlyDict(dict):
    """Read-only lazy dict subclass: keys are known up front, values resolve on __getitem__."""

    def __init__(self, keys):
        super().__init__({k: None for k in keys})

    def get(self, key, default=None):
        if not super().__contains__(key):
            return default
        return self[key]

    def values(self):
        return ValuesView(self)

    def items(self):
        return ItemsView(self)

    def copy(self):
        return {k: self[k] for k in self}

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return copy.deepcopy(self.copy(), memo)

    def __or__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        out = self.copy()
        out.update({k: other[k] for k in other})
        return out

    def __ror__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        out = {k: other[k] for k in other}
        out.update(self.copy())
        return out

    def __repr__(self):
        return f"{type(self).__name__}({list(self)!r})"

    def __eq__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        return len(self) == len(other) and set(self) == set(other) and all(self[k] == other[k] for k in self)

    def _readonly(self, *args, **kwargs):
        raise TypeError(f"{type(self).__name__} is read-only")

    __setitem__ = __delitem__ = pop = popitem = clear = update = setdefault = __ior__ = _readonly

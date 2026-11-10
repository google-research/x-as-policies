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

"""Keep routine verification offline. Historical live experiments require opt-in."""
from pathlib import Path
import pytest

def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", default=False,
                     help="Run integration tests that may use a GPU and external model APIs")

def pytest_collection_modifyitems(config, items):
    live_files = {"test_vlm_judge.py", "test_vision_diagnostics_integration.py"}
    for item in items:
        if Path(str(item.fspath)).name in live_files:
            item.add_marker(pytest.mark.live)
        if "live" in item.keywords and not config.getoption("--run-live"):
            item.add_marker(pytest.mark.skip(reason="Live simulator/API experiment; use --run-live explicitly"))

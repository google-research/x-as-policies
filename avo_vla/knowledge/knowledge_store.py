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

"""Knowledge Store Registry for AVO-VLA.

Manages crystallized domain knowledge modules synthesized from exploratory tasks,
enabling zero-shot and few-shot cross-task knowledge transfer.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger("avo_vla.knowledge")

KNOWLEDGE_DIR = Path(__file__).parent.resolve()
REGISTRY_FILE = KNOWLEDGE_DIR / "registry.json"

class KnowledgeStore:
    """Registry for saving, cataloging, and retrieving crystallized Code-as-Knowledge modules."""

    def __init__(self, knowledge_dir: Optional[Path] = None):
        self.knowledge_dir = Path(knowledge_dir) if knowledge_dir else KNOWLEDGE_DIR
        self.registry_file = self.knowledge_dir / "registry.json"
        self._ensure_registry()

    def _ensure_registry(self):
        """Initialize registry with built-in crystallized modules if not present."""
        if not self.registry_file.exists():
            default_registry = {
                "permanence_spatial_tracker": {
                    "task_family": "permanence_suite",
                    "filename": "permanence_spatial_tracker.py",
                    "description": "Spatial memory tracker handling occlusions, container displacement propagation, and entity swaps.",
                    "archetype_task": "ButtonUnmask",
                    "compatible_tasks": ["ButtonUnmask", "ButtonUnmaskSwap", "VideoUnmask", "VideoUnmaskSwap"]
                },
                "temporal_counter_automata": {
                    "task_family": "counting_suite",
                    "filename": "temporal_counter_automata.py",
                    "description": "State automata tracking repetition counts, phase completions, and stop-button triggers.",
                    "archetype_task": "PickXtimes",
                    "compatible_tasks": ["PickXtimes", "SwingXtimes", "BinFill", "StopCube"]
                }
            }
            with open(self.registry_file, "w") as f:
                json.dump(default_registry, f, indent=2)

    def get_registry(self) -> Dict[str, Any]:
        with open(self.registry_file, "r") as f:
            return json.load(f)

    def list_available_knowledge(self) -> List[Dict[str, Any]]:
        reg = self.get_registry()
        return [{"name": k, **v} for k, v in reg.items()]

    def resolve_module_path(self, module_name_or_path: str) -> Optional[str]:
        """Resolve a knowledge name or path to an absolute python file path."""
        # If it's already an existing file path
        if os.path.exists(module_name_or_path):
            candidate = Path(module_name_or_path).resolve()
            if candidate.is_dir() and (candidate / "bundle.json").is_file():
                from avo_vla.evolution.packages import read_package
                _, main, root = read_package(candidate)
                return str(root / main)
            return str(candidate)

        # Check by registry key
        reg = self.get_registry()
        if module_name_or_path in reg:
            target_file = self.knowledge_dir / reg[module_name_or_path]["filename"]
            if target_file.exists():
                return str(target_file.resolve())

        # Check by filename inside knowledge dir
        candidate = self.knowledge_dir / f"{module_name_or_path}.py"
        if candidate.exists():
            return str(candidate.resolve())

        candidate = self.knowledge_dir / module_name_or_path
        if candidate.exists():
            return str(candidate.resolve())

        return None

    def register_knowledge(self, name: str, task_family: str, filename: str, description: str, archetype: str, compatible: List[str]):
        reg = self.get_registry()
        reg[name] = {
            "task_family": task_family,
            "filename": filename,
            "description": description,
            "archetype_task": archetype,
            "compatible_tasks": compatible
        }
        with open(self.registry_file, "w") as f:
            json.dump(reg, f, indent=2)
        logger.info(f"Registered knowledge module: {name} ({filename})")

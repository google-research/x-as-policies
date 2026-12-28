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
"""Append-only multimodal SFT trajectory exporter (`schema: x_harness.sft.v1`).

Exports training-split evolution rounds, rescue/online turns, or released Hugging Face archive policies to standard
chat-format JSONL (`messages: [system, user, assistant]` + `metadata`). Enforces split discipline: writing records
tagged `split="test"` raises `SplitViolation` unless `allow_test=True` is passed explicitly.
"""
import base64
import json
import os
import threading
import time

from x_harness.core.errors import SplitViolation
from x_harness.harness.vlm import normalize

SCHEMA = "x_harness.sft.v1"
IMAGE_OMITTED = "[image omitted]"


def format_user_content(parts, *, include_images=True):
    """Convert `vlm.normalize(parts)` into OpenAI-style chat content blocks (or a plain string if text-only)."""
    if isinstance(parts, str):
        return parts
    blocks = []
    has_image = False
    for msg in normalize(parts):
        for group in msg.get("groups") or []:
            for item in group:
                if "text" in item:
                    blocks.append({"type": "text", "text": str(item["text"])})
                elif "image" in item:
                    if include_images:
                        has_image = True
                        mime = item.get("mime") or "image/png"
                        b64 = base64.b64encode(item["image"]).decode("ascii")
                        blocks.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        })
                    else:
                        blocks.append({"type": "text", "text": IMAGE_OMITTED})
    if not has_image and all(b["type"] == "text" for b in blocks):
        return "\n".join(b["text"] for b in blocks)
    return blocks


class SFTWriter:
    """Thread-safe append-only JSONL writer for `x_harness.sft.v1` trajectories."""

    def __init__(self, path, *, include_images=True, allow_test=False):
        self.path = os.fspath(path)
        self.include_images = bool(include_images)
        self.allow_test = bool(allow_test)
        self.count = 0
        self._lock = threading.Lock()

    def write(self, record):
        split = str(record.get("split") or "train")
        if split == "test" and not self.allow_test:
            raise SplitViolation("refusing to export test-split trajectories to SFT without allow_test=True")
        line = (json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        parent = os.path.dirname(os.path.abspath(self.path))
        with self._lock:
            os.makedirs(parent, exist_ok=True)
            with open(self.path, "a+b") as f:
                # A previous run may have stopped before its newline, even mid-UTF-8.
                if f.seekable() and f.seek(0, os.SEEK_END):
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        line = b"\n" + line
                f.write(line)
            self.count += 1
        return record

    def record_turn(self, source, *, system, user_parts, assistant_text, metadata=None, split="train"):
        """Format and append one (system, user, assistant) SFT example."""
        if str(split) == "test" and not self.allow_test:
            raise SplitViolation("refusing to export test-split trajectories to SFT without allow_test=True")
        messages = []
        if system:
            messages.append({"role": "system", "content": str(system)})
        messages.append({
            "role": "user",
            "content": format_user_content(user_parts, include_images=self.include_images),
        })
        messages.append({"role": "assistant", "content": str(assistant_text)})
        record = {
            "schema": SCHEMA,
            "source": str(source),
            "split": str(split),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "messages": messages,
            "metadata": dict(metadata or {}),
        }
        return self.write(record)

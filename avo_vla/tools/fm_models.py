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

"""Offline perception foundation models for arm I6-fm: open-vocabulary detection, box-prompted
segmentation and point tracking on the 256x256 front camera.

Loaded by the FM server (scripts/serve_fm_tools.py) and the accuracy check
(scripts/fm_tool_accuracy.py); the sandboxed tracker never imports torch. Weights come from the
local Hugging Face cache (downloaded once on a login node); CoTracker's code lives in ~/envs/fm_extra,
which must be on PYTHONPATH. All image points are (row, col) pixels, matching the grounded
subgoals, and boxes are [row0, col0, row1, col1].
"""
import os

import numpy as np
import torch

from avo_vla.tools.boxes import clamp_box

DETECTORS = {"owlv2": "google/owlv2-base-patch16-ensemble", "gdino": "IDEA-Research/grounding-dino-tiny"}
SAM2 = "facebook/sam2.1-hiera-small"
COTRACKER = ("facebook/cotracker3", {"offline": "scaled_offline.pth", "online": "scaled_online.pth"})


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class Detector:
    """Open-vocabulary boxes for a list of phrases; every box above `threshold`, best first."""

    def __init__(self, name="owlv2", device=None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.name, self.device = name, device or _device()
        repo = DETECTORS[name]
        self.processor = AutoProcessor.from_pretrained(repo)
        if name == "owlv2":
            from transformers import Owlv2ForObjectDetection
            self.model = Owlv2ForObjectDetection.from_pretrained(repo)
        else:
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(repo)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, image, phrases, threshold=0.1):
        image = np.asarray(image, dtype=np.uint8)
        h, w = image.shape[:2]
        phrases = [phrases] if isinstance(phrases, str) else list(phrases)
        if self.name == "owlv2":
            inputs = self.processor(text=[phrases], images=image, return_tensors="pt").to(self.device)
            out = self.model(**inputs)
            # OWLv2 pads to a square before resizing; the front image is already square.
            res = self.processor.post_process_grounded_object_detection(
                out, threshold=threshold, target_sizes=torch.tensor([[max(h, w), max(h, w)]]))[0]
            labels = [phrases[int(i)] for i in res["labels"]]
        else:
            text = ". ".join(p.lower().strip(" .") for p in phrases) + "."
            inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
            out = self.model(**inputs)
            res = self.processor.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=threshold, text_threshold=threshold,
                target_sizes=[(h, w)])[0]
            labels = [str(t) for t in res.get("text_labels", res["labels"])]
        dets = []
        for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), labels):
            x0, y0, x1, y1 = box
            dets.append({"box": clamp_box([y0, x0, y1, x1], h, w), "score": float(score), "label": label})
        return sorted(dets, key=lambda d: -d["score"])


class Segmenter:
    """SAM 2.1 masks from box prompts; returns (bool masks HxW, iou scores)."""

    def __init__(self, device=None):
        from transformers import Sam2Model, Sam2Processor
        self.device = device or _device()
        self.processor = Sam2Processor.from_pretrained(SAM2)
        self.model = Sam2Model.from_pretrained(SAM2).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, image, boxes):
        if not boxes:
            return [], []
        image = np.asarray(image, dtype=np.uint8)
        xyxy = [[b[1], b[0], b[3], b[2]] for b in boxes]
        inputs = self.processor(images=image, input_boxes=[xyxy], return_tensors="pt").to(self.device)
        out = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        masks = masks[:, 0].numpy().astype(bool)
        return list(masks), out.iou_scores[0, :, 0].float().cpu().tolist()


def mask_summary(mask):
    """Centroid (row, col), pixel area and tight box of a boolean mask; None when empty."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    return {"centroid": [float(rows.mean()), float(cols.mean())], "area": int(len(rows)),
            "mask_box": [int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())]}


class PointTracker:
    """CoTracker3 on a clip. Queries are (frame, row, col); returns rows/cols (T, N, 2) and
    visibility (T, N). `mode` picks the offline (bidirectional, whole clip) or online checkpoint."""

    def __init__(self, mode="offline", device=None):
        from huggingface_hub import hf_hub_download
        from cotracker.predictor import CoTrackerOnlinePredictor, CoTrackerPredictor
        self.mode, self.device = mode, device or _device()
        ckpt = hf_hub_download(COTRACKER[0], COTRACKER[1][mode])
        cls = CoTrackerPredictor if mode == "offline" else CoTrackerOnlinePredictor
        self.model = cls(checkpoint=ckpt).to(self.device)

    @torch.no_grad()
    def __call__(self, frames, queries, stride=1):
        frames = np.asarray(frames, dtype=np.uint8)
        index = np.arange(0, len(frames), stride)
        if index[-1] != len(frames) - 1:
            index = np.append(index, len(frames) - 1)
        # Query frames must be in the subsampled clip; map each to its nearest kept frame.
        q = torch.tensor([[float(np.abs(index - t).argmin()), c, r] for t, r, c in queries],
                         dtype=torch.float32, device=self.device)[None]
        video = torch.from_numpy(frames[index]).permute(0, 3, 1, 2)[None].float().to(self.device)
        if self.mode == "offline":
            tracks, vis = self.model(video, queries=q, backward_tracking=True)
        else:
            tracks, vis = self._online(video, q)
        xy = tracks[0].cpu().numpy()
        rc = np.stack([xy[..., 1], xy[..., 0]], axis=-1)
        vis = vis[0].cpu().numpy().astype(bool)
        # Back to the full frame rate: hold each kept frame's estimate until the next kept frame.
        full = np.searchsorted(index, np.arange(len(frames)), side="right") - 1
        return rc[full], vis[full]

    def _online(self, video, q):
        m, step = self.model, self.model.step
        T = video.shape[1]
        # Repeat the last frame so the final window reaches past T; outputs are cut back to T.
        pad = step * 2 + (-T) % step
        video = torch.cat([video, video[:, -1:].expand(-1, pad, -1, -1, -1)], dim=1)
        m(video_chunk=video, is_first_step=True, queries=q)
        tracks = vis = None
        for start in range(0, video.shape[1] - step, step):
            tracks, vis = m(video_chunk=video[:, start:start + step * 2])
        return tracks[:, :T], vis[:, :T]


def env_paths():
    """Extra import path for CoTracker's code (a pip --target install in ~/envs/fm_extra)."""
    extra = os.path.expanduser("~/envs/fm_extra")
    return [extra] if os.path.isdir(extra) else []

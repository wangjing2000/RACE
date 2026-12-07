from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

class FasterRCNNExtractor:
    def __init__(
        self,
        weights_path: str | Path,
        device: torch.device,
        top_n: int = 15,
        score_thresh: float = 0.3,
        min_box_size: int = 8,
    ):
        self.device = device
        self.top_n = top_n
        self.score_thresh = score_thresh
        self.min_box_size = min_box_size

        self.model = fasterrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=91
        )
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _detect_single(self, image: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        img = image.convert("RGB")
        w, h = img.size
        tensor = to_tensor(img).to(self.device)
        outputs = self.model([tensor])[0]

        boxes = outputs["boxes"].detach().cpu().numpy()
        scores = outputs["scores"].detach().cpu().numpy()

        keep = []
        for k in range(len(scores)):
            if scores[k] < self.score_thresh:
                continue
            x1, y1, x2, y2 = boxes[k]
            x1 = max(0.0, min(float(x1), w - 1))
            y1 = max(0.0, min(float(y1), h - 1))
            x2 = max(0.0, min(float(x2), w))
            y2 = max(0.0, min(float(y2), h))
            if (x2 - x1) < self.min_box_size or (y2 - y1) < self.min_box_size:
                continue
            keep.append((scores[k], (x1, y1, x2, y2)))

        keep.sort(key=lambda x: x[0], reverse=True)
        keep = keep[: self.top_n]

        if not keep:
            return (np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32))

        kept_scores = np.array([s for s, _ in keep], dtype=np.float32)
        kept_boxes = np.array([b for _, b in keep], dtype=np.float32)
        return kept_boxes, kept_scores

    @torch.no_grad()
    def detect(self, image: Image.Image | List[Image.Image]) -> Tuple[np.ndarray, np.ndarray] | List[Tuple[np.ndarray, np.ndarray]]:
        if isinstance(image, list):
            return [self._detect_single(img) for img in image]
        return self._detect_single(image)

    @staticmethod
    def crop_regions(image: Image.Image, boxes: np.ndarray):
        crops = []
        for (x1, y1, x2, y2) in boxes:
            box = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            crops.append(image.convert("RGB").crop(box))
        return crops

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image

class CLIPEncoder:
    def __init__(
        self,
        model_dir: str | Path,
        language: str,
        device: torch.device,
        batch_size: int = 64,
        text_max_length: int | None = None,
    ):
        self.language = language
        self.device = device
        self.batch_size = batch_size
        self.model_dir = str(model_dir)

        if language == "zh":
            from transformers import ChineseCLIPModel, ChineseCLIPProcessor
            self.processor = ChineseCLIPProcessor.from_pretrained(
                self.model_dir, local_files_only=True
            )
            self.model = ChineseCLIPModel.from_pretrained(
                self.model_dir, local_files_only=True
            )
            self.text_max_length = text_max_length or 52
        else:
            from transformers import CLIPModel, CLIPProcessor
            self.processor = CLIPProcessor.from_pretrained(
                self.model_dir, local_files_only=True
            )
            self.model = CLIPModel.from_pretrained(
                self.model_dir, local_files_only=True
            )
            self.text_max_length = text_max_length or 77

        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.d_clip = int(self.model.config.projection_dim)

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.d_clip), dtype=np.float32)

        texts = [t if (t is not None and t.strip()) else " " for t in texts]

        feats = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i: i + self.batch_size]
            inputs = self.processor(
                text=chunk,
                padding=True,
                truncation=True,
                max_length=self.text_max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model.get_text_features(**inputs)
            feats.append(out.detach().float().cpu().numpy())
        result = np.concatenate(feats, axis=0).astype(np.float32)
        assert result.shape[1] == self.d_clip, "unexpected CLIP text feature dimension"
        return result

    @torch.no_grad()
    def encode_image(self, images: List[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.d_clip), dtype=np.float32)

        images = [img.convert("RGB") for img in images]
        feats = []
        for i in range(0, len(images), self.batch_size):
            chunk = images[i: i + self.batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model.get_image_features(**inputs)
            feats.append(out.detach().float().cpu().numpy())
        result = np.concatenate(feats, axis=0).astype(np.float32)
        assert result.shape[1] == self.d_clip, "unexpected CLIP image feature dimension"
        return result

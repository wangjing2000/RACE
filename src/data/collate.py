from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from src.utils.seed import make_generator, seed_worker

def _pad_stack(
    tensors: List[torch.Tensor], d_clip: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(tensors)
    lengths = [t.shape[0] for t in tensors]
    max_n = max(lengths) if lengths else 0

    out = torch.zeros(B, max_n, d_clip, dtype=torch.float32)
    mask = torch.zeros(B, max_n, dtype=torch.bool)
    for i, t in enumerate(tensors):
        n = t.shape[0]
        if n > 0:
            out[i, :n] = t
            mask[i, :n] = True
    return out, mask

def race_collate_fn(batch: List[Dict]) -> Dict:
    if not batch:
        raise ValueError("collate received an empty batch")

    d_clip = int(batch[0]["h_t_global"].shape[-1])

    h_t_global = torch.stack([b["h_t_global"] for b in batch], dim=0)
    h_v_global = torch.stack([b["h_v_global"] for b in batch], dim=0)

    text_feats, text_mask = _pad_stack([b["text_feats"] for b in batch], d_clip)
    region_feats, region_mask = _pad_stack([b["region_feats"] for b in batch], d_clip)
    ocr_feats, ocr_mask = _pad_stack([b["ocr_feats"] for b in batch], d_clip)

    label = torch.stack([b["label"] for b in batch], dim=0)
    sample_ids = [b["sample_id"] for b in batch]

    B = h_t_global.shape[0]
    for name, t in [
        ("h_v_global", h_v_global), ("text_mask", text_mask),
        ("region_mask", region_mask), ("ocr_mask", ocr_mask), ("label", label),
    ]:
        if t.shape[0] != B:
            raise ValueError(f"collate batch dimension mismatch: {name}={t.shape[0]} vs {B}")

    return {
        "h_t_global": h_t_global,
        "h_v_global": h_v_global,
        "text_feats": text_feats,
        "text_mask": text_mask,
        "region_feats": region_feats,
        "region_mask": region_mask,
        "ocr_feats": ocr_feats,
        "ocr_mask": ocr_mask,
        "label": label,
        "has_text": text_mask.any(dim=1),
        "has_region": region_mask.any(dim=1),
        "has_ocr": ocr_mask.any(dim=1),
        "sample_ids": sample_ids,
    }

def build_dataloader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = 42,
    drop_last: bool = False,
) -> DataLoader:
    generator = make_generator(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=race_collate_fn,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=(num_workers > 0),
    )

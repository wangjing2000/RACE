from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.dim_check import check_last_dim

_REQUIRED_KEYS = ("h_t_global", "h_v_global", "text_entity_feats",
                  "region_feats", "ocr_entity_feats", "label")

def validate_cache_sample(path, d_clip, meta_path=None, expected_label=None):
    with np.load(path, allow_pickle=False) as d:
        label = d["label"]
        if label.ndim != 0 or label.item() not in (0, 1):
            raise ValueError(f"non-binary label: {path}")
        label = int(label.item())
        for k in _REQUIRED_KEYS[:-1]:
            a = d[k]
            valid_shape = a.shape == (d_clip,) if k.startswith("h_") else a.ndim == 2 and a.shape[1] == d_clip
            if not valid_shape or not np.isfinite(a).all():
                raise ValueError(f"invalid cache dimension or value: {path}: {k} {a.shape}")
        if meta_path is not None:
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            if meta.get("label") != label:
                raise ValueError(f"npz and meta labels differ: {path}")
            for key, feature in (("text_entities", "text_entity_feats"), ("ocr_entities", "ocr_entity_feats")):
                if key in meta and len(meta[key]) != len(d[feature]):
                    raise ValueError(f"meta and feature counts differ: {path}: {key}")
        if expected_label is not None and label != expected_label:
            raise ValueError(f"cache label differs from the source label: {path}")
        return label

class RaceDataset(Dataset):
    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        d_clip: int,
        logger=None,
        strict: bool = True,
        verify_labels: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.d_clip = int(d_clip)
        self.logger = logger
        self.strict = strict
        self.verify_labels = verify_labels

        self.feat_dir = self.cache_dir / "features"
        self.meta_dir = self.cache_dir / "meta"
        split_path = self.cache_dir / "split.json"

        if not split_path.exists():
            raise FileNotFoundError(
                f"split file not found: {split_path}, run offline preprocessing first."
            )
        with open(split_path, "r", encoding="utf-8") as f:
            split_map: Dict[str, str] = json.load(f)

        pairs: List[Tuple[str, int]] = []
        n_missing = n_corrupt = n_mismatch = 0

        for sid, sp in split_map.items():
            if sp != split:
                continue
            npz_path = self.feat_dir / f"{sid}.npz"
            if not npz_path.exists():
                n_missing += 1
                if strict:
                    raise FileNotFoundError(f"missing cache: {npz_path}")
                continue

            label = self._probe_label(npz_path)
            if label is None:
                n_corrupt += 1
                if strict:
                    raise RuntimeError(
                        f"corrupt cache or missing fields: {npz_path}. "
                        f"Delete the file and re-run preprocessing "
                        f"(python main.py preprocess ...)."
                    )
                continue

            if self.verify_labels:
                meta_label = self._meta_label(sid)
                if meta_label is None or meta_label != label:
                    n_mismatch += 1
                    if strict:
                        raise RuntimeError(
                            f"{sid}: npz label={label} differs from meta label={meta_label}, "
                            f"check the source dataset with verify_cache.py."
                        )
                    continue

            pairs.append((sid, label))

        pairs.sort(key=lambda x: x[0])
        self.ids = [p[0] for p in pairs]
        self._labels = [p[1] for p in pairs]

        if n_missing and logger is not None:
            logger.warning(
                f"[{split}] {n_missing} samples have no cached features, preprocessing likely failed, and were excluded."
            )
        if n_corrupt and logger is not None:
            logger.warning(
                f"[{split}] {n_corrupt} samples have a corrupt cache and were excluded from training and evaluation."
            )
        if n_mismatch and logger is not None:
            logger.warning(
                f"[{split}] {n_mismatch} samples have mismatched npz and meta labels, run verify_cache.py."
            )
        if not self.ids:
            raise RuntimeError(f"split='{split}' has no usable sample, check the cache and the split.")

        if logger is not None:
            pos = int(sum(self._labels))
            neg = len(self._labels) - pos
            logger.info(
                f"[{split}] samples={len(self.ids)} | real(0)={neg} fake(1)={pos}"
            )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Dict:
        sid = self.ids[idx]
        npz_path = self.feat_dir / f"{sid}.npz"
        try:
            with np.load(npz_path) as data:
                missing = [k for k in _REQUIRED_KEYS if k not in data.files]
                if missing:
                    raise KeyError(f"missing fields {missing}")
                h_t = torch.from_numpy(data["h_t_global"].astype(np.float32))
                h_v = torch.from_numpy(data["h_v_global"].astype(np.float32))
                text_feats = self._to_2d(data["text_entity_feats"])
                region_feats = self._to_2d(data["region_feats"])
                ocr_feats = self._to_2d(data["ocr_entity_feats"])
                label = torch.tensor(int(data["label"]), dtype=torch.long)
        except Exception as e:
            raise RuntimeError(
                f"cannot read cache: {npz_path} ({e}). "
                f"Delete the file and re-run preprocessing, "
                f"or locate the problem with verify_cache.py."
            ) from e

        check_last_dim(h_t, self.d_clip, f"{sid}.h_t_global")
        check_last_dim(h_v, self.d_clip, f"{sid}.h_v_global")
        for arr, name in [
            (text_feats, "text_feats"),
            (region_feats, "region_feats"),
            (ocr_feats, "ocr_feats"),
        ]:
            if arr.shape[0] > 0:
                check_last_dim(arr, self.d_clip, f"{sid}.{name}")

        return {
            "sample_id": sid,
            "h_t_global": h_t,
            "h_v_global": h_v,
            "text_feats": text_feats,
            "region_feats": region_feats,
            "ocr_feats": ocr_feats,
            "label": label,
        }

    def labels(self) -> List[int]:
        return list(self._labels)

    def class_counts(self) -> Dict[int, int]:
        pos = int(sum(self._labels))
        return {0: len(self._labels) - pos, 1: pos}

    def pos_weight(self) -> float:
        counts = self.class_counts()
        return counts[0] / max(counts[1], 1)

    def _probe_label(self, npz_path: Path) -> Optional[int]:
        try:
            return validate_cache_sample(npz_path, self.d_clip, self.meta_dir / f"{npz_path.stem}.json" if self.verify_labels else None)
        except Exception:
            return None

    def _meta_label(self, sid: str) -> Optional[int]:
        p = self.meta_dir / f"{sid}.json"
        if not p.exists():
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return int(json.load(f).get("label"))
        except Exception:
            return None

    def _to_2d(self, arr: np.ndarray) -> torch.Tensor:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            a = a.reshape(0, self.d_clip) if a.size == 0 else a.reshape(1, -1)
        if a.shape[0] == 0:
            a = a.reshape(0, self.d_clip)
        return torch.from_numpy(a)

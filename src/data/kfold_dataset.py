from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.dim_check import check_last_dim

_REQUIRED_KEYS = ("h_t_global", "h_v_global", "text_entity_feats",
                  "region_feats", "ocr_entity_feats", "label")

from src.data.dataset import RaceDataset

class KFoldRaceDataset(RaceDataset):
    def __init__(self, cache_dir, split, d_clip, fold=None, logger=None, strict=True):
        root = Path(cache_dir)
        if fold is not None:
            split_path = root / "kfold" / f"split_fold{fold}.json"
            fold_root = root / "kfold" / f"cache_fold{fold}"
            expected = json.loads(split_path.read_text(encoding="utf-8"))
            actual = json.loads((fold_root / "split.json").read_text(encoding="utf-8"))
            if actual != expected:
                raise RuntimeError("the per-fold feature cache does not match its split, re-extract it")
            manifest = json.loads((fold_root / "cache_manifest.json").read_text(encoding="utf-8"))
            if manifest.get("extra", {}).get("status") != "complete" or manifest.get("fingerprint", {}).get("tfidf_source") != "train_split":
                raise RuntimeError("each fold needs its own complete preprocessing and a TF-IDF fitted on that fold train split")
            root = fold_root
        super().__init__(root, split, d_clip, logger=logger, strict=strict)
        self.fold = fold

def get_current_fold() -> int | None:
    fold_str = os.environ.get("RACE_KFOLD_FOLD")
    if fold_str is not None:
        return int(fold_str)
    return None

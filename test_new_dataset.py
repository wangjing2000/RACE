from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import build_dataloader
from src.models.race_model import RACEModel
from src.utils.metrics import TABLE_COLUMNS, binary_metrics, confusion
from train import build_ablation, load_config

class CacheDataset(Dataset):
    def __init__(self, cache_dir: Path, split: str | None, d_clip: int):
        self.feat_dir = cache_dir / "features"
        self.d_clip = d_clip

        ids: List[str]
        split_path = cache_dir / "split.json"
        if split and not split_path.exists():
            raise FileNotFoundError(split_path)
        if split and split_path.exists():
            with open(split_path, "r", encoding="utf-8") as f:
                split_map: Dict[str, str] = json.load(f)
            ids = [sid for sid, sp in split_map.items() if sp == split]
        else:
            ids = [p.stem for p in self.feat_dir.glob("*.npz")]
        self.ids = sorted(ids)
        from src.data.dataset import validate_cache_sample
        for sid in self.ids:
            validate_cache_sample(self.feat_dir / f"{sid}.npz", d_clip, cache_dir / "meta" / f"{sid}.json")
        if not self.ids:
            raise RuntimeError(f"{cache_dir} has no usable sample, split={split}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        with np.load(self.feat_dir / f"{sid}.npz") as d:
            def _2d(key):
                a = np.asarray(d[key], dtype=np.float32)
                return a.reshape(0, self.d_clip) if a.size == 0 else a
            return {
                "sample_id": sid,
                "h_t_global": torch.from_numpy(d["h_t_global"].astype(np.float32)),
                "h_v_global": torch.from_numpy(d["h_v_global"].astype(np.float32)),
                "text_feats": torch.from_numpy(_2d("text_entity_feats")),
                "region_feats": torch.from_numpy(_2d("region_feats")),
                "ocr_feats": torch.from_numpy(_2d("ocr_entity_feats")),
                "label": torch.tensor(int(d["label"]), dtype=torch.long),
            }

def parse_args():
    p = argparse.ArgumentParser(description="cross-dataset transfer evaluation")
    p.add_argument("--ckpt", required=True, help="source checkpoint, e.g. best.pt")
    p.add_argument("--test_cache", required=True, help="target cache directory")
    p.add_argument("--config", required=True,
                   help="source config used to rebuild the model dimensions, e.g. configs/weibo.yaml")
    p.add_argument("--split", default="test", help="split of the target cache, pass all for every sample")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out", default=None, help="output JSON path")
    return p.parse_args()

@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RACEModel(
        d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
        d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
        gamma=cfg.hparams.gamma, delta=cfg.hparams.delta,
        dropout=0.0, ablation=build_ablation(cfg, "full"),
    ).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    from src.utils.cache_fingerprint import file_sha256
    source = cfg.cache_dir(cfg.data.dataset) / "tfidf.joblib"
    from src.utils.cache_fingerprint import require_complete_cache
    manifest = require_complete_cache(Path(args.test_cache))
    fp = manifest["fingerprint"]
    if state.get("config", {}).get("tfidf_sha256") != file_sha256(source):
        raise RuntimeError("the source TF-IDF does not match the record in the checkpoint, retrain with the current version")
    if fp.get("tfidf_external_sha256") != file_sha256(source):
        raise RuntimeError("the target cache does not use the source train TF-IDF, build a separate transfer cache as described in the README")
    if fp.get("language") != cfg.language(cfg.data.dataset) or fp.get("models", {}).get("clip") != str(getattr(cfg.models.clip, cfg.language(cfg.data.dataset))):
        raise RuntimeError("source and target use different CLIP languages or models")
    if manifest.get("extra", {}).get("status") != "complete":
        raise RuntimeError("the transfer cache is incomplete")
    if state.get("config", {}).get("dataset") != cfg.data.dataset:
        raise RuntimeError("the checkpoint does not belong to the dataset of the source config")
    split = None if str(args.split).lower() == "all" else args.split
    ds = CacheDataset(Path(args.test_cache), split, cfg.dims.d)
    loader = build_dataloader(ds, args.batch_size, shuffle=False, num_workers=0,
                              pin_memory=(device.type == "cuda"))

    logits, labels, ids = [], [], []
    for batch in loader:
        ids += list(batch["sample_ids"])
        b = {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in batch.items()}
        logits.append(model(b)["logit"].cpu().numpy())
        labels.append(batch["label"].numpy())

    m = binary_metrics(np.concatenate(logits), np.concatenate(labels))

    print("=" * 62)
    print(f"transfer evaluation: ckpt={args.ckpt}")
    print(f"target cache: {args.test_cache}  | split={args.split} | samples={len(ds)}")
    print("=" * 62)
    print(f"  Acc       = {m['acc']:.4f}")
    print(f"  Macro-F1  = {m['macro_f1']:.4f}")
    for name, key in TABLE_COLUMNS[1:]:
        print(f"  {name:<9} = {m[key]:.4f}")
    print(f"  AUC       = {m['auc']:.4f}")
    print(f"\nconfusion matrix, rows are ground truth, columns are predictions, order real then fake:\n"
          f"{confusion(m['_labels'], m['_preds'])}")

    out = Path(args.out) if args.out else \
        Path(args.test_cache) / "transfer_result.json"
    payload = {
        "ckpt": str(args.ckpt),
        "target_cache": str(args.test_cache),
        "split": args.split,
        "samples": len(ds),
        "metrics": {k: v for k, v in m.items() if not k.startswith("_")},
        "predictions": [
            {"sample_id": sid, "logit": float(lg), "label": int(lb)}
            for sid, lg, lb in zip(ids, np.concatenate(logits), np.concatenate(labels))
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out}")

if __name__ == "__main__":
    main()

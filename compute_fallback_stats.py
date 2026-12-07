from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score

from src.data import RaceDataset, build_dataloader
from src.models.race_model import RACEModel
from train import best_ckpt_path, build_ablation, build_logger, load_config

def parse_args():
    p = argparse.ArgumentParser(description="RACE fallback statistics")
    p.add_argument("--dataset", nargs="*", default=["Weibo", "Twitter"])
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--ckpt", default=None, help="Custom checkpoint, default <ckpt_dir>/<ds>/full/best.pt")
    p.add_argument("--config", default=None,
                   help="Custom config, default configs/<ds>.yaml")
    return p.parse_args()

@torch.no_grad()
def collect(model: RACEModel, loader, device) -> Dict[str, np.ndarray]:
    model.eval()
    logits, labels, has_local = [], [], []
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        out = model(batch)
        logits.append(out["logit"].cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
        has_local.append(out["has_local"].cpu().numpy())
    return {
        "logits": np.concatenate(logits),
        "labels": np.concatenate(labels),
        "has_local": np.concatenate(has_local).astype(bool),
    }

def summarize(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    logits, labels, hl = d["logits"], d["labels"], d["has_local"]
    preds = (logits > 0).astype(int)
    total = len(labels)
    n_fb = int((~hl).sum())
    n_nfb = int(hl.sum())

    return {
        "total": total,
        "fallback_count": n_fb,
        "non_fallback_count": n_nfb,
        "trigger_rate": round(n_fb / total, 4) if total else 0.0,
        "fallback_acc": round(float(accuracy_score(labels[~hl], preds[~hl])), 4) if n_fb else float("nan"),
        "non_fallback_acc": round(float(accuracy_score(labels[hl], preds[hl])), 4) if n_nfb else float("nan"),
        "overall_acc": round(float(accuracy_score(labels, preds)), 4),
    }

def print_row(name: str, s: Dict[str, float]):
    print(f"  {name:<9} {s['total']:>6} {s['fallback_count']:>9} "
          f"{s['trigger_rate'] * 100:>10.2f}% {s['fallback_acc']:>11.4f} "
          f"{s['non_fallback_acc']:>14.4f} {s['overall_acc']:>10.4f}")

def main():
    args = parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    header = (f"\n{'Dataset':<9} {'Test':>6} {'Fallback':>9} {'Trigger':>11} "
              f"{'Fallback Acc':>11} {'Non-fallback Acc':>14} {'Overall Acc':>10}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    for ds in args.dataset:
        cfg_path = Path(args.config) if args.config else \
            Path("configs") / f"{ds.lower()}.yaml"
        if not cfg_path.exists():
            print(f"  [SKIP] {ds}: missing config {cfg_path}")
            continue
        cfg = load_config(str(cfg_path))

        ckpt = Path(args.ckpt) if args.ckpt else \
            best_ckpt_path(cfg, ds)
        if not ckpt.exists():
            print(f"  [SKIP] {ds}: missing checkpoint {ckpt}")
            continue

        logger = build_logger(Path(cfg.paths.log_dir) / ds / "fallback_stats.log",
                              name=f"race_fallback_{ds}")
        model = RACEModel(
            d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
            d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
            gamma=cfg.hparams.gamma, delta=cfg.hparams.delta,
            dropout=0.0, ablation=build_ablation(cfg, "full"),
        ).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])

        ds_obj = RaceDataset(Path(cfg.paths.cache_dir) / ds, args.split,
                             d_clip=cfg.dims.d, logger=logger)
        loader = build_dataloader(ds_obj, cfg.train.batch_size, shuffle=False,
                                  num_workers=cfg.train.num_workers,
                                  pin_memory=(device.type == "cuda"))

        s = summarize(collect(model, loader, device))
        print_row(ds, s)
        logger.info(f"{ds} {args.split}: {s}")

    print()

if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.data import RaceDataset, build_dataloader
from src.models.race_model import RACEModel
from src.utils.metrics import TABLE_COLUMNS, binary_metrics
from train import build_ablation, load_config

PARAMS = ["delta", "beta", "lambda_real"]

def parse_args():
    p = argparse.ArgumentParser(description="evaluate all sensitivity checkpoints")
    p.add_argument("--config", required=True)
    p.add_argument("--param", default=None, choices=PARAMS)
    p.add_argument("--split", default="test", choices=["val", "test"])
    return p.parse_args()

@torch.no_grad()
def evaluate_ckpt(model, loader, device) -> Dict[str, float]:
    model.eval()
    logits, labels = [], []
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        logits.append(model(batch)["logit"].cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
    return binary_metrics(np.concatenate(logits), np.concatenate(labels))

def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = cfg.data.dataset

    cache_dir = Path(cfg.paths.cache_dir) / dataset
    ds = RaceDataset(cache_dir, args.split, d_clip=cfg.dims.d, logger=None)
    loader = build_dataloader(ds, cfg.train.batch_size, shuffle=False,
                              num_workers=cfg.train.num_workers,
                              pin_memory=(device.type == "cuda"))

    roots = [Path(cfg.paths.ckpt_dir) / dataset / "sensitivity"]
    params = [args.param] if args.param else PARAMS

    rows: List[Dict] = []
    for param in params:
        cands = []
        legacy = roots[0] / param
        if legacy.exists():
            cands += [d for d in legacy.iterdir() if d.is_dir()]
        cands += [d for d in roots[0].glob(f"{param}=*") if d.is_dir()]

        for d in sorted(cands, key=lambda x: str(x)):
            ckpt_path = d / "best.pt"
            if not ckpt_path.exists():
                continue
            try:
                value = float(d.name.split("=")[-1])
            except ValueError:
                continue

            model = RACEModel(
                d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
                d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
                gamma=cfg.hparams.gamma,
                delta=(value if param == "delta" else cfg.hparams.delta),
                dropout=0.0, ablation=build_ablation(cfg, "full"),
            ).to(device)
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])

            m = evaluate_ckpt(model, loader, device)
            rows.append({"param": param, "value": value,
                         **{k: v for k, v in m.items() if not k.startswith("_")}})
            print(f"  {param}={value:<5} Acc={m['acc']:.4f} mF1={m['macro_f1']:.4f}")

    if not rows:
        print("no sensitivity checkpoint found.")
        return

    out_dir = Path(cfg.paths.log_dir) / dataset / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = ["param", "value"] + [k for _, k in TABLE_COLUMNS] + ["macro_f1", "auc"]
    csv_path = out_dir / f"all_params_{args.split}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([{k: r[k] for k in cols} for r in rows])

    header = ["Param", "Value"] + [name for name, _ in TABLE_COLUMNS] + ["Macro-F1", "AUC"]
    md = ["| " + " | ".join(header) + " |",
          "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows:
        md.append("| " + " | ".join(
            [r["param"], f"{r['value']}"] +
            [f"{r[k]:.4f}" for k in [c for _, c in TABLE_COLUMNS] + ["macro_f1", "auc"]]
        ) + " |")
    md_path = out_dir / f"all_params_{args.split}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md))
    print(f"\nsaved:\n  CSV -> {csv_path}\n  MD  -> {md_path}")

if __name__ == "__main__":
    main()

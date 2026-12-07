from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import classification_report

from src.data import RaceDataset, build_dataloader
from src.models.race_model import AblationConfig, RACEModel
from src.utils.metrics import TABLE_COLUMNS, binary_metrics, confusion
from train import best_ckpt_path, ABLATION_CHOICES, build_ablation, build_logger, load_config

def parse_args():
    p = argparse.ArgumentParser(description="RACE test-set evaluation")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", default=None, help="Single checkpoint to evaluate")
    p.add_argument("--ablation", default=None, choices=ABLATION_CHOICES)
    p.add_argument("--all_ablations", action="store_true",
                   help="Evaluate every ablation and write a comparison table")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--out_dir", default=None, help="Directory for the CSV and MD results")
    return p.parse_args()

def build_model(cfg, ablation: AblationConfig, ckpt_path: Path,
                device: torch.device, dropout: float = 0.0) -> RACEModel:
    model = RACEModel(
        d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
        d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
        gamma=cfg.hparams.gamma, delta=cfg.hparams.delta,
        dropout=dropout, ablation=ablation,
    ).to(device)
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    from src.utils.cache_fingerprint import require_complete_cache
    manifest = require_complete_cache(cfg.cache_dir(cfg.data.dataset), cfg, cfg.data.dataset, training=True)
    if ckpt.get("config", {}).get("cache_fingerprint") != manifest["fingerprint"]["sha1"] or ckpt.get("config", {}).get("ablation_flags") != ablation.__dict__:
        raise RuntimeError("Checkpoint does not match the current cache or ablation config")
    model.load_state_dict(ckpt["model"])
    return model

@torch.no_grad()
def run_eval(model: RACEModel, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        out = model(batch)
        all_logits.append(out["logit"].cpu().numpy())
        all_labels.append(batch["label"].cpu().numpy())

    return binary_metrics(np.concatenate(all_logits), np.concatenate(all_labels))

def print_report(m: Dict, tag: str, logger):
    logger.info("=" * 62)
    logger.info(f"  [{tag}]  Acc={m['acc']:.4f}  Macro-F1={m['macro_f1']:.4f}  "
                f"AUC={m['auc']:.4f}")
    logger.info(f"  Fake  Pre={m['fake_pre']:.4f} Rec={m['fake_rec']:.4f} "
                f"F1={m['fake_f1']:.4f}")
    logger.info(f"  Real  Pre={m['real_pre']:.4f} Rec={m['real_rec']:.4f} "
                f"F1={m['real_f1']:.4f}")
    logger.info("=" * 62)

    report = classification_report(
        m["_labels"], m["_preds"],
        target_names=["real(0)", "fake(1)"], digits=4, zero_division=0,
    )
    logger.info("\n" + report)
    logger.info(f"Confusion Matrix (rows=true, cols=pred, order=[real, fake]):\n"
                f"{confusion(m['_labels'], m['_preds'])}")

def save_comparison(rows: List[Dict], out_dir: Path, dataset: str, split: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset}_{split}_ablation"
    cols = ["tag"] + [k for _, k in TABLE_COLUMNS] + ["macro_f1", "auc"]

    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})

    header = ["Model", "Acc", "Fake Pre", "Fake Rec", "Fake F1",
              "Real Pre", "Real Rec", "Real F1", "Macro-F1", "AUC"]
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows:
        cells = [r["tag"]] + [f"{r[k]:.4f}" for k in
                              [c for _, c in TABLE_COLUMNS] + ["macro_f1", "auc"]]
        lines.append("| " + " | ".join(cells) + " |")

    md_path = out_dir / f"{stem}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path

def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    dataset = cfg.data.dataset
    out_dir = Path(args.out_dir) if args.out_dir else \
        Path(cfg.paths.log_dir) / dataset

    suffix = "all" if args.all_ablations else (args.ablation or "full")
    logger = build_logger(out_dir / f"eval_{args.split}_{suffix}.log",
                          name=f"race_eval_{dataset}_{suffix}")

    cache_dir = Path(cfg.paths.cache_dir) / dataset
    from src.utils.cache_fingerprint import require_complete_cache
    require_complete_cache(cache_dir, cfg, cfg.data.dataset, training=True)
    dataset_obj = RaceDataset(cache_dir, args.split, d_clip=cfg.dims.d, logger=logger)
    loader = build_dataloader(
        dataset_obj, cfg.train.batch_size, shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    ckpt_root = Path(cfg.paths.ckpt_dir) / dataset

    if not args.all_ablations:
        tag = args.ablation or "full"
        ablation = build_ablation(cfg, args.ablation)
        ckpt_path = Path(args.ckpt) if args.ckpt else best_ckpt_path(cfg, tag=tag)
        model = build_model(cfg, ablation, ckpt_path, device)
        print_report(run_eval(model, loader, device), tag, logger)
        return

    rows = []
    for tag in ABLATION_CHOICES:
        ckpt_path = best_ckpt_path(cfg, tag=tag)
        if not ckpt_path.exists():
            logger.warning(f"checkpoint not found: {ckpt_path}, skipped {tag}")
            continue
        ablation = build_ablation(cfg, tag)
        model = build_model(cfg, ablation, ckpt_path, device)
        m = run_eval(model, loader, device)
        print_report(m, tag, logger)
        rows.append({"tag": tag, **{k: v for k, v in m.items() if not k.startswith("_")}})

    if rows:
        csv_p, md_p = save_comparison(rows, out_dir, dataset, args.split)
        logger.info(f"\nAblation table saved:\n  CSV -> {csv_p}\n  MD  -> {md_p}")
        logger.info("\n" + md_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()

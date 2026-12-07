from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from src.data import RaceDataset, build_dataloader
from src.models.losses import RACELoss
from src.models.race_model import RACEModel
from src.utils.checkpoint import save_checkpoint
from src.utils.metrics import binary_metrics
from src.utils.seed import set_seed
from train import (build_ablation, build_logger, build_optimizer,
                   build_scheduler, evaluate, load_config, train_one_epoch)

DEFAULT_GRID = {
    "delta": [round(0.1 * i, 1) for i in range(1, 11)],
    "lambda_real": [round(0.1 * i, 1) for i in range(1, 10)],
    "beta": [round(0.1 * i, 1) for i in range(1, 10)],
}

def parse_args():
    p = argparse.ArgumentParser(description="RACE hyperparameter sensitivity")
    p.add_argument("--config", required=True)
    p.add_argument("--param", required=True, choices=list(DEFAULT_GRID))
    p.add_argument("--values", nargs="+", type=float, default=None,
                   help="custom value grid, default uses the built-in grid")
    p.add_argument("--resume", action="store_true", help="re-validate existing checkpoints and keep every candidate")
    return p.parse_args()

def run_one(cfg, param: str, value: float, device, resume: bool) -> Optional[Dict]:
    dataset = cfg.data.dataset
    tag = f"sensitivity/{param}={value}"
    ckpt_dir = Path(cfg.paths.ckpt_dir) / dataset / tag
    log_path = Path(cfg.paths.log_dir) / dataset / f"sensitivity_{param}_{value}.log"

    resumed = resume and (ckpt_dir / "best.pt").exists()

    logger = build_logger(log_path, name=f"race_sens_{param}_{value}")
    delta = float(cfg.hparams.delta)
    beta = float(cfg.hparams.beta)
    lambda_real = float(cfg.hparams.lambda_real)
    if param == "delta":
        delta = float(value)
    elif param == "beta":
        beta = float(value)
    else:
        lambda_real = float(value)

    logger.info("=" * 60)
    logger.info(f"Sensitivity: {param}={value} | delta={delta} beta={beta} "
                f"lambda_real={lambda_real} | dataset={dataset}")

    set_seed(int(cfg.project.seed), deterministic=bool(cfg.project.deterministic))

    cache_dir = Path(cfg.paths.cache_dir) / dataset
    from src.utils.cache_fingerprint import require_complete_cache
    manifest = require_complete_cache(cache_dir, cfg, dataset, training=True)
    train_set = RaceDataset(cache_dir, "train", d_clip=cfg.dims.d, logger=logger)
    val_set = RaceDataset(cache_dir, "val", d_clip=cfg.dims.d, logger=logger)

    train_loader = build_dataloader(train_set, cfg.train.batch_size, shuffle=True,
                                    num_workers=cfg.train.num_workers,
                                    pin_memory=(device.type == "cuda"),
                                    seed=int(cfg.project.seed))
    val_loader = build_dataloader(val_set, cfg.train.batch_size, shuffle=False,
                                  num_workers=cfg.train.num_workers,
                                  pin_memory=(device.type == "cuda"))

    ablation = build_ablation(cfg, "full")
    model = RACEModel(
        d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
        d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
        gamma=cfg.hparams.gamma, delta=delta,
        dropout=cfg.hparams.dropout, ablation=ablation,
    ).to(device)

    optimizer = build_optimizer(model, cfg)
    total_steps = max(1, len(train_loader)) * int(cfg.train.epochs)
    scheduler = build_scheduler(optimizer, total_steps,
                                warmup_ratio=float(cfg.train.warmup_ratio))
    loss_fn = RACELoss(delta=delta, beta=beta, lambda_real=lambda_real,
                       reduction=cfg.train.align_reduction)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.train.amp) and device.type == "cuda")

    best, wait = float("-inf"), 0
    patience = int(cfg.train.patience)

    for epoch in ([] if resumed else range(1, int(cfg.train.epochs) + 1)):
        train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device,
                        ablation, epoch, int(cfg.train.epochs), logger,
                        bool(getattr(cfg.train, "use_tqdm", True)),
                        float(getattr(cfg.train, "grad_clip", 1.0)), scaler=scaler)
        _, vm = evaluate(model, val_loader, loss_fn, device, ablation, epoch, logger)

        score = vm["macro_f1"]
        if score > best:
            best, wait = score, 0
            save_checkpoint(ckpt_dir / "best.pt", epoch, model.state_dict(),
                            optimizer.state_dict(), scheduler.state_dict(), best,
                            {"dataset": dataset, "param": param, "value": value,
                             "delta": delta, "beta": beta, "lambda_real": lambda_real,
                             "cache_fingerprint": manifest["fingerprint"]["sha1"],
                             "align_reduction": cfg.train.align_reduction})
        else:
            wait += 1
            if wait >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    if ckpt.get("config", {}).get("cache_fingerprint") != manifest["fingerprint"]["sha1"] or ckpt.get("config", {}).get("align_reduction") != cfg.train.align_reduction:
        raise RuntimeError("sensitivity checkpoint comes from a different cache or loss reduction, retrain it")
    model.load_state_dict(ckpt["model"])
    _, vm = evaluate(model, val_loader, loss_fn, device, ablation, int(ckpt["epoch"]), logger)
    return {"param": param, "value": value,
            "best_val_macro_f1": float(vm["macro_f1"]), "val_acc": float(vm["acc"]),
            "val_fake_f1": float(vm["fake_f1"]), "val_real_f1": float(vm["real_f1"]), "val_auc": float(vm["auc"])}

def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    values = args.values or DEFAULT_GRID[args.param]

    print("=" * 62)
    print(f"sensitivity | dataset={cfg.data.dataset} | param={args.param}")
    print(f"values: {values}")
    print(f"device: {device}")
    print("=" * 62)

    rows: List[Dict] = []
    for i, v in enumerate(values, 1):
        print(f"\n[{i}/{len(values)}] {args.param} = {v}")
        t0 = time.time()
        r = run_one(cfg, args.param, v, device, args.resume)
        if r is None:
            continue
        r["elapsed_min"] = round((time.time() - t0) / 60, 2)
        rows.append(r)
        print(f"  -> Val mF1={r['best_val_macro_f1']:.4f} | "
              f"Val Acc={r['val_acc']:.4f}")

    if not rows:
        print("no new result, every candidate was skipped by --resume")
        return

    out_dir = Path(cfg.paths.log_dir) / cfg.data.dataset / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{args.param}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    best = max(rows, key=lambda r: r["best_val_macro_f1"])
    md = ["| " + args.param + " | Val Macro-F1 | Val Acc | Fake F1 | Real F1 | AUC |",
          "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['value']} | {r['best_val_macro_f1']:.4f} | {r['val_acc']:.4f} | "
                  f"{r['val_fake_f1']:.4f} | {r['val_real_f1']:.4f} | {r['val_auc']:.4f} |")
    md.append("")
    md.append(f"best {args.param} = {best['value']}selected by validation macro-F1")
    md_path = out_dir / f"{args.param}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md))
    print(f"\nresults saved:\n  CSV -> {csv_path}\n  MD  -> {md_path}")

if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.optim as optim
import yaml
from torch.optim.lr_scheduler import LambdaLR

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from src.data import RaceDataset, build_dataloader
from src.data.kfold_dataset import KFoldRaceDataset, get_current_fold
from src.models.losses import RACELoss
from src.models.race_model import AblationConfig, RACEModel
from src.utils.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from src.utils.config import Config
from src.utils.meters import MetricBag
from src.utils.metrics import binary_metrics, confusion
from src.utils.seed import set_seed

ABLATION_CHOICES = [
    "full",
    "wo_conflict",
    "wo_relevance",
    "wo_region",
    "wo_gate",
    "wo_align",
    "wo_global_text",
    "global_text_only",
    "wo_ocr",
]

ROOT = Path(__file__).resolve().parent
BASE_CONFIG = ROOT / "config.yaml"

def parse_args():
    p = argparse.ArgumentParser(description="RACE training")
    p.add_argument("--config", required=True, help="e.g. configs/weibo.yaml")
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    p.add_argument("--ablation", default=None, choices=ABLATION_CHOICES,
                   help="single ablation, overrides the ablation section of the config")
    return p.parse_args()

class Cfg:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self) -> str:
        return f"Cfg({self.__dict__})"

def _to_obj(d):
    if not isinstance(d, dict):
        return d
    return Cfg(**{k: _to_obj(v) for k, v in d.items()})

def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

def load_config(path: str):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    base = {}
    if BASE_CONFIG.exists():
        with open(BASE_CONFIG, "r", encoding="utf-8") as f:
            base = yaml.safe_load(f) or {}

    return Config(_deep_merge(base, raw), path)

def build_logger(log_path: Path, name: str = "race") -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger

def _as_dict(obj) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    return {k: v for k, v in vars(obj).items()}

def build_ablation(cfg, tag: Optional[str] = None) -> AblationConfig:
    ab_root = _as_dict(getattr(cfg, "ablation", None))
    tag = tag or "full"
    return AblationConfig(**_as_dict(ab_root.get(tag, {})))

def best_ckpt_path(cfg, dataset: Optional[str] = None, tag: str = "full") -> Path:
    name = str(getattr(getattr(cfg, "checkpoint", None), "best_name", "best.pt"))
    ds = dataset or str(cfg.data.dataset)
    return Path(cfg.paths.ckpt_dir) / ds / tag / name

def build_optimizer(model, cfg):
    return optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )

def build_scheduler(optimizer, total_steps: int, warmup_ratio: float, min_lr_ratio: float = 1e-2):
    warmup = max(1, int(total_steps * float(warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        progress = min(1.0, max(0.0, progress))
        cos = 0.5 * (1.0 + torch.cos(torch.tensor(3.141592653589793 * progress)))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cos)

    return LambdaLR(optimizer, lr_lambda)

def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device,
                    ablation, epoch, total_epochs, logger, use_tqdm,
                    grad_clip: float = 1.0, scaler=None):
    model.train()
    bag = MetricBag()
    all_logits, all_labels = [], []
    use_amp = scaler is not None and scaler.is_enabled()

    desc = f"Epoch {epoch}/{total_epochs} [train]"
    iterator = tqdm(loader, desc=desc, leave=True, dynamic_ncols=True) \
        if (use_tqdm and tqdm) else loader

    for batch in iterator:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(batch)
            result = loss_fn(
                logit=out["logit"],
                label=batch["label"],
                c_ij=out["c_ij"],
                pair_mask=out["pair_mask"],
                s_c=out["s_c"],
                has_local=out["has_local"],
                use_align=ablation.use_align,
                use_conflict=ablation.use_conflict,
            )

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(result["loss"]).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            result["loss"].backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
        scheduler.step()

        B = batch["label"].shape[0]
        bag.update({k: v.item() for k, v in result.items()}, n=B)
        all_logits.extend(out["logit"].detach().cpu().tolist())
        all_labels.extend(batch["label"].cpu().tolist())

        if use_tqdm and tqdm and hasattr(iterator, "set_postfix"):
            avgs = bag.avg()
            m = binary_metrics(torch.tensor(all_logits).numpy(),
                               torch.tensor(all_labels).numpy())
            iterator.set_postfix(loss=f"{avgs['loss']:.4f}",
                                 Acc=f"{m['acc']:.4f}",
                                 mF1=f"{m['macro_f1']:.4f}")

    avgs = bag.avg()
    m = binary_metrics(torch.tensor(all_logits).numpy(),
                       torch.tensor(all_labels).numpy())
    logger.info(
        f"[train] epoch={epoch} loss={avgs['loss']:.4f} "
        f"L_cls={avgs['L_cls']:.4f} L_bag={avgs['L_bag']:.4f} "
        f"L_local={avgs['L_local']:.4f} L_align={avgs['L_align']:.4f} "
        f"Acc={m['acc']:.4f} mF1={m['macro_f1']:.4f} "
        f"lr={optimizer.param_groups[0]['lr']:.2e}"
    )
    return avgs, m

@torch.no_grad()
def evaluate(model, loader, loss_fn, device, ablation, epoch, logger):
    model.eval()
    bag = MetricBag()
    all_logits, all_labels = [], []

    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        out = model(batch)
        result = loss_fn(
            logit=out["logit"],
            label=batch["label"],
            c_ij=out["c_ij"],
            pair_mask=out["pair_mask"],
            s_c=out["s_c"],
            has_local=out["has_local"],
            use_align=ablation.use_align,
            use_conflict=ablation.use_conflict,
        )
        bag.update({k: v.item() for k, v in result.items()},
                   n=batch["label"].shape[0])
        all_logits.extend(out["logit"].cpu().tolist())
        all_labels.extend(batch["label"].cpu().tolist())

    avgs = bag.avg()
    m = binary_metrics(torch.tensor(all_logits).numpy(),
                       torch.tensor(all_labels).numpy())
    logger.info(
        f"[val]   epoch={epoch} loss={avgs['loss']:.4f} "
        f"Acc={m['acc']:.4f} mF1={m['macro_f1']:.4f} "
        f"FakeF1={m['fake_f1']:.4f} RealF1={m['real_f1']:.4f}"
    )
    return avgs, m

def main():
    args = parse_args()
    cfg = load_config(args.config)
    ablation = build_ablation(cfg, args.ablation)
    tag = ablation.tag() if args.ablation is None else args.ablation

    dataset_name = cfg.data.dataset
    run_name = tag
    current_fold = get_current_fold()
    if current_fold is not None:
        run_name = f"{tag}_fold{current_fold}"

    ckpt_dir = Path(cfg.paths.ckpt_dir) / dataset_name / run_name
    log_path = Path(cfg.paths.log_dir) / dataset_name / f"{run_name}.log"

    logger = build_logger(log_path)
    logger.info("=" * 60)
    logger.info(f"Run: dataset={dataset_name}  ablation={run_name}")
    logger.info(f"Ablation flags: {ablation}")
    logger.info(
        f"dims: d={cfg.dims.d} d_l={cfg.dims.d_l} d_g={cfg.dims.d_g} "
        f"d_c={cfg.dims.d_c} d_r={cfg.dims.d_r}"
    )
    logger.info(
        f"hparams: gamma={cfg.hparams.gamma} delta={cfg.hparams.delta} "
        f"beta={cfg.hparams.beta} lambda_real={cfg.hparams.lambda_real} "
        f"dropout={cfg.hparams.dropout}"
    )
    logger.info(
        f"train: epochs={cfg.train.epochs} bs={cfg.train.batch_size} "
        f"lr={cfg.train.lr} wd={cfg.train.weight_decay} "
        f"warmup={cfg.train.warmup_ratio} patience={cfg.train.patience}"
    )

    set_seed(int(cfg.project.seed),
             deterministic=bool(getattr(cfg.project, "deterministic", False)))
    device = torch.device(
        "cuda" if (torch.cuda.is_available() and str(cfg.project.device) == "cuda")
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    logger.info(f"Device: {device}")

    cache_dir = Path(cfg.paths.cache_dir) / dataset_name
    from src.utils.cache_fingerprint import require_complete_cache
    active_cache = cache_dir if current_fold is None else cache_dir / "kfold" / f"cache_fold{current_fold}"
    cache_manifest = require_complete_cache(active_cache, cfg, dataset_name, training=True)
    verify_labels = bool(getattr(cfg.train, "verify_labels", True))
    if current_fold is not None:
        logger.info(f"K-fold mode: fold={current_fold}")
        train_set = KFoldRaceDataset(cache_dir, "train", d_clip=cfg.dims.d,
                                     fold=current_fold, logger=logger)
        val_set = KFoldRaceDataset(cache_dir, "val", d_clip=cfg.dims.d,
                                   fold=current_fold, logger=logger)
    else:
        train_set = RaceDataset(cache_dir, "train", d_clip=cfg.dims.d,
                                logger=logger, verify_labels=verify_labels)
        val_set = RaceDataset(cache_dir, "val", d_clip=cfg.dims.d,
                              logger=logger, verify_labels=verify_labels)

    train_loader = build_dataloader(
        train_set, cfg.train.batch_size, shuffle=True,
        num_workers=cfg.train.num_workers,
        pin_memory=(device.type == "cuda"),
        seed=int(cfg.project.seed),
    )
    val_loader = build_dataloader(
        val_set, cfg.train.batch_size, shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = RACEModel(
        d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
        d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
        gamma=cfg.hparams.gamma, delta=cfg.hparams.delta,
        dropout=cfg.hparams.dropout, ablation=ablation,
    ).to(device)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable params: {n_param:,} ({n_param / 1e6:.2f} M)")

    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * int(cfg.train.epochs)
    scheduler = build_scheduler(optimizer, total_steps,
                                warmup_ratio=float(cfg.train.warmup_ratio))

    pw = None
    if bool(getattr(cfg.train, "use_pos_weight", False)):
        pw = torch.tensor([train_set.pos_weight()], device=device)
        logger.info(f"pos_weight enabled: {float(pw):.4f}")

    loss_fn = RACELoss(
        delta=cfg.hparams.delta,
        beta=cfg.hparams.beta,
        lambda_real=cfg.hparams.lambda_real,
        pos_weight=pw,
        reduction=str(getattr(cfg.train, "align_reduction", "valid")),
    )
    logger.info(f"L_align reduction = {loss_fn.reduction}")

    amp_enabled = bool(getattr(cfg.train, "amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if hasattr(torch, "amp") \
        else torch.cuda.amp.GradScaler(enabled=amp_enabled)
    logger.info(f"AMP: {'on' if amp_enabled else 'off'}")

    start_epoch, best_metric, patience_counter = 1, float("-inf"), 0
    if args.resume:
        ckpt = load_checkpoint(Path(args.resume), device)
        if ckpt.get("config", {}).get("cache_fingerprint") != cache_manifest["fingerprint"]["sha1"] or ckpt.get("config", {}).get("ablation") != run_name:
            raise RuntimeError("the checkpoint does not match the current cache or ablation")
        model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler"):
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", 0.0))
        patience_counter = int(ckpt.get("patience_counter", 0))
        restored = restore_rng_state(ckpt.get("rng"))
        if ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        if ckpt.get("loader_rng") is not None:
            train_loader.generator.set_state(ckpt["loader_rng"].cpu())
        logger.info(
            f"Resumed from epoch {ckpt['epoch']} best_mF1={best_metric:.4f} "
            f"patience={patience_counter} rng_restored={restored}"
        )

    patience = int(cfg.train.patience)
    use_tqdm = bool(getattr(cfg.train, "use_tqdm", True))
    grad_clip = float(getattr(cfg.train, "grad_clip", 1.0))
    monitor = str(getattr(cfg.train, "monitor", "macro_f1"))
    best_name = str(getattr(cfg.checkpoint, "best_name", "best.pt"))
    logger.info(f"monitor={monitor}  best_name={best_name}")

    for epoch in range(start_epoch, int(cfg.train.epochs) + 1):
        train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn,
                        device, ablation, epoch, int(cfg.train.epochs),
                        logger, use_tqdm, grad_clip, scaler=scaler)
        val_avgs, val_m = evaluate(model, val_loader, loss_fn, device, ablation,
                                   epoch, logger)

        if monitor == "loss":
            score = -float(val_avgs["loss"])
        elif monitor == "acc":
            score = float(val_m["acc"])
        else:
            score = float(val_m["macro_f1"])
        is_best = score > best_metric
        if is_best:
            best_metric = score
            patience_counter = 0
        else:
            patience_counter += 1

        meta = {"dataset": dataset_name, "ablation": run_name,
                "ablation_flags": ablation.__dict__.copy(),
                "cache_fingerprint": cache_manifest["fingerprint"]["sha1"],
                "tfidf_sha256": cache_manifest["extra"]["tfidf_sha256"]}
        extra = {"patience_counter": patience_counter,
                 "monitor": monitor,
                 "rng": capture_rng_state(),
                 "scaler": scaler.state_dict(),
                 "loader_rng": train_loader.generator.get_state()}
        save_checkpoint(ckpt_dir / "last.pt", epoch, model.state_dict(),
                        optimizer.state_dict(), scheduler.state_dict(),
                        best_metric, meta, extra=extra)
        if is_best:
            save_checkpoint(ckpt_dir / best_name, epoch, model.state_dict(),
                            optimizer.state_dict(), scheduler.state_dict(),
                            best_metric, meta, extra=extra)
            logger.info(f"  * new best  {monitor}={best_metric:.4f} -> {ckpt_dir / best_name}")

        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch} (patience={patience})")
            break

    logger.info(f"Training done. best_val_{monitor}={best_metric:.4f}")

if __name__ == "__main__":
    main()

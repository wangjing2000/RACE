from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import torch
from sklearn.manifold import TSNE

from src.data import RaceDataset, build_dataloader
from src.models.race_model import AblationConfig, RACEModel
from evaluate import build_model
from train import (ABLATION_CHOICES, best_ckpt_path, build_ablation,
                   build_logger, load_config)


def _best_name(cfg) -> str:
    return str(getattr(getattr(cfg, "checkpoint", None), "best_name", "best.pt"))

def parse_args():
    p = argparse.ArgumentParser(description="RACE visualization")
    sub = p.add_subparsers(dest="cmd", required=True)

    ts = sub.add_parser("tsne")
    ts.add_argument("--config", required=True)
    ts.add_argument("--ckpt", default=None)
    ts.add_argument("--ablation", default=None, choices=ABLATION_CHOICES)
    ts.add_argument("--all_ablations", action="store_true")
    ts.add_argument("--split", default="test", choices=["train", "val", "test"])
    ts.add_argument("--n_samples", type=int, default=2000)
    ts.add_argument("--out", default=None)

    hm = sub.add_parser("heatmap")
    hm.add_argument("--config", required=True)
    hm.add_argument("--ckpt", default=None)
    hm.add_argument("--ablation", default=None, choices=ABLATION_CHOICES)
    hm.add_argument("--split", default="test", choices=["train", "val", "test"])
    hm.add_argument("--sample_idx", type=int, default=0)
    hm.add_argument("--out", default=None)

    ga = sub.add_parser("gate")
    ga.add_argument("--config", required=True)
    ga.add_argument("--ckpt", default=None)
    ga.add_argument("--split", default="test", choices=["train", "val", "test"])
    ga.add_argument("--out", default=None)

    return p.parse_args()

@torch.no_grad()
def collect_features(model: RACEModel, loader, device: torch.device,
                     n_samples: int = 9999) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    model.eval()
    feats, labels, raw = [], [], []
    total = 0

    for batch in loader:
        if total >= n_samples:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        out = model(batch)
        feats.append(out["f_fuse"].cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
        raw.append({k: out[k].cpu() for k in
                    ("c_ij", "eta", "rho", "attn", "pair_mask",
                     "g_c", "alpha", "s_c", "s_g", "has_local")})
        total += batch["label"].shape[0]

    return (np.concatenate(feats)[:n_samples],
            np.concatenate(labels)[:n_samples],
            raw)

def plot_tsne_single(feats: np.ndarray, labels: np.ndarray, ax: plt.Axes,
                     title: str, seed: int = 66):
    perplexity = float(min(30, max(5, len(feats) // 10)))
    _kw = {}
    try:
        _sig = TSNE.__init__.__code__.co_varnames
        _kw["max_iter" if "max_iter" in _sig else "n_iter"] = 1000
    except Exception:
        _kw["n_iter"] = 1000
    proj = TSNE(n_components=2, random_state=seed, perplexity=perplexity,
                init="pca", **_kw).fit_transform(feats)

    colors = {0: "#098DF8", 1: "#F9291A"}
    names = {0: "real", 1: "fake"}
    for cls in (0, 1):
        mask = labels == cls
        ax.scatter(proj[mask, 0], proj[mask, 1], c=colors[cls],
                   label=names[cls], s=10, alpha=0.75, linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, markerscale=2, frameon=False)
    ax.axis("off")

def cmd_tsne(args, cfg, device, logger):
    cache_dir = Path(cfg.paths.cache_dir) / cfg.data.dataset
    ds = RaceDataset(cache_dir, args.split, d_clip=cfg.dims.d, logger=logger)
    loader = build_dataloader(ds, cfg.train.batch_size, shuffle=False,
                              num_workers=cfg.train.num_workers)
    ckpt_root = Path(cfg.paths.ckpt_dir) / cfg.data.dataset

    if not args.all_ablations:
        tag = args.ablation or "full"
        ckpt = Path(args.ckpt) if args.ckpt else ckpt_root / tag / _best_name(cfg)
        model = build_model(cfg, build_ablation(cfg, tag), ckpt, device)
        feats, labels, _ = collect_features(model, loader, device, args.n_samples)
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        plot_tsne_single(feats, labels, ax, f"t-SNE [{tag}]")
        out = Path(args.out) if args.out else \
            Path(cfg.paths.log_dir) / cfg.data.dataset / f"tsne_{tag}.png"
        _save(fig, out, logger, cfg)
        return

    available = [(t, ckpt_root / t / _best_name(cfg)) for t in ABLATION_CHOICES
                 if (ckpt_root / t / _best_name(cfg)).exists()]
    if not available:
        logger.error("no usable ablation checkpoint")
        return

    n = len(available)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.6 * nrows))
    axes_flat = np.array(axes).flatten()

    for i, (tag, ckpt) in enumerate(available):
        model = build_model(cfg, build_ablation(cfg, tag), ckpt, device)
        feats, labels, _ = collect_features(model, loader, device, args.n_samples)
        plot_tsne_single(feats, labels, axes_flat[i], f"{tag}")
        logger.info(f"  t-SNE done: {tag}")

    for j in range(len(available), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(f"t-SNE of fused representation — {cfg.data.dataset}", fontsize=13)
    fig.tight_layout()
    out = Path(args.out) if args.out else \
        Path(cfg.paths.log_dir) / cfg.data.dataset / "tsne_all_ablations.png"
    _save(fig, out, logger, cfg)

def _pick_sample(raw_batches: List[Dict], idx: int) -> Optional[Dict]:
    cursor = 0
    for batch in raw_batches:
        B = batch["c_ij"].shape[0]
        if cursor + B > idx:
            return {k: v[idx - cursor] for k, v in batch.items()}
        cursor += B
    return None

def cmd_heatmap(args, cfg, device, logger):
    cache_dir = Path(cfg.paths.cache_dir) / cfg.data.dataset
    ds = RaceDataset(cache_dir, args.split, d_clip=cfg.dims.d, logger=logger)
    loader = build_dataloader(ds, cfg.train.batch_size, shuffle=False,
                              num_workers=cfg.train.num_workers)
    tag = args.ablation or "full"
    ckpt_root = Path(cfg.paths.ckpt_dir) / cfg.data.dataset
    ckpt = Path(args.ckpt) if args.ckpt else ckpt_root / tag / _best_name(cfg)
    model = build_model(cfg, build_ablation(cfg, tag), ckpt, device)

    _, _, raw = collect_features(model, loader, device, n_samples=args.sample_idx + 1)
    s = _pick_sample(raw, args.sample_idx)
    if s is None:
        logger.error(f"sample_idx={args.sample_idx} is outside the dataset range")
        return

    c, eta, rho, attn = s["c_ij"].numpy(), s["eta"].numpy(), s["rho"].numpy(), s["attn"].numpy()
    pm = s["pair_mask"].numpy()
    if c.shape[0] == 0 or c.shape[1] == 0:
        logger.warning("this sample has no local pair, fallback, heatmap skipped")
        return

    panels = [
        (rho, "Blues", r"relevance $\rho_{ij}$", 0.0, 1.0),
        (eta, "Oranges", r"inconsistency $\eta_{ij}$", 0.0, None),
        (c, "Reds", r"conflict $c_{ij}=\rho_{ij}\eta_{ij}$", 0.0, None),
        (attn, "Purples", r"attention $\pi_{ij}$", 0.0, None),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    for ax, (data, cmap, title, vmin, vmax) in zip(axes, panels):
        d = data.astype(float).copy()
        d[~pm] = np.nan
        im = ax.imshow(d, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("visual units (region | OCR)", fontsize=8)
        ax.set_ylabel("text units", fontsize=8)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle(
        f"sample={args.sample_idx}  [{tag}]  "
        f"s_g={float(s['s_g']):.3f}  s_c={float(s['s_c']):.3f}  "
        f"g_c={float(s['g_c']):.3f}",
        fontsize=11,
    )
    fig.tight_layout()
    out = Path(args.out) if args.out else \
        Path(cfg.paths.log_dir) / cfg.data.dataset / f"heatmap_{tag}_s{args.sample_idx}.png"
    _save(fig, out, logger, cfg)

def cmd_gate(args, cfg, device, logger):
    cache_dir = Path(cfg.paths.cache_dir) / cfg.data.dataset
    ds = RaceDataset(cache_dir, args.split, d_clip=cfg.dims.d, logger=logger)
    loader = build_dataloader(ds, cfg.train.batch_size, shuffle=False,
                              num_workers=cfg.train.num_workers)
    ckpt = best_ckpt_path(cfg)
    model = build_model(cfg, build_ablation(cfg, "full"), ckpt, device)

    _, labels, raw = collect_features(model, loader, device, n_samples=10_000)
    g_c = np.concatenate([b["g_c"].numpy() for b in raw])
    s_c = np.concatenate([b["s_c"].numpy() for b in raw])
    alpha = np.concatenate([b["alpha"].numpy() for b in raw])
    has_local = np.concatenate([b["has_local"].numpy() for b in raw]).astype(bool)

    fb_rate = float((~has_local).mean())
    logger.info(f"fallback share {fb_rate:.1%}: these samples are excluded from the gate distribution")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.linspace(0, 1, 40)
    for cls, color, name in [(0, "#098DF8", "real"), (1, "#F9291A", "fake")]:
        m = (labels == cls) & has_local
        axes[0].hist(g_c[m], bins=bins, alpha=0.6, color=color, label=name, density=True)
        axes[1].hist(s_c[m], bins=40, alpha=0.6, color=color, label=name, density=True)
    axes[0].set_title(r"sample-level conflict gate $g_c=\sigma(s_c-\delta)$", fontsize=10)
    axes[1].set_title(r"conflict strength $s_c$", fontsize=10)
    for ax in axes[:2]:
        ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("value")
        ax.set_ylabel("density")

    axes[2].hist(alpha[has_local].mean(axis=0), bins=40, color="#7B61FF", alpha=0.8)
    axes[2].set_title(r"per-dim fusion weight $\alpha$ (non-fallback samples)", fontsize=10)
    axes[2].set_xlabel(r"$\alpha$")
    axes[2].set_ylabel("dims")

    fig.tight_layout()
    out = Path(args.out) if args.out else \
        Path(cfg.paths.log_dir) / cfg.data.dataset / "gate_distribution.png"
    _save(fig, out, logger, cfg)

def _save(fig: plt.Figure, out_path: Path, logger, cfg=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dpi = int(getattr(getattr(cfg, "visualize", None), "dpi", 300)) if cfg else 150
    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    logger.info(f"figure saved -> {out_path}")

def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    out_dir = Path(cfg.paths.log_dir) / cfg.data.dataset
    logger = build_logger(out_dir / "visualize.log", name="race_vis")

    if args.cmd == "tsne":
        cmd_tsne(args, cfg, device, logger)
    elif args.cmd == "heatmap":
        cmd_heatmap(args, cfg, device, logger)
    elif args.cmd == "gate":
        cmd_gate(args, cfg, device, logger)

if __name__ == "__main__":
    main()

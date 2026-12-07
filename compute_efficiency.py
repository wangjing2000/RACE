from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

from src.data import RaceDataset, build_dataloader
from src.models.losses import RACELoss
from src.models.race_model import RACEModel
from train import build_ablation, load_config

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def module_param_table(model: nn.Module) -> Dict[str, int]:
    table = {}
    for name, mod in model.named_children():
        n = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        table[name] = n
    return table

def estimate_flops(d: int, d_l: int, d_g: int, d_c: int, d_r: int,
                   n_t: int = 12, n_r: int = 15, n_o: int = 10,
                   eta_hidden: int | None = None) -> int:
    n_v = n_r + n_o
    eta_hidden = eta_hidden or max(d_l // 2, 32)
    g_in = 2 * d_g + 1

    flops = 0
    flops += n_t * (d * d_l + d_l * d_l)
    flops += n_v * (d * d_l + d_l * d_l)
    flops += 2 * (d * d_g + d_g * d_g)
    flops += (n_t + n_v) * d_l * d_r
    flops += n_t * n_v * d_r
    flops += n_t * n_v * (d_l * eta_hidden + eta_hidden)
    flops += n_t * n_v * (2 * d_l * d_c + d_c * d_c)
    flops += g_in * d_c + d_c * d_c
    flops += (2 * d_c + 1) * d_c
    flops += d_c * (d_c // 2) + (d_c // 2)
    return 2 * flops

def time_inference(model, batch, device, warmup=10, repeat=50) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeat):
            model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat * 1000.0

def time_train_step(model, batch, optimizer, loss_fn, device, warmup=5, repeat=30) -> float:
    model.train()
    def step():
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        loss = loss_fn(out["logit"], batch["label"], out["c_ij"], out["pair_mask"],
                       out["s_c"], out["has_local"], True, True)["loss"]
        loss.backward()
        optimizer.step()

    for _ in range(warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat * 1000.0

def peak_memory(model, batch, device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)
    torch.sigmoid(model(batch)["logit"]).mean().backward()
    opt.step()
    torch.cuda.synchronize()
    return torch.cuda.get_device_properties(device).total_memory and \
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)

def main():
    p = argparse.ArgumentParser(description="RACE efficiency analysis")
    p.add_argument("--config", required=True)
    p.add_argument("--estimate_only", action="store_true", help="Analytic estimate only, no timing")
    p.add_argument("--sample_stats", action="store_true", help="Report the unit count distribution")
    args = p.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, d_l, d_g, d_c, d_r = (cfg.dims.d, cfg.dims.d_l, cfg.dims.d_g,
                             cfg.dims.d_c, cfg.dims.d_r)

    print("=" * 70)
    print(f"Config: {args.config} | dataset: {cfg.data.dataset} | device: {device}")
    print(f"dims: d={d} d_l={d_l} d_g={d_g} d_c={d_c} d_r={d_r}")
    print("=" * 70)

    model = RACEModel(
        d_clip=d, d_l=d_l, d_g=d_g, d_c=d_c, d_r=d_r,
        gamma=cfg.hparams.gamma, delta=cfg.hparams.delta,
        dropout=cfg.hparams.dropout, ablation=build_ablation(cfg, "full"),
    ).to(device)

    n_param = count_params(model)
    print(f"\n[1] trainable parameters: {n_param:,} ({n_param / 1e6:.2f} M)")
    for name, n in module_param_table(model).items():
        print(f"      - {name:<12} {n:>10,} ({n / n_param * 100:5.1f}%)")

    n_t, n_r, n_o = (cfg.fine_grained.n_text, cfg.fine_grained.n_region,
                     cfg.fine_grained.n_ocr)
    flops = estimate_flops(d, d_l, d_g, d_c, d_r, n_t, n_r, n_o)
    print(f"[2] forward FLOPs per sample (N_T={n_t}, N_R={n_r}, N_O={n_o}): "
          f"{flops:,} ({flops / 1e9:.3f} GFLOPs)")

    cache_dir = Path(cfg.paths.cache_dir) / cfg.data.dataset
    train_set = RaceDataset(cache_dir, "train", d_clip=d, logger=None)

    if args.sample_stats:
        counts = {"N_T": [], "N_R": [], "N_O": []}
        for i in range(min(500, len(train_set))):
            s = train_set[i]
            counts["N_T"].append(int(s["text_feats"].shape[0]))
            counts["N_R"].append(int(s["region_feats"].shape[0]))
            counts["N_O"].append(int(s["ocr_feats"].shape[0]))
        print("\n[3] unit counts over the first 500 training samples:")
        for k, v in counts.items():
            import numpy as np
            print(f"      {k}: mean={np.mean(v):.2f} median={np.median(v):.1f} "
                  f"max={np.max(v)}")

    if args.estimate_only:
        return

    loader = build_dataloader(train_set, cfg.train.batch_size, shuffle=False,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    batch = next(iter(loader))
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in batch.items()}

    inf_ms = time_inference(model, batch, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
    loss_fn = RACELoss(delta=cfg.hparams.delta, beta=cfg.hparams.beta,
                       lambda_real=cfg.hparams.lambda_real)
    tr_ms = time_train_step(model, batch, opt, loss_fn, device)

    bs = cfg.train.batch_size
    print(f"\n[4] inference time per batch: {inf_ms:.2f} ms  ({inf_ms / bs:.4f} ms/sample)")
    print(f"[5] training step time: {tr_ms:.2f} ms  ({tr_ms / bs:.4f} ms/sample)")
    print(f"[6] training time per epoch: {tr_ms * len(loader) / 1000:.2f} s "
          f"({len(train_set)} samples, {len(loader)} batches)")
    print(f"[7] full training ({cfg.train.epochs} epochs): "
          f"{tr_ms * len(loader) / 1000 * cfg.train.epochs / 3600:.3f} h")
    print(f"[8] inference throughput: {bs / (inf_ms / 1000):.1f} samples/s | "
          f"training throughput: {bs / (tr_ms / 1000):.1f} samples/s")

    mem = peak_memory(model, batch, device)
    if mem:
        print(f"[9] peak memory: {mem:.2f} GB")
    else:
        print("[9] peak memory: reported on CUDA only")

if __name__ == "__main__":
    main()

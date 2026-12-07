from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.data import RaceDataset, build_dataloader
from src.models.race_model import RACEModel
from train import best_ckpt_path, build_ablation, build_logger, load_config

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS = re.compile(r"\s+")

def normalize(text: str, language: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    if language == "en":
        s = s.casefold()
    return s

@torch.no_grad()
def collect(model: RACEModel, cache_dir: Path, split: str, d_clip: int,
            device, batch_size: int, language: str) -> List[Dict]:
    ds = RaceDataset(cache_dir, split, d_clip=d_clip, logger=None)
    loader = build_dataloader(ds, batch_size, shuffle=False, num_workers=0)

    records: List[Dict] = []
    for batch in loader:
        ids = batch["sample_ids"]
        b = {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in batch.items()}
        Z_t, t_mask, Z_v, v_mask = model.encode_units(b)

        r_mask, o_mask = b["region_mask"], b["ocr_mask"]

        for bi, sid in enumerate(ids):
            meta_path = cache_dir / "meta" / f"{sid}.json"
            if not meta_path.exists():
                continue
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            n_t = int(t_mask[bi].sum())
            n_r = int(r_mask[bi].sum())
            n_o = int(o_mask[bi].sum())
            if n_t == 0 or n_o == 0:
                continue

            z_v_valid = Z_v[bi][v_mask[bi]]
            ocr_z = z_v_valid[n_r:n_r + n_o]
            text_z = Z_t[bi][t_mask[bi]]

            text_units = [normalize(u, language)
                          for u in (meta.get("text_entities") or [])][:n_t]
            ocr_units = [normalize(u, language)
                         for u in (meta.get("ocr_entities") or [])][:n_o]
            text_units += [""] * (n_t - len(text_units))
            ocr_units += [""] * (n_o - len(ocr_units))

            if len(ocr_z) != n_o or len(text_z) != n_t:
                continue

            records.append({
                "sid": sid,
                "text_z": text_z.detach().cpu(),
                "ocr_z": ocr_z.detach().cpu(),
                "text_units": text_units,
                "ocr_units": ocr_units,
            })
    return records

def build_pairs(records: List[Dict], n_pairs: int, seed: int
                ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]],
                           List[Tuple[torch.Tensor, torch.Tensor]]]:
    rng = np.random.default_rng(seed)

    pool: List[Tuple[int, int, str]] = []
    for ri, rec in enumerate(records):
        for oi, u in enumerate(rec["ocr_units"]):
            if u:
                pool.append((ri, oi, u))
    if not pool:
        return [], []

    matched, mismatched = [], []
    for ri, rec in enumerate(records):
        if len(matched) >= n_pairs:
            break
        ocr_index = {u: i for i, u in enumerate(rec["ocr_units"]) if u}
        for ti, tunit in enumerate(rec["text_units"]):
            if len(matched) >= n_pairs:
                break
            if not tunit or tunit not in ocr_index:
                continue
            oi = ocr_index[tunit]
            if oi >= rec["ocr_z"].shape[0] or ti >= rec["text_z"].shape[0]:
                continue

            neg = None
            for _ in range(20):
                rj, oj, uj = pool[int(rng.integers(0, len(pool)))]
                if rj == ri or uj == tunit:
                    continue
                if oj >= records[rj]["ocr_z"].shape[0]:
                    continue
                neg = records[rj]["ocr_z"][oj]
                break
            if neg is None:
                continue

            matched.append((rec["text_z"][ti], rec["ocr_z"][oi]))
            mismatched.append((rec["text_z"][ti], neg))

    return matched, mismatched

@torch.no_grad()
def score_pairs(model: RACEModel,
                pairs: List[Tuple[torch.Tensor, torch.Tensor]],
                device, chunk: int = 512) -> np.ndarray:
    if not pairs:
        return np.zeros(0, dtype=np.float32)
    out = []
    for i in range(0, len(pairs), chunk):
        part = pairs[i:i + chunk]
        t = torch.stack([p[0] for p in part]).to(device)
        v = torch.stack([p[1] for p in part]).to(device)
        out.append(model.relevance(t, v).float().cpu())
    return torch.cat(out).numpy()

def main():
    p = argparse.ArgumentParser(description="Relevance score analysis")
    p.add_argument("--config", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--ckpt", default=None)
    p.add_argument("--n_pairs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--device", default=None, help="cuda or cpu, auto by default")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = build_logger(Path(cfg.paths.log_dir) / cfg.data.dataset / "relevance_analysis.log",
                          name=f"race_rel_{cfg.data.dataset}")

    ckpt = Path(args.ckpt) if args.ckpt else best_ckpt_path(cfg)
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint {ckpt}")
    model = RACEModel(
        d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
        d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
        gamma=cfg.hparams.gamma, delta=cfg.hparams.delta,
        dropout=0.0, ablation=build_ablation(cfg, "full"),
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    model.eval()

    language = cfg.language(cfg.data.dataset)
    records = collect(model, Path(cfg.paths.cache_dir) / cfg.data.dataset,
                      args.split, cfg.dims.d, device, cfg.train.batch_size, language)
    logger.info(f"Samples available for pairing: {len(records)}")

    matched, mismatched = build_pairs(records, args.n_pairs, args.seed)
    assert len(matched) == len(mismatched)
    if len(matched) < 20:
        logger.error("Too few matched pairs for statistics, check the entity text in meta")
        return

    rho_pos = score_pairs(model, matched, device)
    rho_neg = score_pairs(model, mismatched, device)

    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score

    n = len(rho_pos)
    scores = np.concatenate([rho_pos, rho_neg])
    y = np.concatenate([np.ones(n), np.zeros(n)])
    auroc = float(roc_auc_score(y, scores))
    p_win = float((rho_pos > rho_neg).mean())

    try:
        stat, pval = wilcoxon(rho_pos, rho_neg)
    except ValueError:
        pval = float("nan")

    result = {
        "dataset": cfg.data.dataset,
        "split": args.split,
        "device": str(device),
        "pairs": n,
        "matched_rho_mean": round(float(rho_pos.mean()), 4),
        "matched_rho_std": round(float(rho_pos.std()), 4),
        "mismatched_rho_mean": round(float(rho_neg.mean()), 4),
        "mismatched_rho_std": round(float(rho_neg.std()), 4),
        "P(rho+ > rho-)": round(p_win, 4),
        "auroc": round(auroc, 4),
        "wilcoxon_p": float(pval),
    }

    print(f"\n{'=' * 62}")
    print(f"  Relevance score analysis - {result['dataset']} ({args.split})")
    print(f"{'=' * 62}")
    print(f"  Matched pairs:          {n}")
    print(f"  Matched   ρ:            {result['matched_rho_mean']:.4f} "
          f"± {result['matched_rho_std']:.4f}")
    print(f"  Mismatched ρ:           {result['mismatched_rho_mean']:.4f} "
          f"± {result['mismatched_rho_std']:.4f}")
    print(f"  P(ρ⁺ > ρ⁻):             {p_win * 100:.1f}%")
    print(f"  AUROC:                  {auroc:.3f}")
    print(f"  Wilcoxon p:             {pval:.3e}")
    print(f"{'=' * 62}\n")

    out = Path(args.out) if args.out else \
        Path(cfg.paths.log_dir) / cfg.data.dataset / "relevance_analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Saved -> {out}")

if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

def load_split_ids(cache_dir: Path) -> Dict[str, str]:
    split_path = cache_dir / "split.json"
    if not split_path.exists():
        raise FileNotFoundError(f"split.json not found: {split_path}")
    with open(split_path, "r", encoding="utf-8") as f:
        return json.load(f)

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def heuristic_s_c(txt: np.ndarray, reg: np.ndarray, ocr: np.ndarray,
                  topk: int = 5) -> float:
    vis = [x for x in (reg, ocr) if x.shape[0] > 0]
    if not vis or txt.shape[0] == 0:
        return 0.0
    V = np.concatenate(vis, axis=0)
    T = txt / (np.linalg.norm(txt, axis=1, keepdims=True) + 1e-12)
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    d = 1.0 - T @ Vn.T
    k = min(topk, d.size)
    return float(np.sort(d.ravel())[-k:].mean())

def s_c_from_model(cfg, device, logger) -> Dict[str, float]:
    import torch
    from src.data import RaceDataset, build_dataloader
    from src.models.race_model import RACEModel
    from train import best_ckpt_path, build_ablation

    ckpt = best_ckpt_path(cfg)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Missing checkpoint {ckpt}. s_c has to come from the model;"
            f" add --heuristic explicitly for an exploratory comparison."
        )

    model = RACEModel(
        d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
        d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
        gamma=cfg.hparams.gamma, delta=cfg.hparams.delta,
        dropout=0.0, ablation=build_ablation(cfg, "full"),
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    model.eval()

    out: Dict[str, float] = {}
    cache_dir = Path(cfg.paths.cache_dir) / cfg.data.dataset
    with torch.no_grad():
        for split in ("train", "val", "test"):
            ds = RaceDataset(cache_dir, split, d_clip=cfg.dims.d, logger=None)
            loader = build_dataloader(ds, cfg.train.batch_size, shuffle=False,
                                      num_workers=0)
            for batch in loader:
                ids = batch["sample_ids"]
                b = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
                s = model(b)["s_c"].cpu().numpy()
                out.update({sid: float(v) for sid, v in zip(ids, s)})
    logger.info(f"s_c computed from the model: {len(out)} samples (source: {ckpt})")
    return out

def kmeans_threshold(v: np.ndarray, seed: int = 42) -> float:
    from sklearn.cluster import KMeans
    v = np.asarray(v, dtype=np.float64).reshape(-1, 1)
    if len(v) < 2:
        return float(v.mean()) if len(v) else 0.0
    km = KMeans(n_clusters=2, random_state=seed, n_init=10).fit(v)
    return float(np.mean(km.cluster_centers_))

def analyze(dataset: str, cache_dir: Path, s_c_map: Dict[str, float],
            use_heuristic: bool, exclude_fallback: bool = False) -> Optional[Dict]:
    split_map = load_split_ids(cache_dir)
    feat_dir = cache_dir / "features"

    rows: List[Dict] = []
    n_skipped = 0
    for sid in split_map:
        npz = feat_dir / f"{sid}.npz"
        if not npz.exists():
            raise FileNotFoundError(npz)
        with np.load(npz) as d:
            label = int(d["label"])
            s_g = cosine(d["h_t_global"], d["h_v_global"])
            txt = d["text_entity_feats"]
            reg = d["region_feats"]
            ocr = d["ocr_entity_feats"]

        n_t, n_v = txt.shape[0], reg.shape[0] + ocr.shape[0]
        is_fallback = (n_t == 0 or n_v == 0)

        if is_fallback:
            if exclude_fallback:
                n_skipped += 1
                continue
            s_c = 0.0
        elif sid in s_c_map:
            s_c = s_c_map[sid]
        elif use_heuristic:
            s_c = heuristic_s_c(txt, reg, ocr)
        else:
            raise RuntimeError(f"samples lack a model conflict score: {sid}")

        rows.append({"id": sid, "label": label, "s_g": s_g,
                     "s_c": s_c, "fallback": is_fallback})

    if not rows:
        return None

    labels = np.array([r["label"] for r in rows])
    fake = [r for r in rows if r["label"] == 1]
    if len(fake) < 4:
        return None

    s_g_f = np.array([r["s_g"] for r in fake])
    s_c_f = np.array([r["s_c"] for r in fake])
    tau_g = kmeans_threshold(s_g_f)
    tau_c = kmeans_threshold(s_c_f)

    cnt = {"LAC": 0, "GTM": 0, "TOF": 0}
    groups = {k: [] for k in cnt}
    n_fallback_fake = 0
    for r in fake:
        n_fallback_fake += int(r["fallback"])
        if r["s_g"] < tau_g:
            k = "GTM"
        elif r["s_c"] >= tau_c:
            k = "LAC"
        else:
            k = "TOF"
        cnt[k] += 1
        groups[k].append(r)

    n_fake = len(fake)
    return {
        "dataset": dataset,
        "total": len(rows),
        "fake": n_fake,
        "real": int((labels == 0).sum()),
        "n_fallback_fake": n_fallback_fake,
        "n_skipped": n_skipped,
        "s_c_source": "heuristic" if use_heuristic else "model",
        "tau_g": round(tau_g, 4),
        "tau_c": round(tau_c, 4),
        "counts": cnt,
        "sum_check": int(sum(cnt.values())),
        "ratios": {k: round(v / n_fake, 4) for k, v in cnt.items()},
        "details": {
            k: {
                "s_g_mean": round(float(np.mean([r["s_g"] for r in v])), 4) if v else None,
                "s_c_mean": round(float(np.mean([r["s_c"] for r in v])), 4) if v else None,
            } for k, v in groups.items()
        },
    }

def main():
    p = argparse.ArgumentParser(description="Count the three fake patterns (LAC / GTM / TOF)")
    p.add_argument("--dataset", nargs="*", default=None,
                   help="Weibo / Twitter / Weibo21 / Fakeddit")
    p.add_argument("--all", action="store_true", help="Analyse every dataset defined in config.yaml")
    p.add_argument("--heuristic", action="store_true",
                   help="Use a heuristic s_c instead of the model (exploratory only)")
    p.add_argument("--exclude-fallback", action="store_true",
                   help="Drop fallback samples with missing local features (old convention, not recommended)")
    p.add_argument("--config", default=None,
                   help="Custom config, defaults to configs/<ds>.yaml")
    p.add_argument("--out", default=None, help="Output JSON path")
    args = p.parse_args()

    import torch
    from train import build_logger, load_config

    base = Path(__file__).resolve().parent
    datasets = args.dataset or (["Weibo", "Twitter", "Weibo21", "Fakeddit"]
                                if args.all else ["Weibo", "Twitter"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []
    for ds in datasets:
        cfg_path = Path(args.config) if args.config else \
            base / "configs" / f"{ds.lower()}.yaml"
        if not cfg_path.exists():
            print(f"[SKIP] {ds}: missing config {cfg_path}")
            continue
        cfg = load_config(str(cfg_path))
        logger = build_logger(Path(cfg.paths.log_dir) / ds / "conflict_types.log",
                              name=f"race_types_{ds}")

        cache_dir = Path(cfg.paths.cache_dir) / ds
        if not (cache_dir / "features").exists():
            print(f"[SKIP] {ds}: missing cache {cache_dir}")
            continue

        from src.utils.cache_fingerprint import require_complete_cache
        require_complete_cache(cache_dir, cfg, ds, training=True)
        s_c_map: Dict[str, float] = {}
        if not args.heuristic:
            s_c_map = s_c_from_model(cfg, device, logger)

        r = analyze(ds, cache_dir, s_c_map, use_heuristic=args.heuristic,
                    exclude_fallback=args.exclude_fallback)
        if r is None:
            print(f"[SKIP] {ds}: too few samples or no valid candidate")
            continue
        results.append(r)

    if not results:
        print("No dataset to analyse.")
        return

    print(f"\n{'Dataset':<10} {'Total':>7} {'Fake':>7} {'Real':>7} {'FB':>6} "
          f"{'LAC':>16} {'GTM':>16} {'TOF':>16} {'sum':>7}")
    print("-" * 100)
    for r in results:
        c, q = r["counts"], r["ratios"]
        print(f"{r['dataset']:<10} {r['total']:>7} {r['fake']:>7} {r['real']:>7} "
              f"{r['n_fallback_fake']:>6} "
              f"{c['LAC']:>6} ({q['LAC']*100:>4.1f}%) "
              f"{c['GTM']:>6} ({q['GTM']*100:>4.1f}%) "
              f"{c['TOF']:>6} ({q['TOF']*100:>4.1f}%) {r['sum_check']:>7}")
    print(f"\ns_c source: {results[0]['s_c_source']}")
    print()

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved -> {out}")

if __name__ == "__main__":
    main()

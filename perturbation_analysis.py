from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.data.collate import race_collate_fn
from src.models.race_model import RACEModel
from train import best_ckpt_path, build_ablation, build_logger, load_config

DEFAULT_RATES = [0.0, 0.1, 0.2, 0.3, 0.4]

@dataclass
class CachedSample:
    sid: str
    label: int
    caption: str
    h_t: np.ndarray
    h_v: np.ndarray
    text_feats: np.ndarray
    region_feats: np.ndarray
    ocr_feats: np.ndarray
    text_ner: List[str]
    ocr_text: str

def load_cached_samples(cache_dir: Path, split: str,
                        need_raw: bool) -> List[CachedSample]:
    split_path = cache_dir / "split.json"
    if not split_path.exists():
        raise FileNotFoundError(f"missing {split_path}")
    split_map = json.loads(split_path.read_text(encoding="utf-8"))

    out: List[CachedSample] = []
    missing_raw = 0
    for sid, sp in split_map.items():
        if sp != split:
            continue
        npz = cache_dir / "features" / f"{sid}.npz"
        meta_p = cache_dir / "meta" / f"{sid}.json"
        if not (npz.exists() and meta_p.exists()):
            raise FileNotFoundError(f"missing sample cache: {sid}")
        try:
            with np.load(npz) as d:
                rec = CachedSample(
                    sid=sid, label=int(d["label"]),
                    caption="",
                    h_t=d["h_t_global"].astype(np.float32),
                    h_v=d["h_v_global"].astype(np.float32),
                    text_feats=d["text_entity_feats"].astype(np.float32),
                    region_feats=d["region_feats"].astype(np.float32),
                    ocr_feats=d["ocr_entity_feats"].astype(np.float32),
                    text_ner=[], ocr_text="",
                )
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"cannot read perturbation samples: {sid}") from exc

        rec.caption = meta.get("caption", "") or ""
        rec.text_ner = list(meta.get("text_entities_ner") or [])
        rec.ocr_text = meta.get("ocr_text", "") or ""
        if need_raw and ("text_entities_ner" not in meta or "ocr_text" not in meta):
            missing_raw += 1
            continue
        out.append(rec)

    if need_raw and missing_raw:
        raise RuntimeError(
            f"{missing_raw} samples have a meta without text_entities_ner or "
            f"ocr_text, a v1 cache. This mode needs the raw material, "
            f"re-run preprocessing first:\n"
            f"  python main.py preprocess --dataset <ds> --force-split\n"
            f"or use --mode cached, which works on the cached features only."
        )
    return out

def encode_units(clip, texts: Sequence[str], memo: Dict[str, np.ndarray],
                 batch_size: int = 256) -> np.ndarray:
    if not texts:
        return np.zeros((0, clip.d_clip), dtype=np.float32)

    todo = [t for t in dict.fromkeys(texts) if t not in memo]
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        feats = clip.encode_text(list(chunk))
        for t, f in zip(chunk, feats):
            memo[t] = f
    return np.stack([memo[t] for t in texts]).astype(np.float32)

_WORD = re.compile(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']")

def ocr_tokenize(text: str, language: str) -> List[str]:
    if not text:
        return []
    if language == "zh":
        import jieba
        return [w for w in jieba.cut(text) if w.strip()]
    return _WORD.findall(text)

def ocr_detokenize(tokens: Sequence[str], language: str) -> str:
    return "".join(tokens) if language == "zh" else " ".join(tokens)

def perturb_full(sample: CachedSample, mode: str, rate: float,
                  rng: np.random.Generator, units, clip, memo: Dict[str, np.ndarray],
                  n_text: int, n_ocr: int, tfidf_topk: int, ocr_topk: int,
                  language: str, min_keep: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    text_feats, ocr_feats = sample.text_feats, sample.ocr_feats

    if rate <= 0.0:
        return text_feats, ocr_feats

    if mode == "ner":
        ner = list(sample.text_ner)
        keep = [e for e in ner if rng.random() >= rate]
        if len(keep) < min_keep:
            idx = rng.choice(len(ner), size=min(min_keep, len(ner)), replace=False)
            keep = [ner[i] for i in sorted(idx)]
        found = units.complete(keep, sample.caption, n_text, tfidf_topk)
        text_feats = encode_units(clip, found, memo)
    else:
        tokens = ocr_tokenize(sample.ocr_text, language)
        keep = [t for t in tokens if rng.random() >= rate]
        if len(keep) < min_keep:
            idx = rng.choice(len(tokens), size=min(min_keep, len(tokens)), replace=False)
            keep = [tokens[i] for i in sorted(idx)]
        if keep == tokens:
            return text_feats, ocr_feats
        text = ocr_detokenize(keep, language).strip()
        if not text:
            ocr_feats = np.zeros((0, clip.d_clip), dtype=np.float32)
        else:
            found = units.extract(text, max_units=n_ocr, tfidf_topk=ocr_topk)
            ocr_feats = encode_units(clip, found, memo)

    return text_feats, ocr_feats

def perturb_cached(sample: CachedSample, mode: str, rate: float,
                   rng: np.random.Generator, min_keep: int = 0
                   ) -> Tuple[np.ndarray, np.ndarray]:
    text_feats, ocr_feats = sample.text_feats, sample.ocr_feats
    if rate <= 0.0:
        return text_feats, ocr_feats
    feats = text_feats if mode == "ner" else ocr_feats
    n = int(feats.shape[0])
    if n == 0:
        return text_feats, ocr_feats

    keep_idx = np.flatnonzero(rng.random(n) >= rate)
    if keep_idx.size < min(min_keep, n):
        keep_idx = np.sort(rng.choice(n, size=min(min_keep, n), replace=False))
    kept = feats[keep_idx]
    return (kept, ocr_feats) if mode == "ner" else (text_feats, kept)

@torch.no_grad()
def evaluate(model: RACEModel, samples: List[CachedSample],
             perturbed: List[Tuple[np.ndarray, np.ndarray]],
             d_clip: int, device, batch_size: int) -> Dict[str, float]:
    logits, labels = [], []

    for start in range(0, len(samples), batch_size):
        chunk = samples[start:start + batch_size]
        outs = perturbed[start:start + batch_size]
        batch = [{
            "sample_id": s.sid,
            "h_t_global": torch.from_numpy(s.h_t),
            "h_v_global": torch.from_numpy(s.h_v),
            "text_feats": torch.from_numpy(t),
            "region_feats": torch.from_numpy(s.region_feats),
            "ocr_feats": torch.from_numpy(o),
            "label": torch.tensor(s.label, dtype=torch.long),
        } for s, (t, o) in zip(chunk, outs)]

        b = race_collate_fn(batch)
        b = {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in b.items()}
        logits.append(model(b)["logit"].cpu().numpy())
        labels.append(b["label"].cpu().numpy())

    y_logit = np.concatenate(logits)
    y_true = np.concatenate(labels)
    y_pred = (y_logit > 0).astype(int)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }

def build_model(cfg, ckpt: Path, device) -> RACEModel:
    model = RACEModel(
        d_clip=cfg.dims.d, d_l=cfg.dims.d_l, d_g=cfg.dims.d_g,
        d_c=cfg.dims.d_c, d_r=cfg.dims.d_r,
        gamma=cfg.hparams.gamma, delta=cfg.hparams.delta,
        dropout=0.0, ablation=build_ablation(cfg, "full"),
    ).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model

def build_rerun_tools(cfg, dataset: str, device, cache_dir: Path):
    from src.preprocess.clip_cache import CLIPEncoder
    from src.preprocess.ner_extractor import (
        KeywordExtractor, NERExtractor, SemanticUnitExtractor,
    )

    language = cfg.language(dataset)
    clip = CLIPEncoder(cfg.clip_path(dataset), language, device)

    tfidf_path = cache_dir / "tfidf.joblib"
    if not tfidf_path.exists():
        raise FileNotFoundError(
            f"Missing {tfidf_path}: re-running keyword completion needs the "
            f"train-fitted TF-IDF. "
            f"Run preprocessing first, it writes that file."
        )
    keyword = KeywordExtractor.load(tfidf_path, language)
    ner = NERExtractor(cfg.ner_path(dataset), language, device)
    units = SemanticUnitExtractor(ner, keyword)
    return clip, units, language

def parse_args():
    p = argparse.ArgumentParser(description="robustness to fine-grained extraction errors")
    p.add_argument("--config", nargs="*", default=None,
                   help="one or more dataset configs, default configs/weibo.yaml configs/twitter.yaml")
    p.add_argument("--dataset", nargs="*", default=None,
                   help="dataset name, resolved to configs/<name>.yaml when --config is absent")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--mode", default="full", choices=["full", "cached"],
                   help="full re-runs NER and TF-IDF, cached deletes cached features")
    p.add_argument("--rates", nargs="*", type=float, default=DEFAULT_RATES,
                   help="perturbation ratios, default 0 0.1 0.2 0.3 0.4")
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4],
                   help="number of seeds, default 5")
    p.add_argument("--min_keep", type=int, default=0,
                   help="minimum units kept after perturbation, 0 allows an empty set and triggers fallback")
    p.add_argument("--ckpt", default=None,
                   help="custom checkpoint, single dataset only, default <ckpt_dir>/<ds>/full/best.pt")
    p.add_argument("--limit", type=int, default=None, help="use only the first N test samples, for debugging")
    p.add_argument("--out", default=None, help="output JSON path")
    return p.parse_args()

def resolve_configs(args) -> List[Path]:
    if args.config:
        return [Path(c) for c in args.config]
    names = args.dataset or ["Weibo", "Twitter"]
    return [Path("configs") / f"{n.lower()}.yaml" for n in names]

def main():
    args = parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {device}   mode={args.mode}")

    results: Dict[str, Dict] = {}
    for cfg_path in resolve_configs(args):
        if not cfg_path.exists():
            print(f"[SKIP] missing config {cfg_path}")
            continue
        cfg = load_config(str(cfg_path))
        ds_name = cfg.data.dataset
        logger = build_logger(Path(cfg.paths.log_dir) / ds_name / "perturbation.log",
                              name=f"race_pert_{ds_name}")

        ckpt = Path(args.ckpt) if args.ckpt else best_ckpt_path(cfg, ds_name)
        if not ckpt.exists():
            print(f"[SKIP] {ds_name}: missing checkpoint {ckpt}")
            continue

        cache_dir = Path(cfg.paths.cache_dir) / ds_name
        from src.utils.cache_fingerprint import require_complete_cache
        require_complete_cache(cache_dir, cfg, ds_name, training=True)
        need_raw = args.mode == "full"
        try:
            samples = load_cached_samples(cache_dir, args.split, need_raw=need_raw)
        except RuntimeError as e:
            print(f"[SKIP] {ds_name}: {e}")
            continue
        if args.limit:
            samples = samples[: args.limit]
        if not samples:
            print(f"[SKIP] {ds_name}: no usable samples")
            continue

        model = build_model(cfg, ckpt, device)
        fg = cfg.fine_grained
        ocr_topk = int(fg.tfidf_topk) if bool(getattr(fg, "ocr_tfidf", False)) else 0

        clip = units = None
        language = cfg.language(ds_name)
        if need_raw:
            try:
                clip, units, language = build_rerun_tools(cfg, ds_name, device, cache_dir)
            except Exception as e:
                print(f"[SKIP] {ds_name}: resources required by full mode are missing -> {e}")
                continue

        memo: Dict[str, np.ndarray] = {}
        per_ds = {"ner": {}, "ocr": {}}
        for mode in ("ner", "ocr"):
            for r in args.rates:
                accs, f1s = [], []
                for sd in args.seeds:
                    rng = np.random.default_rng(sd)
                    if need_raw:
                        perturbed = [
                            perturb_full(s, mode, r, rng, units, clip, memo,
                                          int(fg.n_text), int(fg.n_ocr),
                                          int(fg.tfidf_topk), ocr_topk,
                                          language, args.min_keep)
                            for s in samples
                        ]
                    else:
                        perturbed = [
                            perturb_cached(s, mode, r, rng, args.min_keep)
                            for s in samples
                        ]
                    m = evaluate(model, samples, perturbed, int(cfg.dims.d),
                                 device, int(cfg.train.batch_size))
                    accs.append(m["acc"])
                    f1s.append(m["macro_f1"])

                s = {
                    "rate": r,
                    "acc_mean": float(np.mean(accs)),
                    "acc_std": float(np.std(accs)),
                    "f1_mean": float(np.mean(f1s)),
                    "f1_std": float(np.std(f1s)),
                    "n": len(samples),
                }
                per_ds[mode][f"{r:g}"] = s
                logger.info(
                    f"{ds_name} {mode.upper()} r={r:.0%}  "
                    f"Acc={s['acc_mean']:.4f}±{s['acc_std']:.4f}  "
                    f"Macro-F1={s['f1_mean']:.4f}±{s['f1_std']:.4f}"
                )
        per_ds["mode"] = args.mode
        per_ds["n_samples"] = len(samples)
        results[ds_name] = per_ds

    if not results:
        print("No dataset to analyse.")
        return

    print()
    header = (f"{'Rate':<6}" +
              "".join(f"{ds + ' NER Acc':>14}{ds + ' mF1':>10}"
                      f"{ds + ' OCR Acc':>14}{ds + ' mF1':>10}"
                      for ds in results))
    print(header)
    print("-" * len(header))
    for r in args.rates:
        row = f"{r:<6.0%}"
        for ds, d in results.items():
            ner, ocr = d["ner"].get(f"{r:g}"), d["ocr"].get(f"{r:g}")
            row += (f"{ner['acc_mean']:>14.4f}{ner['f1_mean']:>10.4f}"
                    f"{ocr['acc_mean']:>14.4f}{ocr['f1_mean']:>10.4f}")
        print(row)
    print()

    out = Path(args.out) if args.out else Path("outputs") / f"perturbation_{args.mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out}")
    if args.mode == "cached":
        print("Note: cached mode deletes the final features, it approximates full mode.")

if __name__ == "__main__":
    main()

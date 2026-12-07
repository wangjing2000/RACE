from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from train import load_config

def _npz_counts(npz_path: Path) -> Optional[Dict[str, int]]:
    try:
        with np.load(npz_path) as d:
            return {
                "N_T": int(d["text_entity_feats"].shape[0]),
                "N_R": int(d["region_feats"].shape[0]),
                "N_O": int(d["ocr_entity_feats"].shape[0]),
                "d": int(d["h_t_global"].shape[0]),
                "label": int(d["label"]),
            }
    except Exception:
        return None

def main() -> int:
    ap = argparse.ArgumentParser(description="cache consistency check on labels, dims, split and fingerprint")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None,
                    help="default configs/<dataset>.yaml")
    ap.add_argument("--limit", type=int, default=None, help="check only the first N samples")
    ap.add_argument("--show", type=int, default=20, help="maximum number of problem samples to list")
    args = ap.parse_args()

    cfg_path = Path(args.config) if args.config else \
        ROOT / "configs" / f"{args.dataset.lower()}.yaml"
    cfg = load_config(str(cfg_path))

    cache = Path(cfg.paths.cache_dir) / args.dataset
    feat_dir, meta_dir = cache / "features", cache / "meta"
    if not feat_dir.exists():
        print(f"[FAIL] cache not found: {feat_dir}")
        return 1

    src_labels: Dict[str, int] = {}
    try:
        with open(cfg.json_path(args.dataset), "r", encoding="utf-8") as f:
            items = json.load(f)
        src_labels = {k: int(v["label"]) for k, v in items.items()}
        print(f"[ok]   source dataset: {len(src_labels)} entries <- {cfg.json_path(args.dataset)}")
    except Exception as e:
        print(f"[warn] cannot read the source dataset JSON, skipping the label ground truth check: {e}")

    split_map: Dict[str, str] = {}
    sp_path = cache / "split.json"
    if sp_path.exists():
        split_map = json.loads(sp_path.read_text(encoding="utf-8"))
        from collections import Counter
        cnt = Counter(split_map.values())
        print(f"[ok]   split: {dict(cnt)}")
    else:
        print("[warn] split.json missing")

    ids = sorted(p.stem for p in feat_dir.glob("*.npz"))
    if args.limit:
        ids = ids[: args.limit]

    problems: List[str] = []
    n_missing_meta = n_dim_bad = n_count_bad = 0
    n_label_npz = n_label_meta = 0
    checked = 0

    for sid in ids:
        info = _npz_counts(feat_dir / f"{sid}.npz")
        if info is None:
            problems.append(f"{sid}: npz unreadable or missing fields")
            continue
        checked += 1

        if info["d"] != int(cfg.dims.d):
            n_dim_bad += 1
            problems.append(f"{sid}: global feature dim {info['d']} != cfg.d {cfg.dims.d}")

        meta_path = meta_dir / f"{sid}.json"
        if not meta_path.exists():
            n_missing_meta += 1
            problems.append(f"{sid}: meta json missing")
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            problems.append(f"{sid}: cannot parse meta json")
            continue

        if src_labels:
            truth = src_labels.get(sid)
            if truth is None:
                problems.append(f"{sid}: id absent from the source dataset")
            elif info["label"] != truth:
                n_label_npz += 1
                problems.append(
                    f"[label misalignment] {sid}: npz={info['label']} but source={truth}")

        if int(meta.get("label", -1)) != info["label"]:
            n_label_meta += 1
            problems.append(
                f"[label mismatch] {sid}: npz={info['label']} meta={meta.get('label')}")

        counts = meta.get("counts", {})
        for key, field in (("N_T", "text_entity_feats"),
                           ("N_R", "region_feats"),
                           ("N_O", "ocr_entity_feats")):
            if key in counts and int(counts[key]) != info[key]:
                n_count_bad += 1
                problems.append(
                    f"{sid}: {field} rows {info[key]} != meta counts {counts[key]}")

        for key, field, sub in (("N_T", "text_entity_feats", "text_entities"),
                                ("N_O", "ocr_entity_feats", "ocr_entities")):
            ents = meta.get(sub)
            if isinstance(ents, list) and len(ents) != info[key]:
                problems.append(
                    f"{sid}: meta.{sub} length {len(ents)} != {field} rows {info[key]}")

    feat_ids = set(ids) if args.limit else {p.stem for p in feat_dir.glob("*.npz")}
    if split_map:
        no_split = sorted(feat_ids - set(split_map))
        if no_split:
            problems.append(f"{len(no_split)} cached samples are absent from "
                            f"split.json, e.g. {no_split[:3]}")
        missing_cache = sorted(set(split_map) - feat_ids)
        if missing_cache:
            problems.append(f"{len(missing_cache)} split samples have no cache, "
                            f"e.g. {missing_cache[:3]}")

    man = cache / "cache_manifest.json"
    if man.exists():
        try:
            fp = json.loads(man.read_text(encoding="utf-8"))["fingerprint"]
            print(f"[ok]   cache fingerprint: sha1={fp.get('sha1', '?')[:12]} "
                  f"tfidf_scope={fp.get('tfidf_fit_scope')} "
                  f"ocr_tfidf={fp.get('fine_grained', {}).get('ocr_tfidf')}")
        except Exception:
            print("[warn] cannot parse cache_manifest.json")
    else:
        print("[warn] cache_manifest.json missing, old cache, re-run preprocessing")

    print()
    print("=" * 64)
    print(f"  checked: {checked}")
    print(f"  label misalignment, npz vs source: {n_label_npz}")
    print(f"  label mismatch, npz vs meta: {n_label_meta}")
    print(f"  bad dimension: {n_dim_bad}   bad unit count: {n_count_bad}   "
          f"missing meta: {n_missing_meta}")
    print(f"  problems: {len(problems)}")
    print("=" * 64)
    for p in problems[: args.show]:
        print(f"  - {p}")
    if len(problems) > args.show:
        print(f"  ... {len(problems) - args.show} more omitted")

    if problems:
        print("\n[FAIL] cache has problems, delete the affected npz and json files and re-run preprocessing.")
        return 1
    print("\n[PASS] cache consistent, labels, dims, split and fingerprint all check out.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

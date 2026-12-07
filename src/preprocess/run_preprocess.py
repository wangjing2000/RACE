from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.utils import load_config, set_seed, setup_logger, get_run_log_path
from src.utils.cache_fingerprint import (
    build_fingerprint,
    check_manifest,
    write_manifest,
)
from src.preprocess.clip_cache import CLIPEncoder
from src.preprocess.faster_rcnn_extractor import FasterRCNNExtractor
from src.preprocess.ner_extractor import (
    KeywordExtractor,
    NERExtractor,
    SemanticUnitExtractor,
)

def build_split(
    ids: List[str],
    labels: List[int],
    ratios: List[float],
    seed: int,
    stratified: bool,
) -> Dict[str, str]:
    from sklearn.model_selection import train_test_split

    train_r, val_r, test_r = ratios
    strat = labels if stratified else None

    ids_train, ids_tmp, y_train, y_tmp = train_test_split(
        ids, labels,
        test_size=(val_r + test_r),
        random_state=seed,
        stratify=strat,
        shuffle=True,
    )
    rel_test = test_r / (val_r + test_r)
    strat_tmp = y_tmp if stratified else None
    ids_val, ids_test = train_test_split(
        ids_tmp,
        test_size=rel_test,
        random_state=seed,
        stratify=strat_tmp,
        shuffle=True,
    )

    mapping = {}
    for i in ids_train:
        mapping[i] = "train"
    for i in ids_val:
        mapping[i] = "val"
    for i in ids_test:
        mapping[i] = "test"
    return mapping

def load_or_build_split(cfg, dataset, items, logger, force=False) -> Dict[str, str]:
    split_path = cfg.cache_dir(dataset) / "split.json"
    if split_path.exists() and not force:
        with open(split_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        if set(mapping) != set(items) or set(mapping.values()) - {"train", "val", "test"}:
            raise ValueError("the source data does not match the existing split, back up the cache and rebuild the split")
        logger.info(f"loaded existing split: {split_path} ({len(mapping)} samples)")
        return mapping

    ids = list(items.keys())
    labels = [int(items[i]["label"]) for i in ids]
    mapping = build_split(
        ids, labels,
        ratios=list(cfg.split.ratios),
        seed=int(cfg.split.seed),
        stratified=bool(cfg.split.stratified),
    )
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    n_tr = sum(v == "train" for v in mapping.values())
    n_va = sum(v == "val" for v in mapping.values())
    n_te = sum(v == "test" for v in mapping.values())
    logger.info(f"split written: train={n_tr} val={n_va} test={n_te} -> {split_path}")
    return mapping

def _write_sample(
    sample_id: str,
    item: Dict,
    caption: str,
    label: int,
    split_label: str,
    d: int,
    h_t_global: np.ndarray,
    h_v_global: np.ndarray,
    text_entities: List[str],
    text_entities_ner: List[str],
    text_entity_feats: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    region_feats: np.ndarray,
    ocr_blocks: List,
    ocr_text: str,
    ocr_entities: List[str],
    ocr_entity_feats: np.ndarray,
    feat_dir: Path,
    meta_dir: Path,
) -> None:
    n_t = int(text_entity_feats.shape[0])
    n_o = int(region_feats.shape[0])
    n_r = int(ocr_entity_feats.shape[0])
    n_v = n_o + n_r
    has_local = (n_t > 0) and (n_v > 0)

    feat_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        feat_dir / f"{sample_id}.npz",
        h_t_global=h_t_global.astype(np.float32),
        h_v_global=h_v_global.astype(np.float32),
        text_entity_feats=text_entity_feats.astype(np.float32),
        region_feats=region_feats.astype(np.float32),
        region_boxes=boxes.astype(np.float32),
        region_scores=scores.astype(np.float32),
        ocr_entity_feats=ocr_entity_feats.astype(np.float32),
        label=np.int64(label),
    )

    meta = {
        "post_id": item.get("post_id", sample_id),
        "image_path": item["image_path"],
        "caption": caption,
        "label": int(label),
        "split": split_label,
        "d": int(d),
        "text_entities": list(text_entities),
        "text_entities_ner": list(text_entities_ner),
        "ocr_entities": list(ocr_entities),
        "ocr_text": ocr_text,
        "ocr_blocks": ocr_blocks,
        "region_boxes": np.asarray(boxes).tolist(),
        "region_scores": np.asarray(scores).tolist(),
        "counts": {"N_T": n_t, "N_R": n_o, "N_O": n_r, "N_V": n_v},
        "flags": {
            "has_text_entity": n_t > 0,
            "has_region": n_o > 0,
            "has_ocr": len(ocr_blocks) > 0,
            "has_ocr_entity": n_r > 0,
            "has_local": has_local,
        },
    }
    with open(meta_dir / f"{sample_id}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def process_sample(
    sample_id: str,
    item: Dict,
    split_label: str,
    tools: Dict,
    cfg,
    feat_dir: Path,
    meta_dir: Path,
) -> None:
    dataset_dir = cfg.dataset_dir(tools["dataset"])
    image_path = dataset_dir / item["image_path"]
    caption = item.get("caption", "") or ""
    label = int(item["label"])

    image = Image.open(image_path).convert("RGB")

    clip: CLIPEncoder = tools["clip"]
    frcnn: FasterRCNNExtractor = tools["frcnn"]
    ocr = tools["ocr"]
    units: SemanticUnitExtractor = tools["units"]
    fg = cfg.fine_grained
    ocr_topk = int(fg.tfidf_topk) if bool(getattr(fg, "ocr_tfidf", False)) else 0

    h_v_global = clip.encode_image([image])[0]
    h_t_global = clip.encode_text([caption])[0]

    text_entities, text_ner = units.extract_detailed(
        caption, max_units=fg.n_text, tfidf_topk=fg.tfidf_topk)
    text_entity_feats = clip.encode_text(text_entities)

    boxes, scores = frcnn.detect(image)
    crops = frcnn.crop_regions(image, boxes)
    region_feats = clip.encode_image(crops)
    boxes = boxes[: region_feats.shape[0]]
    scores = scores[: region_feats.shape[0]]

    ocr_blocks = ocr.extract(image_path)
    ocr_text = ocr.concat_text(ocr_blocks)
    ocr_entities = units.extract(ocr_text, max_units=fg.n_ocr, tfidf_topk=ocr_topk)
    ocr_entity_feats = clip.encode_text(ocr_entities)

    d = clip.d_clip
    for arr, name in [
        (h_t_global, "h_t_global"), (h_v_global, "h_v_global"),
    ]:
        assert arr.shape == (d,), f"{name} must have shape ({d},), got {arr.shape}"
    for arr, name in [
        (text_entity_feats, "text_entity_feats"),
        (region_feats, "region_feats"),
        (ocr_entity_feats, "ocr_entity_feats"),
    ]:
        assert arr.ndim == 2 and arr.shape[1] == d, f"{name} last dim must be {d}"

    _write_sample(
        sample_id=sample_id, item=item, caption=caption, label=label,
        split_label=split_label, d=d,
        h_t_global=h_t_global, h_v_global=h_v_global,
        text_entities=text_entities, text_entities_ner=text_ner,
        text_entity_feats=text_entity_feats,
        boxes=boxes, scores=scores, region_feats=region_feats,
        ocr_blocks=ocr_blocks, ocr_text=ocr_text, ocr_entities=ocr_entities,
        ocr_entity_feats=ocr_entity_feats,
        feat_dir=feat_dir, meta_dir=meta_dir,
    )

def process_samples_batch(
    sample_ids: List[str],
    items: List[Dict],
    split_labels: List[str],
    tools: Dict,
    cfg,
    feat_dir: Path,
    meta_dir: Path,
) -> List[str]:
    if not sample_ids:
        return []

    dataset_dir = cfg.dataset_dir(tools["dataset"])
    clip: CLIPEncoder = tools["clip"]
    frcnn: FasterRCNNExtractor = tools["frcnn"]
    ocr = tools["ocr"]
    units: SemanticUnitExtractor = tools["units"]
    fg = cfg.fine_grained
    d = clip.d_clip
    ocr_topk = int(fg.tfidf_topk) if bool(getattr(fg, "ocr_tfidf", False)) else 0

    failed: List[str] = []

    try:
        images: List[Optional[Image.Image]] = []
        captions: List[str] = []
        labels: List[int] = []
        image_paths: List[Optional[Path]] = []

        for sid, item in zip(sample_ids, items):
            try:
                image_path = dataset_dir / item["image_path"]
                images.append(Image.open(image_path).convert("RGB"))
                captions.append(item.get("caption", "") or "")
                labels.append(int(item["label"]))
                image_paths.append(image_path)
            except Exception:
                failed.append(sid)
                images.append(None)
                captions.append(item.get("caption", "") or "")
                labels.append(int(item.get("label", 0)))
                image_paths.append(None)

        valid_mask = [img is not None for img in images]
        valid_images = [img for img in images if img is not None]
        valid_captions = [c for c, v in zip(captions, valid_mask) if v]

        h_v_global_all = clip.encode_image(valid_images)
        h_t_global_all = clip.encode_text(valid_captions)

        text_entities_all, text_ner_all = units.extract_detailed_batch(
            valid_captions, max_units=fg.n_text, tfidf_topk=fg.tfidf_topk)

        all_text_entities: List[str] = []
        entity_offsets: List[int] = []
        for ents in text_entities_all:
            entity_offsets.append(len(all_text_entities))
            all_text_entities.extend(ents)
        text_entity_feats_all = clip.encode_text(all_text_entities)

        frcnn_results = frcnn.detect(valid_images)

        all_crops = []
        boxes_all = []
        scores_all = []
        box_offsets: List[int] = []
        for img, (boxes, scores) in zip(valid_images, frcnn_results):
            crops = frcnn.crop_regions(img, boxes)
            box_offsets.append(len(all_crops))
            all_crops.extend(crops)
            boxes_all.append(boxes)
            scores_all.append(scores)
        region_feats_all = clip.encode_image(all_crops)

        ocr_blocks_all: List[List] = []
        ocr_texts: List[str] = []
        for img_path in image_paths:
            if img_path is None:
                ocr_blocks_all.append([])
                ocr_texts.append("")
            else:
                blocks = ocr.extract(img_path)
                ocr_blocks_all.append(blocks)
                ocr_texts.append(ocr.concat_text(blocks))

        valid_ocr_texts = [t for t, v in zip(ocr_texts, valid_mask) if v]
        ocr_entities_all = units.extract(valid_ocr_texts, max_units=fg.n_ocr,
                                        tfidf_topk=ocr_topk)

        all_ocr_entities: List[str] = []
        ocr_offsets: List[int] = []
        for ents in ocr_entities_all:
            ocr_offsets.append(len(all_ocr_entities))
            all_ocr_entities.extend(ents)
        ocr_entity_feats_all = clip.encode_text(all_ocr_entities)

        valid_idx = 0
        for i, (sid, item, split_label) in enumerate(zip(sample_ids, items, split_labels)):
            if not valid_mask[i]:
                continue

            h_t_global = h_t_global_all[valid_idx]
            h_v_global = h_v_global_all[valid_idx]

            ent_start = entity_offsets[valid_idx]
            ent_end = (entity_offsets[valid_idx + 1]
                       if valid_idx + 1 < len(entity_offsets)
                       else len(text_entity_feats_all))
            text_entities = text_entities_all[valid_idx]
            text_ner = text_ner_all[valid_idx]
            text_entity_feats = text_entity_feats_all[ent_start:ent_end]

            boxes = boxes_all[valid_idx]
            scores = scores_all[valid_idx]
            box_start = box_offsets[valid_idx]
            box_end = (box_offsets[valid_idx + 1]
                       if valid_idx + 1 < len(box_offsets)
                       else len(region_feats_all))
            region_feats = region_feats_all[box_start:box_end]
            boxes = boxes[:region_feats.shape[0]]
            scores = scores[:region_feats.shape[0]]

            ocr_start = ocr_offsets[valid_idx]
            ocr_end = (ocr_offsets[valid_idx + 1]
                       if valid_idx + 1 < len(ocr_offsets)
                       else len(ocr_entity_feats_all))
            ocr_entities = ocr_entities_all[valid_idx]
            ocr_entity_feats = ocr_entity_feats_all[ocr_start:ocr_end]

            _write_sample(
                sample_id=sid, item=item,
                caption=captions[i],
                label=int(labels[i]),
                split_label=split_label, d=d,
                h_t_global=h_t_global, h_v_global=h_v_global,
                text_entities=text_entities, text_entities_ner=text_ner,
                text_entity_feats=text_entity_feats,
                boxes=boxes, scores=scores, region_feats=region_feats,
                ocr_blocks=ocr_blocks_all[i],
                ocr_text=ocr_texts[i],
                ocr_entities=ocr_entities,
                ocr_entity_feats=ocr_entity_feats,
                feat_dir=feat_dir, meta_dir=meta_dir,
            )

            valid_idx += 1

    except Exception as e:
        print(f"[warn] batch processing raised, falling back to single-sample mode: {e}")
        for sid, item, split_label in zip(sample_ids, items, split_labels):
            if sid in failed:
                continue
            try:
                process_sample(sid, item, split_label, tools, cfg, feat_dir, meta_dir)
            except Exception:
                failed.append(sid)

    return failed

def process_dataset(dataset: str, config_path: str, force_split: bool = False,
                    limit: int = None, tfidf_from: Optional[str] = None,
                    allow_stale: bool = False, cache_out: Optional[str] = None, split_override: Optional[str] = None) -> None:
    cfg = load_config(config_path)
    set_seed(cfg.project.seed, deterministic=cfg.project.deterministic)

    log_path = get_run_log_path(cfg.path("log_dir"), dataset, "preprocess")
    logger = setup_logger("preprocess", log_path, resume=True)
    logger.info("=" * 60)
    logger.info(f"preprocessing dataset: {dataset}")

    missing = cfg.validate_pretrained(dataset)
    if missing:
        for m in missing:
            logger.error(f"missing pretrained resources -> {m}")
        raise FileNotFoundError("pretrained resources are incomplete, preprocessing stopped.")

    json_path = cfg.json_path(dataset)
    with open(json_path, "r", encoding="utf-8") as f:
        items: Dict[str, Dict] = json.load(f)
    if not items or any(item.get("label") not in (0, 1) for item in items.values()):
        raise ValueError("dataset is empty or contains non-binary labels, RACE uses 0=real and 1=fake")
    logger.info(f"samples: {len(items)} (source: {json_path})")

    base_root = cfg.cache_dir(dataset)
    cache_root = Path(cache_out).resolve() if cache_out else base_root
    if allow_stale:
        raise ValueError("the main path refuses to mix with an old cache, use a new cache directory")
    if tfidf_from and cache_root == base_root:
        raise ValueError("transfer caches need --cache-out and must not overwrite the target main cache")
    if tfidf_from and force_split:
        raise ValueError("transfer must keep the original target split")
    if tfidf_from and not (base_root / "split.json").exists():
        raise FileNotFoundError("build the target main split first")
    if force_split and (any((cache_root / "features").glob("*.npz")) or (cache_root / "tfidf.joblib").exists()):
        raise RuntimeError("move the old cache away before --force-split, mixing old features is not allowed")
    if split_override:
        if cache_root == base_root or tfidf_from or force_split:
            raise ValueError("a separate split needs a separate cache and cannot be combined with transfer or --force-split")
        split_map = json.loads(Path(split_override).read_text(encoding="utf-8"))
        if set(split_map) != set(items) or set(split_map.values()) - {"train", "val", "test"}:
            raise ValueError("the fold split does not match the source dataset")
    else:
        split_map = load_or_build_split(cfg, dataset, items, logger, force=force_split)
    if cache_root != base_root:
        cache_root.mkdir(parents=True, exist_ok=True)
        p = cache_root / "split.json"
        if p.exists() and json.loads(p.read_text(encoding="utf-8")) != split_map:
            raise RuntimeError("transfer cache split mismatch, use a new directory")
        p.write_text(json.dumps(split_map, ensure_ascii=False, indent=2), encoding="utf-8")
    feat_dir = cache_root / "features"
    meta_dir = cache_root / "meta"

    tfidf_source = (f"external:{Path(tfidf_from).resolve().as_posix()}"
                    if tfidf_from else "train_split")
    fp = build_fingerprint(cfg, dataset, split_map, tfidf_source, items=items)
    check_manifest(cache_root, fp, logger)
    from src.utils.cache_fingerprint import file_sha256
    manifest_path = cache_root / "cache_manifest.json"
    old_extra = json.loads(manifest_path.read_text(encoding="utf-8")).get("extra", {}) if manifest_path.exists() else {}
    old_hash = old_extra.get("tfidf_sha256")
    existing_tfidf = cache_root / "tfidf.joblib"
    if old_hash and (not existing_tfidf.exists() or file_sha256(existing_tfidf) != old_hash):
        raise RuntimeError("the cached TF-IDF changed, use a new cache directory")
    if any(feat_dir.glob("*.npz")) and not existing_tfidf.exists():
        raise RuntimeError("features exist but the TF-IDF is missing, mixing is not allowed")
    write_manifest(cache_root, fp, {"status": "in_progress", "tfidf_sha256": old_hash})

    device = torch.device(
        "cuda" if (cfg.project.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    logger.info(f"device: {device}")

    language = cfg.language(dataset)

    logger.info("loading CLIP, Faster R-CNN, PaddleOCR and NER ...")
    clip = CLIPEncoder(cfg.clip_path(dataset), language, device)
    logger.info(f"CLIP loaded, d={clip.d_clip}")

    frcnn = FasterRCNNExtractor(
        cfg.faster_rcnn_path(), device,
        top_n=cfg.preprocess.faster_rcnn.n_region,
        score_thresh=cfg.preprocess.faster_rcnn.score_thresh,
        min_box_size=cfg.preprocess.faster_rcnn.min_box_size,
    )

    from src.preprocess.ocr_extractor import OCRExtractor
    ocr_dirs = cfg.paddleocr_paths(dataset)
    ocr = OCRExtractor(
        det_model_dir=ocr_dirs["det_model_dir"],
        rec_model_dir=ocr_dirs["rec_model_dir"],
        cls_model_dir=ocr_dirs["cls_model_dir"],
        language=language,
        use_gpu=bool(cfg.preprocess.ocr.use_gpu) and device.type == "cuda",
        drop_score=cfg.preprocess.ocr.drop_score,
        max_text_len=cfg.preprocess.ocr.max_text_len,
    )

    ner = NERExtractor(cfg.ner_path(dataset), language, device)

    tfidf_path = cache_root / "tfidf.joblib"
    if tfidf_from:
        keyword = KeywordExtractor.load(tfidf_from, language)
        if keyword.fit_scope != "train":
            raise ValueError("the transfer TF-IDF must come from the source train split")
        keyword.save(tfidf_path)
        logger.info(f"reusing the external TF-IDF: {tfidf_from}"
                    f" for target-domain-adaptation-free transfer")
    elif tfidf_path.exists() and not force_split:
        keyword = KeywordExtractor.load(tfidf_path, language)
        logger.info(f"reusing the existing TF-IDF: {tfidf_path}")
    else:
        train_corpus = [items[i].get("caption", "") or ""
                        for i, sp in split_map.items() if sp == "train" and i in items]
        keyword = KeywordExtractor(language, train_corpus)
        keyword.fit_scope = "train"
        keyword.save(tfidf_path)
        if keyword.fitted:
            logger.info(f"TF-IDF fitted on the train split, {len(train_corpus)} samples"
                        f" -> {tfidf_path}")
        else:
            logger.warning("TF-IDF fitting failed, the training corpus may be empty, keyword completion is skipped.")

    write_manifest(cache_root, fp, {"status": "in_progress", "tfidf_sha256": file_sha256(tfidf_path)})
    units = SemanticUnitExtractor(ner, keyword)

    tools = {
        "dataset": dataset, "clip": clip, "frcnn": frcnn,
        "ocr": ocr, "units": units,
    }

    resume = bool(cfg.preprocess.resume)
    batch_size = getattr(cfg.preprocess, "batch_size", 8)

    failed_path = cache_root / "failed.json"
    failed: Dict[str, str] = {}

    done, skipped, n_fail = 0, 0, 0
    t0 = time.time()
    ids = list(items.keys())

    if limit is not None and limit > 0:
        ids = ids[:limit]
        logger.info(f"debug mode: only the first {limit} samples")

    pending_ids = []
    for sid in ids:
        npz_ok = (feat_dir / f"{sid}.npz").exists()
        meta_ok = (meta_dir / f"{sid}.json").exists()
        if resume and npz_ok and meta_ok:
            from src.data.dataset import validate_cache_sample
            try:
                validate_cache_sample(feat_dir / f"{sid}.npz", int(cfg.dims.d), meta_dir / f"{sid}.json", int(items[sid]["label"]))
            except (ValueError, OSError, KeyError, RuntimeError):
                pending_ids.append(sid)
                continue
            skipped += 1
        else:
            pending_ids.append(sid)

    pbar = tqdm(total=len(ids), desc=f"Preprocess[{dataset}]", ncols=100)
    pbar.set_postfix(done=done, skip=skipped, fail=n_fail)
    pbar.update(skipped)

    for i in range(0, len(pending_ids), batch_size):
        batch_ids = pending_ids[i:i + batch_size]
        batch_items = [items[sid] for sid in batch_ids]
        batch_splits = [split_map.get(sid, "train") for sid in batch_ids]

        try:
            batch_failed = process_samples_batch(
                batch_ids, batch_items, batch_splits,
                tools, cfg, feat_dir, meta_dir,
            )
            done += (len(batch_ids) - len(batch_failed))
            for sid in batch_failed:
                n_fail += 1
                failed[sid] = "batch processing failed"
                logger.warning(f"sample {sid} batch processing failed")
        except Exception as e:
            logger.warning(f"batch processing failed, falling back to single-sample mode: {e}")
            for sid, item, split_label in zip(batch_ids, batch_items, batch_splits):
                try:
                    process_sample(sid, item, split_label, tools, cfg, feat_dir, meta_dir)
                    done += 1
                except Exception as ex:
                    n_fail += 1
                    failed[sid] = repr(ex)
                    logger.warning(f"sample {sid} failed: {ex}")

        pbar.update(len(batch_ids))
        pbar.set_postfix(done=done, skip=skipped, fail=n_fail)
    pbar.close()

    with open(failed_path, "w", encoding="utf-8") as f:
        json.dump(failed, f, ensure_ascii=False, indent=2)

    stats = {
        "dataset": dataset,
        "language": language,
        "d": clip.d_clip,
        "total": len(ids),
        "newly_done": done,
        "skipped": skipped,
        "failed": n_fail,
        "tfidf_fit_scope": "train",
        "ocr_tfidf": bool(getattr(cfg.fine_grained, "ocr_tfidf", False)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(cache_root / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    from src.utils.cache_fingerprint import file_sha256
    stats["tfidf_sha256"] = file_sha256(tfidf_path) if tfidf_path.exists() else None
    stats["status"] = "complete" if not failed and len(ids) == len(items) else "incomplete"
    write_manifest(cache_root, fp, stats)
    logger.info(f"preprocessing finished: {stats}")

def main():
    parser = argparse.ArgumentParser(description="RACE offline preprocessing")
    parser.add_argument("--dataset", required=True,
                        help="dataset: Weibo, Twitter, Weibo21 or Fakeddit")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--force-split", action="store_true",
                        help="rebuild the split and refit TF-IDF, overwriting split.json")
    parser.add_argument("--limit", type=int, default=None,
                        help="process only the first N samples, for debugging")
    parser.add_argument("--tfidf-from", default=None,
                        help="reuse an external TF-IDF, e.g. the source-domain cache/tfidf.joblib")
    parser.add_argument("--allow-stale-cache", action="store_true",
                        help="disabled, the main experiment path must not reuse a stale cache")
    parser.add_argument("--cache-out", default=None, help="separate cache directory, required for transfer")
    parser.add_argument("--split-override", default=None, help="separate split JSON for k-fold")
    args = parser.parse_args()
    process_dataset(args.dataset, args.config, force_split=args.force_split,
                    limit=args.limit, tfidf_from=args.tfidf_from,
                    allow_stale=args.allow_stale_cache, cache_out=args.cache_out, split_override=args.split_override)

if __name__ == "__main__":
    main()

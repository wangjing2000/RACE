from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List

PREPROCESS_VERSION = 3

def _sha1(obj) -> str:
    return hashlib.sha1(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def build_fingerprint(cfg, dataset: str, split_map: Dict[str, str],
                      tfidf_source: str, items=None) -> Dict:
    fg = cfg.fine_grained
    ds_cfg = getattr(cfg.datasets, dataset)
    lang = str(ds_cfg.language)
    payload = {
        "preprocess_version": PREPROCESS_VERSION,
        "dataset": dataset,
        "language": lang,
        "dims": {"d": int(cfg.dims.d)},
        "models": {
            "clip": str(getattr(cfg.models.clip, lang)),
            "ner": str(getattr(cfg.models.ner, lang)),
            "faster_rcnn": str(cfg.models.faster_rcnn),
            "paddleocr": str(getattr(cfg.models.paddleocr, lang)),
        },
        "fine_grained": {
            "n_text": int(fg.n_text),
            "n_region": int(fg.n_region),
            "n_ocr": int(fg.n_ocr),
            "tfidf_topk": int(fg.tfidf_topk),
            "ocr_tfidf": bool(getattr(fg, "ocr_tfidf", False)),
        },
        "faster_rcnn": {
            "score_thresh": float(cfg.preprocess.faster_rcnn.score_thresh),
            "min_box_size": int(cfg.preprocess.faster_rcnn.min_box_size),
        },
        "ocr": {
            "drop_score": float(cfg.preprocess.ocr.drop_score),
            "max_text_len": int(cfg.preprocess.ocr.max_text_len),
        },
        "tfidf_fit_scope": "train",
        "tfidf_source": tfidf_source,
        "items_sha1": _sha1(items) if items is not None else None,
        "tfidf_external_sha256": file_sha256(tfidf_source[len("external:"):]) if tfidf_source.startswith("external:") else None,
        "detector_top_n": int(cfg.preprocess.faster_rcnn.n_region),
        "split_sha1": _sha1({k: split_map[k] for k in sorted(split_map)}),
    }
    payload["sha1"] = _sha1(payload)
    return payload

def diff_fingerprints(old: Dict, new: Dict, prefix: str = "") -> List[str]:
    out: List[str] = []
    for k in sorted(set(old) | set(new)):
        if k == "sha1":
            continue
        a, b = old.get(k), new.get(k)
        path = f"{prefix}{k}"
        if isinstance(a, dict) and isinstance(b, dict):
            out.extend(diff_fingerprints(a, b, path + "."))
        elif a != b:
            out.append(f"{path}: {a!r} -> {b!r}")
    return out

def check_manifest(cache_root: Path, fp: Dict, logger=None,
                   allow_stale: bool = False) -> bool:
    def _info(m):
        if logger is not None:
            logger.info(m)

    def _warn(m):
        if logger is not None:
            logger.warning(m)
        else:
            print(f"[warn] {m}")

    path = Path(cache_root) / "cache_manifest.json"
    if not path.exists():
        if any((Path(cache_root) / "features").glob("*.npz")) or (Path(cache_root) / "tfidf.joblib").exists():
            raise RuntimeError(f"the old cache has no fingerprint and cannot be reused safely: {cache_root}; move it to a backup directory and re-extract")
        return True
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"the cache manifest is corrupt: {path}") from exc

    if old.get("fingerprint", {}).get("sha1") == fp["sha1"]:
        _info("fingerprint matches, existing features can be reused.")
        return True

    diffs = diff_fingerprints(old.get("fingerprint", {}), fp)
    msg = ("the cache does not match the current configuration and cannot be reused:\n  - "
           + "\n  - ".join(diffs[:15]))
    if allow_stale:
        _warn(msg + "\n  (--allow-stale-cache is set, reusing anyway, results may be unreliable)")
        return False
    raise RuntimeError(
        msg + "\n\nDelete the cache and re-run, or pass --allow-stale-cache to force reuse."
    )

def write_manifest(cache_root: Path, fp: Dict, extra: Dict | None = None) -> Path:
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    payload = {"fingerprint": fp, "extra": extra or {},
               "written_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = cache_root / "cache_manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def require_complete_cache(cache_root, cfg=None, dataset=None, *, training=False):
    root = Path(cache_root)
    manifest = json.loads((root / "cache_manifest.json").read_text(encoding="utf-8"))
    fp = manifest["fingerprint"]
    extra = manifest.get("extra", {})
    if fp.get("preprocess_version") != PREPROCESS_VERSION or extra.get("status") != "complete":
        raise RuntimeError(f"the cache is not a complete v{PREPROCESS_VERSION}: {root}; re-extract it")
    mapping = json.loads((root / "split.json").read_text(encoding="utf-8"))
    if fp.get("split_sha1") != _sha1(mapping):
        raise RuntimeError("the cache does not match split.json")
    if not extra.get("tfidf_sha256") or file_sha256(root / "tfidf.joblib") != extra["tfidf_sha256"]:
        raise RuntimeError("TF-IDF cache integrity check failed")
    if training and fp.get("tfidf_source") != "train_split":
        raise RuntimeError("training may only use a TF-IDF fitted on its own train split")
    if cfg is not None and dataset is not None:
        items = json.loads(cfg.json_path(dataset).read_text(encoding="utf-8"))
        expected = build_fingerprint(cfg, dataset, mapping, fp["tfidf_source"], items=items)
        check_manifest(root, expected)
    return manifest

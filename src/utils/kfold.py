from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple


def generate_kfold_split(
    dataset_dir: str | Path,
    k: int = 10,
    seed: int = 66,
    val_ratio: float = 0.1,
    val_of_total: float | None = 0.1,
) -> None:
    import numpy as np
    
    dataset_dir = Path(dataset_dir)
    feat_dir = dataset_dir / "features"
    
    split_map = json.loads((dataset_dir / "split.json").read_text(encoding="utf-8"))
    all_ids = sorted(split_map)
    if set(all_ids) != {f.stem for f in feat_dir.glob("*.npz")}:
        raise RuntimeError("the main cache is incomplete or has extra samples, check it first")
    
    n_samples = len(all_ids)
    print(f"samples: {n_samples}")
    
    pos_ids = []
    neg_ids = []
    
    for sid in all_ids:
        npz_path = feat_dir / f"{sid}.npz"
        try:
            with np.load(npz_path) as d:
                if int(d["label"]) == 1:
                    pos_ids.append(sid)
                elif int(d["label"]) == 0:
                    neg_ids.append(sid)
                else:
                    raise ValueError(f"non-binary label: {sid}")
        except Exception as exc:
            raise RuntimeError(f"invalid cache: {sid}") from exc
    
    print(f"fake: {len(pos_ids)}, real: {len(neg_ids)}")
    
    rng = random.Random(seed)
    rng.shuffle(pos_ids)
    rng.shuffle(neg_ids)
    
    kfold_dir = dataset_dir / "kfold"
    kfold_dir.mkdir(parents=True, exist_ok=True)
    
    for fold in range(k):
        pos_fold_size = len(pos_ids) // k
        pos_test_start = fold * pos_fold_size
        pos_test_end = (fold + 1) * pos_fold_size if fold < k - 1 else len(pos_ids)
        
        neg_fold_size = len(neg_ids) // k
        neg_test_start = fold * neg_fold_size
        neg_test_end = (fold + 1) * neg_fold_size if fold < k - 1 else len(neg_ids)
        
        test_ids = set(pos_ids[pos_test_start:pos_test_end] + neg_ids[neg_test_start:neg_test_end])
        
        train_val_pos = [sid for sid in pos_ids if sid not in test_ids]
        train_val_neg = [sid for sid in neg_ids if sid not in test_ids]
        
        if val_of_total is not None:
            val_pos_size = min(int(round(len(pos_ids) * val_of_total)),
                               len(train_val_pos))
            val_neg_size = min(int(round(len(neg_ids) * val_of_total)),
                               len(train_val_neg))
        else:
            val_pos_size = int(len(train_val_pos) * val_ratio)
            val_neg_size = int(len(train_val_neg) * val_ratio)
        
        val_ids = set(train_val_pos[:val_pos_size] + train_val_neg[:val_neg_size])
        train_ids = set(train_val_pos[val_pos_size:] + train_val_neg[val_neg_size:])
        
        split_map: Dict[str, str] = {}
        for sid in all_ids:
            if sid in test_ids:
                split_map[sid] = "test"
            elif sid in val_ids:
                split_map[sid] = "val"
            else:
                split_map[sid] = "train"
        
        split_path = kfold_dir / f"split_fold{fold}.json"
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump(split_map, f, indent=2, ensure_ascii=False)
        
        print(f"\nFold {fold}:")
        print(f"  Train: {len(train_ids)} ({len(train_ids)-len([s for s in train_ids if s in pos_ids])} real, {len([s for s in train_ids if s in pos_ids])} fake)")
        print(f"  Val:   {len(val_ids)} ({len(val_ids)-len([s for s in val_ids if s in pos_ids])} real, {len([s for s in val_ids if s in pos_ids])} fake)")
        print(f"  Test:  {len(test_ids)} ({len(test_ids)-len([s for s in test_ids if s in pos_ids])} real, {len([s for s in test_ids if s in pos_ids])} fake)")
        if n_samples:
            print(f"  ratio:  train {len(train_ids)/n_samples:.1%} | "
                  f"val {len(val_ids)/n_samples:.1%} | "
                  f"test {len(test_ids)/n_samples:.1%}")


def get_kfold_split_path(dataset_dir: str | Path, fold: int) -> Path:
    return Path(dataset_dir) / "kfold" / f"split_fold{fold}.json"


def run_kfold_experiment(
    config_path: str,
    k: int = 10,
    ablation: str | None = None,
    resume_fold: int = 0,
) -> None:
    import subprocess
    import sys
    
    config_path = Path(config_path)
    from train import load_config
    cfg = load_config(str(config_path))
    root = cfg.cache_dir(cfg.data.dataset) / "kfold"
    for fold in range(resume_fold, k):
        subprocess.run([sys.executable, "-m", "src.preprocess.run_preprocess",
                        "--dataset", cfg.data.dataset, "--config", str(config_path),
                        "--cache-out", str(root / f"cache_fold{fold}"),
                        "--split-override", str(root / f"split_fold{fold}.json")], check=True)
        print(f"\n{'='*60}")
        print(f"Running Fold {fold}/{k-1}")
        print(f"{'='*60}")
        
        cmd = [
            sys.executable, "main.py", "train",
            "--config", str(config_path),
        ]
        
        if ablation:
            cmd += ["--ablation", ablation]
        
        env = os.environ.copy()
        env["RACE_KFOLD_FOLD"] = str(fold)
        
        result = subprocess.run(cmd, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"Fold {fold} failed with exit code {result.returncode}")


def collect_kfold_results(
    dataset_name: str,
    k: int = 10,
    ablation: str | None = None,
    config_path: str | Path | None = None,
) -> Dict[str, dict]:
    import numpy as np

    tag = ablation or "full"

    ckpt_root, log_root = Path("checkpoints"), Path("logs")
    try:
        from train import load_config as _load_merged
        _p = Path(config_path) if config_path is not None else \
            Path("configs") / f"{dataset_name.lower()}.yaml"
        if _p.exists():
            _c = _load_merged(str(_p))
            ckpt_root = Path(_c.paths.ckpt_dir)
            log_root = Path(_c.paths.log_dir)
    except Exception:
        pass

    results: Dict[str, list] = {
        "f1": [],
        "acc": [],
        "loss": [],
    }
    
    for fold in range(k):
        ckpt_dir = ckpt_root / dataset_name / f"{tag}_fold{fold}"
        best_ckpt = ckpt_dir / "best.pt"
        
        if best_ckpt.exists():
            try:
                import torch
                ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
                if "best_metric" in ckpt:
                    results["f1"].append(ckpt["best_metric"])
            except Exception as e:
                print(f"[fold {fold}] cannot read the checkpoint, reading the log instead: {type(e).__name__}")
        
        log_path = log_root / dataset_name / f"{tag}_fold{fold}.log"
        if log_path.exists():
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if "[val]" in line and "Acc=" in line and ("mF1=" in line or "F1=" in line):
                        parts = line.split()
                        for part in parts:
                            if part.startswith("mF1=") or part.startswith("F1="):
                                f1_val = float(part.split("=")[1])
                                if len(results["f1"]) <= fold:
                                    results["f1"].append(f1_val)
                            elif part.startswith("Acc="):
                                acc_val = float(part.split("=")[1])
                                if len(results["acc"]) <= fold:
                                    results["acc"].append(acc_val)
                            elif part.startswith("loss="):
                                loss_val = float(part.split("=")[1])
                                if len(results["loss"]) <= fold:
                                    results["loss"].append(loss_val)
    
    summary = {}
    for key, values in results.items():
        if values:
            summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "all": values,
                "max": float(max(values)),
                "min": float(min(values)),
            }
    
    return summary


def run_kfold_test(
    dataset_name: str,
    k: int = 10,
    ablation: str | None = None,
    resume_fold: int = 0,
    config_path: str | Path | None = None,
) -> Dict[str, dict]:
    import numpy as np
    import torch
    import logging
    from pathlib import Path
    
    import sys
    if str(Path(__file__).resolve().parents[2]) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    
    from src.data.kfold_dataset import KFoldRaceDataset
    from src.data import build_dataloader
    from src.models.race_model import RACEModel, AblationConfig
    from src.utils.config import load_config as _load_config
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
    
    tag = ablation or "full"
    if config_path is None:
        config_path = Path("configs") / f"{dataset_name.lower()}.yaml"
    config_path = Path(config_path)

    from train import load_config as _load_merged

    def _to_plain(o):
        if isinstance(o, dict):
            return {k: _to_plain(v) for k, v in o.items()}
        if hasattr(o, "to_dict") and callable(getattr(o, "to_dict")):
            return _to_plain(o.to_dict())
        if hasattr(o, "__dict__") and not isinstance(o, (str, int, float, bool, type(None))):
            return {k: _to_plain(v) for k, v in vars(o).items() if not k.startswith("_")}
        return o

    cfg_dict = _to_plain(_load_merged(str(config_path)))
    
    cache_dir = Path(cfg_dict["paths"].get("cache_dir", "cache")) / dataset_name
    ckpt_root = Path(cfg_dict["paths"].get("ckpt_dir", "checkpoints")) / dataset_name
    d_clip = int(cfg_dict["dims"]["d"])
    d_l = int(cfg_dict["dims"]["d_l"])
    d_g = int(cfg_dict["dims"]["d_g"])
    d_c = int(cfg_dict["dims"]["d_c"])
    d_r = int(cfg_dict["dims"]["d_r"])
    gamma = float(cfg_dict["hparams"]["gamma"])
    delta = float(cfg_dict["hparams"]["delta"])
    batch_size = int(cfg_dict["train"]["batch_size"])
    num_workers = int(cfg_dict["train"]["num_workers"])
    
    from train import build_ablation
    ab_kwargs = build_ablation(_load_merged(str(config_path)), tag).__dict__.copy()
    
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    
    log_dir = Path(cfg_dict["paths"]["log_dir"]) / dataset_name
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"kfold_test_{tag}.log"
    
    logger = logging.getLogger(f"kfold_test_{dataset_name}_{tag}")
    logger.setLevel(logging.INFO)
    for h in logger.handlers[:]:
        logger.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    
    logger.info(f"k-fold test evaluation: dataset={dataset_name}, tag={tag}, device={device}")
    logger.info(f"config={config_path}")
    
    fold_results: Dict[str, list] = {
        "Acc": [], "F1": [], "F1_fake": [], "F1_real": [], "AUC": [],
        "Pre_fake": [], "Pre_real": [], "Rec_fake": [], "Rec_real": [],
    }
    
    evaluated_folds = []
    for fold in range(resume_fold, k):
        ckpt_path = ckpt_root / f"{tag}_fold{fold}" / "best.pt"
        if not ckpt_path.exists():
            logger.warning(f"[fold {fold}] checkpoint missing: {ckpt_path}, skipped")
            continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold}/{k-1}")
        logger.info(f"{'='*60}")
        
        try:
            test_set = KFoldRaceDataset(
                cache_dir=cache_dir, split="test", d_clip=d_clip,
                fold=fold, logger=logger,
            )
        except Exception as e:
            logger.warning(f"[fold {fold}] cannot load the test set: {e}, skipped")
            continue
        
        test_loader = build_dataloader(
            test_set, batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=(device.type == "cuda"),
        )
        
        try:
            model = RACEModel(
                d_clip=d_clip, d_l=d_l, d_g=d_g, d_c=d_c, d_r=d_r,
                gamma=gamma, delta=delta, dropout=0.0,
                ablation=AblationConfig(**ab_kwargs),
            ).to(device)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"], strict=True)
            model.eval()
        except Exception as e:
            logger.warning(f"[fold {fold}] cannot load the model: {e}, skipped")
            continue
        
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                out = model(batch)
                all_logits.append(out["logit"].cpu())
                all_labels.append(batch["label"].cpu())
        
        logits = torch.cat(all_logits).numpy()
        labels = torch.cat(all_labels).numpy()
        probs = 1 / (1 + np.exp(-logits))
        preds = (logits > 0).astype(int)
        
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        f1_r = f1_score(labels, preds, pos_label=1, zero_division=0)
        f1_n = f1_score(labels, preds, pos_label=0, zero_division=0)
        pre_r = precision_score(labels, preds, pos_label=1, zero_division=0)
        pre_n = precision_score(labels, preds, pos_label=0, zero_division=0)
        rec_r = recall_score(labels, preds, pos_label=1, zero_division=0)
        rec_n = recall_score(labels, preds, pos_label=0, zero_division=0)
        try:
            auc = roc_auc_score(labels, probs)
        except ValueError:
            auc = float("nan")
        
        evaluated_folds.append(fold)
        fold_results["Acc"].append(acc)
        fold_results["F1"].append(f1)
        fold_results["F1_fake"].append(f1_r)
        fold_results["F1_real"].append(f1_n)
        fold_results["AUC"].append(auc)
        fold_results["Pre_fake"].append(pre_r)
        fold_results["Pre_real"].append(pre_n)
        fold_results["Rec_fake"].append(rec_r)
        fold_results["Rec_real"].append(rec_n)
        
        logger.info(
            f"[fold {fold}] Acc={acc:.4f} F1={f1:.4f} "
            f"F1_fake={f1_r:.4f} F1_real={f1_n:.4f} AUC={auc:.4f} "
            f"Pre_fake={pre_r:.4f} Pre_real={pre_n:.4f} "
            f"Rec_fake={rec_r:.4f} Rec_real={rec_n:.4f}"
        )
    
    logger.info(f"\n{'='*60}")
    logger.info(f"k-fold test summary, {len(fold_results['F1'])} folds")
    logger.info(f"{'='*60}")
    
    summary = {}
    for metric, values in fold_results.items():
        if values:
            mean = float(np.mean(values))
            std = float(np.std(values))
            summary[metric] = {
                "mean": mean, "std": std,
                "all": values,
                "max": float(max(values)),
                "min": float(min(values)),
            }
            logger.info(
                f"{metric}: {mean*100:.2f}% ± {std*100:.2f}%  "
                f"(range: {min(values)*100:.2f}% ~ {max(values)*100:.2f}%)"
            )
            logger.info(f"  per fold: {[f'{v*100:.2f}%' for v in values]}")
    
    logger.info(f"\nlog saved: {log_path}")
    
    import json
    result_json = {
        "dataset": dataset_name,
        "tag": tag,
        "k": k,
        "n_folds_evaluated": len(fold_results["F1"]),
        "fold_ids": [f"fold{i}" for i in evaluated_folds],
        "metrics": {k: {"mean": v["mean"], "std": v["std"], "all": v["all"]}
                     for k, v in summary.items()},
    }
    json_path = log_dir / f"kfold_test_{tag}_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)
    logger.info(f"summary JSON saved: {json_path}")
    
    return summary

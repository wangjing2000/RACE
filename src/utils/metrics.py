from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

def binary_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    logits = np.asarray(logits).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(int)
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (logits > 0).astype(int)

    def _p(pred_pos: int) -> float:
        return float(precision_score(labels, preds, pos_label=pred_pos, zero_division=0))

    def _r(pred_pos: int) -> float:
        return float(recall_score(labels, preds, pos_label=pred_pos, zero_division=0))

    def _f(pred_pos: int) -> float:
        return float(f1_score(labels, preds, pos_label=pred_pos, zero_division=0))

    try:
        auc = float(roc_auc_score(labels, probs))
    except ValueError:
        auc = float("nan")

    return {
        "acc": float(accuracy_score(labels, preds)),
        "fake_pre": _p(1), "fake_rec": _r(1), "fake_f1": _f(1),
        "real_pre": _p(0), "real_rec": _r(0), "real_f1": _f(0),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "auc": auc,
        "_preds": preds,
        "_labels": labels,
        "_probs": probs,
    }

def confusion(labels: np.ndarray, preds: np.ndarray) -> np.ndarray:
    return confusion_matrix(labels, preds, labels=[0, 1])

TABLE_COLUMNS = [
    ("Acc", "acc"),
    ("Fake Pre", "fake_pre"),
    ("Fake Rec", "fake_rec"),
    ("Fake F1", "fake_f1"),
    ("Real Pre", "real_pre"),
    ("Real Rec", "real_rec"),
    ("Real F1", "real_f1"),
]

def format_table_row(name: str, m: Dict[str, float], decimals: int = 4) -> str:
    cells = [name] + [f"{m[key]:.{decimals}f}" for _, key in TABLE_COLUMNS]
    cells.append(f"{m['macro_f1']:.{decimals}f}")
    return "| " + " | ".join(cells) + " |"

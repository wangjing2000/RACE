from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

def _to_keyed(value, prefix: str = "p") -> Dict[str, float]:
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items()}
    if isinstance(value, (int, float)):
        return {f"{prefix}1": float(value)}
    if isinstance(value, list):
        return {f"{prefix}{i + 1}": float(v) for i, v in enumerate(value)}
    raise ValueError(f"cannot parse scores: {type(value)}")

def load_scores(path: Path) -> Dict[str, Dict[str, float]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"score file not found: {path}")

    if path.suffix.lower() == ".csv":
        rows: Dict[str, Dict[str, float]] = {}
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            has_fold = "fold" in (reader.fieldnames or [])
            for i, row in enumerate(reader):
                model_rows = rows.setdefault(row["model"], {})
                fold = row["fold"] if has_fold else f"p{len(model_rows) + 1}"
                if str(fold) in model_rows:
                    raise ValueError(f"duplicate fold: {row['model']} {fold}")
                model_rows[str(fold)] = float(row["acc"])
        return rows

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("score JSON must map a model to a list of accuracies or to fold ids")
    return {k: _to_keyed(v) for k, v in raw.items()}

def load_race_from_kfold(summary_path: Path) -> Dict[str, float]:
    raw = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    metrics = raw.get("metrics", raw)
    acc = metrics.get("Acc") or metrics.get("acc")
    if isinstance(acc, dict) and "all" in acc:
        vals = [float(v) for v in acc["all"]]
    elif isinstance(acc, list):
        vals = [float(v) for v in acc]
    else:
        raise ValueError(f"cannot parse per-fold accuracy from {summary_path}")
    ids = raw.get("fold_ids")
    if ids is None or len(ids) != len(vals) or len(set(ids)) != len(ids):
        raise ValueError("the k-fold summary has no reliable fold_ids, re-run with the fixed version")
    return dict(zip(ids, vals))

def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()

def align_folds(ref: Dict[str, float], base: Dict[str, float],
                allow_partial: bool = False) -> Tuple[List[str], List[str]]:
    ref_keys, base_keys = list(ref), list(base)
    common = [k for k in ref_keys if k in base]
    missing = [k for k in ref_keys if k not in base]
    extra = [k for k in base_keys if k not in ref]

    if not common:
        raise ValueError(
            f"the two models share no fold id, ref={ref_keys[:5]} "
            f"base={base_keys[:5]}, make both sides use the same fold ids."
        )
    if not allow_partial and (missing or extra or len(common) != 10):
        raise ValueError(
            f"fold ids not aligned: the baseline is missing {missing[:10]}, "
            f"extra {extra[:10]}. The paired test needs the same ten partitions; "
            f"add --allow-partial for a partial comparison."
        )
    return common, [f"unaligned folds: missing={missing[:10]} extra={extra[:10]}"] \
        if (missing or extra) else []

def paired_test(ref: Dict[str, float], base: Dict[str, float],
                folds: List[str]) -> Dict[str, float]:
    r = np.array([ref[k] for k in folds], dtype=float)
    b = np.array([base[k] for k in folds], dtype=float)
    n = len(folds)
    if n < 2:
        raise ValueError("fewer than 2 paired samples, the t-test is undefined")
    if not np.isfinite(r).all() or not np.isfinite(b).all() or ((r < 0) | (r > 1) | (b < 0) | (b > 1)).any():
        raise ValueError("accuracy must be finite and within 0 to 1")
    diff = r - b

    t_stat, p_val = stats.ttest_rel(r, b)
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1))
    se = sd_d / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    d_z = mean_d / sd_d if sd_d > 0 else float("nan")

    return {
        "n": n,
        "folds": folds,
        "delta": mean_d,
        "ci_low": mean_d - t_crit * se,
        "ci_high": mean_d + t_crit * se,
        "t": float(t_stat),
        "p": float(p_val),
        "dz": float(d_z),
    }

def parse_args():
    p = argparse.ArgumentParser(description="paired t-test and significance analysis")
    p.add_argument("--scores", default=None,
                   help="score file, JSON mapping a model to accuracies or fold ids, or CSV with model,acc[,fold]")
    p.add_argument("--ref", default="RACE", help="reference model, default RACE")
    p.add_argument("--baseline", nargs="*", default=None,
                   help="baselines as name:score_file, repeatable")
    p.add_argument("--kfold_summary", default=None,
                   help="per-fold accuracy of RACE, from the summary.json written by run_kfold.py test")
    p.add_argument("--dataset", default=None, help="dataset name, used for labels and default paths")
    p.add_argument("--allow_partial", action="store_true",
                   help="test on the shared folds when ids differ, raises by default")
    p.add_argument("--out", default=None, help="output Markdown path")
    return p.parse_args()

def main():
    args = parse_args()

    scores: Dict[str, Dict[str, float]] = {}
    if args.scores:
        scores.update(load_scores(Path(args.scores)))
    if args.kfold_summary:
        scores[args.ref] = load_race_from_kfold(Path(args.kfold_summary))
    elif args.dataset and args.ref not in scores:
        default_summary = Path("logs") / args.dataset / "kfold_test_full_summary.json"
        if default_summary.exists():
            scores[args.ref] = load_race_from_kfold(default_summary)

    for item in (args.baseline or []):
        if ":" not in item:
            raise ValueError(f"--baseline expects name:score_file, got {item}")
        name, path = item.split(":", 1)
        sub = load_scores(Path(path))
        if name in sub:
            scores[name] = sub[name]
        elif len(sub) == 1:
            scores[name] = next(iter(sub.values()))
        else:
            raise ValueError(f"{path} contains several models, cannot pick {name}")

    if args.ref not in scores:
        raise SystemExit(
            f"missing per-fold scores for reference {args.ref}. "
            "Pass --scores or --kfold_summary."
        )

    ref = scores[args.ref]
    baselines = [m for m in scores if m != args.ref]
    if not baselines:
        raise SystemExit("no baseline to compare against, pass --baseline or --scores.")

    rows: List[Tuple[str, Dict[str, float]]] = []
    for name in baselines:
        folds, warns = align_folds(ref, scores[name], args.allow_partial)
        for w in warns:
            print(f"[warn] {name}: {w}")
        rows.append((name, paired_test(ref, scores[name], folds)))

    p_adj = holm_adjust([r["p"] for _, r in rows])

    ds = args.dataset or "Dataset"
    lines = [
        "| Dataset | Baseline | n (folds) | Δ Acc (95% CI) | p | p_adj (Holm) | d_z |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (name, s), pa in zip(rows, p_adj):
        lines.append(
            f"| {ds} | {name} | {s['n']} | {s['delta']:.4f} "
            f"[{s['ci_low']:.4f}, {s['ci_high']:.4f}] | "
            f"{s['p']:.4f} | {pa:.4g} | {s['dz']:.2f} |"
        )

    md = "\n".join(lines)
    print(f"\npaired t-test, two-sided, aligned by fold, Holm corrected")
    print(f"reference: {args.ref}   folds: {rows[0][1]['n']}")
    print(md)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md + "\n", encoding="utf-8")
        print(f"\nsaved -> {out}")

if __name__ == "__main__":
    main()

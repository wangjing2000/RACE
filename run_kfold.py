from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.kfold import (
    collect_kfold_results,
    generate_kfold_split,
    run_kfold_experiment,
    run_kfold_test,
)

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description="K-fold Cross Validation for RACE")
    p.add_argument("--dataset", required=True,
                   help="dataset name defined under datasets in config.yaml, e.g. Weibo")
    p.add_argument("--action", required=True,
                   choices=["generate", "run", "collect", "test"])
    p.add_argument("--config", default=None,
                   help="dataset config, default configs/<dataset>.yaml")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--ablation", default=None,
                   choices=["full", "wo_conflict", "wo_relevance", "wo_region",
                            "wo_gate", "wo_align", "wo_global_text",
                            "global_text_only", "wo_ocr"])
    p.add_argument("--resume_fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--val_of_total", type=float, default=0.1,
                   help="validation fraction of all samples, default 0.1, kept near 8:1:1 together with a 1/k test split")
    return p.parse_args()


def main():
    args = parse_args()

    config_path = Path(args.config) if args.config else \
        ROOT / "configs" / f"{args.dataset.lower()}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    from train import load_config

    cfg = load_config(str(config_path))
    dataset_dir = Path(cfg.paths.cache_dir) / args.dataset
    tag = args.ablation or "full"

    if args.action == "generate":
        generate_kfold_split(dataset_dir=dataset_dir, k=args.k,
                             seed=args.seed,
                             val_of_total=args.val_of_total)

    elif args.action == "run":
        run_kfold_experiment(
            config_path=str(config_path), k=args.k,
            ablation=None if tag == "full" else tag,
            resume_fold=args.resume_fold,
        )

    elif args.action == "test":
        print(f"\n{'=' * 60}")
        print(f"  k-fold test evaluation: {args.dataset} ({tag})")
        print(f"{'=' * 60}\n")
        summary = run_kfold_test(
            dataset_name=args.dataset, k=args.k,
            ablation=None if tag == "full" else tag,
            resume_fold=args.resume_fold,
            config_path=config_path,
        )
        print("\n=== test-set summary ===")
        for metric, stats in summary.items():
            print(f"{metric:>10}: {stats['mean'] * 100:>6.2f}% ± {stats['std'] * 100:.2f}%  "
                  f"[{min(stats['all']) * 100:.2f}% ~ {max(stats['all']) * 100:.2f}%]")

    elif args.action == "collect":
        results = collect_kfold_results(
            dataset_name=args.dataset, k=args.k,
            ablation=None if tag == "full" else tag,
            config_path=config_path,
        )
        print("\n=== validation summary, read from the training logs ===")
        for metric, stats in results.items():
            print(f"{metric:>10}: {stats['mean'] * 100:>6.2f}% ± {stats['std'] * 100:.2f}%")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import sys

ABLATION_CHOICES = [
    "full",
    "wo_conflict",
    "wo_relevance",
    "wo_region",
    "wo_gate",
    "wo_align",
    "wo_global_text",
    "global_text_only",
    "wo_ocr",
]

def _add_common(p: argparse.ArgumentParser, default_cfg: str | None = None):
    p.add_argument("--config", required=default_cfg is None,
                   default=default_cfg,
                   help="path to a yaml config, e.g. configs/weibo.yaml")

def _add_ablation(p: argparse.ArgumentParser):
    p.add_argument("--ablation", default=None, choices=ABLATION_CHOICES)

def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="main.py",
        description="RACE: Relevance-Guided Cross-modal Conflict Evidence Learning",
    )
    sub = root.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("preprocess", help="offline multi-granularity feature extraction, builds the cache")
    pp.add_argument("--dataset", required=True)
    pp.add_argument("--config", default="config.yaml")
    pp.add_argument("--force-split", action="store_true")
    pp.add_argument("--limit", type=int, default=None)
    pp.add_argument("--tfidf-from", default=None,
                    help="reuse the source-domain TF-IDF for transfer runs")
    pp.add_argument("--allow-stale-cache", action="store_true")
    pp.add_argument("--cache-out", default=None)

    tr = sub.add_parser("train", help="train the model")
    _add_common(tr)
    _add_ablation(tr)
    tr.add_argument("--resume", default=None, help="checkpoint to resume from")

    ev = sub.add_parser("evaluate", help="evaluate on the test or validation split")
    _add_common(ev)
    _add_ablation(ev)
    ev.add_argument("--ckpt", default=None)
    ev.add_argument("--split", default="test", choices=["val", "test"])
    ev.add_argument("--all_ablations", action="store_true", help="evaluate all ablations and write a comparison table")
    ev.add_argument("--out_dir", default=None)

    ts = sub.add_parser("tsne", help="t-SNE plot of the fused representation")
    _add_common(ts)
    _add_ablation(ts)
    ts.add_argument("--ckpt", default=None)
    ts.add_argument("--split", default="test", choices=["train", "val", "test"])
    ts.add_argument("--all_ablations", action="store_true")
    ts.add_argument("--n_samples", type=int, default=2000)
    ts.add_argument("--out", default=None)

    hm = sub.add_parser("heatmap", help="heatmap of local evidence")
    _add_common(hm)
    _add_ablation(hm)
    hm.add_argument("--ckpt", default=None)
    hm.add_argument("--split", default="test", choices=["train", "val", "test"])
    hm.add_argument("--sample_idx", type=int, default=0)
    hm.add_argument("--out", default=None)

    ga = sub.add_parser("gate", help="distribution of the fusion gate")
    _add_common(ga)
    ga.add_argument("--ckpt", default=None)
    ga.add_argument("--split", default="test", choices=["train", "val", "test"])
    ga.add_argument("--out", default=None)

    se = sub.add_parser("sensitivity", help="hyperparameter sensitivity")
    _add_common(se)
    se.add_argument("--param", required=True, choices=["delta", "lambda_real", "beta"])
    se.add_argument("--values", nargs="*", type=float, default=None)
    se.add_argument("--resume", action="store_true")

    rl = sub.add_parser("relevance", help="relevance score analysis")
    _add_common(rl)
    rl.add_argument("--split", default="test", choices=["train", "val", "test"])
    rl.add_argument("--ckpt", default=None)
    rl.add_argument("--n_pairs", type=int, default=1000)
    rl.add_argument("--seed", type=int, default=66)
    rl.add_argument("--device", default=None)
    rl.add_argument("--out", default=None)

    ct = sub.add_parser("conflict_types", help="fake pattern distribution LAC/GTM/TOF")
    ct.add_argument("--dataset", nargs="*", default=None)
    ct.add_argument("--all", action="store_true")
    ct.add_argument("--heuristic", action="store_true")
    ct.add_argument("--exclude-fallback", action="store_true")
    ct.add_argument("--config", default=None)
    ct.add_argument("--out", default=None)

    fb = sub.add_parser("fallback", help="natural fallback rates")
    fb.add_argument("--dataset", nargs="*", default=["Weibo", "Twitter"])
    fb.add_argument("--split", default="test", choices=["val", "test"])
    fb.add_argument("--ckpt", default=None)
    fb.add_argument("--config", default=None)

    pb = sub.add_parser("perturbation", help="robustness to NER/OCR extraction errors")
    pb.add_argument("--config", nargs="*", default=None)
    pb.add_argument("--dataset", nargs="*", default=None)
    pb.add_argument("--split", default="test", choices=["val", "test"])
    pb.add_argument("--rates", nargs="*", type=float, default=None)
    pb.add_argument("--seeds", nargs="*", type=int, default=None)
    pb.add_argument("--ckpt", default=None)
    pb.add_argument("--mode", default="full", choices=["full", "cached"],
                    help="full re-runs NER and TF-IDF, cached deletes cached features")
    pb.add_argument("--min_keep", type=int, default=0)
    pb.add_argument("--limit", type=int, default=None)
    pb.add_argument("--out", default=None)

    ef = sub.add_parser("efficiency", help="parameters, FLOPs, throughput and memory")
    _add_common(ef)
    ef.add_argument("--estimate_only", action="store_true")
    ef.add_argument("--sample_stats", action="store_true")

    tf = sub.add_parser("transfer", help="cross-dataset transfer evaluation")
    tf.add_argument("--ckpt", required=True, help="source checkpoint, e.g. best.pt")
    tf.add_argument("--test_cache", required=True, help="target cache directory")
    _add_common(tf)
    tf.add_argument("--split", default="test")
    tf.add_argument("--batch_size", type=int, default=None)
    tf.add_argument("--out", default=None)

    st = sub.add_parser("significance", help="paired t-test and significance")
    st.add_argument("--scores", default=None, help="score file in JSON or CSV")
    st.add_argument("--ref", default="RACE")
    st.add_argument("--baseline", nargs="*", default=None, help="name:score_file")
    st.add_argument("--kfold_summary", default=None)
    st.add_argument("--dataset", default=None)
    st.add_argument("--allow_partial", action="store_true")
    st.add_argument("--out", default=None)

    vf = sub.add_parser("verify", help="cache consistency check on labels, dims, split and fingerprint")
    vf.add_argument("--dataset", required=True)
    vf.add_argument("--config", default=None)
    vf.add_argument("--limit", type=int, default=None)

    return root

def _passthrough(module: str, argv: list[str]):
    import importlib

    mod = importlib.import_module(module)
    sys.argv = [f"{module}.py"] + argv
    mod.main()

def main():
    args = build_parser().parse_args()

    if args.cmd == "preprocess":
        argv = ["--dataset", args.dataset, "--config", args.config]
        if args.force_split:
            argv += ["--force-split"]
        if args.limit:
            argv += ["--limit", str(args.limit)]
        if args.tfidf_from:
            argv += ["--tfidf-from", args.tfidf_from]
        if args.allow_stale_cache:
            argv += ["--allow-stale-cache"]
        if args.cache_out:
            argv += ["--cache-out", args.cache_out]
        _passthrough("src.preprocess.run_preprocess", argv)

    elif args.cmd == "train":
        argv = ["--config", args.config]
        if args.resume:
            argv += ["--resume", args.resume]
        if args.ablation:
            argv += ["--ablation", args.ablation]
        _passthrough("train", argv)

    elif args.cmd == "evaluate":
        argv = ["--config", args.config, "--split", args.split]
        for flag, val in [("--ckpt", args.ckpt), ("--ablation", args.ablation),
                          ("--out_dir", args.out_dir)]:
            if val:
                argv += [flag, str(val)]
        if args.all_ablations:
            argv += ["--all_ablations"]
        _passthrough("evaluate", argv)

    elif args.cmd in ("tsne", "heatmap", "gate"):
        argv = [args.cmd, "--config", args.config, "--split", args.split]
        for flag in ("ckpt", "ablation", "out"):
            val = getattr(args, flag, None)
            if val:
                argv += [f"--{flag}", str(val)]
        if getattr(args, "all_ablations", False):
            argv += ["--all_ablations"]
        if getattr(args, "n_samples", None):
            argv += ["--n_samples", str(args.n_samples)]
        if getattr(args, "sample_idx", None) is not None:
            argv += ["--sample_idx", str(args.sample_idx)]
        _passthrough("visualize", argv)

    elif args.cmd == "sensitivity":
        argv = ["--config", args.config, "--param", args.param]
        if args.values:
            argv += ["--values"] + [str(v) for v in args.values]
        if args.resume:
            argv += ["--resume"]
        _passthrough("sensitivity_analysis", argv)

    elif args.cmd == "relevance":
        argv = ["--config", args.config, "--split", args.split,
                "--n_pairs", str(args.n_pairs), "--seed", str(args.seed)]
        for flag, val in [("--ckpt", args.ckpt), ("--device", args.device),
                          ("--out", args.out)]:
            if val:
                argv += [flag, str(val)]
        _passthrough("analyze_relevance", argv)

    elif args.cmd == "conflict_types":
        argv = []
        if args.dataset:
            argv += ["--dataset"] + args.dataset
        if args.all:
            argv += ["--all"]
        if args.heuristic:
            argv += ["--heuristic"]
        if args.exclude_fallback:
            argv += ["--exclude-fallback"]
        for flag, val in [("--config", args.config), ("--out", args.out)]:
            if val:
                argv += [flag, str(val)]
        _passthrough("analyze_conflict_types", argv)

    elif args.cmd == "fallback":
        argv = ["--dataset"] + args.dataset + ["--split", args.split]
        for flag, val in [("--ckpt", args.ckpt), ("--config", args.config)]:
            if val:
                argv += [flag, str(val)]
        _passthrough("compute_fallback_stats", argv)

    elif args.cmd == "perturbation":
        argv = ["--split", args.split]
        if args.config:
            argv += ["--config"] + args.config
        if args.dataset:
            argv += ["--dataset"] + args.dataset
        if args.rates:
            argv += ["--rates"] + [str(r) for r in args.rates]
        if args.seeds:
            argv += ["--seeds"] + [str(s) for s in args.seeds]
        argv += ["--mode", args.mode, "--min_keep", str(args.min_keep)]
        if args.limit:
            argv += ["--limit", str(args.limit)]
        for flag, val in [("--ckpt", args.ckpt), ("--out", args.out)]:
            if val:
                argv += [flag, str(val)]
        _passthrough("perturbation_analysis", argv)

    elif args.cmd == "efficiency":
        argv = ["--config", args.config]
        if args.estimate_only:
            argv += ["--estimate_only"]
        if args.sample_stats:
            argv += ["--sample_stats"]
        _passthrough("compute_efficiency", argv)

    elif args.cmd == "transfer":
        argv = ["--ckpt", args.ckpt, "--test_cache", args.test_cache,
                "--config", args.config, "--split", args.split]
        for flag, val in [("--batch_size", args.batch_size), ("--out", args.out)]:
            if val:
                argv += [flag, str(val)]
        _passthrough("test_new_dataset", argv)

    elif args.cmd == "significance":
        argv = ["--ref", args.ref]
        if args.scores:
            argv += ["--scores", args.scores]
        if args.baseline:
            argv += ["--baseline"] + args.baseline
        for flag, val in [("--kfold_summary", args.kfold_summary),
                          ("--dataset", args.dataset), ("--out", args.out)]:
            if val:
                argv += [flag, str(val)]
        if args.allow_partial:
            argv += ["--allow_partial"]
        _passthrough("statistical_test", argv)

    elif args.cmd == "verify":
        argv = ["--dataset", args.dataset]
        if args.config:
            argv += ["--config", args.config]
        if args.limit:
            argv += ["--limit", str(args.limit)]
        _passthrough("verify_cache", argv)

if __name__ == "__main__":
    main()

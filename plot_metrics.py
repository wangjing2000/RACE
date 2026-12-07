from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap, to_rgb

rcParams["font.family"] = "Calibri"
rcParams["font.sans-serif"] = ["Calibri"]
rcParams["axes.unicode_minus"] = False

METRIC_KEYS = {
    "Acc": "Acc",
    "Fake-F1": "F1_fake",
    "Real-F1": "F1_real",
}

MAIN_COLORS = {
    "Acc": "#d3b3d9",
    "Fake-F1": "#a2c986",
    "Real-F1": "#a1d8e8",
}

def lighten_color(hex_color: str, factor: float):
    rgb = np.array(to_rgb(hex_color))
    white = np.array([1.0, 1.0, 1.0])
    return tuple(rgb * (1 - factor) + white * factor)

def make_light_colormap(hex_color: str, n_shades: int = 3):
    shades = []
    for i in range(n_shades):
        factor = 0.7 - i * 0.2
        shades.append(lighten_color(hex_color, factor))
    shades.reverse()
    return LinearSegmentedColormap.from_list(
        "light_" + hex_color.lstrip("#"), shades, N=100)

def poly_fit(x: np.ndarray, y: np.ndarray, degree: int = 2):
    deg = min(degree, max(len(x) - 1, 1))
    coeffs = np.polyfit(x, y, deg)
    poly = np.poly1d(coeffs)
    x_smooth = np.linspace(x.min(), x.max(), 200)
    return x_smooth, poly(x_smooth)

def parse_args():
    p = argparse.ArgumentParser(description="per-fold metric curves")
    p.add_argument("--json", required=True, help="kfold_test_*_summary.json")
    p.add_argument("--out", default=None, help="output PNG, default outputs/kfold_metrics.png")
    p.add_argument("--degree", type=int, default=2, help="polynomial degree of the fitted curve, 0 draws lines only")
    return p.parse_args()

def main():
    args = parse_args()
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))

    k = int(data.get("k", 10))
    folds = np.arange(1, k + 1)
    metrics = data["metrics"]

    available = {name: key for name, key in METRIC_KEYS.items()
                 if key in metrics and len(metrics[key]["all"]) >= 2}
    if not available:
        raise SystemExit(f"{args.json} has no plottable metric, needs Acc, F1_fake and F1_real")

    fig, ax = plt.subplots(figsize=(11, 7))

    all_y = [v for key in available.values() for v in metrics[key]["all"]]
    y_min, y_max = min(all_y) - 0.015, max(all_y) + 0.015

    for name, key in available.items():
        values = np.array(metrics[key]["all"], dtype=float)
        x = np.arange(1, len(values) + 1)
        color = MAIN_COLORS.get(name, "#888888")
        std = values.std()

        if args.degree > 0 and len(values) >= 3:
            x_line, y_line = poly_fit(x, values, args.degree)
        else:
            x_line, y_line = x, values

        ax.fill_between(x_line, y_line - 1.96 * std, y_line + 1.96 * std,
                        alpha=0.25, color=lighten_color(color, 0.6))
        ax.fill_between(x_line, y_line - std, y_line + std,
                        alpha=0.35, color=lighten_color(color, 0.4))
        ax.plot(x_line, y_line, color=color, linewidth=2.5, label=name)
        ax.scatter(x, values, color=color, s=60, zorder=5,
                   edgecolors="white", linewidths=1.2)

    ax.set_xlabel("Fold", fontsize=14)
    ax.set_ylabel("Score", fontsize=14)
    ax.set_title(f"{data.get('dataset', '')} — {k}-fold "
                 f"({data.get('tag', 'full')})", fontsize=16)
    ax.set_xticks(folds)
    ax.set_ylim(y_min, y_max)
    ax.tick_params(axis="both", labelsize=12)

    legend = ax.legend(fontsize=13, loc="best", framealpha=0.9)
    for text in legend.get_texts():
        text.set_fontfamily("Calibri")

    ax.grid(True, alpha=0.25, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = Path(args.out) if args.out else Path("outputs") / "kfold_metrics.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    print(f"figure saved -> {out}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Line graph of Iris classification accuracy versus replacement percentage.

Reads a summary CSV written by test_classification_improved.py (columns pct,
baseline_mean, baseline_std, projection_mean, projection_std). By default it
uses the most recent summary in outputs/classification/.

Usage (from the repository root):
    python experiments/plot_classification_results.py
    python experiments/plot_classification_results.py --input outputs/classification/<file>_summary.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "outputs" / "classification"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, help="summary CSV from test_classification_improved.py")
    ap.add_argument("--output", type=Path, help="output PNG path (a PDF is written alongside)")
    args = ap.parse_args()

    path = args.input
    if path is None:
        candidates = sorted(OUTDIR.glob("*_summary.csv"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise SystemExit("No summary found. Run experiments/test_classification_improved.py first.")
        path = candidates[-1]
    s = pd.read_csv(path).sort_values("pct")
    pct = s["pct"].to_numpy()
    proj_mean, proj_std = s["projection_mean"].to_numpy(), s["projection_std"].fillna(0).to_numpy()
    base_mean = float(s["baseline_mean"].iloc[0])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    baseline_color, projection_color = "#2C3E50", "#6C5CE7"
    ax.plot([pct.min(), pct.max()], [base_mean, base_mean], color=baseline_color, linestyle="--",
            linewidth=1, label="Baseline", zorder=3)
    ax.plot(pct, proj_mean, color=projection_color, linewidth=1.5, label="Projection",
            zorder=4, marker="o", markersize=4, clip_on=False)
    ax.fill_between(pct, proj_mean - proj_std, proj_mean + proj_std, alpha=0.08,
                    color=projection_color, zorder=2, clip_on=False)

    ax.set_xlim(pct.min(), pct.max())
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("Replacement Percentage (%)", fontsize=12, labelpad=10)
    ax.set_ylabel("Classification Accuracy", fontsize=12, labelpad=10)
    ax.legend(loc="lower left", framealpha=0.95, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=10)
    ax.set_xticks(pct if len(pct) <= 11 else np.arange(0, 101, 10))
    ax.grid(True, alpha=0.3, linewidth=0.5)
    plt.tight_layout()

    out = args.output or path.with_name(path.name.replace("_summary.csv", "_line_graph.png"))
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"Saved {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()

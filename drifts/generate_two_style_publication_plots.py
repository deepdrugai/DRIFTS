#!/usr/bin/env python3
"""Create publication plots from the frozen DRIFTS-v2 analysis outputs.

This script is visualization-only.  It reads finalized CSV files under the
analysis directory and never imports or calls an experimental implementation.
The source method key remains ``DRIFTS-v2`` for data lookup, while every
user-facing label generated here is ``Drift``.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


SOURCE_METHOD = "DRIFTS-v2"
DISPLAY = {SOURCE_METHOD: "Drift"}
DISPLAY.update({
    "Mean+PCA5": "Mean PCA", "KNN+PCA5": "KNN PCA", "MICE+PCA5": "MICE PCA", "EM+PCA5": "EM PCA",
    "Mean+KPCA5": "Mean KPCA", "KNN+KPCA5": "KNN KPCA", "MICE+KPCA5": "MICE KPCA", "EM+KPCA5": "EM KPCA",
    "Mean+UMAP5 (tuned)": "Mean UMAP", "KNN+UMAP5 (tuned)": "KNN UMAP", "MICE+UMAP5 (tuned)": "MICE UMAP", "EM+UMAP5 (tuned)": "EM UMAP",
    "Full PCA5": "Full PCA", "Full KPCA5": "Full KPCA", "Full UMAP5 (tuned)": "Full UMAP",
})
RATES = [0.10, 0.20, 0.30, 0.40, 0.50]
RATE_PCT = [10, 20, 30, 40, 50]
SEEDS = list(range(10))

PCA = ["Mean+PCA5", "KNN+PCA5", "MICE+PCA5", "EM+PCA5"]
UMAP = ["Mean+UMAP5 (tuned)", "KNN+UMAP5 (tuned)", "MICE+UMAP5 (tuned)", "EM+UMAP5 (tuned)"]
KPCA = ["Mean+KPCA5", "KNN+KPCA5", "MICE+KPCA5", "EM+KPCA5"]
INCOMPLETE = PCA + KPCA + UMAP
COMPLETE = ["Full PCA5", "Full KPCA5", "Full UMAP5 (tuned)"]
ALL_METHODS = COMPLETE + INCOMPLETE + [SOURCE_METHOD]

STYLE = {
    SOURCE_METHOD: {"color": "#b2182b", "marker": "*", "linestyle": "-", "linewidth": 2.8},
    "KNN+PCA5": {"color": "#2166ac", "marker": "o", "linestyle": "-", "linewidth": 2.0},
    "KNN+UMAP5 (tuned)": {"color": "#1b7837", "marker": "D", "linestyle": "-", "linewidth": 2.0},
    "Full PCA5": {"color": "#303030", "marker": "s", "linestyle": "--", "linewidth": 1.8},
    "Mean+PCA5": {"color": "#762a83", "marker": "o", "linestyle": "-", "linewidth": 1.7},
    "MICE+PCA5": {"color": "#008837", "marker": "o", "linestyle": "-", "linewidth": 1.7},
    "EM+PCA5": {"color": "#8c510a", "marker": "o", "linestyle": "-", "linewidth": 1.7},
    "Mean+UMAP5 (tuned)": {"color": "#e66101", "marker": "D", "linestyle": "-", "linewidth": 1.7},
    "MICE+UMAP5 (tuned)": {"color": "#5e3c99", "marker": "D", "linestyle": "-", "linewidth": 1.7},
    "EM+UMAP5 (tuned)": {"color": "#a6611a", "marker": "D", "linestyle": "-", "linewidth": 1.7},
    "Mean+KPCA5": {"color": "#006d2c", "marker": "^", "linestyle": "-", "linewidth": 1.7},
    "KNN+KPCA5": {"color": "#0571b0", "marker": "^", "linestyle": "-", "linewidth": 1.7},
    "MICE+KPCA5": {"color": "#a50f15", "marker": "^", "linestyle": "-", "linewidth": 1.7},
    "EM+KPCA5": {"color": "#4d4d4d", "marker": "^", "linestyle": "-", "linewidth": 1.7},
    "Full KPCA5": {"color": "#7f3b08", "marker": "s", "linestyle": ":", "linewidth": 1.8},
    "Full UMAP5 (tuned)": {"color": "#08519c", "marker": "s", "linestyle": "-.", "linewidth": 1.8},
}

METRIC_INFO = {
    "pcc_incomplete": ("Pairwise distance PCC", "pcc_incomplete_mean", "pcc_incomplete_sd"),
    "trustworthiness_incomplete": ("Trustworthiness (k=10)", "trustworthiness_incomplete_mean", "trustworthiness_incomplete_sd"),
    "continuity_incomplete": ("Continuity (k=10)", "continuity_incomplete_mean", "continuity_incomplete_sd"),
}


def label(method: str) -> str:
    return DISPLAY.get(method, method)


def clean_presentation_text(text: str) -> str:
    """Apply the requested short algorithm names to user facing text."""
    for source, shown in sorted(DISPLAY.items(), key=lambda item: len(item[0]), reverse=True):
        text = text.replace(source, shown)
    text = text.replace("tuned UMAP", "UMAP")
    text = text.replace("tuned", "")
    text = text.replace("PCA5", "PCA").replace("KPCA5", "KPCA").replace("UMAP5", "UMAP")
    text = text.replace("incomplete-data", "incomplete data")
    text = text.replace("complete-data", "complete data")
    text = text.replace("global-PCC", "global PCC")
    text = text.replace("−", " - ").replace("–", " to ").replace("—", " - ")
    return text


def validate_inputs(root: Path) -> dict[str, pd.DataFrame]:
    paths = {
        "summary": root / "missingness" / "missingness_summary.csv",
        "raw": root / "missingness" / "missingness_raw.csv",
        "stats": root / "missingness" / "missingness_stats.csv",
        "missing_runtime": root / "missingness" / "missingness_runtime.csv",
        "runtime_summary": root / "runtime" / "runtime_summary.csv",
        "runtime_performance": root / "runtime" / "runtime_performance.csv",
        "final_summary": root / "final_evaluation" / "umap_final_summary.csv",
        "final_raw": root / "final_evaluation" / "umap_final_raw.csv",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise RuntimeError("Required finalized inputs are missing:\n" + "\n".join(missing))
    data = {name: pd.read_csv(path) for name, path in paths.items()}

    summary = data["summary"]
    expected_summary = {(rate, method) for rate in RATES for method in ALL_METHODS}
    actual_summary = {(round(float(r.rate), 12), r.method) for r in summary.itertuples()}
    if len(summary) != len(expected_summary) or len(actual_summary) != len(summary):
        raise RuntimeError("Missingness summary has duplicate or missing method/rate rows.")
    if expected_summary != actual_summary:
        raise RuntimeError("Missingness summary does not contain the expected rates and methods.")
    if set(summary.n_seeds.unique()) != {10}:
        raise RuntimeError("Expected 10 seeds per missingness rate.")
    raw = data["raw"]
    if set(raw.status.unique()) != {"ok"}:
        raise RuntimeError("Finalized raw results contain non-success rows.")
    metric_cols = ["pcc_incomplete", "trustworthiness", "continuity", "runtime"]
    if not np.isfinite(raw[metric_cols].to_numpy(dtype=float)).all():
        raise RuntimeError("Finalized raw results contain NaN or Inf values.")
    if raw.duplicated(["rate", "seed", "method"]).any():
        raise RuntimeError("Finalized raw results contain duplicate rate/seed/method keys.")
    if set(raw.seed.unique()) != set(SEEDS):
        raise RuntimeError("Finalized raw results do not contain seeds 0 through 9.")
    stats = data["stats"]
    if set(stats.baseline) != set(INCOMPLETE):
        raise RuntimeError("Holm statistics do not contain exactly the 12 incomplete-data baselines.")
    numeric_frames = [summary, data["missing_runtime"], data["runtime_summary"], data["runtime_performance"], data["final_summary"]]
    for frame in numeric_frames:
        nums = frame.select_dtypes(include=[np.number])
        if not np.isfinite(nums.to_numpy(dtype=float)).all():
            # Runtime summary legitimately has NaN in non-applicable cold/warm columns.
            allowed = {"mean_cold_start_seconds", "mean_warm_runtime_seconds"}
            bad_cols = [c for c in nums.columns if not np.isfinite(frame[c].to_numpy(dtype=float)).all() and c not in allowed]
            if bad_cols:
                raise RuntimeError(f"Non-finite finalized values in {bad_cols}.")
    return data


def configure_plot():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 13, "axes.labelsize": 11,
        "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def savefig(fig, out: Path, stem: str):
    fig.savefig(out / f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def base_axis(ax, ylabel: str, title: str | None = None, x_label: str = "Missingness rate (%)"):
    ax.set_xlabel(x_label)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=12)
    ax.set_xticks(RATE_PCT)
    ax.set_xlim(8, 52)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def error_bounds(mean, sd):
    return np.asarray(mean, float) - np.asarray(sd, float), np.asarray(mean, float) + np.asarray(sd, float)


def plot_curve(ax, summary, method, metric, *, reference=False, reference_stats=None, annotate=False):
    info = METRIC_INFO[metric]
    spec = STYLE[method]
    if reference:
        final_columns = {
            "pcc_incomplete": ("pcc_mean", "pcc_sd"),
            "trustworthiness_incomplete": ("trustworthiness_mean", "trustworthiness_sd"),
            "continuity_incomplete": ("continuity_mean", "continuity_sd"),
        }
        mean_col, sd_col = final_columns[metric]
        mean = float(reference_stats[mean_col])
        sd = float(reference_stats[sd_col])
        x = np.asarray(RATE_PCT)
        y = np.full(len(x), mean)
        lo, hi = error_bounds(np.full(len(x), mean), np.full(len(x), sd))
        ax.plot(x, y, color=spec["color"], marker=spec["marker"], linestyle=spec["linestyle"], linewidth=spec["linewidth"], label=f"{label(method)} (complete data reference)", alpha=0.9)
        ax.fill_between(x, lo, hi, color=spec["color"], alpha=0.10)
        return
    sub = summary[summary.method == method].sort_values("rate")
    x = sub.rate.to_numpy(float) * 100
    y = sub[info[1]].to_numpy(float)
    sd = sub[info[2]].to_numpy(float)
    lo, hi = error_bounds(y, sd)
    ax.plot(x, y, color=spec["color"], marker=spec["marker"], linestyle=spec["linestyle"], linewidth=spec["linewidth"], markersize=8 if method == SOURCE_METHOD else 5.5, label=label(method), zorder=4 if method == SOURCE_METHOD else 3)
    ax.fill_between(x, lo, hi, color=spec["color"], alpha=0.10, linewidth=0)
    if annotate:
        for xx, yy in zip(x, y):
            ax.annotate(f"{yy:.3f}", (xx, yy), xytext=(3, 5), textcoords="offset points", fontsize=7)


def final_reference(final_summary, method):
    row = final_summary[final_summary.method == method]
    if len(row) != 1:
        raise RuntimeError(f"Expected one final-summary row for {method}.")
    return row.iloc[0]


def style_a(data, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    summary, final = data["summary"], data["final_summary"]
    four = [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5"]
    for metric, stem, title in [
        ("pcc_incomplete", "A1_pcc_three_models_plus_full", "Global geometry across missingness"),
        ("trustworthiness_incomplete", "A2_trustworthiness_three_models_plus_full", "Local neighborhood preservation across missingness"),
        ("continuity_incomplete", "A3_continuity_three_models_plus_full", "Neighborhood continuity across missingness"),
    ]:
        fig, ax = plt.subplots(figsize=(8.4, 5.5))
        for method in four:
            plot_curve(ax, summary, method, metric, reference=method in COMPLETE, reference_stats=final_reference(final, method) if method in COMPLETE else None)
        base_axis(ax, METRIC_INFO[metric][0], title)
        ax.legend(frameon=False, ncol=2, loc="lower left")
        savefig(fig, out, stem)

    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    runtime = data["missing_runtime"]
    for method in four:
        spec = STYLE[method]
        if method in COMPLETE:
            row = data["runtime_summary"].query("method == @method").iloc[0]
            x = np.asarray(RATE_PCT)
            y = np.full(5, float(row["mean_runtime_seconds"]))
            sd = np.full(5, float(row["sd_runtime_seconds"]))
            ax.plot(x, y, color=spec["color"], marker=spec["marker"], linestyle=spec["linestyle"], linewidth=spec["linewidth"], label=f"{label(method)} (complete data reference)")
            ax.fill_between(x, y-sd, y+sd, color=spec["color"], alpha=.10)
        else:
            sub = runtime[runtime.method == method].sort_values("rate")
            x = sub.rate.to_numpy(float) * 100
            y = sub.total_runtime_seconds_mean.to_numpy(float)
            sd = sub.total_runtime_seconds_sd.to_numpy(float)
            ax.plot(x, y, color=spec["color"], marker=spec["marker"], linestyle=spec["linestyle"], linewidth=spec["linewidth"], label=label(method))
            ax.fill_between(x, y-sd, y+sd, color=spec["color"], alpha=.10)
    base_axis(ax, "Total runtime (seconds; log scale)", "Runtime across missingness")
    ax.set_yscale("log")
    ax.legend(frameon=False, ncol=2)
    savefig(fig, out, "A4_runtime_three_models_plus_full")

    final30 = data["final_summary"]
    runtime_summary = data["runtime_summary"]
    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    for method in four:
        row = final_reference(final30, method)
        rt = runtime_summary.query("method == @method").iloc[0]
        spec = STYLE[method]
        x = float(rt["mean_warm_runtime_seconds"] if method.endswith("UMAP5 (tuned)") and pd.notna(rt["mean_warm_runtime_seconds"]) else rt["mean_runtime_seconds"])
        y = float(row.pcc_mean)
        ax.scatter(x, y, s=170 if method == SOURCE_METHOD else 75, color=spec["color"], marker=spec["marker"], edgecolor="black", linewidth=.5, zorder=3)
        ax.annotate(label(method), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Mean runtime (seconds; warm UMAP where applicable; log scale)")
    ax.set_ylabel("Pairwise distance PCC")
    ax.set_title("Global geometry versus runtime at 30% missingness", pad=12)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=.22)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    savefig(fig, out, "A5_pcc_vs_runtime_three_models_plus_full")

    for ymetric, stem, ylabel in [("trustworthiness_mean", "A6_pcc_vs_trustworthiness", "Trustworthiness (k=10)"), ("continuity_mean", "A7_pcc_vs_continuity", "Continuity (k=10)")]:
        fig, ax = plt.subplots(figsize=(7.2, 5.5))
        for method in four:
            row = final_reference(final30, method); spec = STYLE[method]
            ax.scatter(row.pcc_mean, row[ymetric], s=170 if method == SOURCE_METHOD else 75, color=spec["color"], marker=spec["marker"], edgecolor="black", linewidth=.5)
            ax.annotate(label(method), (row.pcc_mean, row[ymetric]), xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Pairwise distance PCC")
        ax.set_ylabel(ylabel)
        ax.set_title("Global and local geometry tradeoff at 30% missingness", pad=12)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.22)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        savefig(fig, out, stem)


def plot_group_curve(data, out, stem, methods, metric, title, *, reference=False):
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for method in methods:
        plot_curve(ax, data["summary"], method, metric)
    base_axis(ax, METRIC_INFO[metric][0], title)
    ax.legend(frameon=False, ncol=2)
    savefig(fig, out, stem)


def style_b(data, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    methods_pca = [SOURCE_METHOD] + PCA
    methods_umap = [SOURCE_METHOD] + UMAP
    methods_kpca = [SOURCE_METHOD] + KPCA
    groups = [
        ("B1_drifts_vs_pca_pcc", methods_pca, "pcc_incomplete", "Drift versus PCA pipelines: global geometry"),
        ("B2_drifts_vs_umap_pcc", methods_umap, "pcc_incomplete", "Drift versus UMAP pipelines: global geometry"),
        ("B3_drifts_vs_kpca_pcc", methods_kpca, "pcc_incomplete", "Drift versus KPCA pipelines: global geometry"),
        ("B4_drifts_vs_pca_trustworthiness", methods_pca, "trustworthiness_incomplete", "Drift versus PCA pipelines: local neighborhoods"),
        ("B5_drifts_vs_umap_trustworthiness", methods_umap, "trustworthiness_incomplete", "Drift versus UMAP pipelines: local neighborhoods"),
        ("B6_drifts_vs_pca_continuity", methods_pca, "continuity_incomplete", "Drift versus PCA pipelines: continuity"),
        ("B7_drifts_vs_umap_continuity", methods_umap, "continuity_incomplete", "Drift versus UMAP pipelines: continuity"),
    ]
    for stem, methods, metric, title in groups:
        plot_group_curve(data, out, stem, methods, metric, title)

    stats = data["stats"]
    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    for baseline in PCA:
        sub = stats[stats.baseline == baseline].sort_values("rate")
        spec = STYLE[baseline]
        ax.plot(sub.rate * 100, sub.mean_difference, marker=spec["marker"], color=spec["color"], linewidth=1.9, label=f"Drift - {label(baseline)}")
    ax.axhline(0, color="black", linewidth=.9)
    ax.set_xlabel("Missingness rate (%)"); ax.set_ylabel("PCC advantage: Drift - baseline")
    ax.set_title("Drift global PCC advantage over PCA pipelines", pad=12)
    ax.set_xticks(RATE_PCT); ax.set_xlim(8, 52); ax.grid(alpha=.22)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.legend(frameon=False, ncol=2)
    savefig(fig, out, "B8_drifts_pcc_advantage")

    fig, ax = plt.subplots(figsize=(9.3, 6.0))
    for baseline in INCOMPLETE:
        sub = stats[stats.baseline == baseline].sort_values("rate")
        spec = STYLE[baseline]
        ax.plot(sub.rate * 100, sub.mean_difference, marker=spec["marker"], color=spec["color"], linewidth=1.4, label=f"Drift - {label(baseline)}")
    ax.axhline(0, color="black", linewidth=.9)
    ax.set_xlabel("Missingness rate (%)"); ax.set_ylabel("PCC advantage: Drift - baseline")
    ax.set_title("Drift global PCC advantage over all incomplete data baselines", pad=12)
    ax.set_xticks(RATE_PCT); ax.set_xlim(8, 52); ax.grid(alpha=.22)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.legend(frameon=False, ncol=2, fontsize=7.5)
    savefig(fig, out, "B8b_drifts_advantage_all_baselines")

    fig, (ax, axd) = plt.subplots(2, 1, figsize=(8.8, 7.2), height_ratios=[3, 1.2], sharex=True)
    for method in [SOURCE_METHOD, "KNN+PCA5"]:
        plot_curve(ax, data["summary"], method, "pcc_incomplete")
    base_axis(ax, "Pairwise distance PCC", "Drift versus strongest conventional incomplete data baseline")
    ax.legend(frameon=False, loc="lower left")
    sub = stats[stats.baseline == "KNN+PCA5"].sort_values("rate")
    axd.axhline(0, color="black", linewidth=.8)
    axd.bar(sub.rate * 100, sub.mean_difference, width=2.8, color=STYLE["KNN+PCA5"]["color"], alpha=.8)
    for x, y in zip(sub.rate * 100, sub.mean_difference): axd.text(x, y, f"{y:.3f}", ha="center", va="bottom", fontsize=8)
    axd.set_ylabel("Δ PCC"); axd.set_xlabel("Missingness rate (%)"); axd.set_xticks(RATE_PCT); axd.grid(alpha=.18, axis="y")
    axd.spines["top"].set_visible(False); axd.spines["right"].set_visible(False)
    fig.tight_layout(); savefig(fig, out, "B9_drifts_vs_strongest_baseline")

    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    for method in [SOURCE_METHOD] + PCA:
        sub = data["summary"][data["summary"].method == method].sort_values("rate")
        base = float(sub.iloc[0].pcc_incomplete_mean)
        spec = STYLE[method]
        ax.plot(sub.rate * 100, 100 * (sub.pcc_incomplete_mean / base - 1), marker=spec["marker"], color=spec["color"], linestyle=spec["linestyle"], linewidth=spec["linewidth"], label=label(method))
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xlabel("Missingness rate (%)"); ax.set_ylabel("Relative PCC change from 10% (%)")
    ax.set_title("Relative global PCC degradation from the 10% condition", pad=12)
    ax.set_xticks(RATE_PCT); ax.set_xlim(8, 52); ax.grid(alpha=.22); ax.legend(frameon=False, ncol=2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    savefig(fig, out, "B10_relative_pcc_change")

    final30 = data["final_summary"]
    balance_methods = [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Mean+PCA5", "Mean+UMAP5 (tuned)"]
    for ymetric, stem, ylabel in [("trustworthiness_mean", "B11_global_local_balance_30pct_trustworthiness", "Trustworthiness (k=10)"), ("continuity_mean", "B11_global_local_balance_30pct_continuity", "Continuity (k=10)")]:
        fig, ax = plt.subplots(figsize=(7.2, 5.5))
        for method in balance_methods:
            row = final_reference(final30, method); spec = STYLE[method]
            ax.scatter(row.pcc_mean, row[ymetric], s=170 if method == SOURCE_METHOD else 75, color=spec["color"], marker=spec["marker"], edgecolor="black", linewidth=.5)
            ax.annotate(label(method), (row.pcc_mean, row[ymetric]), xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Pairwise distance PCC"); ax.set_ylabel(ylabel); ax.set_title("Global and local balance at 30% missingness", pad=12)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        savefig(fig, out, stem)

    # The requested B11 filename denotes the companion pair; keep a compact combined version too.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, ymetric, ylabel in zip(axes, ["trustworthiness_mean", "continuity_mean"], ["Trustworthiness (k=10)", "Continuity (k=10)"]):
        for method in balance_methods:
            row = final_reference(final30, method); spec = STYLE[method]
            ax.scatter(row.pcc_mean, row[ymetric], s=150 if method == SOURCE_METHOD else 65, color=spec["color"], marker=spec["marker"], edgecolor="black", linewidth=.5)
            ax.annotate(label(method), (row.pcc_mean, row[ymetric]), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set_xlabel("Pairwise distance PCC"); ax.set_ylabel(ylabel); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.2)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.suptitle("Global and local balance at 30% missingness", y=1.02); fig.tight_layout(); savefig(fig, out, "B11_global_local_balance_30pct")

    # Runtime–accuracy tradeoff uses the 30% finalized missingness condition.
    summ30 = data["summary"].query("rate == 0.3").set_index("method")
    rt30 = data["missing_runtime"].query("rate == 0.3").set_index("method")
    methods = [SOURCE_METHOD] + INCOMPLETE
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    for method in methods:
        x = float(rt30.loc[method, "total_runtime_seconds_mean"]); y = float(summ30.loc[method, "pcc_incomplete_mean"]); spec = STYLE[method]
        ax.scatter(x, y, s=170 if method == SOURCE_METHOD else 55, color=spec["color"], marker=spec["marker"], edgecolor="black", linewidth=.4)
        if method in [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "KNN+KPCA5"]:
            ax.annotate(label(method), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("Mean end to end runtime (seconds; log scale)"); ax.set_ylabel("Pairwise distance PCC")
    ax.set_title("Runtime and global geometry tradeoff at 30% missingness", pad=12); ax.set_ylim(0, 1); ax.grid(alpha=.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    savefig(fig, out, "B12_runtime_accuracy_all_incomplete_methods")

    baselines = list(stats.baseline.unique())
    mat = stats.pivot(index="baseline", columns="rate", values="mean_difference").reindex(index=baselines, columns=RATES)
    pmat = stats.pivot(index="baseline", columns="rate", values="wilcoxon_p_holm").reindex(index=baselines, columns=RATES)
    fig, ax = plt.subplots(figsize=(9.8, 7.0))
    im = ax.imshow(mat.to_numpy(float), cmap="RdBu_r", aspect="auto")
    fig.colorbar(im, ax=ax, label="Drift - baseline PCC")
    ax.set_xticks(range(5), RATE_PCT); ax.set_yticks(range(len(baselines)), [label(b) for b in baselines])
    ax.set_xlabel("Missingness rate (%)"); ax.set_ylabel("Incomplete data baseline"); ax.set_title("Paired global PCC differences and Holm adjusted tests", pad=12)
    for i in range(len(baselines)):
        for j in range(5):
            val = mat.iloc[i, j]; p = pmat.iloc[i, j]
            star = " *" if p < 0.05 else ""
            ax.text(j, i, f"{val:+.3f}{star}", ha="center", va="center", fontsize=8)
    ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, len(baselines), 1), minor=True); ax.grid(which="minor", color="white", linewidth=1.1); ax.tick_params(which="minor", bottom=False, left=False)
    savefig(fig, out, "B13_significance_heatmap")


def requested_pair(data, out: Path):
    """Create the two explicitly requested comparison plots."""
    out.mkdir(parents=True, exist_ok=True)
    final30 = data["final_summary"]
    representative = [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5", "Full KPCA5", "Full UMAP5 (tuned)"]
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    for xpos, method in enumerate(representative):
        row = final_reference(final30, method)
        spec = STYLE[method]
        is_full = method in COMPLETE
        ax.errorbar(xpos, row.pcc_mean, yerr=row.pcc_sd, marker=spec["marker"], markersize=11 if method == SOURCE_METHOD else 7, color=spec["color"], linestyle="none", capsize=4, linewidth=1.2, markeredgecolor="black", markeredgewidth=.45, label="Full data reference" if is_full and method == "Full PCA5" else "Incomplete data method" if not is_full and method == SOURCE_METHOD else None)
        ax.annotate(label(method), (xpos, row.pcc_mean), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(representative)), ["Drift", "KNN PCA", "KNN UMAP", "Full PCA", "Full KPCA", "Full UMAP"], rotation=22, ha="right")
    ax.set_ylabel("Pairwise distance PCC")
    ax.set_title("Drift with representative algorithms and Full data points at 30% missingness", pad=12)
    ax.set_ylim(0, 1); ax.grid(axis="y", alpha=.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    handles = [Line2D([0], [0], marker="*", color=STYLE[SOURCE_METHOD]["color"], linestyle="none", markersize=11, label="Drift"), Patch(facecolor="#303030", alpha=.2, edgecolor="#303030", label="Full data reference")]
    ax.legend(handles=handles, frameon=False, loc="lower left")
    savefig(fig, out, "C1_drift_with_algorithms_and_full_data")

    fig, ax = plt.subplots(figsize=(10.6, 6.4))
    all_incomplete = [SOURCE_METHOD] + INCOMPLETE
    for method in all_incomplete:
        plot_curve(ax, data["summary"], method, "pcc_incomplete")
    base_axis(ax, "Pairwise distance PCC", "Drift with all imputation algorithms")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    savefig(fig, out, "C2_drift_with_all_imputation_algorithms")


def supplementary(data, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for metric, stem, title in [
        ("pcc_incomplete", "S1_drifts_vs_complete_references_pcc", "Drift versus complete data references: global geometry"),
        ("trustworthiness_incomplete", "S2_drifts_vs_complete_references_trustworthiness", "Drift versus complete data references: local neighborhoods"),
        ("continuity_incomplete", "S3_drifts_vs_complete_references_continuity", "Drift versus complete data references: continuity"),
    ]:
        fig, ax = plt.subplots(figsize=(8.5, 5.7))
        plot_curve(ax, data["summary"], SOURCE_METHOD, metric)
        for method in COMPLETE:
            plot_curve(ax, data["summary"], method, metric, reference=True, reference_stats=final_reference(data["final_summary"], method))
        base_axis(ax, METRIC_INFO[metric][0], title)
        ax.legend(frameon=False, ncol=2)
        savefig(fig, out, stem)


def caption_text():
    return """# Figure captions

All figures were generated from finalized CSV/JSON outputs under `cover_curved_final_analysis/`; no models, imputers, or tuning jobs were run. Curves use the finalized mean ± SD across 10 seeds. Complete-data reference lines use the finalized 30% benchmark mean ± SD and are not treated as missing-data competitors.

## Style A

- **A1_pcc_three_models_plus_full** — Pairwise-distance PCC across 10–50% missingness for Drift, KNN+PCA5, tuned KNN+UMAP5, and Full PCA5. Full PCA5 is displayed as a complete-data reference line; the figure is a descriptive global-geometry comparison.
- **A2_trustworthiness_three_models_plus_full** — Trustworthiness at k=10 for the same four methods and conditions. The complete-data reference caveat applies.
- **A3_continuity_three_models_plus_full** — Continuity at k=10 for the same four methods and conditions. The complete-data reference caveat applies.
- **A4_runtime_three_models_plus_full** — Total runtime across missingness on a logarithmic seconds axis. Declining Drift runtime at higher missingness reflects fewer complete training rows and is not a scalability claim.
- **A5_pcc_vs_runtime_three_models_plus_full** — Final 30% global-PCC versus mean runtime; warm runtime is used for tuned UMAP. Full PCA5 is a complete-data reference.
- **A6_pcc_vs_trustworthiness** — Final 30% global PCC versus trustworthiness, showing the global–local trade-off.
- **A7_pcc_vs_continuity** — Final 30% global PCC versus continuity, showing the corresponding global–local trade-off.

## Style B

- **B1–B7** — Drift is compared with the four corresponding incomplete-data PCA, tuned UMAP, or KPCA pipelines across all five missingness rates. No complete-data reference is included.
- **B8_drifts_pcc_advantage** — Drift - each PCA baseline in incomplete-row PCC; positive values favor Drift.
- **B8b_drifts_advantage_all_baselines** — Drift - all 12 incomplete data baselines in incomplete-row PCC; positive values favor Drift.
- **B9_drifts_vs_strongest_baseline** — Drift versus KNN+PCA5, the strongest conventional incomplete-data baseline, with the paired PCC difference shown below.
- **B10_relative_pcc_change** — Each method’s percentage PCC change relative to its own 10% value; starting levels are not treated as equivalent.
- **B11_global_local_balance_30pct** — Companion scatter panels for PCC versus trustworthiness and continuity at 30% missingness.
- **B12_runtime_accuracy_all_incomplete_methods** — End-to-end runtime versus incomplete-row PCC for all incomplete-data methods at 30% missingness. Complete-data references are excluded.
- **B13_significance_heatmap** — Paired Drift - baseline PCC differences. Asterisk marks Holm-adjusted p < 0.05 using the finalized per-rate families of 12 tests; no new tests were calculated.

## Requested comparison pair

- **C1_drift_with_algorithms_and_full_data** — Drift with representative incomplete data algorithms and Full data reference points at 30% missingness.
- **C2_drift_with_all_imputation_algorithms** — Drift with all 12 imputation based algorithms across 10% to 50% missingness.

## Supplementary complete-data references

- **S1–S3** — Drift versus Full PCA5, Full KPCA5, and Full tuned UMAP5 reference lines for PCC, trustworthiness, and continuity. These are reference comparisons, not missing-data baseline claims.
"""


def write_index(root: Path):
    rows = []
    def add(stem, style, metric, methods, rates, main, location, message):
        rows.append({"figure_id": stem, "style": style, "filename_png": f"{stem}.png", "filename_pdf": f"{stem}.pdf", "metric": metric, "methods": "; ".join(label(x) for x in methods), "missingness_rates": rates, "main_or_supplementary": main, "recommended_manuscript_location": location, "one_sentence_message": message})
    for stem, metric, methods, msg in [
        ("A1_pcc_three_models_plus_full", "PCC", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5"], "Drift preserves global geometry above incomplete-data competitors while Full PCA5 provides a complete-data reference."),
        ("A2_trustworthiness_three_models_plus_full", "trustworthiness", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5"], "Tuned UMAP and Drift preserve local neighborhoods strongly."),
        ("A3_continuity_three_models_plus_full", "continuity", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5"], "Local continuity is retained across missingness."),
        ("A4_runtime_three_models_plus_full", "runtime", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5"], "Runtime should be interpreted descriptively under changing complete-row counts."),
        ("A5_pcc_vs_runtime_three_models_plus_full", "PCC/runtime", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5"], "Global geometry and computational cost occupy different regions of the trade-off."),
        ("A6_pcc_vs_trustworthiness", "PCC/trustworthiness", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5"], "Global and local geometry are distinct evaluation axes."),
        ("A7_pcc_vs_continuity", "PCC/continuity", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Full PCA5"], "Global PCC and continuity reveal complementary behavior."),
    ]: add(stem, "A", metric, methods, "10,20,30,40,50%" if stem in {"A1_pcc_three_models_plus_full", "A2_trustworthiness_three_models_plus_full", "A3_continuity_three_models_plus_full", "A4_runtime_three_models_plus_full"} else "30%", "main", "Main paper", msg)
    for stem, metric, methods in [
        ("B1_drifts_vs_pca_pcc", "PCC", [SOURCE_METHOD] + PCA), ("B2_drifts_vs_umap_pcc", "PCC", [SOURCE_METHOD] + UMAP), ("B3_drifts_vs_kpca_pcc", "PCC", [SOURCE_METHOD] + KPCA),
        ("B4_drifts_vs_pca_trustworthiness", "trustworthiness", [SOURCE_METHOD] + PCA), ("B5_drifts_vs_umap_trustworthiness", "trustworthiness", [SOURCE_METHOD] + UMAP), ("B6_drifts_vs_pca_continuity", "continuity", [SOURCE_METHOD] + PCA), ("B7_drifts_vs_umap_continuity", "continuity", [SOURCE_METHOD] + UMAP),
        ("B8_drifts_pcc_advantage", "PCC difference", [SOURCE_METHOD] + PCA), ("B8b_drifts_advantage_all_baselines", "PCC difference", [SOURCE_METHOD] + INCOMPLETE), ("B9_drifts_vs_strongest_baseline", "PCC difference", [SOURCE_METHOD, "KNN+PCA5"]), ("B10_relative_pcc_change", "relative PCC", [SOURCE_METHOD] + PCA),
        ("B11_global_local_balance_30pct", "PCC/local geometry", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)", "Mean+PCA5", "Mean+UMAP5 (tuned)"],), ("B12_runtime_accuracy_all_incomplete_methods", "PCC/runtime", [SOURCE_METHOD] + INCOMPLETE), ("B13_significance_heatmap", "PCC difference/statistics", [SOURCE_METHOD] + INCOMPLETE),
    ]: add(stem, "B", metric, methods, "10,20,30,40,50%" if not stem.startswith("B11") and not stem.startswith("B12") and not stem.startswith("B13") else "30%" if stem.startswith("B11") or stem.startswith("B12") else "10,20,30,40,50%", "main" if stem in {"B9_drifts_vs_strongest_baseline", "B11_global_local_balance_30pct", "B12_runtime_accuracy_all_incomplete_methods"} else "supplementary", "Main paper" if stem in {"B9_drifts_vs_strongest_baseline", "B11_global_local_balance_30pct", "B12_runtime_accuracy_all_incomplete_methods"} else "Supplementary", "Drift-centered incomplete-data comparison.")
    add("C1_drift_with_algorithms_and_full_data", "C", "PCC", [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)"] + COMPLETE, "30%", "main", "Main paper", "Drift is shown with representative algorithms and Full data reference points.")
    add("C2_drift_with_all_imputation_algorithms", "C", "PCC", [SOURCE_METHOD] + INCOMPLETE, "10,20,30,40,50%", "main", "Main paper", "Drift is shown with all imputation based algorithms across missingness.")
    for stem, metric in [("S1_drifts_vs_complete_references_pcc", "PCC"), ("S2_drifts_vs_complete_references_trustworthiness", "trustworthiness"), ("S3_drifts_vs_complete_references_continuity", "continuity")]:
        add(stem, "Supplementary complete-data references", metric, [SOURCE_METHOD] + COMPLETE, "10,20,30,40,50%", "supplementary", "Supplementary", "Complete-data reference comparison, not an incomplete-data baseline claim.")
    for row in rows:
        for key in ("style", "metric", "methods", "recommended_manuscript_location", "one_sentence_message"):
            row[key] = clean_presentation_text(str(row[key]))
    pd.DataFrame(rows).to_csv(root / "figures_two_styles" / "FIGURE_INDEX.csv", index=False, quoting=csv.QUOTE_MINIMAL)


def write_recommendations(root: Path):
    text = """# Recommended manuscript figures

1. `requested_pair/C2_drift_with_all_imputation_algorithms.pdf` - Drift versus all imputation based algorithms across missingness.
2. `requested_pair/C1_drift_with_algorithms_and_full_data.pdf` - Drift with representative algorithms and Full data reference points.
3. `style_B_drifts_missingness/B11_global_local_balance_30pct.pdf` - Compact global and local geometry comparison at the primary 30% condition.

Use the remaining Style-A and Style-B figures for supplementary material, especially the all-baseline advantage curves, significance heatmap, runtime trade-off, and complete-data reference panels.

The optional embedding panel was not generated because no comparable finalized embedding-coordinate files were present; generating it would require recomputation.
"""
    (root / "figures_two_styles" / "FIGURE_RECOMMENDATIONS.md").write_text(clean_presentation_text(text))


def generate(root: Path, selected: str):
    root = root.resolve()
    data = validate_inputs(root)
    configure_plot()
    base = root / "figures_two_styles"
    (base / "style_A_three_models_plus_full").mkdir(parents=True, exist_ok=True)
    (base / "style_B_drifts_missingness").mkdir(parents=True, exist_ok=True)
    (base / "combined_publication_panels").mkdir(parents=True, exist_ok=True)
    (base / "requested_pair").mkdir(parents=True, exist_ok=True)
    (base / "supplementary").mkdir(parents=True, exist_ok=True)
    if selected in {"all", "A"}:
        style_a(data, base / "style_A_three_models_plus_full")
    if selected in {"all", "B"}:
        style_b(data, base / "style_B_drifts_missingness")
    if selected == "all":
        supplementary(data, base / "supplementary")
        requested_pair(data, base / "requested_pair")
        # Copy-free combined panel directory: the principal panels are regenerated as one vector page.
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        for ax, metric, title in zip(axes, ["pcc_incomplete", "trustworthiness_incomplete", "continuity_incomplete"], ["PCC", "Trustworthiness", "Continuity"]):
            for method in [SOURCE_METHOD, "KNN+PCA5", "KNN+UMAP5 (tuned)"]:
                plot_curve(ax, data["summary"], method, metric)
            base_axis(ax, METRIC_INFO[metric][0], title)
            ax.legend(frameon=False, fontsize=7)
        fig.suptitle("Drift and representative incomplete data comparators", y=1.02)
        savefig(fig, base / "combined_publication_panels", "combined_global_local_missingness")
        write_index(root, )
        (base / "FIGURE_CAPTIONS.md").write_text(clean_presentation_text(caption_text()))
        write_recommendations(root)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parents[1] / "cover_curved_final_analysis")
    parser.add_argument("--format-all", action="store_true", help="Generate both styles and supplementary figures.")
    parser.add_argument("--style", choices=["A", "B"], help="Generate one style only.")
    parser.add_argument("--validate-only", action="store_true", help="Load and validate frozen inputs without writing figures.")
    args = parser.parse_args()
    selected = args.style or "all"
    data = validate_inputs(args.outdir.resolve())
    if args.validate_only:
        print(f"Validated {len(data['raw'])} finalized raw rows, {len(data['summary'])} summary rows, 5 rates, and 10 seeds per rate.")
        return
    generate(args.outdir, selected)
    print(f"Generated two-style publication figures under {args.outdir.resolve() / 'figures_two_styles'} using display label 'Drift'.")


if __name__ == "__main__":
    main()

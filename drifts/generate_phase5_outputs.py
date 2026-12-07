#!/usr/bin/env python3
"""Generate Phase-5 audits, tables, figures, and report from frozen CSV outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RATES = [0.10, 0.20, 0.30, 0.40, 0.50]
SEEDS = list(range(10))
METHODS = [
    "Full PCA5", "Full KPCA5", "Full UMAP5 (tuned)",
    "Mean+PCA5", "Mean+KPCA5", "Mean+UMAP5 (tuned)",
    "KNN+PCA5", "KNN+KPCA5", "KNN+UMAP5 (tuned)",
    "MICE+PCA5", "MICE+KPCA5", "MICE+UMAP5 (tuned)",
    "EM+PCA5", "EM+KPCA5", "EM+UMAP5 (tuned)", "DRIFTS-v2",
]
INCOMPLETE_BASELINES = [
    "Mean+PCA5", "KNN+PCA5", "MICE+PCA5", "EM+PCA5",
    "Mean+KPCA5", "KNN+KPCA5", "MICE+KPCA5", "EM+KPCA5",
    "Mean+UMAP5 (tuned)", "KNN+UMAP5 (tuned)",
    "MICE+UMAP5 (tuned)", "EM+UMAP5 (tuned)",
]
PLOT_PCA = ["Mean+PCA5", "KNN+PCA5", "MICE+PCA5", "EM+PCA5"]
PLOT_UMAP = ["Mean+UMAP5 (tuned)", "KNN+UMAP5 (tuned)", "MICE+UMAP5 (tuned)", "EM+UMAP5 (tuned)"]
COMPLETE_REFERENCES = ["Full PCA5", "Full KPCA5", "Full UMAP5 (tuned)"]


def category(method: str) -> str:
    if method == "DRIFTS-v2":
        return "proposed method"
    if method.startswith("Full "):
        return "complete-data reference"
    return "incomplete-data pipeline"


def fmt(value: float, digits: int = 4) -> str:
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def fmt_mean_sd(mean: float, sd: float, digits: int = 4) -> str:
    return f"{fmt(mean, digits)} ± {fmt(sd, digits)}"


def load_inputs(root: Path):
    missing = root / "missingness"
    required = [
        missing / "missingness_checkpoint.csv", missing / "missingness_raw.csv",
        missing / "missingness_summary.csv", missing / "missingness_stats.csv",
        missing / "missingness_runtime.csv", missing / "drifts_gradient_guard_audit.csv",
        root / "final_evaluation" / "umap_final_raw.csv",
        root / "final_evaluation" / "umap_final_summary.csv",
        root / "runtime" / "runtime_raw.csv", root / "runtime" / "runtime_summary.csv",
        root / "runtime" / "runtime_performance.csv",
        root / "umap_tuning" / "umap_tuning_best_configs.csv",
    ]
    absent = [str(path) for path in required if not path.exists()]
    if absent:
        raise RuntimeError("Missing Phase-4/Phase-2/3 inputs:\n" + "\n".join(absent))
    return {
        "checkpoint": pd.read_csv(missing / "missingness_checkpoint.csv"),
        "raw": pd.read_csv(missing / "missingness_raw.csv"),
        "summary": pd.read_csv(missing / "missingness_summary.csv"),
        "stats": pd.read_csv(missing / "missingness_stats.csv"),
        "runtime_missing": pd.read_csv(missing / "missingness_runtime.csv"),
        "guard": pd.read_csv(missing / "drifts_gradient_guard_audit.csv"),
        "final_raw": pd.read_csv(root / "final_evaluation" / "umap_final_raw.csv"),
        "final_summary": pd.read_csv(root / "final_evaluation" / "umap_final_summary.csv"),
        "runtime_raw": pd.read_csv(root / "runtime" / "runtime_raw.csv"),
        "runtime_summary": pd.read_csv(root / "runtime" / "runtime_summary.csv"),
        "runtime_performance": pd.read_csv(root / "runtime" / "runtime_performance.csv"),
        "best": pd.read_csv(root / "umap_tuning" / "umap_tuning_best_configs.csv"),
    }


def validate_phase4(data: dict, root: Path) -> dict:
    frame = data["checkpoint"]
    key_cols = ["rate", "seed", "method"]
    expected_keys = {(rate, seed, method) for rate in RATES for seed in SEEDS for method in METHODS}
    actual_keys = {(round(float(row.rate), 12), int(row.seed), row.method) for row in frame.itertuples()}
    duplicate_count = int(frame.duplicated(key_cols).sum())
    metric_cols = ["pcc_all", "pcc_incomplete", "trustworthiness", "continuity"]
    nonfinite = int((~np.isfinite(frame[metric_cols].to_numpy(dtype=float))).sum())
    condition_sizes = frame.groupby(["rate", "seed"]).size()
    masks = frame.groupby(["rate", "seed"]).mask_sha256.nunique()
    failures = frame[frame.status != "ok"]
    guard = data["guard"]
    guard_keys = guard.groupby(["rate", "seed"]).size()
    checks = {
        "expected_rows": 800,
        "actual_rows": int(len(frame)),
        "rates": sorted(frame.rate.unique().tolist()),
        "seeds": sorted(frame.seed.unique().tolist()),
        "methods": sorted(frame.method.unique().tolist()),
        "condition_count": int(frame[["rate", "seed"]].drop_duplicates().shape[0]),
        "condition_sizes_all_16": bool((condition_sizes == 16).all()),
        "duplicate_keys": duplicate_count,
        "missing_keys": len(expected_keys - actual_keys),
        "unexpected_failed_rows": int(len(failures)),
        "nonfinite_success_metrics": nonfinite,
        "one_mask_hash_per_condition": bool((masks == 1).all()),
        "guard_audit_rows": int(len(guard)),
        "guard_audit_four_stages_per_condition": bool((guard_keys == 4).all()) and len(guard_keys) == 50,
        "required_incomplete_dimensions": [1, 3, 6, 8],
    }
    if checks["actual_rows"] != 800 or checks["condition_count"] != 50 or not checks["condition_sizes_all_16"]:
        raise RuntimeError(f"Phase-4 row completeness failed: {checks}")
    if checks["duplicate_keys"] or checks["missing_keys"] or checks["unexpected_failed_rows"] or checks["nonfinite_success_metrics"]:
        raise RuntimeError(f"Phase-4 integrity failed: {checks}")
    if checks["rates"] != RATES or checks["seeds"] != SEEDS or checks["methods"] != sorted(METHODS):
        raise RuntimeError(f"Phase-4 domain values failed: {checks}")
    if not checks["one_mask_hash_per_condition"] or not checks["guard_audit_four_stages_per_condition"]:
        raise RuntimeError(f"Phase-4 mask/guard audit failed: {checks}")
    best = data["best"]
    if len(best) != 5 or (best.min_dist > best.spread).any():
        raise RuntimeError("Frozen UMAP configurations are invalid or incomplete.")
    checks["frozen_umap_configs"] = best[["pipeline", "stage", "n_neighbors", "min_dist", "spread", "validation_pcc_mean", "trustworthiness_mean", "continuity_mean"]].to_dict("records")
    checks["phase4_checkpoint"] = str(root / "missingness" / "missingness_checkpoint.csv")
    (root / "phase4_validation.json").write_text(json.dumps(checks, indent=2, default=str))
    return checks


def audit_holm(data: dict, root: Path):
    stats = data["stats"]
    records = []
    for rate, group in stats.groupby("rate", sort=True):
        for row in group.itertuples():
            records.append({"rate": float(rate), "baseline": row.baseline, "raw_p": float(row.wilcoxon_p), "holm_adjusted_p": float(row.wilcoxon_p_holm)})
    audit = {
        "correction_method": "Holm step-down family-wise error correction",
        "family_definition": "Separate family within each missingness rate across the 12 incomplete-data baselines versus DRIFTS-v2.",
        "family_size_per_rate": 12,
        "number_of_rates": 5,
        "total_raw_tests": len(records),
        "total_adjusted_tests": len(records),
        "source": str(root / "missingness" / "missingness_stats.csv"),
        "tests": records,
    }
    (root / "holm_correction_audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def make_tables(data: dict, root: Path):
    tables = root / "final_tables"
    tables.mkdir(parents=True, exist_ok=True)

    final = data["final_summary"].copy()
    final["category"] = final.method.map(category)
    table1 = final.rename(columns={
        "pcc_mean": "PCC mean", "pcc_sd": "PCC SD",
        "trustworthiness_mean": "trustworthiness mean", "trustworthiness_sd": "trustworthiness SD",
        "continuity_mean": "continuity mean", "continuity_sd": "continuity SD",
    })[["method", "category", "PCC mean", "PCC SD", "trustworthiness mean", "trustworthiness SD", "continuity mean", "continuity SD"]]
    table1.to_csv(tables / "Table_1_final_30pct_benchmark.csv", index=False)

    table2 = data["runtime_summary"].copy()
    table2["category"] = table2.method.map(category)
    table2 = table2.rename(columns={
        "mean_runtime_seconds": "mean runtime", "sd_runtime_seconds": "SD",
        "median_runtime_seconds": "median", "min_runtime_seconds": "min", "max_runtime_seconds": "max",
        "mean_imputation_seconds": "mean imputation time", "mean_reduction_seconds": "mean reduction time",
        "mean_cold_start_seconds": "cold-start UMAP time", "mean_warm_runtime_seconds": "warm UMAP time",
    })
    table2[["method", "category", "mean runtime", "SD", "median", "min", "max", "mean imputation time", "mean reduction time", "cold-start UMAP time", "warm UMAP time"]].to_csv(tables / "Table_2_runtime.csv", index=False)

    summary = data["summary"]
    pcc_rows = []
    local_rows = []
    for method in METHODS:
        sub = summary[summary.method == method].set_index("rate")
        pcc_row = {"method": method, "category": category(method)}
        local_row = {"method": method, "category": category(method)}
        for rate in RATES:
            pcc_row[f"PCC at {int(rate * 100)}%"] = fmt_mean_sd(sub.loc[rate, "pcc_incomplete_mean"], sub.loc[rate, "pcc_incomplete_sd"])
            local_row[f"trustworthiness at {int(rate * 100)}%"] = fmt_mean_sd(sub.loc[rate, "trustworthiness_incomplete_mean"], sub.loc[rate, "trustworthiness_incomplete_sd"])
            local_row[f"continuity at {int(rate * 100)}%"] = fmt_mean_sd(sub.loc[rate, "continuity_incomplete_mean"], sub.loc[rate, "continuity_incomplete_sd"])
        pcc_rows.append(pcc_row)
        local_rows.append(local_row)
    pd.DataFrame(pcc_rows).to_csv(tables / "Table_3_missingness_pcc.csv", index=False)
    pd.DataFrame(local_rows).to_csv(tables / "Table_4_missingness_local_geometry.csv", index=False)

    table5 = data["stats"].rename(columns={
        "mean_difference": "paired mean difference", "wilcoxon_p": "Wilcoxon p", "wilcoxon_p_holm": "Holm-adjusted p",
    })
    table5.to_csv(tables / "Table_5_statistical_tests.csv", index=False)

    guard = data["guard"].rename(columns={
        "n_training_rows": "n_train", "n_validation_rows": "n_val", "n_pairwise_distances": "number pairwise distances",
        "pcc_guard_triggered": "guard triggered",
    })
    guard.to_csv(tables / "Table_6_drifts_guard_audit.csv", index=False)

    frozen = data["best"][["pipeline", "stage", "n_neighbors", "min_dist", "spread", "validation_pcc_mean", "trustworthiness_mean", "continuity_mean"]].rename(columns={
        "stage": "winning stage", "validation_pcc_mean": "validation PCC", "trustworthiness_mean": "validation trustworthiness", "continuity_mean": "validation continuity",
    })
    frozen.to_csv(root / "frozen_umap_configs.csv", index=False)


def make_default_vs_tuned(data: dict, root: Path):
    raw = data["final_raw"]
    pairs = {
        "Full UMAP": ("Full UMAP5 (default)", "Full UMAP5 (tuned)"),
        "Mean+UMAP": ("Mean+UMAP5 (default)", "Mean+UMAP5 (tuned)"),
        "KNN+UMAP": ("KNN+UMAP5 (default)", "KNN+UMAP5 (tuned)"),
        "MICE+UMAP": ("MICE+UMAP5 (default)", "MICE+UMAP5 (tuned)"),
        "EM+UMAP": ("EM+UMAP5 (default)", "EM+UMAP5 (tuned)"),
    }
    rows = []
    for pipeline, (default, tuned) in pairs.items():
        d = raw[raw.method == default]
        t = raw[raw.method == tuned]
        row = {"pipeline": pipeline}
        for metric in ["pcc", "trustworthiness", "continuity"]:
            row[f"default_{metric}"] = d[metric].mean()
            row[f"tuned_{metric}"] = t[metric].mean()
            row[f"delta_{metric}"] = t[metric].mean() - d[metric].mean()
            row[f"default_{metric}_SD"] = d[metric].std(ddof=1)
            row[f"tuned_{metric}_SD"] = t[metric].std(ddof=1)
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(root / "default_vs_tuned_umap.csv", index=False)
    return result


def style_axis(ax, ylabel: str, xlabel: str = "Missingness rate (%)"):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.set_xlim(8, 52)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_sensitivity(summary: pd.DataFrame, root: Path, metric: str, ylabel: str, filename: str, include_references: bool = True):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    colors = plt.get_cmap("tab10").colors
    methods = ["DRIFTS-v2"] + PLOT_PCA + PLOT_UMAP
    for i, method in enumerate(methods):
        sub = summary[summary.method == method].sort_values("rate")
        ax.errorbar(sub.rate * 100, sub[f"{metric}_mean"], yerr=sub[f"{metric}_sd"], marker="o", linewidth=2, capsize=3, label=method, color=colors[i % len(colors)])
    if include_references:
        for i, method in enumerate(COMPLETE_REFERENCES):
            sub = summary[summary.method == method].sort_values("rate")
            ax.errorbar(sub.rate * 100, sub[f"{metric}_mean"], yerr=sub[f"{metric}_sd"], linestyle="--", marker="s", alpha=0.75, capsize=2, label=f"{method} (complete-data reference)", color=colors[(i + 6) % len(colors)])
    style_axis(ax, ylabel)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(root / "figures" / filename.replace(".png", ".png"), dpi=400)
    fig.savefig(root / "figures" / filename.replace(".png", ".pdf"))
    plt.close(fig)


def plot_runtime(summary: pd.DataFrame, root: Path):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    colors = plt.get_cmap("tab10").colors
    methods = ["DRIFTS-v2"] + PLOT_PCA + PLOT_UMAP
    for i, method in enumerate(methods):
        sub = summary[summary.method == method].sort_values("rate")
        ax.errorbar(sub.rate * 100, sub.total_runtime_seconds_mean, yerr=sub.total_runtime_seconds_sd, marker="o", linewidth=2, capsize=3, label=method, color=colors[i % len(colors)])
    for i, method in enumerate(COMPLETE_REFERENCES):
        sub = summary[summary.method == method].sort_values("rate")
        ax.errorbar(sub.rate * 100, sub.total_runtime_seconds_mean, yerr=sub.total_runtime_seconds_sd, linestyle="--", marker="s", alpha=0.75, capsize=2, label=f"{method} (complete-data reference)", color=colors[(i + 6) % len(colors)])
    style_axis(ax, "Total runtime (seconds)")
    ax.set_yscale("log")
    ax.set_ylabel("Total runtime (seconds; log scale)")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(root / "figures" / "missingness_vs_runtime.png", dpi=400)
    fig.savefig(root / "figures" / "missingness_vs_runtime.pdf")
    plt.close(fig)


def plot_pcc_runtime(data: dict, root: Path):
    frame = data["runtime_performance"].copy()
    fig, ax = plt.subplots(figsize=(10, 6.2))
    markers = {"proposed method": "*", "incomplete-data pipeline": "o", "complete-data reference": "s"}
    colors = {"proposed method": "#d62728", "incomplete-data pipeline": "#1f77b4", "complete-data reference": "#555555"}
    for _, row in frame.iterrows():
        cat = category(row.method)
        ax.scatter(row.mean_runtime_seconds, row.pcc_mean, s=130 if cat == "proposed method" else 55, marker=markers[cat], color=colors[cat], edgecolor="black", linewidth=0.4, label=cat)
        ax.annotate(row.method, (row.mean_runtime_seconds, row.pcc_mean), fontsize=7, xytext=(4, 4), textcoords="offset points")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.set_xscale("log")
    ax.set_xlabel("Mean warmed runtime (seconds; log scale)")
    ax.set_ylabel("Incomplete-row PCC")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(unique.values(), unique.keys(), frameon=False)
    fig.tight_layout()
    fig.savefig(root / "figures" / "pcc_vs_runtime.png", dpi=400)
    fig.savefig(root / "figures" / "pcc_vs_runtime.pdf")
    plt.close(fig)


def make_report(data: dict, root: Path, checks: dict, holm: dict, default_tuned: pd.DataFrame):
    summary = data["summary"]
    guard = data["guard"]
    runtime = data["runtime_summary"]
    lines = [
        "# DRIFTS-v2 Cover-curved Phase-5 report",
        "",
        "This report was generated from the completed frozen Phase-1–4 CSV outputs. No embeddings or model outputs were recomputed.",
        "",
        "## Validation",
        "",
        f"Phase 4 contains {checks['actual_rows']} successful method-condition rows across {checks['condition_count']} rate–seed conditions and 16 methods per condition. Duplicate keys: {checks['duplicate_keys']}; missing keys: {checks['missing_keys']}; unexpected failures: {checks['unexpected_failed_rows']}.",
        f"All recorded metric values are finite, and each condition has one shared mask hash. The guard audit contains {checks['guard_audit_rows']} stage records.",
        "",
        "## Frozen UMAP configurations",
        "",
        "| Pipeline | Stage | n_neighbors | min_dist | spread | Validation PCC | Trustworthiness | Continuity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["best"].itertuples():
        lines.append(f"| {row.pipeline} | {row.stage} | {row.n_neighbors} | {row.min_dist:g} | {row.spread:g} | {row.validation_pcc_mean:.4f} | {row.trustworthiness_mean:.4f} | {row.continuity_mean:.4f} |")
    lines += ["", "## Default versus tuned UMAP", "", "| Pipeline | Δ PCC | Δ trustworthiness | Δ continuity |", "|---|---:|---:|---:|"]
    for row in default_tuned.itertuples():
        lines.append(f"| {row.pipeline} | {row.delta_pcc:.4f} | {row.delta_trustworthiness:.4f} | {row.delta_continuity:.4f} |")
    lines += ["", "## Missingness sensitivity", "", "Mean ± SD incomplete-row PCC:", "", "| Method | 10% | 20% | 30% | 40% | 50% |", "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        sub = summary[summary.method == method].set_index("rate")
        values = [fmt_mean_sd(sub.loc[rate, "pcc_incomplete_mean"], sub.loc[rate, "pcc_incomplete_sd"]) for rate in RATES]
        lines.append("| " + " | ".join([method] + values) + " |")
    lines += ["", "## Guard audit", "", f"Guard-triggered stages: {int(guard.pcc_guard_triggered.sum())}. The triggers occur only at rate 0.50, seed 2, across DRIFTS stages 1–4, where the training set contains 2 rows and one pairwise distance.", "", "## Holm correction", "", f"The correction is applied separately within each missingness rate across {holm['family_size_per_rate']} incomplete-data baselines, for {holm['total_raw_tests']} raw tests total. Complete-data references are excluded from this inferential family.", "", "## Runtime caveat", "", "Runtime is reported descriptively. DRIFTS runtime can decline at higher missingness because fewer complete rows remain for stage training; this should not be interpreted as algorithmic scalability improvement.", "", "## Output files", "", "All generated tables are under `final_tables/`; figures are under `figures/`. Validation and correction audits are `phase4_validation.json` and `holm_correction_audit.json`. "]
    (root / "manuscript_report.md").write_text("\n".join(lines) + "\n")


def generate(root: Path):
    root = root.resolve()
    data = load_inputs(root)
    checks = validate_phase4(data, root)
    holm = audit_holm(data, root)
    make_tables(data, root)
    default_tuned = make_default_vs_tuned(data, root)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_sensitivity(data["summary"], root, "pcc_incomplete", "Incomplete-row pairwise-distance PCC", "missingness_vs_pcc.png")
    plot_sensitivity(data["summary"], root, "trustworthiness_incomplete", "Trustworthiness on incomplete rows (k=10)", "missingness_vs_trustworthiness.png")
    plot_sensitivity(data["summary"], root, "continuity_incomplete", "Continuity on incomplete rows (k=10)", "missingness_vs_continuity.png")
    plot_runtime(data["summary"], root)
    plot_pcc_runtime(data, root)
    # Readable supplementary panels include all methods, while the main panels stay interpretable.
    for metric, ylabel, filename in [("pcc_incomplete", "Incomplete-row PCC", "supplementary_missingness_all_methods_pcc.png"), ("trustworthiness_incomplete", "Trustworthiness (k=10)", "supplementary_missingness_all_methods_tw.png"), ("continuity_incomplete", "Continuity (k=10)", "supplementary_missingness_all_methods_continuity.png")]:
        fig, ax = plt.subplots(figsize=(12, 8))
        for method in METHODS:
            sub = data["summary"][data["summary"].method == method].sort_values("rate")
            ax.errorbar(sub.rate * 100, sub[f"{metric}_mean"], yerr=sub[f"{metric}_sd"], marker="o", linewidth=1.2, capsize=2, label=method)
        style_axis(ax, ylabel)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7, ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=400)
        fig.savefig(figures / filename.replace(".png", ".pdf"))
        plt.close(fig)
    make_report(data, root, checks, holm, default_tuned)
    print(json.dumps({"phase4_validation": checks, "holm": holm, "figures": str(figures), "tables": str(root / "final_tables")}, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parents[1] / "cover_curved_final_analysis")
    args = parser.parse_args()
    generate(args.outdir)


if __name__ == "__main__":
    main()

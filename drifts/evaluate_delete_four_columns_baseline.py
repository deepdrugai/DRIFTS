#!/usr/bin/env python3
"""Evaluate the complete-column deletion baseline for the finalized Cover benchmark.

This script does NOT train DRIFTS or refit any imputation/reduction model.  It uses the
existing finalized benchmark definition and masks, deletes the four designated
incomplete columns [1, 3, 6, 8], retains [0, 2, 4, 5, 7], and evaluates the resulting
5D representation under exactly the same geometry conventions used by the missingness
sensitivity analysis.

Outputs are written separately from the original finalized 12-baseline analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cover_analysis_common import INCOMPLETE, make_mask, standardized_benchmark  # noqa: E402
from geometry_metrics import (  # noqa: E402
    bootstrap_mean_ci,
    geometry_metrics,
    holm_adjust,
    paired_wilcoxon,
)

RATES = [0.10, 0.20, 0.30, 0.40, 0.50]
SEEDS = list(range(10))
RETAINED = [0, 2, 4, 5, 7]
METHOD = "Delete4→Native5D"
ORIGINAL_BASELINES = [
    "Mean+PCA5", "KNN+PCA5", "MICE+PCA5", "EM+PCA5",
    "Mean+KPCA5", "KNN+KPCA5", "MICE+KPCA5", "EM+KPCA5",
    "Mean+UMAP5 (tuned)", "KNN+UMAP5 (tuned)", "MICE+UMAP5 (tuned)", "EM+UMAP5 (tuned)",
]


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = ["pcc_all", "pcc_incomplete", "trustworthiness", "continuity", "runtime_seconds", "n_incomplete_rows"]
    for rate, group in raw.groupby("rate", sort=True):
        row = {"rate": float(rate), "method": METHOD, "n_seeds": int(len(group))}
        for metric in metrics:
            vals = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_ci(
                vals,
                seed=20260928 + int(round(float(rate) * 1000)) + sum(ord(c) for c in METHOD),
                n_boot=5000,
            )
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{metric}_median"] = float(np.median(vals))
            row[f"{metric}_ci95_low"] = float(low)
            row[f"{metric}_ci95_high"] = float(high)
        rows.append(row)
    return pd.DataFrame(rows)


def validate_existing_masks(existing_raw: pd.DataFrame, X: np.ndarray) -> list[dict]:
    validations = []
    for rate in RATES:
        for seed in SEEDS:
            _, mask, incomplete_rows = make_mask(X, seed, rate)
            sha = hashlib.sha256(mask.tobytes()).hexdigest()
            subset = existing_raw[(np.isclose(existing_raw["rate"], rate)) & (existing_raw["seed"] == seed)]
            if subset.empty:
                raise RuntimeError(f"Finalized raw results missing rate={rate}, seed={seed}")
            existing_shas = set(subset["mask_sha256"].astype(str))
            if existing_shas != {sha}:
                raise RuntimeError(
                    f"Mask hash mismatch for rate={rate}, seed={seed}: generated={sha}, existing={sorted(existing_shas)}"
                )
            existing_n = set(subset["n_incomplete_rows"].astype(int))
            generated_n = int(incomplete_rows.sum())
            if existing_n != {generated_n}:
                raise RuntimeError(
                    f"Incomplete-row count mismatch for rate={rate}, seed={seed}: generated={generated_n}, existing={sorted(existing_n)}"
                )
            validations.append({"rate": rate, "seed": seed, "mask_sha256": sha, "n_incomplete_rows": generated_n, "match": True})
    return validations


def compute_baseline(X: np.ndarray, existing_raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    Z = X[:, RETAINED].copy()
    if not np.isfinite(Z).all():
        raise FloatingPointError("Non-finite values in retained complete-column representation")

    for rate in RATES:
        for seed in SEEDS:
            _, mask, incomplete_rows = make_mask(X, seed, rate)
            mask_sha = hashlib.sha256(mask.tobytes()).hexdigest()
            n_complete = int(mask.all(axis=1).sum())
            n_incomplete = int(incomplete_rows.sum())
            n_masked = int((~mask).sum())

            # Runtime measures only the deletion/slicing transform. Geometry metric time is
            # intentionally excluded, matching the convention that evaluation is not method runtime.
            start = time.perf_counter()
            Z_eval = X[:, RETAINED].copy()
            runtime = time.perf_counter() - start

            all_metrics = geometry_metrics(X, Z_eval, None, k=10, context=f"{METHOD}, rate={rate}, seed={seed}, all")
            inc_metrics = geometry_metrics(X, Z_eval, incomplete_rows, k=10, context=f"{METHOD}, rate={rate}, seed={seed}, incomplete")

            rows.append({
                "rate": rate,
                "seed": seed,
                "method": METHOD,
                "retained_columns": json.dumps(RETAINED),
                "deleted_columns": json.dumps(INCOMPLETE),
                "pcc_all": all_metrics["pcc"],
                "pcc_incomplete": inc_metrics["pcc"],
                "trustworthiness": inc_metrics["trustworthiness"],
                "continuity": inc_metrics["continuity"],
                "runtime_seconds": runtime,
                "n_complete_rows": n_complete,
                "n_incomplete_rows": n_incomplete,
                "n_masked_cells": n_masked,
                "mask_sha256": mask_sha,
                "status": "ok",
            })
    return pd.DataFrame(rows)


def deletion_vs_drifts(existing_raw: pd.DataFrame, deletion_raw: pd.DataFrame) -> pd.DataFrame:
    records = []
    for rate in RATES:
        dr = existing_raw[(np.isclose(existing_raw["rate"], rate)) & (existing_raw["method"] == "DRIFTS-v2")][["seed", "pcc_incomplete"]].rename(columns={"pcc_incomplete": "DRIFTS-v2"})
        de = deletion_raw[np.isclose(deletion_raw["rate"], rate)][["seed", "pcc_incomplete"]].rename(columns={"pcc_incomplete": METHOD})
        paired = dr.merge(de, on="seed", validate="one_to_one").set_index("seed")
        result = paired_wilcoxon(paired, "DRIFTS-v2", METHOD)
        records.append({"rate": rate, "baseline": METHOD, **result})
    return pd.DataFrame(records)


def revised_13_baseline_stats(existing_raw: pd.DataFrame, deletion_raw: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat(
        [
            existing_raw[["rate", "seed", "method", "pcc_incomplete"]].copy(),
            deletion_raw[["rate", "seed", "method", "pcc_incomplete"]].copy(),
        ],
        ignore_index=True,
    )
    records = []
    baselines = ORIGINAL_BASELINES + [METHOD]
    for rate in RATES:
        group = combined[np.isclose(combined["rate"], rate)]
        pivot = group.pivot(index="seed", columns="method", values="pcc_incomplete")
        family = []
        for baseline in baselines:
            if baseline not in pivot.columns:
                raise RuntimeError(f"Missing baseline {baseline} at rate={rate}")
            result = paired_wilcoxon(pivot, "DRIFTS-v2", baseline)
            rec = {"rate": rate, "baseline": baseline, **result}
            records.append(rec)
            family.append(rec)
        adjusted = holm_adjust([rec["wilcoxon_p"] for rec in family])
        for rec, adj in zip(family, adjusted):
            rec["wilcoxon_p_holm_13"] = float(adj)
            rec["holm_family_size"] = 13
            rec["holm_family_definition"] = "13 incomplete-data baselines within this missingness rate"
    return pd.DataFrame(records)


def make_primary_30_table(existing_table: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    out = existing_table.copy()
    row30 = summary[np.isclose(summary["rate"], 0.30)].iloc[0]

    # Map flexibly onto the columns of the finalized table.
    new = {c: np.nan for c in out.columns}
    if "method" in out.columns:
        new["method"] = METHOD
    elif "Method" in out.columns:
        new["Method"] = METHOD
    if "category" in out.columns:
        new["category"] = "complete-column deletion baseline"
    elif "Category" in out.columns:
        new["Category"] = "complete-column deletion baseline"

    mappings = {
        "pcc_mean": row30["pcc_incomplete_mean"],
        "pcc_sd": row30["pcc_incomplete_sd"],
        "trustworthiness_mean": row30["trustworthiness_mean"],
        "trustworthiness_sd": row30["trustworthiness_sd"],
        "continuity_mean": row30["continuity_mean"],
        "continuity_sd": row30["continuity_sd"],
    }
    # Also support the exact title-cased variants used by some Phase-5 tables.
    aliases = {
        "PCC mean": "pcc_mean", "PCC SD": "pcc_sd",
        "trustworthiness mean": "trustworthiness_mean", "trustworthiness SD": "trustworthiness_sd",
        "continuity mean": "continuity_mean", "continuity SD": "continuity_sd",
    }
    for col, val in mappings.items():
        if col in new:
            new[col] = val
    for col, key in aliases.items():
        if col in new:
            new[col] = mappings[key]
    return pd.concat([out, pd.DataFrame([new])], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=HERE.parent)
    args = parser.parse_args()
    root = args.package_root.resolve()

    benchmark = root / "benchmark_results" / "final_evaluation" / "Cover_curved_9D_benchmark.csv"
    existing_raw_path = root / "benchmark_results" / "missingness" / "missingness_raw.csv"
    existing_stats_path = root / "statistical_outputs" / "missingness_stats.csv"
    existing_primary_path = root / "benchmark_results" / "final_tables" / "Table_1_final_30pct_benchmark.csv"
    outdir = root / "benchmark_results" / "deletion_baseline"
    outdir.mkdir(parents=True, exist_ok=True)

    if not benchmark.exists() or not existing_raw_path.exists():
        raise FileNotFoundError("Required finalized benchmark/raw missingness files are not present")

    X = standardized_benchmark(benchmark)
    existing_raw = pd.read_csv(existing_raw_path)
    validations = validate_existing_masks(existing_raw, X)
    deletion_raw = compute_baseline(X, existing_raw)
    summary = summarize(deletion_raw)
    pair_stats = deletion_vs_drifts(existing_raw, deletion_raw)
    revised_stats = revised_13_baseline_stats(existing_raw, deletion_raw)

    drifts_only = existing_raw[existing_raw["method"] == "DRIFTS-v2"].copy()
    compare_rows = []
    for rate in RATES:
        dg = drifts_only[np.isclose(drifts_only["rate"], rate)]
        bg = deletion_raw[np.isclose(deletion_raw["rate"], rate)]
        compare_rows.append({
            "rate": rate,
            "drifts_pcc_mean": float(dg["pcc_incomplete"].mean()),
            "drifts_pcc_sd": float(dg["pcc_incomplete"].std(ddof=1)),
            "deletion_pcc_mean": float(bg["pcc_incomplete"].mean()),
            "deletion_pcc_sd": float(bg["pcc_incomplete"].std(ddof=1)),
            "drifts_minus_deletion_pcc": float(dg["pcc_incomplete"].mean() - bg["pcc_incomplete"].mean()),
            "drifts_trustworthiness_mean": float(dg["trustworthiness"].mean()),
            "deletion_trustworthiness_mean": float(bg["trustworthiness"].mean()),
            "drifts_continuity_mean": float(dg["continuity"].mean()),
            "deletion_continuity_mean": float(bg["continuity"].mean()),
        })
    comparison = pd.DataFrame(compare_rows)

    deletion_raw.to_csv(outdir / "deletion_baseline_raw.csv", index=False)
    summary.to_csv(outdir / "deletion_baseline_summary.csv", index=False)
    pair_stats.to_csv(outdir / "deletion_baseline_vs_drifts_stats.csv", index=False)
    revised_stats.to_csv(outdir / "missingness_stats_with_deletion_13_baselines.csv", index=False)
    comparison.to_csv(outdir / "drifts_vs_deletion_summary.csv", index=False)
    pd.DataFrame(validations).to_csv(outdir / "mask_validation.csv", index=False)

    # Main comparison figure.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x = comparison["rate"].to_numpy() * 100.0
    ax.errorbar(x, comparison["drifts_pcc_mean"], yerr=comparison["drifts_pcc_sd"], marker="o", label="DRIFTS-v2")
    ax.errorbar(x, comparison["deletion_pcc_mean"], yerr=comparison["deletion_pcc_sd"], marker="s", linestyle="--", label="Delete4→Native5D")
    ax.set_xlabel("Missingness rate per incomplete coordinate (%)")
    ax.set_ylabel("Incomplete-row pairwise-distance PCC")
    ax.set_xticks(x)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "drifts_vs_deletion_pcc.png", dpi=300)
    fig.savefig(outdir / "drifts_vs_deletion_pcc.pdf")
    plt.close(fig)

    if existing_primary_path.exists():
        primary = pd.read_csv(existing_primary_path)
        make_primary_30_table(primary, summary).to_csv(outdir / "Table_1_final_30pct_benchmark_with_deletion.csv", index=False)

    # Preserve the original 12-baseline stats and document the distinction.
    audit = {
        "baseline_name": METHOD,
        "deleted_columns": INCOMPLETE,
        "retained_columns": RETAINED,
        "representation": "standardized native complete columns only; no fitting and no imputation",
        "reference_space": "standardized original 9D benchmark",
        "evaluation_rows": "same incomplete-row mask union as finalized benchmark for each rate and seed",
        "trustworthiness_k": 10,
        "continuity_k": 10,
        "rates": RATES,
        "seeds": SEEDS,
        "mask_conditions_verified": len(validations),
        "all_mask_hashes_match_finalized_raw": all(v["match"] for v in validations),
        "original_holm_file_preserved": str(existing_stats_path),
        "revised_holm_family_size": 13,
        "revised_holm_scope": "separately within each missingness rate",
        "notes": [
            "No DRIFTS model was trained or rerun.",
            "The baseline output is deterministic; rate/seed variation arises only because metrics are evaluated on the corresponding incomplete-row subsets.",
            "Runtime measures only native column selection/copy and should be interpreted descriptively.",
        ],
    }
    (outdir / "deletion_baseline_audit.json").write_text(json.dumps(audit, indent=2) + "\n")

    # Human-readable report.
    lines = [
        "# Delete-four-columns baseline",
        "",
        "Deleted columns: [1, 3, 6, 8]",
        "Retained columns: [0, 2, 4, 5, 7]",
        "Method: direct native 5D column selection; no imputation, training, PCA, KPCA, or UMAP.",
        "Metrics: pairwise-distance PCC, trustworthiness (k=10), continuity (k=10).",
        "Evaluation subsets: exactly the same incomplete rows used by the finalized benchmark for each rate/seed.",
        "",
        "## Summary",
        "",
        summary[["rate", "pcc_incomplete_mean", "pcc_incomplete_sd", "trustworthiness_mean", "trustworthiness_sd", "continuity_mean", "continuity_sd"]].to_markdown(index=False),
        "",
        "## Paired comparison: DRIFTS-v2 minus deletion baseline",
        "",
        pair_stats.to_markdown(index=False),
        "",
        "The original 12-baseline Holm analysis was not overwritten. A separate revised 13-baseline file is provided.",
    ]
    (outdir / "README.md").write_text("\n".join(lines) + "\n")

    # Remove the obsolete sentinel if present now that the baseline exists.
    sentinel = root / "benchmark_results" / "DELETION_BASELINE_NOT_YET_RUN.txt"
    if sentinel.exists():
        sentinel.unlink()

    print("Deletion baseline complete")
    print(summary[["rate", "pcc_incomplete_mean", "pcc_incomplete_sd", "trustworthiness_mean", "continuity_mean"]].to_string(index=False))
    print("\nDRIFTS-v2 minus deletion baseline:")
    print(pair_stats.to_string(index=False))
    print(f"\nOutputs: {outdir}")


if __name__ == "__main__":
    main()

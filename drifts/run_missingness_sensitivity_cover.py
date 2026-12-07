#!/usr/bin/env python3
"""Run frozen-UMAP missingness sensitivity experiments and paper figures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cover_analysis_common import (
    PROJECT_DIR,
    fit_reducer,
    impute_matrix,
    make_mask,
    run_drifts,
    save_json,
    standardized_benchmark,
    write_benchmark,
)
from geometry_metrics import bootstrap_mean_ci, geometry_metrics, holm_adjust, paired_wilcoxon


RATES = [0.10, 0.20, 0.30, 0.40, 0.50]
SEEDS = list(range(10))
IMPUTERS = [("Mean", "mean"), ("KNN", "knn"), ("MICE", "mice"), ("EM", "em")]
METHODS = [
    "Full PCA5", "Full KPCA5", "Full UMAP5 (tuned)",
    "Mean+PCA5", "Mean+KPCA5", "Mean+UMAP5 (tuned)",
    "KNN+PCA5", "KNN+KPCA5", "KNN+UMAP5 (tuned)",
    "MICE+PCA5", "MICE+KPCA5", "MICE+UMAP5 (tuned)",
    "EM+PCA5", "EM+KPCA5", "EM+UMAP5 (tuned)",
    "DRIFTS-v2",
]
CHECKPOINT_COLUMNS = [
    "rate", "seed", "method", "pcc_all", "pcc_incomplete",
    "trustworthiness", "continuity", "runtime", "n_complete_rows",
    "n_incomplete_rows", "n_masked_cells", "mask_sha256", "status",
    "error_type", "error_message",
]
GUARD_AUDIT_COLUMNS = [
    "rate", "seed", "stage", "n_training_rows", "n_validation_rows",
    "n_pairwise_distances", "pcc_guard_triggered", "reason", "event_count",
]


def load_configs(path: Path):
    frame = pd.read_csv(path)
    return {
        row.pipeline: {
            "n_neighbors": int(row.n_neighbors),
            "min_dist": float(row.min_dist),
            "spread": float(row.spread),
            "metric": row.metric,
            "n_components": int(row.n_components),
        }
        for row in frame.itertuples()
    }


def checkpoint_key(row):
    return (round(float(row["rate"]), 12), int(row["seed"]), str(row["method"]))


def load_checkpoint(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=CHECKPOINT_COLUMNS)
    frame = pd.read_csv(path)
    missing = [column for column in CHECKPOINT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missingness checkpoint is missing columns: {missing}")
    frame = frame[CHECKPOINT_COLUMNS].copy()
    frame["__key"] = frame.apply(checkpoint_key, axis=1)
    return frame.drop_duplicates("__key", keep="last").drop(columns="__key")


def atomic_write_csv(path: Path, frame: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", prefix=f".{path.name}.", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        frame.to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_checkpoint(path: Path, frame: pd.DataFrame):
    frame = frame[CHECKPOINT_COLUMNS].copy()
    frame["__key"] = frame.apply(checkpoint_key, axis=1)
    frame = frame.drop_duplicates("__key", keep="last").drop(columns="__key")
    atomic_write_csv(path, frame)


def append_failure_history(path: Path, row: dict):
    if row["status"] not in {"failed", "metric_undefined"}:
        return
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=CHECKPOINT_COLUMNS)
    atomic_write_csv(path, pd.concat([old, pd.DataFrame([row], columns=CHECKPOINT_COLUMNS)], ignore_index=True))


def upsert_checkpoint(path: Path, frame: pd.DataFrame, row: dict) -> pd.DataFrame:
    key = checkpoint_key(row)
    existing = frame[frame.apply(checkpoint_key, axis=1) == key] if not frame.empty else frame
    if not existing.empty:
        append_failure_history(path.parent / "missingness_failures.csv", existing.iloc[-1].to_dict())
    updated = pd.concat([frame, pd.DataFrame([row], columns=CHECKPOINT_COLUMNS)], ignore_index=True)
    write_checkpoint(path, updated)
    return load_checkpoint(path)


def condition_complete(frame: pd.DataFrame, rate: float, seed: int) -> bool:
    if frame.empty:
        return False
    done = frame[(frame.rate == rate) & (frame.seed == seed) & (frame.status == "ok")]
    return set(done.method) == set(METHODS)


def failure_row(rate, seed, method, n_complete, n_incomplete, n_masked, mask_sha256, runtime, error_type, error_message):
    return {
        "rate": rate, "seed": seed, "method": method,
        "pcc_all": np.nan, "pcc_incomplete": np.nan,
        "trustworthiness": np.nan, "continuity": np.nan,
        "runtime": runtime, "n_complete_rows": n_complete,
        "n_incomplete_rows": n_incomplete, "n_masked_cells": n_masked,
        "mask_sha256": mask_sha256, "status": "failed",
        "error_type": error_type, "error_message": error_message,
    }


def metric_row(rate, seed, method, X, Z, incomplete_rows, runtime, n_complete, n_masked, mask_sha256):
    context = f"method={method}, rate={rate}, seed={seed}"
    metrics_all = geometry_metrics(X, Z, None, k=10, context=context)
    metrics_incomplete = geometry_metrics(X, Z, incomplete_rows, k=10, context=context)
    pcc_values = [metrics_all["pcc"], metrics_incomplete["pcc"]]
    status = "ok"
    error_type = ""
    error_message = ""
    if any(not np.isfinite(value) for value in pcc_values):
        status = "metric_undefined"
        error_type = "constant_distance_vector"
        error_message = f"PCC undefined for finite input: {context}"
    return {
        "rate": rate, "seed": seed, "method": method,
        "pcc_all": metrics_all["pcc"], "pcc_incomplete": metrics_incomplete["pcc"],
        "trustworthiness": metrics_incomplete["trustworthiness"],
        "continuity": metrics_incomplete["continuity"], "runtime": runtime,
        "n_complete_rows": n_complete, "n_incomplete_rows": int(incomplete_rows.sum()),
        "n_masked_cells": n_masked, "mask_sha256": mask_sha256,
        "status": status, "error_type": error_type, "error_message": error_message,
    }


def append_guard_audit(path: Path, rate: float, seed: int, stages: list[dict], failure: str = ""):
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=GUARD_AUDIT_COLUMNS)
    if stages:
        records = [
            {
                "rate": rate, "seed": seed, "stage": int(stage["stage"]),
                "n_training_rows": stage.get("n_training_rows", np.nan),
                "n_validation_rows": stage.get("n_validation_rows", np.nan),
                "n_pairwise_distances": stage.get("n_pairwise_distances", np.nan),
                "pcc_guard_triggered": bool(stage.get("pcc_guard_triggered", False)),
                "reason": stage.get("pcc_guard_reason", ""),
                "event_count": int(stage.get("pcc_guard_event_count", 0)),
            }
            for stage in stages
        ]
    else:
        records = [{
            "rate": rate, "seed": seed, "stage": "unknown",
            "n_training_rows": np.nan, "n_validation_rows": np.nan,
            "n_pairwise_distances": np.nan, "pcc_guard_triggered": False,
            "reason": failure or "DRIFTS produced no stage diagnostics", "event_count": 0,
        }]
    additions = pd.DataFrame(records, columns=GUARD_AUDIT_COLUMNS)
    frame = pd.concat([existing, additions], ignore_index=True)
    frame = frame.drop_duplicates(["rate", "seed", "stage"], keep="last").sort_values(["rate", "seed", "stage"], key=lambda col: col.astype(str)).reset_index(drop=True)
    atomic_write_csv(path, frame)


def make_summary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = ["pcc_all", "pcc_incomplete", "trustworthiness_incomplete", "continuity_incomplete", "n_incomplete", "total_runtime_seconds"]
    for (rate, method), group in raw.groupby(["rate", "method"], sort=True):
        row = {"rate": rate, "method": method, "n_seeds": len(group)}
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_ci(values, seed=20260928 + int(round(rate * 1000)) + sum(ord(c) for c in method), n_boot=5000)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_median"] = float(np.median(values))
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def make_stats(raw: pd.DataFrame) -> pd.DataFrame:
    baseline_methods = [
        "Mean+PCA5", "KNN+PCA5", "MICE+PCA5", "EM+PCA5",
        "Mean+KPCA5", "KNN+KPCA5", "MICE+KPCA5", "EM+KPCA5",
        "Mean+UMAP5 (tuned)", "KNN+UMAP5 (tuned)", "MICE+UMAP5 (tuned)", "EM+UMAP5 (tuned)",
    ]
    records = []
    for rate, group in raw.groupby("rate", sort=True):
        pivot = group.pivot(index="seed", columns="method", values="pcc_incomplete")
        family = []
        for baseline in baseline_methods:
            if baseline not in pivot:
                continue
            result = paired_wilcoxon(pivot, "DRIFTS-v2", baseline)
            record = {"rate": rate, "baseline": baseline, **result}
            records.append(record)
            family.append(record)
        corrected = holm_adjust([row["wilcoxon_p"] for row in family])
        for record, adjusted in zip(family, corrected):
            record["wilcoxon_p_holm"] = float(adjusted)
    return pd.DataFrame(records)


def plot_metric(summary, output, metric, ylabel, selected_methods, ylim=(0.0, 1.0)):
    plt.figure(figsize=(8.5, 5.5))
    for method in selected_methods:
        frame = summary[summary.method == method].sort_values("rate")
        if frame.empty:
            continue
        plt.plot(frame.rate, frame[f"{metric}_mean"], marker="o", label=method)
        plt.fill_between(frame.rate, frame[f"{metric}_ci95_low"], frame[f"{metric}_ci95_high"], alpha=0.15)
    plt.xlabel("Missingness rate per incomplete coordinate")
    plt.ylabel(ylabel)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()


def make_figures(summary: pd.DataFrame, raw: pd.DataFrame, outdir: Path, best_umap: str):
    figures = outdir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    main_methods = ["DRIFTS-v2", "Mean+PCA5", "KNN+PCA5", "MICE+PCA5", "EM+PCA5", best_umap]
    plot_metric(summary, figures / "figure1_pcc_incomplete_rows.png", "pcc_incomplete", "Incomplete-row PCC", main_methods, (0.0, 1.0))
    plot_metric(summary, figures / "figure2_trustworthiness.png", "trustworthiness_incomplete", "Trustworthiness (k=10)", main_methods, (0.0, 1.0))
    plot_metric(summary, figures / "figure3_continuity.png", "continuity_incomplete", "Continuity (k=10)", main_methods, (0.0, 1.0))
    plot_metric(summary, figures / "figure4_runtime.png", "total_runtime_seconds", "Total runtime (seconds)", main_methods, (0.0, None))

    plt.figure(figsize=(8.5, 5.5))
    runtime = summary.groupby("method", as_index=False)["total_runtime_seconds_mean"].mean()
    pcc = summary.groupby("method", as_index=False)["pcc_incomplete_mean"].mean()
    scatter = runtime.merge(pcc, on="method")
    for _, row in scatter.iterrows():
        if row.method in main_methods:
            plt.scatter(row.total_runtime_seconds_mean, row.pcc_incomplete_mean, s=42)
            plt.annotate(row.method, (row.total_runtime_seconds_mean, row.pcc_incomplete_mean), fontsize=7, xytext=(4, 4), textcoords="offset points")
    plt.xlabel("Mean total runtime (seconds)")
    plt.ylabel("Mean incomplete-row PCC")
    plt.xlim(left=0.0)
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures / "figure5_pcc_vs_runtime.png", dpi=300)
    plt.close()


def run(args):
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    configs = load_configs(args.tuning_best.resolve())
    if args.figures_only:
        summary_path = outdir / "missingness_summary.csv"
        if not summary_path.exists():
            raise RuntimeError("--figures-only requires an existing missingness_summary.csv")
        summary = pd.read_csv(summary_path)
        tuning_frame = pd.read_csv(args.tuning_best.resolve())
        incomplete_umap = ["Mean+UMAP5", "KNN+UMAP5", "MICE+UMAP5", "EM+UMAP5"]
        tuning_frame = tuning_frame[tuning_frame.pipeline.isin(incomplete_umap)].sort_values("validation_pcc_mean", ascending=False)
        best_umap_pipeline = tuning_frame.iloc[0].pipeline + " (tuned)"
        make_figures(summary, summary, outdir, best_umap_pipeline)
        print(f"Figures regenerated in {outdir / 'figures'}", flush=True)
        return
    benchmark_file = write_benchmark(outdir, args.n, args.data_seed)
    X = standardized_benchmark(benchmark_file)
    if args.diagnostic and (args.rate is None or args.seed is None):
        raise ValueError("--diagnostic requires both --rate and --seed")
    rates = [args.rate] if args.rate is not None else ([0.30] if args.smoke else RATES)
    seeds = [args.seed] if args.seed is not None else ([0] if args.smoke else SEEDS)
    checkpoint_path = outdir / "missingness_checkpoint.csv"
    checkpoint = load_checkpoint(checkpoint_path)

    # Absorb one-time UMAP/Numba setup before sensitivity timing begins.
    fit_reducer(X, "umap", 0, configs["Full UMAP5"])

    for rate in rates:
        for seed in seeds:
            if args.resume and condition_complete(checkpoint, rate, seed):
                print(f"missingness rate={rate:.2f} seed={seed} skipped (checkpoint complete)", flush=True)
                continue
            Xm, mask, incomplete_rows = make_mask(X, seed, rate)
            n_complete = int(mask.all(axis=1).sum())
            n_incomplete = int(incomplete_rows.sum())
            n_masked = int((~mask).sum())
            mask_sha256 = hashlib.sha256(mask.tobytes()).hexdigest()
            successful = set(checkpoint[(checkpoint.rate == rate) & (checkpoint.seed == seed) & (checkpoint.status == "ok")].method) if not checkpoint.empty else set()

            def save_record(record):
                nonlocal checkpoint
                checkpoint = upsert_checkpoint(checkpoint_path, checkpoint, record)
                if args.diagnostic:
                    print(f"diagnostic method={record['method']} status={record['status']} rate={rate:.2f} seed={seed} error={record['error_message']}", flush=True)

            def skip_method(method):
                return args.resume and method in successful

            def run_reducer(method, Xi, reducer_name, runtime_prefix=0.0, umap_params=None):
                if skip_method(method):
                    return
                start = time.perf_counter()
                try:
                    Z = fit_reducer(Xi, reducer_name, seed, umap_params)
                    runtime = runtime_prefix + time.perf_counter() - start
                    record = metric_row(rate, seed, method, X, Z, incomplete_rows, runtime, n_complete, n_masked, mask_sha256)
                except FloatingPointError as exc:
                    runtime = runtime_prefix + time.perf_counter() - start
                    record = failure_row(rate, seed, method, n_complete, n_incomplete, n_masked, mask_sha256, runtime, "nonfinite_output", str(exc))
                except Exception as exc:
                    runtime = runtime_prefix + time.perf_counter() - start
                    record = failure_row(rate, seed, method, n_complete, n_incomplete, n_masked, mask_sha256, runtime, "algorithm_error", f"{type(exc).__name__}: {exc}")
                save_record(record)

            # DRIFTS is audited independently; a failure must not prevent baseline diagnostics.
            if not skip_method("DRIFTS-v2"):
                start = time.perf_counter()
                try:
                    drifts, drifts_runtime = run_drifts(benchmark_file, seed, rate, epochs=args.epochs)
                    if not np.array_equal(mask, drifts["mask"]):
                        raise RuntimeError(f"Mask mismatch at rate={rate}, seed={seed}")
                    append_guard_audit(outdir / "drifts_gradient_guard_audit.csv", rate, seed, drifts.get("stages", []))
                    record = metric_row(rate, seed, "DRIFTS-v2", X, drifts["final"], incomplete_rows, drifts_runtime, n_complete, n_masked, mask_sha256)
                except FloatingPointError as exc:
                    append_guard_audit(outdir / "drifts_gradient_guard_audit.csv", rate, seed, [], f"{type(exc).__name__}: {exc}")
                    record = failure_row(rate, seed, "DRIFTS-v2", n_complete, n_incomplete, n_masked, mask_sha256, time.perf_counter() - start, "nonfinite_output", f"method=DRIFTS-v2, rate={rate}, seed={seed}; {exc}")
                except Exception as exc:
                    append_guard_audit(outdir / "drifts_gradient_guard_audit.csv", rate, seed, [], f"{type(exc).__name__}: {exc}")
                    record = failure_row(rate, seed, "DRIFTS-v2", n_complete, n_incomplete, n_masked, mask_sha256, time.perf_counter() - start, "algorithm_error", f"method=DRIFTS-v2, rate={rate}, seed={seed}; {type(exc).__name__}: {exc}")
                save_record(record)

            run_reducer("Full PCA5", X, "pca")
            run_reducer("Full KPCA5", X, "kpca")
            run_reducer("Full UMAP5 (tuned)", X, "umap", umap_params=configs["Full UMAP5"])

            for label, imputer_name in IMPUTERS:
                methods = [f"{label}+PCA5", f"{label}+KPCA5", f"{label}+UMAP5 (tuned)"]
                if all(skip_method(method) for method in methods):
                    continue
                imp_start = time.perf_counter()
                try:
                    Xi, _ = impute_matrix(Xm, imputer_name, seed)
                    imp_elapsed = time.perf_counter() - imp_start
                    if not np.isfinite(Xi).all():
                        raise FloatingPointError(
                            f"Non-finite imputation output: method={label}, rate={rate}, seed={seed}, "
                            f"nan={int(np.isnan(Xi).sum())}, posinf={int(np.isposinf(Xi).sum())}, neginf={int(np.isneginf(Xi).sum())}"
                        )
                except FloatingPointError as exc:
                    for method in methods:
                        if not skip_method(method):
                            save_record(failure_row(rate, seed, method, n_complete, n_incomplete, n_masked, mask_sha256, time.perf_counter() - imp_start, "nonfinite_imputation", str(exc)))
                    continue
                except Exception as exc:
                    for method in methods:
                        if not skip_method(method):
                            save_record(failure_row(rate, seed, method, n_complete, n_incomplete, n_masked, mask_sha256, time.perf_counter() - imp_start, "imputation_error", f"{type(exc).__name__}: {exc}"))
                    continue
                run_reducer(methods[0], Xi, "pca", imp_elapsed)
                run_reducer(methods[1], Xi, "kpca", imp_elapsed)
                run_reducer(methods[2], Xi, "umap", imp_elapsed, configs[f"{label}+UMAP5"])

            print(f"missingness rate={rate:.2f} seed={seed} complete={n_complete} incomplete={n_incomplete}", flush=True)
            if args.diagnostic:
                print(checkpoint[checkpoint.rate.eq(rate) & checkpoint.seed.eq(seed)].to_string(index=False), flush=True)
                return

    rows = checkpoint[checkpoint.status == "ok"].copy()
    if rows.empty:
        raise RuntimeError("No successful missingness results are available in the checkpoint.")
    expected_keys = {(rate, seed, method) for rate in rates for seed in seeds for method in METHODS}
    actual_keys = {checkpoint_key(row) for _, row in rows.iterrows()}
    missing_keys = expected_keys - actual_keys
    if missing_keys:
        failed = checkpoint[checkpoint.status != "ok"]
        failed.to_csv(outdir / "missingness_failures.csv", index=False)
        raise RuntimeError(f"Missingness incomplete: {len(missing_keys)} method conditions remain; see {outdir / 'missingness_failures.csv'}")
    rows["n_incomplete"] = rows["n_incomplete_rows"]
    rows["trustworthiness_incomplete"] = rows["trustworthiness"]
    rows["continuity_incomplete"] = rows["continuity"]
    rows["total_runtime_seconds"] = rows["runtime"]
    raw = rows
    summary = make_summary(raw)
    stats = make_stats(raw)
    runtime = summary[["rate", "method", "n_seeds", "total_runtime_seconds_mean", "total_runtime_seconds_sd", "total_runtime_seconds_median", "total_runtime_seconds_ci95_low", "total_runtime_seconds_ci95_high"]]
    raw.to_csv(outdir / "missingness_raw.csv", index=False)
    summary.to_csv(outdir / "missingness_summary.csv", index=False)
    stats.to_csv(outdir / "missingness_stats.csv", index=False)
    runtime.to_csv(outdir / "missingness_runtime.csv", index=False)

    incomplete_umap = ["Mean+UMAP5", "KNN+UMAP5", "MICE+UMAP5", "EM+UMAP5"]
    best_umap_key = max(incomplete_umap, key=lambda key: configs[key]["n_neighbors"] * 0 + 0)  # replaced below from tuning file
    tuning_frame = pd.read_csv(args.tuning_best.resolve())
    tuning_frame = tuning_frame[tuning_frame.pipeline.isin(incomplete_umap)].sort_values("validation_pcc_mean", ascending=False)
    best_umap_pipeline = tuning_frame.iloc[0].pipeline + " (tuned)"
    make_figures(summary, raw, outdir, best_umap_pipeline)
    save_json(outdir / "missingness_definition.json", {"data_seed": args.data_seed, "rates": rates, "masking_seeds": seeds, "incomplete_indices": [1, 3, 6, 8], "umap_tuning_best_file": str(args.tuning_best.resolve()), "best_tuned_umap_for_figures": best_umap_pipeline, "bootstrap_replicates": 5000, "continuity_k": 10, "trustworthiness_k": 10})
    print(summary.to_string(index=False))
    print(stats.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=PROJECT_DIR / "cover_curved_final_analysis" / "missingness")
    parser.add_argument("--tuning-best", type=Path, default=PROJECT_DIR / "cover_curved_final_analysis" / "umap_tuning" / "umap_tuning_best_configs.csv")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--data-seed", type=int, default=321)
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--rate", type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()

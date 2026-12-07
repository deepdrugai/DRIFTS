#!/usr/bin/env python3
"""CPU runtime benchmark for DRIFTS and the complete baseline pipelines."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cover_analysis_common import (
    DEFAULT_UMAP,
    PROJECT_DIR,
    fit_reducer,
    impute_matrix,
    make_mask,
    run_drifts,
    save_json,
    standardized_benchmark,
    write_benchmark,
    environment_metadata,
)


IMPUTERS = [("Mean", "mean"), ("KNN", "knn"), ("MICE", "mice"), ("EM", "em")]
REDUCERS = [("PCA5", "pca"), ("KPCA5", "kpca"), ("tuned UMAP5", "umap")]


def config_from_row(row) -> dict:
    return {
        "n_neighbors": int(row.n_neighbors),
        "min_dist": float(row.min_dist),
        "spread": float(row.spread),
        "metric": row.metric,
        "n_components": int(row.n_components),
    }


def load_configs(path: Path) -> dict[str, dict]:
    frame = pd.read_csv(path)
    return {row.pipeline: config_from_row(row) for row in frame.itertuples()}


def timed_reducer(X, reducer, seed, params=None):
    start = time.perf_counter()
    fit_reducer(X, reducer, seed, params)
    return time.perf_counter() - start


def cold_umap_subprocess(X, params, seed) -> float:
    with tempfile.NamedTemporaryFile(suffix=".npy") as handle:
        np.save(handle, X)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--cold-child",
            "--cold-input",
            handle.name,
            "--cold-seed",
            str(seed),
            "--cold-params",
            json.dumps(params),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    return float(result.stdout.strip().splitlines()[-1])


def warm_umap_runtime(X, params, seed) -> float:
    # The unmeasured call absorbs Numba compilation and any first-call setup.
    fit_reducer(X, "umap", seed, params)
    start = time.perf_counter()
    fit_reducer(X, "umap", seed, params)
    return time.perf_counter() - start


def record_row(rows, repetition, method, category, imputation_seconds, reduction_seconds, total_seconds, cold_seconds=np.nan, warm_seconds=np.nan):
    rows.append(
        {
            "repetition": repetition,
            "method": method,
            "category": category,
            "imputation_seconds": imputation_seconds,
            "reduction_fit_transform_seconds": reduction_seconds,
            "total_runtime_seconds": total_seconds,
            "cold_start_runtime_seconds": cold_seconds,
            "warm_runtime_seconds": warm_seconds,
        }
    )


def run_benchmark(args):
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    tuning_path = args.tuning_best.resolve()
    configs = load_configs(tuning_path)
    benchmark_file = write_benchmark(outdir, args.n, args.data_seed)
    X = standardized_benchmark(benchmark_file)
    default = dict(DEFAULT_UMAP)
    default["n_components"] = 5
    rows = []
    repetitions = 1 if args.smoke else args.repetitions

    for repetition in range(repetitions):
        seed = repetition
        Xm, _, _ = make_mask(X, seed, args.rate)

        start = time.perf_counter()
        fit_reducer(X, "pca", seed)
        reduction = time.perf_counter() - start
        record_row(rows, repetition, "Full PCA5", "complete reference", 0.0, reduction, reduction)

        start = time.perf_counter()
        fit_reducer(X, "kpca", seed)
        reduction = time.perf_counter() - start
        record_row(rows, repetition, "Full KPCA5", "complete reference", 0.0, reduction, reduction)

        cold = cold_umap_subprocess(X, configs["Full UMAP5"], seed)
        warm = warm_umap_runtime(X, configs["Full UMAP5"], seed)
        record_row(rows, repetition, "Full UMAP5 (tuned)", "complete reference", 0.0, warm, warm, cold, warm)

        for imputer_label, imputer_name in IMPUTERS:
            for reducer_label, reducer_name in REDUCERS:
                start = time.perf_counter()
                Xi, _ = impute_matrix(Xm, imputer_name, seed)
                imputation = time.perf_counter() - start
                if reducer_name == "umap":
                    config = configs[f"{imputer_label}+UMAP5"]
                    cold = cold_umap_subprocess(Xi, config, seed)
                    warm = warm_umap_runtime(Xi, config, seed)
                    reduction = warm
                    total = imputation + warm
                    record_row(rows, repetition, f"{imputer_label}+UMAP5 (tuned)", "incomplete pipeline", imputation, reduction, total, cold, warm)
                else:
                    reduction = timed_reducer(Xi, reducer_name, seed)
                    record_row(rows, repetition, f"{imputer_label}+{reducer_label}", "incomplete pipeline", imputation, reduction, imputation + reduction)

        start = time.perf_counter()
        _, drifts_time = run_drifts(benchmark_file, seed, args.rate, epochs=args.epochs)
        # The existing DRIFTS run includes training, stage selection, and final transformation.
        _ = time.perf_counter() - start
        record_row(rows, repetition, "DRIFTS-v2", "proposed method", 0.0, drifts_time, drifts_time)
        print(f"runtime repetition {repetition} complete", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(outdir / "runtime_raw.csv", index=False)
    summary = (
        raw.groupby(["method", "category"], as_index=False)
        .agg(
            mean_runtime_seconds=("total_runtime_seconds", "mean"),
            sd_runtime_seconds=("total_runtime_seconds", lambda x: x.std(ddof=1)),
            median_runtime_seconds=("total_runtime_seconds", "median"),
            min_runtime_seconds=("total_runtime_seconds", "min"),
            max_runtime_seconds=("total_runtime_seconds", "max"),
            mean_imputation_seconds=("imputation_seconds", "mean"),
            mean_reduction_seconds=("reduction_fit_transform_seconds", "mean"),
            mean_cold_start_seconds=("cold_start_runtime_seconds", "mean"),
            mean_warm_runtime_seconds=("warm_runtime_seconds", "mean"),
        )
        .sort_values("mean_runtime_seconds")
    )
    summary.to_csv(outdir / "runtime_summary.csv", index=False)

    performance_path = outdir.parent / "final_evaluation" / "umap_final_summary.csv"
    if performance_path.exists():
        performance = pd.read_csv(performance_path)
        performance = performance.rename(columns={"method": "method"})
        table = summary.merge(performance, on="method", how="left")
        table[["method", "pcc_mean", "trustworthiness_mean", "continuity_mean", "mean_runtime_seconds"]].to_csv(outdir / "runtime_performance.csv", index=False)

    metadata = environment_metadata()
    metadata.update({"data_seed": args.data_seed, "rate": args.rate, "repetitions": repetitions, "timing": "time.perf_counter; CSV and plotting excluded", "umap_warm_runtime_is_primary": True, "tuning_best_file": str(tuning_path)})
    save_json(outdir / "runtime_environment.json", metadata)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=PROJECT_DIR / "cover_curved_final_analysis" / "runtime")
    parser.add_argument("--tuning-best", type=Path, default=PROJECT_DIR / "cover_curved_final_analysis" / "umap_tuning" / "umap_tuning_best_configs.csv")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--data-seed", type=int, default=321)
    parser.add_argument("--rate", type=float, default=0.30)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cold-child", action="store_true")
    parser.add_argument("--cold-input", type=Path)
    parser.add_argument("--cold-seed", type=int, default=0)
    parser.add_argument("--cold-params", type=str)
    args = parser.parse_args()
    if args.cold_child:
        X = np.load(args.cold_input)
        params = json.loads(args.cold_params)
        start = time.perf_counter()
        fit_reducer(X, "umap", args.cold_seed, params)
        print(time.perf_counter() - start)
        return
    run_benchmark(args)


if __name__ == "__main__":
    main()

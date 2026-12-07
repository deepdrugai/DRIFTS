#!/usr/bin/env python3
"""Checkpointed, resumable UMAP tuning and frozen final evaluation."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cover_analysis_common import (
    DEFAULT_UMAP,
    INCOMPLETE,
    PROJECT_DIR,
    fit_reducer,
    impute_matrix,
    make_mask,
    run_drifts,
    save_json,
    standardized_benchmark,
    write_benchmark,
)
from geometry_metrics import geometry_metrics


PIPELINES = ["Full UMAP5", "Mean+UMAP5", "KNN+UMAP5", "MICE+UMAP5", "EM+UMAP5"]
IMPUTER_FOR = {
    "Mean+UMAP5": "mean",
    "KNN+UMAP5": "knn",
    "MICE+UMAP5": "mice",
    "EM+UMAP5": "em",
}
GRID = {
    "n_neighbors": [5, 10, 15, 30, 50, 75, 100, 150, 200],
    "min_dist": [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.80],
    "spread": [0.5, 1.0, 2.0],
    "metric": ["euclidean"],
    "n_components": [5],
}
CHECKPOINT_COLUMNS = [
    "search_stage", "pipeline", "config_id", "n_neighbors", "min_dist", "spread",
    "metric", "n_components", "tuning_data_seed", "masking_seed", "missing_rate",
    "pcc", "trustworthiness", "continuity", "fit_runtime_seconds", "status", "error_message",
]
INVALID_AUDIT_COLUMNS = [
    "search_stage", "pipeline", "config_id", "n_neighbors", "min_dist", "spread",
    "metric", "n_components", "reason_excluded",
]
KEY_COLUMNS = [
    "search_stage", "pipeline", "n_neighbors", "min_dist", "spread", "metric",
    "n_components", "tuning_data_seed", "masking_seed", "missing_rate",
]


def config_key(config: dict) -> str:
    return json.dumps({k: config[k] for k in ["n_neighbors", "min_dist", "spread", "metric", "n_components"]}, sort_keys=True, separators=(",", ":"))


def validate_config(config: dict) -> tuple[bool, str]:
    """Validate UMAP's mathematical hyperparameter constraints before fitting."""
    if float(config["min_dist"]) > float(config["spread"]):
        return False, "min_dist must be less than or equal to spread"
    return True, ""


def invalid_audit_record(stage: str, pipeline: str, config_id: int, config: dict, reason: str) -> dict:
    return {
        "search_stage": stage,
        "pipeline": pipeline,
        "config_id": config_id,
        "n_neighbors": config["n_neighbors"],
        "min_dist": config["min_dist"],
        "spread": config["spread"],
        "metric": config["metric"],
        "n_components": config["n_components"],
        "reason_excluded": reason,
    }


def split_valid_configs(configs_by_pipeline: dict[str, list[tuple[int, dict]]], stage: str):
    valid = {}
    invalid = []
    for pipeline, configs in configs_by_pipeline.items():
        valid[pipeline] = []
        for config_id, config in configs:
            is_valid, reason = validate_config(config)
            if is_valid:
                valid[pipeline].append((config_id, config))
            else:
                invalid.append(invalid_audit_record(stage, pipeline, config_id, config, reason))
    return valid, invalid


def write_invalid_config_audit(path: Path, records: list[dict]):
    if not records and not path.exists():
        return
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=INVALID_AUDIT_COLUMNS)
    additions = pd.DataFrame(records, columns=INVALID_AUDIT_COLUMNS) if records else pd.DataFrame(columns=INVALID_AUDIT_COLUMNS)
    frame = pd.concat([existing, additions], ignore_index=True)
    frame = frame[INVALID_AUDIT_COLUMNS].drop_duplicates(
        ["search_stage", "pipeline", "config_id", "n_neighbors", "min_dist", "spread", "metric", "n_components"],
        keep="last",
    ).sort_values(["search_stage", "pipeline", "config_id"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", prefix=f".{path.name}.", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        frame.to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def all_grid_configs() -> list[dict]:
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]


def choose_stage_a(count: int, seed: int) -> list[dict]:
    configs = all_grid_configs()
    default = dict(DEFAULT_UMAP)
    default["n_components"] = 5
    default_key = config_key(default)
    rng = np.random.default_rng(seed)
    selected = {default_key: default}
    remaining = [c for c in configs if config_key(c) != default_key]
    count = min(count, len(configs))
    if count > 1:
        if count == 48:
            indices = rng.choice(len(remaining), size=min(count - 1, len(remaining)), replace=False)
        else:
            indices = rng.permutation(len(remaining))[: min(count - 1, len(remaining))]
        for idx in indices:
            config = remaining[int(idx)]
            selected[config_key(config)] = config
    return list(selected.values())


def local_configs(center: dict, max_count: int, pipeline: str | None = None, audit: list[dict] | None = None, id_base: int = 0) -> list[dict]:
    neighbor_values = GRID["n_neighbors"]
    min_values = GRID["min_dist"]
    spread_values = GRID["spread"]

    def nearby(values, value):
        index = values.index(value)
        return values[max(0, index - 1) : min(len(values), index + 2)]

    candidates = []
    for n_neighbors, min_dist, spread in itertools.product(
        nearby(neighbor_values, center["n_neighbors"]),
        nearby(min_values, center["min_dist"]),
        nearby(spread_values, center["spread"]),
    ):
        candidate = {"n_neighbors": n_neighbors, "min_dist": min_dist, "spread": spread, "metric": "euclidean", "n_components": 5}
        distance = (
            abs(neighbor_values.index(n_neighbors) - neighbor_values.index(center["n_neighbors"]))
            + abs(min_values.index(min_dist) - min_values.index(center["min_dist"]))
            + abs(spread_values.index(spread) - spread_values.index(center["spread"]))
        )
        candidates.append((distance, config_key(candidate), candidate))
    candidates.sort(key=lambda item: (item[0], item[1]))
    selected = []
    for candidate_index, (_, _, config) in enumerate(candidates):
        is_valid, reason = validate_config(config)
        if not is_valid:
            if audit is not None and pipeline is not None:
                audit.append(invalid_audit_record("B", pipeline, id_base + candidate_index, config, reason))
            continue
        selected.append(config)
        if len(selected) == max_count:
            break
    return selected


def checkpoint_key(row: dict | pd.Series) -> tuple:
    return (
        str(row["search_stage"]), str(row["pipeline"]), int(row["n_neighbors"]), round(float(row["min_dist"]), 12),
        round(float(row["spread"]), 12), str(row["metric"]), int(row["n_components"]), int(row["tuning_data_seed"]),
        int(row["masking_seed"]), round(float(row["missing_rate"]), 12),
    )


def empty_checkpoint() -> pd.DataFrame:
    return pd.DataFrame(columns=CHECKPOINT_COLUMNS)


def load_checkpoint(path: Path) -> pd.DataFrame:
    if not path.exists():
        return empty_checkpoint()
    frame = pd.read_csv(path)
    missing = [column for column in CHECKPOINT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Checkpoint {path} is missing required columns: {missing}")
    frame = frame[CHECKPOINT_COLUMNS].copy()
    frame["__key"] = frame.apply(checkpoint_key, axis=1)
    frame = frame.drop_duplicates("__key", keep="last").drop(columns="__key")
    return frame


def atomic_write_checkpoint(path: Path, frame: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = frame[CHECKPOINT_COLUMNS].copy()
    frame["__key"] = frame.apply(checkpoint_key, axis=1)
    frame = frame.drop_duplicates("__key", keep="last").drop(columns="__key")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", prefix=f".{path.name}.", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        frame.to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def classify_invalid_checkpoint_rows(path: Path, frame: pd.DataFrame) -> pd.DataFrame:
    """Reclassify previously recorded UMAP constraint failures without deleting rows."""
    if frame.empty:
        return frame
    invalid = (
        frame["status"].eq("failed")
        & (pd.to_numeric(frame["min_dist"]) > pd.to_numeric(frame["spread"]))
    )
    if invalid.any():
        frame = frame.copy()
        frame.loc[invalid, "status"] = "invalid_config"
        atomic_write_checkpoint(path, frame)
        return load_checkpoint(path)
    return frame


def append_checkpoint(path: Path, row: dict, current: pd.DataFrame) -> pd.DataFrame:
    updated = pd.DataFrame([row], columns=CHECKPOINT_COLUMNS) if current.empty else pd.concat([current, pd.DataFrame([row])], ignore_index=True)
    atomic_write_checkpoint(path, updated)
    return load_checkpoint(path)


def checkpoint_success_keys(frame: pd.DataFrame) -> set[tuple]:
    if frame.empty:
        return set()
    return {checkpoint_key(row) for _, row in frame[frame.status == "ok"].iterrows()}


def checkpoint_to_tuning_rows(frame: pd.DataFrame) -> list[dict]:
    rows = []
    frame = frame[frame.status != "invalid_config"]
    for _, row in frame.iterrows():
        rows.append({
            "pipeline": row.pipeline,
            "stage": row.search_stage,
            "config_id": row.config_id,
            "config_key": config_key({"n_neighbors": int(row.n_neighbors), "min_dist": float(row.min_dist), "spread": float(row.spread), "metric": row.metric, "n_components": int(row.n_components)}),
            "n_neighbors": int(row.n_neighbors), "min_dist": float(row.min_dist), "spread": float(row.spread),
            "metric": row.metric, "n_components": int(row.n_components), "mask_seed": int(row.masking_seed),
            "rate": float(row.missing_rate), "n_incomplete": np.nan, "status": row.status, "error": row.error_message,
            "pcc": row.pcc, "trustworthiness": row.trustworthiness, "continuity": row.continuity,
            "umap_fit_transform_seconds": row.fit_runtime_seconds,
        })
    return rows


def aggregate_tuning(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame()
    group_cols = ["pipeline", "stage", "config_key", "n_neighbors", "min_dist", "spread", "metric", "n_components"]
    summary = frame.groupby(group_cols, as_index=False).agg(
        validation_pcc_mean=("pcc", "mean"),
        validation_pcc_sd=("pcc", lambda x: x.std(ddof=1) if len(x) > 1 else 0.0),
        trustworthiness_mean=("trustworthiness", "mean"),
        trustworthiness_sd=("trustworthiness", lambda x: x.std(ddof=1) if len(x) > 1 else 0.0),
        continuity_mean=("continuity", "mean"),
        continuity_sd=("continuity", lambda x: x.std(ddof=1) if len(x) > 1 else 0.0),
        n_validation_seeds=("mask_seed", "nunique"),
        n_failures=("status", lambda x: int((x != "ok").sum())),
    )
    return summary.sort_values(["pipeline", "validation_pcc_mean"], ascending=[True, False]).reset_index(drop=True)


def best_configs(summary: pd.DataFrame) -> pd.DataFrame:
    picks = []
    for pipeline, group in summary.groupby("pipeline", sort=True):
        group = group[group.validation_pcc_mean.notna()]
        if group.empty:
            raise RuntimeError(f"No valid UMAP configuration for {pipeline}")
        group = group.sort_values(["validation_pcc_mean", "trustworthiness_mean", "continuity_mean", "config_key"], ascending=[False, False, False, True])
        row = group.iloc[0].to_dict()
        row["selection_rule"] = "highest mean validation PCC; trustworthiness/continuity only exact-tie break-ties"
        picks.append(row)
    return pd.DataFrame(picks)


def prepare_cache(X: np.ndarray, pipelines: list[str], mask_seeds: list[int], rate: float) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    cache = {}
    for pipeline in pipelines:
        for mask_seed in mask_seeds:
            Xm, _, incomplete_rows = make_mask(X, mask_seed, rate)
            if pipeline == "Full UMAP5":
                Xi = X
            else:
                Xi, _ = impute_matrix(Xm, IMPUTER_FOR[pipeline], mask_seed)
            cache[(pipeline, mask_seed)] = (Xi, incomplete_rows)
    return cache


def expected_plan(stage: str, pipelines: list[str], configs_by_pipeline: dict[str, list[tuple[int, dict]]], mask_seeds: list[int], data_seed: int, rate: float) -> list[dict]:
    plan = []
    for pipeline in pipelines:
        for config_id, config in configs_by_pipeline[pipeline]:
            for masking_seed in mask_seeds:
                plan.append({"search_stage": stage, "pipeline": pipeline, "config_id": config_id, **config, "tuning_data_seed": data_seed, "masking_seed": masking_seed, "missing_rate": rate})
    return plan


def print_progress(stage, fit_index, total, row, completed, fit_times, started):
    median_runtime = float(np.median(fit_times)) if fit_times else 0.0
    remaining = max(0, total - completed)
    eta = median_runtime * remaining
    pcc = "nan" if not np.isfinite(row["pcc"]) else f"{row['pcc']:.6f}"
    tw = "nan" if not np.isfinite(row["trustworthiness"]) else f"{row['trustworthiness']:.6f}"
    cont = "nan" if not np.isfinite(row["continuity"]) else f"{row['continuity']:.6f}"
    print(
        "[UMAP TUNING] "
        f"stage={stage} fit={fit_index}/{total} pipeline={row['pipeline']} "
        f"n_neighbors={row['n_neighbors']} min_dist={row['min_dist']:.2f} spread={row['spread']:.1f} "
        f"seed={row['masking_seed']} PCC={pcc} TW={tw} CONT={cont} "
        f"runtime={row['fit_runtime_seconds']:.3f}s completed={completed} remaining={remaining} ETA={eta:.1f}s",
        flush=True,
    )


def execute_plan(plan: list[dict], X: np.ndarray, cache: dict, checkpoint_path: Path, checkpoint: pd.DataFrame, resume: bool, force: bool, log_every: int) -> tuple[pd.DataFrame, int, int]:
    successes = checkpoint_success_keys(checkpoint)
    plan_keys = {checkpoint_key(row) for row in plan}
    already = 0 if force else len(successes & plan_keys)
    total = len(plan)
    fit_times = list(checkpoint.loc[checkpoint["status"] == "ok", "fit_runtime_seconds"].dropna().astype(float)) if not checkpoint.empty else []
    started = time.perf_counter()
    for fit_index, request in enumerate(plan, 1):
        key = checkpoint_key(request)
        if resume and not force and key in successes:
            continue
        status = "ok"
        error = ""
        is_valid, reason = validate_config(request)
        start = time.perf_counter()
        if not is_valid:
            status = "invalid_config"
            error = reason
            elapsed = 0.0
            metrics = {"pcc": np.nan, "trustworthiness": np.nan, "continuity": np.nan}
        else:
            Xi, incomplete_rows = cache[(request["pipeline"], request["masking_seed"])]
            try:
                umap_params = {key: request[key] for key in ["n_neighbors", "min_dist", "spread", "metric", "n_components"]}
                Z = fit_reducer(Xi, "umap", request["masking_seed"], umap_params)
                elapsed = time.perf_counter() - start
                metrics = geometry_metrics(X, Z, incomplete_rows, k=10)
            except Exception as exc:
                status = "failed"
                error = f"{type(exc).__name__}: {exc}"
                elapsed = time.perf_counter() - start
                metrics = {"pcc": np.nan, "trustworthiness": np.nan, "continuity": np.nan}
        row = {**request, "pcc": metrics["pcc"], "trustworthiness": metrics["trustworthiness"], "continuity": metrics["continuity"], "fit_runtime_seconds": elapsed, "status": status, "error_message": error}
        checkpoint = append_checkpoint(checkpoint_path, row, checkpoint)
        if status == "ok":
            successes.add(key)
            fit_times.append(elapsed)
            already += 1
        if fit_index % max(1, log_every) == 0 or fit_index == total:
            print_progress(request["search_stage"], fit_index, total, row, already, fit_times, started)
    return checkpoint, already, total


def ensure_benchmark(outdir: Path, n: int, data_seed: int) -> Path:
    path = outdir / "Cover_curved_9D_benchmark.csv"
    return path if path.exists() else write_benchmark(outdir, n, data_seed)


def write_definition(path: Path, args, checkpoint_path: Path, stage_a_count: int, stage_b_estimate: int | None, completed: int, expected_a: int, expected_b: int | None, invalid_count: int = 0):
    definition = {
        "tuning_data_seed": args.data_seed,
        "tuning_masking_seeds": args.mask_seeds,
        "n": args.n,
        "rate": args.rate,
        "incomplete_indices": INCOMPLETE,
        "stage_a": {"strategy": "fixed reproducible random subset plus default", "count_per_pipeline": stage_a_count, "random_seed_base": 20260928, "expected_fits": expected_a},
        "stage_b": {"strategy": "local Cartesian neighborhood around top Stage-A configurations", "top_configs_per_pipeline": args.local_top, "max_local_configs_per_center": args.local_max, "estimated_configs": stage_b_estimate, "expected_fits": expected_b},
        "grid": GRID,
        "validity_constraints": {
            "umap": "min_dist <= spread",
            "invalid_config_status": "invalid_config",
            "invalid_configs_excluded_from_ranking_and_stage_B": True,
            "invalid_config_audit": str(path.parent / "umap_invalid_configs.csv"),
            "invalid_config_records": invalid_count,
        },
        "selection": "highest mean validation pairwise-distance PCC; trustworthiness and continuity only exact PCC tie-breakers",
        "checkpoint": str(checkpoint_path),
        "completed_successful_fits_at_write": completed,
        "final_evaluation_data_seed": args.final_data_seed,
        "final_evaluation_masking_seeds": args.final_seeds,
    }
    save_json(path, definition)


def final_evaluation(outdir: Path, benchmark_file: Path, configs: dict[str, dict], seeds: list[int], rate: float, epochs: int):
    rows = []
    default = dict(DEFAULT_UMAP)
    default["n_components"] = 5
    for seed in seeds:
        drifts, drifts_time = run_drifts(benchmark_file, seed, rate, epochs=epochs)
        X = drifts["orig"]
        Xm, mask, incomplete_rows = make_mask(X, seed, rate)
        if not np.array_equal(mask, drifts["mask"]):
            raise RuntimeError(f"Mask mismatch for seed {seed}")
        representations = {"Full PCA5": fit_reducer(X, "pca", seed), "Full KPCA5": fit_reducer(X, "kpca", seed), "DRIFTS-v2": drifts["final"]}
        for method, imputer_name in [("Mean", "mean"), ("KNN", "knn"), ("MICE", "mice"), ("EM", "em")]:
            Xi, _ = impute_matrix(Xm, imputer_name, seed)
            representations[f"{method}+PCA5"] = fit_reducer(Xi, "pca", seed)
            representations[f"{method}+KPCA5"] = fit_reducer(Xi, "kpca", seed)
            representations[f"{method}+UMAP5 (default)"] = fit_reducer(Xi, "umap", seed, default)
            representations[f"{method}+UMAP5 (tuned)"] = fit_reducer(Xi, "umap", seed, configs[f"{method}+UMAP5"])
        representations["Full UMAP5 (default)"] = fit_reducer(X, "umap", seed, default)
        representations["Full UMAP5 (tuned)"] = fit_reducer(X, "umap", seed, configs["Full UMAP5"])
        for method, Z in representations.items():
            rows.append({"seed": seed, "rate": rate, "method": method, "n_incomplete": int(incomplete_rows.sum()), "drifts_runtime_seconds": drifts_time if method == "DRIFTS-v2" else np.nan, **geometry_metrics(X, Z, incomplete_rows, k=10)})
    raw = pd.DataFrame(rows)
    summary = raw.groupby("method", as_index=False).agg(
        pcc_mean=("pcc", "mean"), pcc_sd=("pcc", lambda x: x.std(ddof=1)),
        trustworthiness_mean=("trustworthiness", "mean"), trustworthiness_sd=("trustworthiness", lambda x: x.std(ddof=1)),
        continuity_mean=("continuity", "mean"), continuity_sd=("continuity", lambda x: x.std(ddof=1)),
    ).sort_values("pcc_mean", ascending=False)
    raw.to_csv(outdir / "umap_final_raw.csv", index=False)
    summary.to_csv(outdir / "umap_final_summary.csv", index=False)
    return raw, summary


def load_frozen_configs(path: Path) -> dict[str, dict]:
    frame = pd.read_csv(path)
    return {row.pipeline: {"n_neighbors": int(row.n_neighbors), "min_dist": float(row.min_dist), "spread": float(row.spread), "metric": row.metric, "n_components": int(row.n_components)} for row in frame.itertuples()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=PROJECT_DIR / "cover_curved_final_analysis" / "umap_tuning")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--data-seed", type=int, default=999)
    parser.add_argument("--mask-seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    parser.add_argument("--rate", type=float, default=0.30)
    parser.add_argument("--stage-a-count", type=int, default=48)
    parser.add_argument("--local-top", type=int, default=3)
    parser.add_argument("--local-max", type=int, default=20)
    parser.add_argument("--final-seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--final-data-seed", type=int, default=321)
    parser.add_argument("--final-epochs", type=int, default=350)
    parser.add_argument("--skip-final", action="store_true")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stage", choices=["A", "B", "all"], default="all")
    parser.add_argument("--pipeline", action="append", choices=PIPELINES)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--log-every", type=int, default=1)
    args = parser.parse_args()

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = (args.checkpoint or (outdir / "umap_tuning_checkpoint.csv")).resolve()
    pipelines = args.pipeline or PIPELINES

    if args.final_only:
        best_path = outdir / "umap_tuning_best_configs.csv"
        if not best_path.exists():
            raise RuntimeError("--final-only requires completed umap_tuning_best_configs.csv")
        final_dir = outdir.parent / "final_evaluation"
        final_benchmark = ensure_benchmark(final_dir, args.n, args.final_data_seed)
        _, summary = final_evaluation(final_dir, final_benchmark, load_frozen_configs(best_path), args.final_seeds, args.rate, args.final_epochs)
        print(summary.to_string(index=False))
        return

    stage_a_count = 4 if args.smoke else args.stage_a_count
    local_top = 1 if args.smoke else args.local_top
    local_max = 4 if args.smoke else args.local_max
    benchmark_file = ensure_benchmark(outdir, args.n, args.data_seed)
    X = standardized_benchmark(benchmark_file)
    checkpoint = load_checkpoint(checkpoint_path)
    checkpoint = classify_invalid_checkpoint_rows(checkpoint_path, checkpoint)
    if not checkpoint.empty and not args.resume and not args.force:
        raise RuntimeError(f"Checkpoint already exists at {checkpoint_path}; use --resume to continue or --force to explicitly rerun fits.")

    requested_configs_a = {pipeline: [(idx, config) for idx, config in enumerate(choose_stage_a(stage_a_count, 20260928 + PIPELINES.index(pipeline)))] for pipeline in pipelines}
    configs_a, invalid_audit = split_valid_configs(requested_configs_a, "A")
    invalid_audit_path = outdir / "umap_invalid_configs.csv"
    write_invalid_config_audit(invalid_audit_path, invalid_audit)
    plan_a = expected_plan("A", pipelines, configs_a, args.mask_seeds, args.data_seed, args.rate)
    expected_a = len(plan_a)
    stage_a_success = len(checkpoint_success_keys(checkpoint) & {checkpoint_key(row) for row in plan_a})
    write_definition(outdir / "umap_tuning_definition.json", args, checkpoint_path, stage_a_count, None, stage_a_success, expected_a, None, len(pd.read_csv(invalid_audit_path)))

    if args.stage in {"A", "all"}:
        pending_a = stage_a_success < expected_a or args.force
        if pending_a:
            warm = X[: min(32, len(X))]
            fit_reducer(warm, "umap", 0, DEFAULT_UMAP)
        cache = prepare_cache(X, pipelines, args.mask_seeds, args.rate)
        checkpoint, stage_a_success, _ = execute_plan(plan_a, X, cache, checkpoint_path, checkpoint, args.resume, args.force, args.log_every)
        stage_a_complete = stage_a_success == expected_a
        if not stage_a_complete:
            raise RuntimeError(f"Stage A incomplete: {stage_a_success}/{expected_a} successful fits. Resume with --resume.")
        stage_a_rows = checkpoint_to_tuning_rows(checkpoint[checkpoint.search_stage == "A"])
        stage_a_summary = aggregate_tuning(stage_a_rows)
        stage_a_summary.to_csv(outdir / "umap_stage_A_summary.csv", index=False)
    else:
        stage_a_rows = checkpoint_to_tuning_rows(checkpoint[checkpoint.search_stage == "A"])
        stage_a_summary = aggregate_tuning(stage_a_rows)
        if stage_a_summary.empty:
            raise RuntimeError("Stage B requires Stage A checkpoint results")
        expected_a = len(plan_a)
        stage_a_success = len(checkpoint_success_keys(checkpoint) & {checkpoint_key(row) for row in plan_a})
        if stage_a_success != expected_a:
            raise RuntimeError(f"Stage B requires complete Stage A: {stage_a_success}/{expected_a}")

    best_a = {}
    for pipeline in pipelines:
        selected = stage_a_summary[stage_a_summary.pipeline == pipeline]
        selected = selected[selected.validation_pcc_mean.notna()].sort_values(["validation_pcc_mean", "trustworthiness_mean", "continuity_mean", "config_key"], ascending=[False, False, False, True]).head(local_top)
        best_a[pipeline] = selected

    configs_b = {}
    invalid_b_audit = []
    for pipeline in pipelines:
        configs = []
        for center_index, (_, center) in enumerate(best_a[pipeline].iterrows()):
            center_config = {key: center[key] for key in ["n_neighbors", "min_dist", "spread", "metric", "n_components"]}
            configs.extend(local_configs(center_config, local_max, pipeline, invalid_b_audit, 100000 + PIPELINES.index(pipeline) * 10000 + center_index * 1000))
        unique = {config_key(config): config for config in configs}
        base = 100000 + PIPELINES.index(pipeline) * 10000
        configs_b[pipeline] = [(base + idx, config) for idx, config in enumerate(unique.values())]
    write_invalid_config_audit(invalid_audit_path, invalid_b_audit)
    plan_b = expected_plan("B", pipelines, configs_b, args.mask_seeds, args.data_seed, args.rate)
    expected_b = len(plan_b)
    checkpoint_success = checkpoint_success_keys(checkpoint)
    completed_b = len(checkpoint_success & {checkpoint_key(row) for row in plan_b})
    write_definition(outdir / "umap_tuning_definition.json", args, checkpoint_path, stage_a_count, sum(len(v) for v in configs_b.values()), stage_a_success + completed_b, expected_a, expected_b, len(pd.read_csv(invalid_audit_path)))

    if args.stage in {"B", "all"}:
        pending_b = completed_b < expected_b or args.force
        if pending_b:
            warm = X[: min(32, len(X))]
            fit_reducer(warm, "umap", 0, DEFAULT_UMAP)
        if "cache" not in locals():
            cache = prepare_cache(X, pipelines, args.mask_seeds, args.rate)
        checkpoint, completed_b, _ = execute_plan(plan_b, X, cache, checkpoint_path, checkpoint, args.resume, args.force, args.log_every)
        if completed_b != expected_b:
            raise RuntimeError(f"Stage B incomplete: {completed_b}/{expected_b} successful fits. Resume with --resume.")

    if args.stage == "A":
        return
    tuning_rows = checkpoint_to_tuning_rows(checkpoint)
    aggregate = aggregate_tuning(tuning_rows)
    pd.DataFrame(tuning_rows).to_csv(outdir / "umap_tuning_all_configs.csv", index=False)
    aggregate.to_csv(outdir / "umap_tuning_all_configs_summary.csv", index=False)
    best = best_configs(aggregate[aggregate.pipeline.isin(pipelines)])
    if set(pipelines) == set(PIPELINES):
        best.to_csv(outdir / "umap_tuning_best_configs.csv", index=False)
        if not args.skip_final:
            final_dir = outdir.parent / "final_evaluation"
            final_benchmark = ensure_benchmark(final_dir, args.n, args.final_data_seed)
            _, summary = final_evaluation(final_dir, final_benchmark, load_frozen_configs(outdir / "umap_tuning_best_configs.csv"), args.final_seeds, args.rate, args.final_epochs)
            print(summary.to_string(index=False))
    print(best[["pipeline", "stage", "n_neighbors", "min_dist", "spread", "validation_pcc_mean", "trustworthiness_mean", "continuity_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()

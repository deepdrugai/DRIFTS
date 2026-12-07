#!/usr/bin/env python3
"""Phase-aware orchestration for the final analysis."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from cover_analysis_common import PROJECT_DIR


def run_logged(name: str, command: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("a") as log:
        log.write("\nCOMMAND: " + " ".join(command) + "\n")
        log.flush()
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        log.write(f"RETURN_CODE: {completed.returncode}\n")
    record = {"name": name, "command": command, "log": str(log_path), "started_unix": started, "finished_unix": time.time(), "return_code": completed.returncode}
    if completed.returncode != 0:
        raise RuntimeError(f"{name} failed with return code {completed.returncode}; see {log_path}")
    return record


def phase_complete(root: Path, phase: str) -> bool:
    if phase == "tuning":
        return all((root / "umap_tuning" / name).exists() for name in ["umap_tuning_checkpoint.csv", "umap_tuning_all_configs.csv", "umap_tuning_best_configs.csv"])
    if phase == "final":
        return all((root / "final_evaluation" / name).exists() for name in ["umap_final_raw.csv", "umap_final_summary.csv"])
    if phase == "runtime":
        return all((root / "runtime" / name).exists() for name in ["runtime_raw.csv", "runtime_summary.csv", "runtime_environment.json"])
    if phase == "missingness":
        return all((root / "missingness" / name).exists() for name in ["missingness_raw.csv", "missingness_summary.csv", "missingness_stats.csv", "missingness_runtime.csv"])
    if phase == "figures":
        return all((root / "figures" / name).exists() for name in ["missingness_vs_pcc.png", "missingness_vs_pcc.pdf", "missingness_vs_trustworthiness.png", "missingness_vs_trustworthiness.pdf", "missingness_vs_continuity.png", "missingness_vs_continuity.pdf", "missingness_vs_runtime.png", "missingness_vs_runtime.pdf", "pcc_vs_runtime.png", "pcc_vs_runtime.pdf"]) and all((root / "final_tables" / name).exists() for name in ["Table_1_final_30pct_benchmark.csv", "Table_2_runtime.csv", "Table_3_missingness_pcc.csv", "Table_4_missingness_local_geometry.csv", "Table_5_statistical_tests.csv", "Table_6_drifts_guard_audit.csv"]) and (root / "holm_correction_audit.json").exists() and (root / "manuscript_report.md").exists()
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=PROJECT_DIR / "cover_curved_final_analysis")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--phase", choices=["all", "tuning", "final", "runtime", "missingness", "figures"], default="all")
    parser.add_argument("--log-every", type=int, default=1)
    args = parser.parse_args()

    root = args.outdir.resolve()
    tuning = root / "umap_tuning"
    runtime = root / "runtime"
    missingness = root / "missingness"
    logs = root / "logs"
    for directory in [tuning, runtime, missingness, logs]:
        directory.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    records = []

    phases = [args.phase] if args.phase != "all" else ["tuning", "final", "runtime", "missingness", "figures"]
    for phase in phases:
        if args.resume and not args.force and phase_complete(root, phase):
            print(f"[WRAPPER] skipping completed phase={phase}", flush=True)
            continue
        if phase == "tuning":
            command = [python, str(PROJECT_DIR / "drifts" / "tune_umap_cover_benchmark.py"), "--outdir", str(tuning), "--stage", "all", "--skip-final", "--log-every", str(args.log_every)]
            if args.resume:
                command.append("--resume")
            if args.force:
                command.append("--force")
        elif phase == "final":
            if not phase_complete(root, "tuning"):
                raise RuntimeError("Phase final requires completed UMAP tuning outputs.")
            command = [python, str(PROJECT_DIR / "drifts" / "tune_umap_cover_benchmark.py"), "--outdir", str(tuning), "--final-only"]
        elif phase == "runtime":
            if not phase_complete(root, "tuning") or not phase_complete(root, "final"):
                raise RuntimeError("Phase runtime requires completed tuning and final-evaluation outputs.")
            command = [python, str(PROJECT_DIR / "drifts" / "benchmark_runtime_cover.py"), "--outdir", str(runtime), "--tuning-best", str(tuning / "umap_tuning_best_configs.csv")]
        elif phase == "missingness":
            if not phase_complete(root, "tuning"):
                raise RuntimeError("Phase missingness requires completed UMAP tuning outputs.")
            command = [python, str(PROJECT_DIR / "drifts" / "run_missingness_sensitivity_cover.py"), "--outdir", str(missingness), "--tuning-best", str(tuning / "umap_tuning_best_configs.csv")]
            if args.resume:
                command.append("--resume")
        elif phase == "figures":
            if not phase_complete(root, "missingness"):
                raise RuntimeError("Phase figures requires completed missingness outputs and statistics.")
            command = [python, str(PROJECT_DIR / "drifts" / "generate_phase5_outputs.py"), "--outdir", str(root)]
        else:
            raise ValueError(phase)
        records.append(run_logged(phase, command, logs / f"{phase}.log"))

    (logs / "execution_manifest.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()

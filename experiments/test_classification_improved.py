#!/usr/bin/env python3
"""Iris classification with DRIFTS-v2 projections substituted for one feature.

For each seed, Iris is split into train / validation / test (stratified). A
single-stage DRIFTS-v2 model (the benchmark implementation, see
run_drifts_v2_2d_to_1d.py) is fitted on the training rows only, using the same
30% masking (75/25 split) as the 2D -> 1D experiments. For a chosen feature,
a percentage of training and validation rows then has that feature replaced by
the DRIFTS output of the head that drops it. That head treats the feature as
missing, so the substitute is computed without the true value. The substitute
is rescaled to the training distribution of the replaced feature.

Baseline: classifier trained on the original features.
Projection: classifier trained on the adjusted features.
Both are evaluated on the original, untouched test rows.

Usage (from the repository root):
    python experiments/test_classification_improved.py
    python experiments/test_classification_improved.py --replacement-pcts 0 10 20 30 40 50 60 70 80 90 100
    python experiments/plot_classification_results.py
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_drifts_v2_2d_to_1d as R  # noqa: E402

OUTDIR = R.ROOT / "outputs" / "classification"


# ============================================================================
# Classification model
# ============================================================================

class IrisClassifier(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=100, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def train_classifier(X_train, y_train, X_val, y_val, epochs=45, lr=0.001, seed=0):
    """Train the classifier; keep the state with the best validation accuracy."""
    torch.manual_seed(seed)
    model = IrisClassifier(input_dim=X_train.shape[1], num_classes=len(np.unique(y_train)))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    Xt, yt = torch.FloatTensor(X_train), torch.LongTensor(y_train)
    Xv, yv = torch.FloatTensor(X_val), torch.LongTensor(y_val)
    best_acc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        criterion(model(Xt), yt).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xv).argmax(1) == yv).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def evaluate_classifier(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        pred = model(torch.FloatTensor(X_test)).argmax(1)
    return (pred == torch.LongTensor(y_test)).float().mean().item()


# ============================================================================
# DRIFTS-v2 fitted on training rows only
# ============================================================================

def fit_drifts(X_train, seed):
    """Fit single-stage DRIFTS-v2 on training rows; return project(X, drop) -> 1D values."""
    D = R.load_benchmark_drifts()
    rng = np.random.default_rng(seed)
    n = len(X_train)
    n_mask = int(n * R.MASK_RATIO)
    masked = rng.choice(n, n_mask, replace=False)
    keep_dim = rng.choice([0, 1], size=n_mask, p=list(R.MASK_SPLIT))
    complete = np.setdiff1d(np.arange(n), masked)
    C = X_train[complete]
    mu = C.mean(0)
    sd = np.where(C.std(0) < 1e-8, 1.0, C.std(0))
    xonly = X_train[masked[keep_dim == 0], 0]
    yonly = X_train[masked[keep_dim == 1], 1]
    rate = [len(yonly) / n, len(xonly) / n]
    ax = ((xonly - mu[0]) / sd[0]).astype(np.float32).reshape(-1, 1)
    ay = ((yonly - mu[1]) / sd[1]).astype(np.float32).reshape(-1, 1)
    anchors = {0: torch.tensor(ay) if len(ay) >= 2 else None,
               1: torch.tensor(ax) if len(ax) >= 2 else None}
    res = R.train_stage_2d(D, ((C - mu) / sd).astype(np.float32), anchors, rate, seed)

    def project(X, drop):
        Z = torch.tensor(((X - mu) / sd).astype(np.float32))
        with torch.no_grad():
            return res["predict"](Z, drop).numpy().ravel()

    return project


def scale_to_match(values, reference):
    """Rescale values to the mean and standard deviation of the reference feature."""
    return (values - values.mean()) / (values.std() + 1e-8) * reference.std() + reference.mean()


# ============================================================================
# Experiment
# ============================================================================

def run_seed(feature_indices, dim_to_replace, percentages, seed):
    iris = load_iris()
    X = iris.data[:, list(feature_indices)].astype(np.float32)
    y = iris.target
    X_trval, X_test, y_trval, y_test = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_trval, y_trval, test_size=0.2,
                                                      random_state=seed, stratify=y_trval)
    scaler = StandardScaler().fit(X_train)            # fitted on training rows only
    X_train, X_val, X_test = (scaler.transform(a).astype(np.float32) for a in (X_train, X_val, X_test))

    project = fit_drifts(X_train, seed)                # DRIFTS never sees validation or test rows
    sub_train = scale_to_match(project(X_train, dim_to_replace), X_train[:, dim_to_replace])
    sub_val = scale_to_match(project(X_val, dim_to_replace), X_train[:, dim_to_replace])

    baseline = evaluate_classifier(train_classifier(X_train, y_train, X_val, y_val, seed=seed), X_test, y_test)
    rows = []
    for pct in percentages:
        prng = np.random.default_rng(seed * 1000 + pct)
        Xtr, Xva = X_train.copy(), X_val.copy()
        rt = prng.choice(len(Xtr), int(len(Xtr) * pct / 100), replace=False)
        rv = prng.choice(len(Xva), int(len(Xva) * pct / 100), replace=False)
        Xtr[rt, dim_to_replace] = sub_train[rt]
        Xva[rv, dim_to_replace] = sub_val[rv]
        acc = baseline if pct == 0 else evaluate_classifier(
            train_classifier(Xtr, y_train, Xva, y_val, seed=seed), X_test, y_test)
        rows.append({"seed": seed, "pct": pct, "baseline": baseline, "projection": acc})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feature-pair", type=int, nargs=2, default=[2, 3],
                    help="feature indices (0=sepal length, 1=sepal width, 2=petal length, 3=petal width)")
    ap.add_argument("--dim-to-replace", type=int, default=1, choices=[0, 1],
                    help="which feature of the pair to replace")
    ap.add_argument("--n-runs", type=int, default=5, help="number of seeds")
    ap.add_argument("--replacement-pcts", type=int, nargs="+", default=[0, 25, 50, 75, 100])
    args = ap.parse_args()

    names = R.IRIS_FEATURES
    pair = tuple(args.feature_pair)
    replaced = names[pair[args.dim_to_replace]]
    print(f"Pair: {names[pair[0]]} x {names[pair[1]]} | replacing: {replaced} | seeds: {args.n_runs}")
    rows = []
    for i in range(args.n_runs):
        rows += run_seed(pair, args.dim_to_replace, args.replacement_pcts, seed=42 + i)
        print(f"  seed {42 + i} done", flush=True)

    raw = pd.DataFrame(rows)
    summary = raw.groupby("pct").agg(baseline_mean=("baseline", "mean"), baseline_std=("baseline", "std"),
                                     projection_mean=("projection", "mean"),
                                     projection_std=("projection", "std")).reset_index()
    tag = f"{names[pair[0]]}_{names[pair[1]]}_replace_{replaced}".replace(" ", "_")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(OUTDIR / f"iris_classification_{tag}_raw.csv", index=False)
    summary.to_csv(OUTDIR / f"iris_classification_{tag}_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(f"Saved: {OUTDIR / f'iris_classification_{tag}_summary.csv'}")


if __name__ == "__main__":
    main()

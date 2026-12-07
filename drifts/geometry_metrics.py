#!/usr/bin/env python3
"""Shared geometry metrics and paired-statistics helpers for final analyses."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, wilcoxon
from sklearn.manifold import trustworthiness
from sklearn.metrics import pairwise_distances


def _finite_or_raise(values: np.ndarray, label: str, context: str = ""):
    values = np.asarray(values)
    if np.isfinite(values).all():
        return
    suffix = f"; {context}" if context else ""
    raise FloatingPointError(
        f"Non-finite {label}{suffix}: "
        f"nan={int(np.isnan(values).sum())}, "
        f"posinf={int(np.isposinf(values).sum())}, "
        f"neginf={int(np.isneginf(values).sum())}"
    )


def _subset(X: np.ndarray, rows: np.ndarray | None) -> np.ndarray:
    X = np.asarray(X)
    return X if rows is None else X[np.asarray(rows, dtype=bool)]


def pairwise_distance_pcc(
    X_high: np.ndarray,
    X_low: np.ndarray,
    rows: np.ndarray | None = None,
    context: str = "",
) -> float:
    """Pearson correlation of pairwise Euclidean distances."""
    high = _subset(X_high, rows)
    low = _subset(X_low, rows)
    _finite_or_raise(high, "reference embedding", context)
    _finite_or_raise(low, "candidate embedding", context)
    if len(high) < 3:
        return float("nan")
    d_high = pdist(high)
    d_low = pdist(low)
    _finite_or_raise(d_high, "reference distance vector", context)
    _finite_or_raise(d_low, "candidate distance vector", context)
    if np.std(d_high) == 0.0 or np.std(d_low) == 0.0:
        return float("nan")
    return float(pearsonr(d_high, d_low).statistic)


def _valid_k(n: int, k: int) -> int:
    if n < 4:
        return 1
    return min(int(k), max(1, (n - 1) // 2 - 1))


def trustworthiness_score(
    X_high: np.ndarray,
    X_low: np.ndarray,
    rows: np.ndarray | None = None,
    k: int = 10,
) -> float:
    high = _subset(X_high, rows)
    low = _subset(X_low, rows)
    _finite_or_raise(high, "reference embedding", "trustworthiness")
    _finite_or_raise(low, "candidate embedding", "trustworthiness")
    if len(high) < 4:
        return float("nan")
    return float(trustworthiness(high, low, n_neighbors=_valid_k(len(high), k)))


def continuity_score(
    X_high: np.ndarray,
    X_low: np.ndarray,
    rows: np.ndarray | None = None,
    k: int = 10,
) -> float:
    """Continuity of the low-dimensional neighborhoods.

    The implementation mirrors the standard trustworthiness penalty with the
    roles reversed: high-dimensional neighbors are required to remain close
    in the low-dimensional ranking.
    """
    high = _subset(X_high, rows)
    low = _subset(X_low, rows)
    _finite_or_raise(high, "reference embedding", "continuity")
    _finite_or_raise(low, "candidate embedding", "continuity")
    n = len(high)
    if n < 4:
        return float("nan")
    k = _valid_k(n, k)
    high_dist = pairwise_distances(high)
    low_dist = pairwise_distances(low)
    high_order = np.argsort(high_dist, axis=1)
    low_order = np.argsort(low_dist, axis=1)

    low_rank = np.empty_like(low_order)
    row_ids = np.arange(n)[:, None]
    low_rank[row_ids, low_order] = np.arange(n)

    penalty = 0.0
    for i in range(n):
        high_neighbors = set(high_order[i, 1 : k + 1])
        low_neighbors = set(low_order[i, 1 : k + 1])
        missing = high_neighbors - low_neighbors
        penalty += sum(low_rank[i, j] - k for j in missing)

    denominator = n * k * (2 * n - 3 * k - 1)
    return float(1.0 - 2.0 * penalty / denominator)


def geometry_metrics(
    X_high: np.ndarray,
    X_low: np.ndarray,
    rows: np.ndarray | None = None,
    k: int = 10,
    context: str = "",
) -> dict[str, float]:
    return {
        "pcc": pairwise_distance_pcc(X_high, X_low, rows, context),
        "trustworthiness": trustworthiness_score(X_high, X_low, rows, k),
        "continuity": continuity_score(X_high, X_low, rows, k),
    }


def bootstrap_mean_ci(
    values: Iterable[float],
    seed: int,
    n_boot: int = 5000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    values = np.asarray(list(values), dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    sample = rng.choice(values, size=(n_boot, len(values)), replace=True)
    means = sample.mean(axis=1)
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Holm step-down correction, preserving NaNs."""
    raw = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(raw.shape, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(raw))
    if len(valid) == 0:
        return adjusted
    order = valid[np.argsort(raw[valid])]
    running = 0.0
    m = len(order)
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * raw[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def paired_wilcoxon(
    results: "object",
    method_column: str,
    baseline_column: str,
) -> dict[str, float | int]:
    """Return a one-sided DRIFTS-minus-baseline paired Wilcoxon result."""
    drift = np.asarray(results[method_column], dtype=float)
    base = np.asarray(results[baseline_column], dtype=float)
    diff = drift - base
    finite = np.isfinite(diff)
    diff = diff[finite]
    if len(diff) == 0 or np.allclose(diff, 0.0):
        p_value = 1.0 if len(diff) else float("nan")
    else:
        try:
            _, p_value = wilcoxon(diff, alternative="greater")
        except ValueError:
            p_value = float("nan")
    return {
        "mean_difference": float(np.mean(diff)) if len(diff) else float("nan"),
        "wins": int(np.sum(diff > 0)),
        "losses": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
        "wilcoxon_p": float(p_value),
    }

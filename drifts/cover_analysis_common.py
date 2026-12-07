#!/usr/bin/env python3
"""Common benchmark, masking, imputation, DRIFTS, and reduction utilities."""

from __future__ import annotations

import importlib.util
import inspect
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.decomposition import KernelPCA, PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
DRIFTS_FILE = PROJECT_DIR / "drifts" / "drifts9_v2_highbest.py"
FEATURES = [f"f{i}" for i in range(9)]
INCOMPLETE = [1, 3, 6, 8]
DEFAULT_UMAP = {"n_neighbors": 15, "min_dist": 0.1, "spread": 1.0, "metric": "euclidean", "n_components": 5}
DRIFTS_INIT = [1.0, 7.0, -5.0, -5.0, -5.0, -5.0]


def generate_benchmark(n: int = 500, data_seed: int = 321, noise: float = 0.01):
    rng = np.random.default_rng(data_seed)
    U = rng.uniform(0.05, np.pi - 0.05, size=(n, 4))
    z5 = rng.normal(size=n)
    t1, t2, t3, t4 = U.T
    X = np.column_stack(
        [
            np.cos(t1),
            np.sin(t1),
            np.cos(t2),
            np.sin(t2),
            z5,
            np.cos(t3),
            np.sin(t3),
            np.cos(t4),
            np.sin(t4),
        ]
    ).astype(np.float32)
    X[:, INCOMPLETE] += noise * rng.normal(size=(n, len(INCOMPLETE)))
    y = (t1 + t2 > np.pi).astype(int)
    return X, y


def write_benchmark(outdir: Path, n: int, data_seed: int, noise: float = 0.01) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    X, y = generate_benchmark(n, data_seed, noise)
    path = outdir / "Cover_curved_9D_benchmark.csv"
    frame = pd.DataFrame(X, columns=FEATURES)
    frame.insert(0, "Label", y)
    frame.to_csv(path, index=False)
    return path


def standardized_benchmark(benchmark_file: Path) -> np.ndarray:
    frame = pd.read_csv(benchmark_file)
    return StandardScaler().fit_transform(frame[FEATURES].values.astype(np.float32)).astype(np.float32)


def make_mask(X: np.ndarray, seed: int, rate: float):
    rng = np.random.default_rng(seed)
    X = np.asarray(X)
    Xm = X.copy()
    mask = np.ones_like(X, dtype=bool)
    n_missing = round(len(X) * rate)
    for j in INCOMPLETE:
        rows = rng.choice(len(X), n_missing, replace=False)
        mask[rows, j] = False
        Xm[rows, j] = np.nan
    return Xm, mask, ~mask.all(axis=1)


class GaussianEMImputer:
    """Multivariate Gaussian EM imputer using conditional means."""

    def __init__(self, max_iter=200, tol=1e-6, ridge=1e-6):
        self.max_iter = max_iter
        self.tol = tol
        self.ridge = ridge
        self.mean_ = None
        self.cov_ = None
        self.n_iter_ = 0
        self.converged_ = False

    def _solve(self, A, B):
        A = np.asarray(A, float)
        B = np.asarray(B, float)
        Areg = A + self.ridge * np.eye(A.shape[0])
        try:
            return np.linalg.solve(Areg, B)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(Areg) @ B

    def fit(self, X):
        X = np.asarray(X, float)
        n, d = X.shape
        if np.any(np.all(np.isnan(X), axis=0)):
            raise ValueError("At least one column is completely missing.")
        mu = np.nanmean(X, axis=0)
        X0 = X.copy()
        rows, cols = np.where(np.isnan(X0))
        X0[rows, cols] = mu[cols]
        Sigma = np.cov(X0, rowvar=False, bias=True)
        Sigma = 0.5 * (Sigma + Sigma.T) + self.ridge * np.eye(d)

        for it in range(1, self.max_iter + 1):
            sum_ex = np.zeros(d)
            sum_exx = np.zeros((d, d))
            for row in X:
                obs = ~np.isnan(row)
                mis = ~obs
                if not np.any(mis):
                    ex = row.copy()
                    exx = np.outer(ex, ex)
                elif not np.any(obs):
                    ex = mu.copy()
                    exx = np.outer(mu, mu) + Sigma
                else:
                    o = np.where(obs)[0]
                    mm = np.where(mis)[0]
                    S_oo = Sigma[np.ix_(o, o)]
                    S_mo = Sigma[np.ix_(mm, o)]
                    S_om = Sigma[np.ix_(o, mm)]
                    S_mm = Sigma[np.ix_(mm, mm)]
                    alpha = self._solve(S_oo, row[o] - mu[o])
                    cm = mu[mm] + S_mo @ alpha
                    cc = S_mm - S_mo @ self._solve(S_oo, S_om)
                    cc = 0.5 * (cc + cc.T)
                    ex = row.copy()
                    ex[mm] = cm
                    exx = np.outer(ex, ex)
                    exx[np.ix_(mm, mm)] += cc
                sum_ex += ex
                sum_exx += exx
            mu_new = sum_ex / n
            Sigma_new = sum_exx / n - np.outer(mu_new, mu_new)
            Sigma_new = 0.5 * (Sigma_new + Sigma_new.T) + self.ridge * np.eye(d)
            delta = max(np.max(np.abs(mu_new - mu)), np.max(np.abs(Sigma_new - Sigma)))
            mu, Sigma = mu_new, Sigma_new
            if delta < self.tol:
                self.converged_ = True
                self.n_iter_ = it
                break
        if not self.converged_:
            self.n_iter_ = self.max_iter
        self.mean_, self.cov_ = mu, Sigma
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        out = X.copy()
        for row in out:
            obs = ~np.isnan(row)
            mis = ~obs
            if not np.any(mis):
                continue
            if not np.any(obs):
                row[mis] = self.mean_[mis]
                continue
            o = np.where(obs)[0]
            mm = np.where(mis)[0]
            S_oo = self.cov_[np.ix_(o, o)]
            S_mo = self.cov_[np.ix_(mm, o)]
            alpha = self._solve(S_oo, row[o] - self.mean_[o])
            row[mm] = self.mean_[mm] + S_mo @ alpha
        return out

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def impute_matrix(Xm: np.ndarray, name: str, seed: int):
    name = name.lower()
    if name == "mean":
        estimator = SimpleImputer(strategy="mean")
    elif name == "knn":
        estimator = KNNImputer(n_neighbors=5, weights="distance")
    elif name == "mice":
        estimator = IterativeImputer(random_state=seed, max_iter=20, initial_strategy="mean", sample_posterior=False)
    elif name == "em":
        estimator = GaussianEMImputer(max_iter=200, tol=1e-6, ridge=1e-6)
    else:
        raise ValueError(f"Unknown imputer: {name}")
    return StandardScaler().fit_transform(estimator.fit_transform(Xm)), estimator


def median_gamma(X: np.ndarray) -> float:
    distances = pdist(X)
    distances = distances[distances > 0]
    median = np.median(distances) if len(distances) else 1.0
    return float(1.0 / (2.0 * median * median + 1e-12))


def fit_reducer(X: np.ndarray, method: str, seed: int, umap_params: dict | None = None):
    method = method.lower()
    if method == "pca":
        return PCA(n_components=5, random_state=seed).fit_transform(X)
    if method == "kpca":
        return KernelPCA(n_components=5, kernel="rbf", gamma=median_gamma(X), eigen_solver="arpack", random_state=seed).fit_transform(X)
    if method == "umap":
        import umap

        params = dict(DEFAULT_UMAP if umap_params is None else umap_params)
        params.pop("n_components", None)
        return umap.UMAP(n_components=5, random_state=seed, transform_seed=seed, n_jobs=1, low_memory=True, metric=params.pop("metric", "euclidean"), **params).fit_transform(X)
    raise ValueError(f"Unknown reducer: {method}")


def load_drifts(benchmark_file: Path):
    spec = importlib.util.spec_from_file_location("drifts_analysis_module", str(DRIFTS_FILE))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.FEATURES = FEATURES.copy()
    module.DATA_FILE = Path(benchmark_file)

    import torch
    import torch.nn as nn

    def init(self, mn, hidden=(128, 128, 64), res_scale=0.5):
        nn.Module.__init__(self)
        d = 2 * mn
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
            d = h
        self.enc = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(d, mn - 1) for _ in range(mn)])
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.logits = nn.Parameter(torch.tensor(DRIFTS_INIT, dtype=torch.float32))
        self.m = mn
        self.res_scale = res_scale

    module.V2.__init__ = init
    return module


def run_drifts(benchmark_file: Path, seed: int, rate: float, epochs: int = 350):
    module = load_drifts(benchmark_file)
    kwargs = dict(res_scale=1.0, epochs=epochs, lr=2e-3, native=True, rate=rate)
    if "inc_indices" in inspect.signature(module.run).parameters:
        kwargs["inc_indices"] = INCOMPLETE
    start = time.perf_counter()
    result = module.run(seed, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


def environment_metadata() -> dict:
    import importlib.metadata

    package_names = ["numpy", "pandas", "scipy", "scikit-learn", "umap-learn", "torch"]
    versions = {}
    for name in package_names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    cpu = platform.processor() or platform.machine()
    try:
        cpu_info = subprocess.check_output(["/bin/bash", "-lc", "lscpu"], text=True, stderr=subprocess.STDOUT, timeout=10)
    except Exception:
        cpu_info = cpu
    import torch

    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "packages": versions,
        "cpu": cpu,
        "cpu_info": cpu_info,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "gpu_used": False,
    }


def save_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))

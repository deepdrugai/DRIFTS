#!/usr/bin/env python3
import argparse, importlib.util, inspect, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, wilcoxon
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.decomposition import PCA, KernelPCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.manifold import trustworthiness

try:
    import umap
except ImportError as e:
    raise ImportError('Install UMAP with: pip install umap-learn') from e

FEATURES = [f'f{i}' for i in range(9)]
INCOMPLETE = [1, 3, 6, 8]
INIT = [1.0, 7.0, -5.0, -5.0, -5.0, -5.0]


def generate_benchmark(n=500, data_seed=321, noise=0.01):
    rng = np.random.default_rng(data_seed)
    U = rng.uniform(0.05, np.pi - 0.05, size=(n, 4))
    z5 = rng.normal(size=n)
    t1, t2, t3, t4 = U.T
    X = np.column_stack([
        np.cos(t1), np.sin(t1),
        np.cos(t2), np.sin(t2),
        z5,
        np.cos(t3), np.sin(t3),
        np.cos(t4), np.sin(t4),
    ]).astype(np.float32)
    X[:, INCOMPLETE] += noise * rng.normal(size=(n, 4))
    y = (t1 + t2 > np.pi).astype(int)  # visualization only
    return X, y


def load_drifts(path, data_file):
    spec = importlib.util.spec_from_file_location('drifts_mod', str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.FEATURES = FEATURES.copy()
    if hasattr(m, 'DATA_FILE'):
        m.DATA_FILE = Path(data_file)

    # Same optimized architecture used in the previous DRIFTS-v2 benchmark.
    def init(self, mn, hidden=(128, 128, 64), res_scale=.5):
        nn.Module.__init__(self)
        d = 2 * mn
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
            d = h
        self.enc = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(d, mn - 1) for _ in range(mn)])
        for h in self.heads:
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
        self.logits = nn.Parameter(torch.tensor(INIT, dtype=torch.float32))
        self.m = mn
        self.res_scale = res_scale

    m.V2.__init__ = init
    return m


class GaussianEMImputer:
    '''Multivariate-Gaussian EM imputation for continuous variables.'''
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
            raise ValueError('At least one column is completely missing.')

        mu = np.nanmean(X, axis=0)
        X0 = X.copy()
        r, c = np.where(np.isnan(X0))
        X0[r, c] = mu[c]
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
                    xo = row[o]
                    S_oo = Sigma[np.ix_(o, o)]
                    S_mo = Sigma[np.ix_(mm, o)]
                    S_om = Sigma[np.ix_(o, mm)]
                    S_mm = Sigma[np.ix_(mm, mm)]

                    alpha = self._solve(S_oo, xo - mu[o])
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

            delta = max(
                np.max(np.abs(mu_new - mu)),
                np.max(np.abs(Sigma_new - Sigma))
            )
            mu, Sigma = mu_new, Sigma_new

            if delta < self.tol:
                self.converged_ = True
                self.n_iter_ = it
                break

        if not self.converged_:
            self.n_iter_ = self.max_iter

        self.mean_ = mu
        self.cov_ = Sigma
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        out = X.copy()
        for i, row in enumerate(out):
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


def pc(A, B, rows=None):
    if rows is not None:
        A, B = A[rows], B[rows]
    return float(pearsonr(pdist(A), pdist(B)).statistic)


def tw(A, B, rows=None, k=10):
    if rows is not None:
        A, B = A[rows], B[rows]
    k = min(k, max(1, (len(A) - 1) // 2 - 1))
    return float(trustworthiness(A, B, n_neighbors=k, metric='euclidean'))


def median_gamma(X):
    d = pdist(X)
    d = d[d > 0]
    med = np.median(d) if len(d) else 1.0
    return 1.0 / (2.0 * med * med + 1e-12)


def pca5(X, seed):
    return PCA(n_components=5, random_state=seed).fit_transform(X)


def kpca5(X, seed):
    return KernelPCA(
        n_components=5,
        kernel='rbf',
        gamma=median_gamma(X),
        eigen_solver='arpack',
        random_state=seed
    ).fit_transform(X)


def umap5(X, seed, n_neighbors=15, min_dist=0.1):
    return umap.UMAP(
        n_components=5,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric='euclidean',
        random_state=seed,
        transform_seed=seed,
        n_jobs=1,
        low_memory=True
    ).fit_transform(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--drifts-file', required=True)
    ap.add_argument('--outdir', default='cover_curved_umap_em_results')
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--rate', type=float, default=0.30)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=350)
    ap.add_argument('--data-seed', type=int, default=321)
    ap.add_argument('--noise', type=float, default=0.01)
    ap.add_argument('--umap-neighbors', type=int, default=15)
    ap.add_argument('--umap-min-dist', type=float, default=0.1)
    ap.add_argument('--em-max-iter', type=int, default=200)
    ap.add_argument('--em-tol', type=float, default=1e-6)
    ap.add_argument('--em-ridge', type=float, default=1e-6)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    Xraw, y = generate_benchmark(args.n, args.data_seed, args.noise)
    benchmark_file = out / 'Cover_curved_9D_benchmark.csv'
    df = pd.DataFrame(Xraw, columns=FEATURES)
    df.insert(0, 'Label', y)
    df.to_csv(benchmark_file, index=False)

    definition = {
        'n': args.n,
        'latent_dim': 5,
        'ambient_dim': 9,
        'target_dim': 5,
        'latent_variables': ['theta1', 'theta2', 'theta3', 'theta4', 'z5'],
        'observed_features': [
            'cos(theta1)', 'sin(theta1)', 'cos(theta2)', 'sin(theta2)',
            'z5', 'cos(theta3)', 'sin(theta3)', 'cos(theta4)', 'sin(theta4)'
        ],
        'incomplete_indices': INCOMPLETE,
        'missing_rate_per_incomplete_feature': args.rate,
        'data_seed': args.data_seed,
        'noise_sd_on_incomplete_coordinates': args.noise,
        'UMAP': {
            'n_components': 5,
            'n_neighbors': args.umap_neighbors,
            'min_dist': args.umap_min_dist,
            'metric': 'euclidean'
        },
        'EM': {
            'model': 'multivariate Gaussian EM',
            'max_iter': args.em_max_iter,
            'tol': args.em_tol,
            'ridge': args.em_ridge
        }
    }
    (out / 'benchmark_definition.json').write_text(json.dumps(definition, indent=2))

    rows, stage_rows, em_rows = [], [], []

    for seed in range(args.seeds):
        print(f'\n=== SEED {seed} ===', flush=True)
        m = load_drifts(Path(args.drifts_file), benchmark_file)
        kwargs = dict(res_scale=1.0, epochs=args.epochs, lr=2e-3, native=True, rate=args.rate)
        if 'inc_indices' in inspect.signature(m.run).parameters:
            kwargs['inc_indices'] = INCOMPLETE

        t0 = time.time()
        r = m.run(seed, **kwargs)
        X, Z = r['orig'], r['final']
        er = ~r['complete_rows']

        if 'inc_indices' in inspect.signature(m.make_mask).parameters:
            Xm, _, _ = m.make_mask(X, seed, args.rate, inc_indices=INCOMPLETE)
        else:
            Xm, _, _ = m.make_mask(X, seed, args.rate)

        # -------------------- imputations --------------------
        mean9 = SimpleImputer(strategy='mean').fit_transform(Xm)
        knn9 = KNNImputer(n_neighbors=5, weights='distance').fit_transform(Xm)
        mice9 = IterativeImputer(
            random_state=seed,
            max_iter=20,
            initial_strategy='mean',
            sample_posterior=False
        ).fit_transform(Xm)

        em = GaussianEMImputer(
            max_iter=args.em_max_iter,
            tol=args.em_tol,
            ridge=args.em_ridge
        )
        em9 = em.fit_transform(Xm)
        em_rows.append({'seed': seed, 'em_iterations': em.n_iter_, 'em_converged': em.converged_})

        # Same standardization convention for all imputed matrices.
        mean9 = StandardScaler().fit_transform(mean9)
        knn9 = StandardScaler().fit_transform(knn9)
        mice9 = StandardScaler().fit_transform(mice9)
        em9 = StandardScaler().fit_transform(em9)

        reps = {
            # Complete-data references
            'Full PCA5': pca5(X, seed),
            'Full KPCA5': kpca5(X, seed),
            'Full UMAP5': umap5(X, seed, args.umap_neighbors, args.umap_min_dist),
            # Proposed method
            'DRIFTS-v2': Z,
        }

        for imp_name, Xi in {'Mean': mean9, 'KNN': knn9, 'MICE': mice9, 'EM': em9}.items():
            reps[f'{imp_name}+PCA5'] = pca5(Xi, seed)
            reps[f'{imp_name}+KPCA5'] = kpca5(Xi, seed)
            reps[f'{imp_name}+UMAP5'] = umap5(Xi, seed, args.umap_neighbors, args.umap_min_dist)

        row = {
            'seed': seed,
            'rate': args.rate,
            'n_incomplete': int(er.sum()),
            'runtime_sec': time.time() - t0
        }
        for name, A in reps.items():
            row[f'PCC::{name}'] = pc(X, A, er)
            row[f'TW::{name}'] = tw(X, A, er, k=10)
        rows.append(row)

        for st in r['stages']:
            sr = dict(st)
            sr['seed'] = seed
            stage_rows.append(sr)

        print(
            f"DRIFTS={row['PCC::DRIFTS-v2']:.6f} | "
            f"EM+PCA={row['PCC::EM+PCA5']:.6f} | "
            f"EM+UMAP={row['PCC::EM+UMAP5']:.6f} | "
            f"KNN+UMAP={row['PCC::KNN+UMAP5']:.6f}",
            flush=True
        )

    raw = pd.DataFrame(rows)
    raw.to_csv(out / 'raw_10seeds_extended.csv', index=False)
    pd.DataFrame(stage_rows).to_csv(out / 'stage_diagnostics.csv', index=False)
    pd.DataFrame(em_rows).to_csv(out / 'em_diagnostics.csv', index=False)

    pcc_cols = [c for c in raw.columns if c.startswith('PCC::')]
    methods = [c.split('::', 1)[1] for c in pcc_cols]

    summary_rows = []
    for method in methods:
        pv = raw[f'PCC::{method}']
        tv = raw[f'TW::{method}']
        summary_rows.append({
            'method': method,
            'pcc_mean': pv.mean(),
            'pcc_std': pv.std(ddof=1),
            'trustworthiness_mean': tv.mean(),
            'trustworthiness_std': tv.std(ddof=1),
        })
    summary = pd.DataFrame(summary_rows).sort_values('pcc_mean', ascending=False)
    summary.to_csv(out / 'summary_extended.csv', index=False)

    stats = []
    drifts = raw['PCC::DRIFTS-v2']
    for method in methods:
        if method == 'DRIFTS-v2':
            continue
        diff = drifts - raw[f'PCC::{method}']
        try:
            _, p = wilcoxon(diff, alternative='greater')
        except ValueError:
            p = np.nan
        stats.append({
            'baseline': method,
            'comparison_type': 'complete-data reference' if method.startswith('Full ') else 'incomplete-data baseline',
            'mean_diff_DRIFTS_minus_baseline': diff.mean(),
            'DRIFTS_wins': int((diff > 0).sum()),
            'DRIFTS_losses': int((diff < 0).sum()),
            'ties': int((diff == 0).sum()),
            'wilcoxon_p_one_sided': p,
        })
    stats_df = pd.DataFrame(stats).sort_values('mean_diff_DRIFTS_minus_baseline', ascending=False)
    stats_df.to_csv(out / 'paired_stats_pcc.csv', index=False)

    print('\n=== SUMMARY ===')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    print('\n=== PAIRED PCC TESTS: DRIFTS > BASELINE ===')
    print(stats_df.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    print(f'\nSaved to: {out.resolve()}')


if __name__ == '__main__':
    main()

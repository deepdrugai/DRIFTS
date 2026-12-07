from __future__ import annotations

import os
import argparse
import random
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import math


def _patch_matplotlib(plots_dir: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(plots_dir, exist_ok=True)
    counter = {'i': 0}
    def _save_show(*_args, **_kwargs):
        counter['i'] += 1
        fname = os.path.join(plots_dir, f"figure_{counter['i']:02d}.png")
        plt.savefig(fname, bbox_inches='tight'); plt.close()
        print(f"[saved plot] {fname}")
    plt.show = _save_show

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def set_seed(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def safe_float(val):
    try:
        val = str(val).strip().replace("<", "").replace(">", "")
        x = float(val)
        return x if np.isfinite(x) else None
    except Exception:
        return None

def to_p_nM(x: Optional[float]) -> Optional[float]:
    """Convert nM to pX = -log10(M); returns None if invalid/nonpositive."""
    if x is None or x <= 0:
        return None
    return -np.log10(x / 1e9)  # nM -> M

def _read_and_normalize(path: str, value_name: str) -> pd.DataFrame:
    """
    Read TSV with 3 columns (DrugID, ProteinID, value), clean numeric values,
    and collapse duplicates to one row per (DrugID, ProteinID) via median.
    """
    df = pd.read_csv(path, sep="\t", on_bad_lines="skip", low_memory=False)
    df.columns = ["DrugID", "ProteinID", value_name]
    df[value_name] = df[value_name].map(safe_float)
    df = df.dropna(subset=[value_name])
    df = df.groupby(["DrugID", "ProteinID"], as_index=False, sort=False)[value_name].median()
    return df

def impute_colwise_nanmedian(X: np.ndarray) -> np.ndarray:
    """Impute NaNs/±inf per column with finite column median; if a column has no
    finite values at all, fill it with zeros."""
    X = X.astype(np.float32, copy=True)
    bad = ~np.isfinite(X)
    if bad.any():
        X_nan = X.copy()
        X_nan[~np.isfinite(X_nan)] = np.nan
        col_med = np.nanmedian(X_nan, axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0).astype(np.float32)
        r, c = np.where(bad)
        X[r, c] = col_med[c]
    return X

def standardize_with_stats(X: np.ndarray, mean4: np.ndarray, std4: np.ndarray) -> np.ndarray:
    """Z-score using provided mean/std; protects against tiny std."""
    X = X.astype(np.float32, copy=True)
    sd = np.where(std4 < 1e-8, 1.0, std4).astype(np.float32)
    return (X - mean4) / sd


def assemble_4d_p_values_with_stats(
    path_ki: str, path_kd: str, path_ic50: str, path_ec50: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build X4=(pKi,pKd,pIC50,pEC50) on p-scale from 4 TSVs files.
    - Numeric clean + per (DrugID,ProteinID) median
    - Merge outer on keys
    - Build p-columns
    - Median-impute per column (on p-scale)
    - Compute mean/std (on the imputed p-scale matrix)  -> (mean4,std4)
    - Return z-scored X4 = (p - mean4)/std4 plus (mean4,std4) for anchor standardization
    """
    ki   = _read_and_normalize(path_ki,   "Ki")
    kd   = _read_and_normalize(path_kd,   "Kd")
    ic50 = _read_and_normalize(path_ic50, "IC50")
    ec50 = _read_and_normalize(path_ec50, "EC50")

    base = ki.copy()
    base = base.merge(kd,   on=["DrugID","ProteinID"], how="outer", validate="one_to_one")
    base = base.merge(ic50, on=["DrugID","ProteinID"], how="outer", validate="one_to_one")
    base = base.merge(ec50, on=["DrugID","ProteinID"], how="outer", validate="one_to_one")

    def _to_p_col(s: pd.Series) -> pd.Series: return s.map(to_p_nM)

    base["pKi"]   = _to_p_col(base["Ki"])    if "Ki"   in base else np.nan
    base["pKd"]   = _to_p_col(base["Kd"])    if "Kd"   in base else np.nan
    base["pIC50"] = _to_p_col(base["IC50"])  if "IC50" in base else np.nan
    base["pEC50"] = _to_p_col(base["EC50"])  if "EC50" in base else np.nan

    Xp = base[["pKi","pKd","pIC50","pEC50"]].to_numpy(dtype=np.float32)
    Xp = impute_colwise_nanmedian(Xp)
    mean4 = Xp.mean(axis=0, keepdims=True).astype(np.float32)
    std4  = Xp.std(axis=0,  keepdims=True).astype(np.float32)
    std4  = np.where(std4 < 1e-8, 1.0, std4).astype(np.float32)

    Xz = standardize_with_stats(Xp, mean4, std4)
    finite_ratio = float(np.isfinite(Xz).mean())
    print(f"[X4] shape: {Xz.shape} | finite ratio: {finite_ratio:.3f} | mean: {Xz.mean(0)} | std: {Xz.std(0)}")
    return Xz.astype(np.float32), mean4.astype(np.float32), std4.astype(np.float32)


def extract_4d_to_3d_anchors(
    path_ki: str,
    path_kd: str,
    path_ic50: str,
    path_ec50: str,
    K_per_head: Optional[int] = None,
    method: str = "quantile",
    seed: int = 42
) -> Dict[str, np.ndarray]:
    """
    Returns raw (p-scale) anchors for each 3D head as numpy arrays:
        'wxy' : (N,3) -> (pKi, pKd, pIC50)  [EC50 missing]
        'wxz' : (N,3) -> (pKi, pKd, pEC50)  [IC50 missing]
        'wyz' : (N,3) -> (pKi, pIC50, pEC50)[Kd missing]
        'xyz' : (N,3) -> (pKd, pIC50, pEC50)[Ki missing]
    """
    ki   = _read_and_normalize(path_ki,   "Ki")
    kd   = _read_and_normalize(path_kd,   "Kd")
    ic50 = _read_and_normalize(path_ic50, "IC50")
    ec50 = _read_and_normalize(path_ec50, "EC50")

    ki_map   = {(r.DrugID, r.ProteinID): to_p_nM(r.Ki)   for _, r in ki.iterrows()}
    kd_map   = {(r.DrugID, r.ProteinID): to_p_nM(r.Kd)   for _, r in kd.iterrows()}
    ic50_map = {(r.DrugID, r.ProteinID): to_p_nM(r.IC50) for _, r in ic50.iterrows()}
    ec50_map = {(r.DrugID, r.ProteinID): to_p_nM(r.EC50) for _, r in ec50.iterrows()}

    all_pairs = set().union(ki_map.keys(), kd_map.keys(), ic50_map.keys(), ec50_map.keys())

    wxy, wxz, wyz, xyz = [], [], [], []
    for key in all_pairs:
        pKi   = ki_map.get(key, None)
        pKd   = kd_map.get(key, None)
        pIC50 = ic50_map.get(key, None)
        pEC50 = ec50_map.get(key, None)
        present = [v is not None for v in (pKi, pKd, pIC50, pEC50)]
        if sum(present) != 3:
            continue
        if (pKi is not None) and (pKd is not None) and (pIC50 is not None) and (pEC50 is None):
            wxy.append([pKi, pKd, pIC50])
        if (pKi is not None) and (pKd is not None) and (pEC50 is not None) and (pIC50 is None):
            wxz.append([pKi, pKd, pEC50])
        if (pKi is not None) and (pIC50 is not None) and (pEC50 is not None) and (pKd is None):
            wyz.append([pKi, pIC50, pEC50])
        if (pKd is not None) and (pIC50 is not None) and (pEC50 is not None) and (pKi is None):
            xyz.append([pKd, pIC50, pEC50])

    anchors = {
        "wxy": np.array(wxy, dtype=np.float32) if len(wxy) else np.empty((0,3), dtype=np.float32),
        "wxz": np.array(wxz, dtype=np.float32) if len(wxz) else np.empty((0,3), dtype=np.float32),
        "wyz": np.array(wyz, dtype=np.float32) if len(wyz) else np.empty((0,3), dtype=np.float32),
        "xyz": np.array(xyz, dtype=np.float32) if len(xyz) else np.empty((0,3), dtype=np.float32),
    }

    def _finite_rows_only(A: np.ndarray) -> np.ndarray:
        if A.size == 0:
            return A
        return A[np.isfinite(A).all(axis=1)]

    for k in list(anchors.keys()):
        anchors[k] = _finite_rows_only(anchors[k])

    if K_per_head is not None and K_per_head > 0:
        rng = np.random.default_rng(seed)
        for head, pts in anchors.items():
            if pts.shape[0] == 0:
                continue
            anchors[head] = _condense_to_K(pts, K_per_head, method=method, rng=rng)

    for k in list(anchors.keys()):
        anchors[k] = anchors[k][np.isfinite(anchors[k]).all(axis=1)]

    return anchors

def standardize_anchors_with_X4_stats(
    anchors_p: Dict[str, np.ndarray],
    mean4: np.ndarray,
    std4: np.ndarray
) -> Dict[str, np.ndarray]:
    """
    Column mapping (X4 columns = [pKi, pKd, pIC50, pEC50]):
      wxy -> cols [0,1,2]
      wxz -> cols [0,1,3]
      wyz -> cols [0,2,3]
      xyz -> cols [1,2,3]
    """
    out: Dict[str, np.ndarray] = {}
    colsets = {"wxy":[0,1,2], "wxz":[0,1,3], "wyz":[0,2,3], "xyz":[1,2,3]}
    for head, cols in colsets.items():
        A = anchors_p.get(head, None)
        if A is None or A.size == 0:
            out[head] = np.empty((0,3), dtype=np.float32)
            continue
        mu3 = mean4[:, cols]  # (1,3)
        sd3 = np.where(std4[:, cols] < 1e-8, 1.0, std4[:, cols])  # (1,3)
        out[head] = ((A - mu3) / sd3).astype(np.float32)
    return out


def _condense_to_K(points_3d: np.ndarray, K: int, method: str = "quantile", rng: np.random.Generator = None) -> np.ndarray:
    """Reduce an (N,3) cloud to exactly K representative anchors."""
    if points_3d.shape[0] <= K:
        return points_3d.copy()
    if method == "random":
        idx = rng.choice(points_3d.shape[0], size=K, replace=False)
        return points_3d[idx]
    qside = max(1, int(round(K ** (1/3))))
    if qside < 2 and K > 1:
        qside = 2
    qs = np.linspace(0.05, 0.95, qside)
    qx = np.quantile(points_3d[:,0], qs)
    qy = np.quantile(points_3d[:,1], qs)
    qz = np.quantile(points_3d[:,2], qs)
    grid = np.stack(np.meshgrid(qx, qy, qz, indexing='ij'), axis=-1).reshape(-1, 3)
    if grid.shape[0] > K:
        idx = rng.choice(grid.shape[0], size=K, replace=False)
        grid = grid[idx]
    elif grid.shape[0] < K:
        extra = rng.choice(points_3d.shape[0], size=K - grid.shape[0], replace=False)
        grid = np.vstack([grid, points_3d[extra]])
    return grid.astype(np.float32)

def _torch():
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, random_split
    return torch, nn, F, Dataset, DataLoader, random_split

class Array4DDataset:
    def __init__(self, arr4d: np.ndarray):
        torch, *_ = _torch()
        assert arr4d.ndim == 2 and arr4d.shape[1] == 4, "Input must be (N,4)"
        self.x = torch.from_numpy(arr4d.astype(np.float32))
    def __len__(self): return int(self.x.shape[0])
    def __getitem__(self, idx): return self.x[idx], self.x[idx]

class ProjectionModel:
    def __init__(self, hidden: int = 64):
        torch, nn, *_ = _torch()
        class _Net(nn.Module):
            def __init__(self, hidden: int):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(4, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.ReLU(),
                )
                self.head_wxy = nn.Linear(hidden, 3)
                self.head_wxz = nn.Linear(hidden, 3)
                self.head_wyz = nn.Linear(hidden, 3)
                self.head_xyz = nn.Linear(hidden, 3)
                # weights for loss terms (positive via softplus)
                self.log_lambda = nn.Parameter(torch.log(torch.tensor(1.0)))  # contrastive
                self.log_alpha  = nn.Parameter(torch.log(torch.tensor(0.5)))  # anchor
                self.log_beta   = nn.Parameter(torch.log(torch.tensor(0.5)))  # triplet
                self.log_gamma  = nn.Parameter(torch.log(torch.tensor(1.0)))  # recon
                self.log_tau    = nn.Parameter(torch.log(torch.tensor(0.1)))  # jacobian
                self.log_kappa  = nn.Parameter(torch.log(torch.tensor(0.5)))  # extra anchor scaling
            def forward(self, x):
                h = self.encoder(x)
                return (self.head_wxy(h), self.head_wxz(h), self.head_wyz(h), self.head_xyz(h))
        self.net = _Net(hidden)
    def to(self, device: str):
        self.net = self.net.to(device)
        return self
    def parameters(self): return self.net.parameters()
    def state_dict(self): return self.net.state_dict()
    def load_state_dict(self, sd): return self.net.load_state_dict(sd)
    def __call__(self, x): return self.net(x)

@dataclass
class TrainCfg:
    batch_size: int = 128
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = 'cuda'
    patience: int = 20
    min_delta: float = 1e-4

def _pair_indices(n: int, m: int, device=None):
    import torch
    i = torch.randint(0, n, (m,), device=device)
    j = torch.randint(0, n, (m,), device=device)
    mask = (i != j)
    if mask.sum() < m:
        while mask.sum() < m:
            j = torch.randint(0, n, (m,), device=device)
            mask = (i != j)
    return i, j

def _safe_sq_dists(A: "torch.Tensor", B: Optional["torch.Tensor"]=None) -> "torch.Tensor":
    import torch
    if B is None:
        G = A @ A.t()
        nrm = (A * A).sum(dim=1, keepdim=True)
        D2 = nrm + nrm.t() - 2.0 * G
        D2 = torch.clamp(D2, min=0.0)
        return D2
    else:
        D = torch.cdist(A, B)
        return torch.clamp(D * D, min=0.0)

def _finiteify(t: "torch.Tensor", clamp_val: float = 50.0) -> "torch.Tensor":
    import torch
    t = torch.nan_to_num(t, nan=0.0, posinf=clamp_val, neginf=-clamp_val)
    return torch.clamp(t, -clamp_val, clamp_val)

def projection_consistency(pred: Dict[str, "torch.Tensor"], x4: "torch.Tensor", pair_frac: float):
    import torch.nn.functional as F
    B = x4.shape[0]
    m = max(1, int(B * pair_frac))
    i, j = _pair_indices(B, m, device=x4.device)
    true = {'wxy': x4[:, [0,1,2]], 'wxz': x4[:, [0,1,3]], 'wyz': x4[:, [0,2,3]], 'xyz': x4[:, [1,2,3]]}
    loss = 0.0
    for key in ('wxy','wxz','wyz','xyz'):
        t = _finiteify(true[key]); p = _finiteify(pred[key])
        d2_true = ((t[i] - t[j])**2).sum(dim=1)
        d2_pred = ((p[i] - p[j])**2).sum(dim=1)
        loss = loss + F.mse_loss(d2_pred, d2_true)
    return loss / 4.0

def _contrastive_single(pred3: "torch.Tensor", pair_frac: float, margin: float):
    import torch, torch.nn.functional as F
    P = _finiteify(pred3)
    B = P.shape[0]; m = max(1, int(B * pair_frac))
    i, j = _pair_indices(B, m, device=P.device)
    d2 = ((P[i] - P[j])**2).sum(dim=1)
    y = torch.zeros(m, device=P.device); y[: m // 2] = 1.0
    y = y[torch.randperm(m, device=P.device)]
    pos = (y == 1); neg = ~pos
    lp = (d2[pos]).mean() if pos.any() else torch.tensor(0.0, device=P.device)
    ln = (F.relu(margin*margin - d2[neg])).mean() if neg.any() else torch.tensor(0.0, device=P.device)
    return lp + ln

def contrastive_all(pred: Dict[str, "torch.Tensor"], pair_frac: float, margin: float):
    return sum(_contrastive_single(pred[k], pair_frac, margin) for k in ('wxy','wxz','wyz','xyz')) / 4.0

def _triplet_single(pred3: "torch.Tensor", pair_frac: float, margin: float):
    import torch, torch.nn.functional as F
    P = _finiteify(pred3)
    B = P.shape[0]; m = max(1, int(B * pair_frac))
    a = torch.randint(0, B, (m,), device=P.device)
    p = torch.randint(0, B, (m,), device=P.device)
    n = torch.randint(0, B, (m,), device=P.device)
    mask = (a != p) & (a != n) & (p != n)
    if mask.sum() < m:
        while mask.sum() < m:
            a = torch.randint(0, B, (m,), device=P.device)
            p = torch.randint(0, B, (m,), device=P.device)
            n = torch.randint(0, B, (m,), device=P.device)
            mask = (a != p) & (a != n) & (p != n)
    d2_ap = ((P[a] - P[p])**2).sum(dim=1)
    d2_an = ((P[a] - P[n])**2).sum(dim=1)
    return F.relu(d2_ap - d2_an + margin*margin).mean()

def triplet_all(pred: Dict[str, "torch.Tensor"], pair_frac: float, margin: float):
    return sum(_triplet_single(pred[k], pair_frac, margin) for k in ('wxy','wxz','wyz','xyz')) / 4.0

def plane_reconstruction(pred: Dict[str, "torch.Tensor"], x4: "torch.Tensor"):
    import torch.nn.functional as F, torch
    w = torch.stack([pred['wxy'][:,0], pred['wxz'][:,0], pred['wyz'][:,0]], dim=1).mean(dim=1)
    x = torch.stack([pred['wxy'][:,1], pred['wxz'][:,1], pred['xyz'][:,0]], dim=1).mean(dim=1)
    y = torch.stack([pred['wxy'][:,2], pred['wyz'][:,1], pred['xyz'][:,1]], dim=1).mean(dim=1)
    z = torch.stack([pred['wxz'][:,2], pred['wyz'][:,2], pred['xyz'][:,2]], dim=1).mean(dim=1)
    x4_hat = torch.stack([w,x,y,z], dim=1)
    x4_hat = _finiteify(x4_hat)
    return F.mse_loss(x4_hat, x4)

def anchor_pull_loss(pred3: "torch.Tensor", anchors: "torch.Tensor", k: int = 4, sigma: float = 0.5):
    import torch, torch.nn.functional as F
    if anchors is None or anchors.numel() == 0:
        return torch.tensor(0.0, device=pred3.device)
    A = _finiteify(anchors)
    P = _finiteify(pred3)
    if A.shape[0] == 0:
        return torch.tensor(0.0, device=P.device)
    d = torch.cdist(P, A)
    d = torch.nan_to_num(d, nan=0.0, posinf=1e6, neginf=1e6).clamp(0.0, 1e6)
    k_eff = min(k, A.shape[0])
    vals, idx = torch.topk(d, k=k_eff, largest=False)
    vals = vals.clamp(0.0, 100.0)
    w = torch.exp(- (vals ** 2) / (2 * (sigma ** 2)))
    sel = A[idx]  # (B,k,3)
    denom = (w.sum(dim=1, keepdim=True) + 1e-8)
    target = (w.unsqueeze(-1) * sel).sum(dim=1) / denom
    target = _finiteify(target)
    return F.mse_loss(P, target)

def jacobian_reg(model: "ProjectionModel", x: "torch.Tensor", eps: float = 1e-3):
    import torch
    x = _finiteify(x)
    h0 = model.net.encoder(x)
    D = x.shape[1]
    loss = 0.0
    for d in range(D):
        dx = torch.zeros_like(x)
        dx[:, d] = eps
        h1 = model.net.encoder(_finiteify(x + dx))
        Jd = (h1 - h0) / eps
        Jd = _finiteify(Jd)
        loss = loss + (Jd.pow(2).sum(dim=1)).mean()
    return loss / D

def _pairwise_upper_dists(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    G = X @ X.T
    sq = np.sum(X * X, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * G
    np.maximum(D2, 0.0, out=D2)
    D = np.sqrt(D2, out=D2)
    iu = np.triu_indices(D.shape[0], k=1)
    return D[iu]

def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 2 or b.size < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt((a * a).sum() * (b * b).sum()) + 1e-12
    return float(a.dot(b) / denom)

def _condensed_indices(n: int):
    ii, jj = [], []
    for i in range(n - 1):
        for j in range(i + 1, n):
            ii.append(i); jj.append(j)
    return np.asarray(ii, dtype=np.int32), np.asarray(jj, dtype=np.int32)

def evaluate_pcc_4d_vs_projections(
    model: "ProjectionModel",
    data_loader,
    plots_dir: str,
    max_points: int = 2000,
    seed: int = 42,
    save_csv: bool = True,
    csv_name: str = "pairwise_distances_4d_vs_heads.csv",
):
    import torch
    device = next(model.parameters()).device  
    model.net.eval()  
    with torch.no_grad():
        xs, wxy_list, wxz_list, wyz_list, xyz_list = [], [], [], [], []
        for xb, _ in data_loader:
            xb = xb.to(device)
            wxy, wxz, wyz, xyz = model(xb)
            xs.append(xb.cpu())
            wxy_list.append(wxy.cpu())
            wxz_list.append(wxz.cpu())
            wyz_list.append(wyz.cpu())
            xyz_list.append(xyz.cpu())
    X4  = torch.cat(xs, dim=0).numpy()
    WXY = torch.cat(wxy_list, dim=0).numpy()
    WXZ = torch.cat(wxz_list, dim=0).numpy()
    WYZ = torch.cat(wyz_list, dim=0).numpy()
    XYZ = torch.cat(xyz_list, dim=0).numpy()

    N = X4.shape[0]
    if N < 3:
        print("[PCC] Not enough points to form pairs.")
        return

    rng = np.random.default_rng(seed)
    if N > max_points:
        idx = np.sort(rng.choice(N, size=max_points, replace=False))
        X4s, WXYs, WXZs, WYZs, XYZs = X4[idx], WXY[idx], WXZ[idx], WYZ[idx], XYZ[idx]
    else:
        X4s, WXYs, WXZs, WYZs, XYZs = X4, WXY, WXZ, WYZ, XYZ

    n_sub = X4s.shape[0]
    print(f"[PCC] Using {n_sub} points to compute pairwise distances.")
    d4   = _pairwise_upper_dists(X4s)
    dwxy = _pairwise_upper_dists(WXYs)
    dwxz = _pairwise_upper_dists(WXZs)
    dwyz = _pairwise_upper_dists(WYZs)
    dxyz = _pairwise_upper_dists(XYZs)

    r_wxy = _pearson_r(d4, dwxy)
    r_wxz = _pearson_r(d4, dwxz)
    r_wyz = _pearson_r(d4, dwyz)
    r_xyz = _pearson_r(d4, dxyz)

    print(f"[PCC] 4D↔WXY = {r_wxy:.4f}")
    print(f"[PCC] 4D↔WXZ = {r_wxz:.4f}")
    print(f"[PCC] 4D↔WYZ = {r_wyz:.4f}")
    print(f"[PCC] 4D↔XYZ = {r_xyz:.4f}")

    if save_csv:
        ii, jj = _condensed_indices(n_sub)
        out = pd.DataFrame({
            "i": ii, "j": jj,
            "d4": d4, "dwxy": dwxy, "dwxz": dwxz, "dwyz": dwyz, "dxyz": dxyz,
        })
        os.makedirs(plots_dir, exist_ok=True)
        out_path = os.path.join(plots_dir, csv_name)
        out.to_csv(out_path, index=False)
        print(f"[PCC] Saved {len(out)} pair rows to {out_path}")

    return {
        "r_wxy": r_wxy, "r_wxz": r_wxz, "r_wyz": r_wyz, "r_xyz": r_xyz,
        "n_points_used": n_sub, "n_pairs": int(n_sub * (n_sub - 1) // 2),
    }

def train_one(model: "ProjectionModel", train_loader, val_loader,
              anchors: Optional[Dict[str, "torch.Tensor"]],
              cfg: "TrainCfg", plots_dir: str,
              assert_finite_once: bool = True) -> Tuple[float, int]:
    import torch, torch.nn.functional as F, matplotlib.pyplot as plt

    device = cfg.device if torch.cuda.is_available() and cfg.device.startswith('cuda') else 'cpu'
    model = model.to(device)
    if anchors is not None:
        anchors = {k: v.to(device=device, dtype=torch.float32) for k, v in anchors.items()}

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    hist = {'train': [], 'val': []}
    did_assert = False

    best_val = float('inf')
    best_epoch = -1
    best_state = None
    no_improve = 0

    for epoch in range(1, cfg.epochs+1):
        model.net.train() 
        tr_loss = 0.0
        for xb, _ in train_loader:
            xb = xb.to(device)
            if assert_finite_once and not did_assert:
                if not torch.isfinite(xb).all():
                    raise RuntimeError("Non-finite values detected in training batch inputs.")
                did_assert = True

            wxy, wxz, wyz, xyz = model(_finiteify(xb))
            pred = {'wxy': _finiteify(wxy), 'wxz': _finiteify(wxz), 'wyz': _finiteify(wyz), 'xyz': _finiteify(xyz)}

            L_cons = projection_consistency(pred, xb, pair_frac=0.25)
            L_con  = contrastive_all(pred, pair_frac=0.25, margin=1.0)
            L_tri  = triplet_all(pred, pair_frac=0.25, margin=0.5)
            L_rec  = plane_reconstruction(pred, xb)
            L_jac  = jacobian_reg(model, xb, eps=1e-3)
            L_anc  = 0.0
            if anchors is not None:
                L_anc = (
                    anchor_pull_loss(pred['wxy'], anchors['wxy'], k=4, sigma=0.5) +
                    anchor_pull_loss(pred['wxz'], anchors['wxz'], k=4, sigma=0.5) +
                    anchor_pull_loss(pred['wyz'], anchors['wyz'], k=4, sigma=0.5) +
                    anchor_pull_loss(pred['xyz'], anchors['xyz'], k=4, sigma=0.5)
                ) / 4.0

            w_cons = F.softplus(model.net.log_lambda)
            w_con  = F.softplus(model.net.log_alpha)
            w_tri  = F.softplus(model.net.log_beta)
            w_rec  = F.softplus(model.net.log_gamma)
            w_jac  = F.softplus(model.net.log_tau)
            w_anc  = F.softplus(model.net.log_kappa)

            loss = w_cons*L_cons + w_con*L_con + w_tri*L_tri + w_rec*L_rec + w_jac*L_jac + w_anc*L_anc
            if not torch.isfinite(loss):
                print("[warn] non-finite loss in train batch — skipping this batch")
                continue

            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= max(1, len(train_loader.dataset))

        # Validation
        model.net.eval()  
        va_loss = 0.0
        with torch.no_grad():
            for xb, _ in val_loader:
                xb = xb.to(device)
                wxy, wxz, wyz, xyz = model(_finiteify(xb))
                pred = {'wxy': _finiteify(wxy), 'wxz': _finiteify(wxz), 'wyz': _finiteify(wyz), 'xyz': _finiteify(xyz)}
                L_cons = projection_consistency(pred, xb, pair_frac=0.25)
                L_con  = contrastive_all(pred, pair_frac=0.25, margin=1.0)
                L_tri  = triplet_all(pred, pair_frac=0.25, margin=0.5)
                L_rec  = plane_reconstruction(pred, xb)
                L_jac  = jacobian_reg(model, xb, eps=1e-3)
                L_anc  = 0.0
                if anchors is not None:
                    L_anc = (
                        anchor_pull_loss(pred['wxy'], anchors['wxy'], k=4, sigma=0.5) +
                        anchor_pull_loss(pred['wxz'], anchors['wxz'], k=4, sigma=0.5) +
                        anchor_pull_loss(pred['wyz'], anchors['wyz'], k=4, sigma=0.5) +
                        anchor_pull_loss(pred['xyz'], anchors['xyz'], k=4, sigma=0.5)
                    ) / 4.0
                w_cons = F.softplus(model.net.log_lambda)
                w_con  = F.softplus(model.net.log_alpha)
                w_tri  = F.softplus(model.net.log_beta)
                w_rec  = F.softplus(model.net.log_gamma)
                w_jac  = F.softplus(model.net.log_tau)
                w_anc  = F.softplus(model.net.log_kappa)
                loss = w_cons*L_cons + w_con*L_con + w_tri*L_tri + w_rec*L_rec + w_jac*L_jac + w_anc*L_anc
                if not torch.isfinite(loss):
                    loss = torch.tensor(float('inf'), device=device)
                va_loss += loss.item() * xb.size(0)
        va_loss /= max(1, len(val_loader.dataset))
        hist['train'].append(tr_loss); hist['val'].append(va_loss)
        scheduler.step(va_loss)

        # Early stopping check
        improved = va_loss < (best_val - cfg.min_delta)
        if improved:
            best_val = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(f"Epoch {epoch:03d} | train {tr_loss:.4f} | val {va_loss:.4f} | best {best_val:.4f} (epoch {best_epoch})")

        if no_improve >= cfg.patience:
            print(f"[early-stopping] No improvement ≥ {cfg.min_delta} for {cfg.patience} epochs. Stopping at epoch {epoch}.")
            break

    if best_state is not None:
        import torch
        model.load_state_dict({k: v.to(next(model.parameters()).device) for k, v in best_state.items()})
    else:
        print("[early-stopping] Warning: no best state captured; model left as-is.")

    import matplotlib.pyplot as plt
    plt.figure(); plt.plot(hist['train'], label='train'); plt.plot(hist['val'], label='val')
    plt.xlabel('epoch'); plt.ylabel('loss'); plt.legend(); plt.title('Loss Curves'); plt.tight_layout(); plt.show()

    return best_val, best_epoch

def evaluate_legacy_2d(model: "ProjectionModel", val_loader, plots_dir: str) -> None:
    import matplotlib.pyplot as plt, torch, numpy as np
    device = next(model.parameters()).device  
    model.net.eval() 
    with torch.no_grad():
        xs = []; wxy_list = []; wxz_list = []; wyz_list = []; xyz_list = []
        for xb, _ in val_loader:
            xb = xb.to(device)
            wxy, wxz, wyz, xyz = model(xb)
            xs.append(xb.cpu()); wxy_list.append(wxy.cpu()); wxz_list.append(wxz.cpu()); wyz_list.append(wyz.cpu()); xyz_list.append(xyz.cpu())
    X4  = torch.cat(xs, dim=0).numpy()
    WXY = torch.cat(wxy_list, dim=0).numpy()
    WXZ = torch.cat(wxz_list, dim=0).numpy()
    WYZ = torch.cat(wyz_list, dim=0).numpy()
    XYZ = torch.cat(xyz_list, dim=0).numpy()

    proj_xy_np = np.stack([WXY[:, 2], WXY[:, 0]], axis=1)
    proj_yz_np = np.stack([WXY[:, 0], WXY[:, 1]], axis=1)
    proj_zx_np = np.stack([XYZ[:, 1], XYZ[:, 0]], axis=1)
    original_3d = X4[:, [2,0,1]]  # (pIC50, pKi, pKd)

    fig = plt.figure(figsize=(4, 4)); ax = fig.add_subplot(111, projection='3d')
    ax.scatter(original_3d[:,0], original_3d[:,1], original_3d[:,2], s=10, alpha=0.6)
    ax.set_xlabel('pIC50'); ax.set_ylabel('pKi'); ax.set_zlabel('pKd'); ax.set_title("Original 3D Points")
    plt.tight_layout(); plt.show()

    plt.figure(figsize=(18,5))
    plt.subplot(1,3,1); plt.scatter(original_3d[:,0], original_3d[:,1], s=10); plt.title('Naive: pIC50 vs pKi'); plt.xlabel('pIC50'); plt.ylabel('pKi')
    plt.subplot(1,3,2); plt.scatter(original_3d[:,1], original_3d[:,2], s=10); plt.title('Naive: pKi vs pKd');   plt.xlabel('pKi');   plt.ylabel('pKd')
    plt.subplot(1,3,3); plt.scatter(original_3d[:,0], original_3d[:,2], s=10); plt.title('Naive: pIC50 vs pKd'); plt.xlabel('pIC50'); plt.ylabel('pKd')
    plt.tight_layout(); plt.show()

    plt.figure(figsize=(18,5))
    plt.subplot(1,3,1); plt.scatter(proj_xy_np[:,0], proj_xy_np[:,1], s=10, label='Projected'); plt.title('After Projection: pIC50 vs pKi'); plt.xlabel('pIC50'); plt.ylabel('pKi'); plt.legend()
    plt.subplot(1,3,2); plt.scatter(proj_yz_np[:,0], proj_yz_np[:,1], s=10, label='Projected'); plt.title('After Projection: pKi vs pKd');   plt.xlabel('pKi');   plt.ylabel('pKd');   plt.legend()
    plt.subplot(1,3,3); plt.scatter(proj_zx_np[:,0], proj_zx_np[:,1], s=10, label='Projected'); plt.title('After Projection: pIC50 vs pKd'); plt.xlabel('pIC50'); plt.ylabel('pKd');   plt.legend()
    plt.tight_layout(); plt.show()

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="4D→3D projection with NaN-safe pipeline, anchors, PCC, and early stopping")
    parser.add_argument("--ki",   default="./data/raw/gf-ki.txt")
    parser.add_argument("--kd",   default="./data/raw/gf-kd.txt")
    parser.add_argument("--ic50", default="./data/raw/gf-ic50.txt")
    parser.add_argument("--ec50", default="./data/raw/gf-ec50.txt")
    parser.add_argument("--plots-dir", default="./outputs/4d_to_3d/plots", help="Where to save plots")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--anchor-K", type=int, default=8, help="Condense to K anchors per head (<=0 to disable)")
    parser.add_argument("--anchor-method", default="quantile", choices=["quantile","random"])
    parser.add_argument("--no-assert", action="store_true", help="Disable early NaN tripwire assert")
    parser.add_argument("--pcc-max-points", type=int, default=2000, help="Max validation points to use for PCC distance correlations")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (epochs without sufficient improvement)")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="Minimum improvement in val loss to reset patience")
    args = parser.parse_args(argv)

    _patch_matplotlib(args.plots_dir)
    set_seed(args.seed)

    X4_z, mean4_p, std4_p = assemble_4d_p_values_with_stats(args.ki, args.kd, args.ic50, args.ec50)

    torch, _, _, _, DataLoader, random_split = _torch()
    dataset = Array4DDataset(X4_z)
    n_total = len(dataset)
    if n_total < 4:
        raise RuntimeError(f"Too few samples after assembly: {n_total}")

    n_val = max(1, int(round(n_total * 0.2)))
    n_train = max(1, n_total - n_val)

    train_set, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
    drop_last = len(train_set) > args.batch_size
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=drop_last)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False)

    anchors_std = None
    if args.anchor_K and args.anchor_K > 0:
        anchors_p = extract_4d_to_3d_anchors(args.ki, args.kd, args.ic50, args.ec50,
                                             K_per_head=args.anchor_K, method=args.anchor_method, seed=args.seed)
        anchors_std = standardize_anchors_with_X4_stats(anchors_p, mean4_p, std4_p)
        ensure_dir(args.plots_dir)
        for head, arr in anchors_p.items():
            np.save(os.path.join(args.plots_dir, f"anchors_p_{head}.npy"), arr)
        for head, arr in anchors_std.items():
            np.save(os.path.join(args.plots_dir, f"anchors_std_{head}.npy"), arr)
            print(f"[anchors] {head}: {arr.shape}")

    anchors_torch = None
    if anchors_std is not None:
        anchors_torch = {k: torch.tensor(v, dtype=torch.float32) for k, v in anchors_std.items()}

    model = ProjectionModel(hidden=64)
    cfg = TrainCfg(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        min_delta=args.min_delta,
    )
    best_val, best_epoch = train_one(model, train_loader, val_loader, anchors_torch, cfg, args.plots_dir, assert_finite_once=not args.no_assert)
    print(f"[train] Best val loss {best_val:.6f} at epoch {best_epoch}")

    evaluate_legacy_2d(model, val_loader, args.plots_dir)

    # PCC: pairwise distance correlations (4D vs each 3D head)
    pcc_stats = evaluate_pcc_4d_vs_projections(
        model, val_loader, plots_dir=args.plots_dir,
        max_points=args.pcc_max_points, seed=args.seed,
        save_csv=True, csv_name="pairwise_distances_4d_vs_heads.csv",
    )
    if pcc_stats is not None:
        print("[PCC Summary]", pcc_stats)

    ensure_dir(args.plots_dir)

    # Save model to ./models/ directory
    model_save_path = "./models/model_4d_to_3d.pth"
    ensure_dir(os.path.dirname(model_save_path))
    torch.save({
        "model": model.state_dict(),
        "config": {
            "anchor_K": args.anchor_K,
            "anchor_method": args.anchor_method,
            "paths": {"ki": args.ki, "kd": args.kd, "ic50": args.ic50, "ec50": args.ec50},
            "mean4_p": mean4_p,
            "std4_p": std4_p,
            "best_val": best_val,
            "best_epoch": best_epoch,
        }
    }, model_save_path)
    print(f"[saved] {model_save_path}")
    return 0

if __name__ == "__main__":
    import sys
    raise SystemExit(main())

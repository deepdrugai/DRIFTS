"""
Test Full Cascade Pipeline: 4D → 3D → 2D → 1D

This script loads the trained models and runs the complete cascade
to verify the end-to-end pipeline works correctly.

Usage:
    python cascade/test_cascade.py
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def safe_float(val):
    try:
        val = str(val).strip().replace("<", "").replace(">", "")
        return float(val)
    except:
        return None


def to_p_nM(x):
    if x is None or x <= 0:
        return None
    return -np.log10(x / 1e9)


def load_4d_data(path_ki, path_kd, path_ic50, path_ec50):
    """Load and prepare 4D data."""
    print("\n" + "="*70)
    print("LOADING 4D DATA")
    print("="*70)

    ki = pd.read_csv(path_ki, sep="\t", on_bad_lines='skip')
    kd = pd.read_csv(path_kd, sep="\t", on_bad_lines='skip')
    ic50 = pd.read_csv(path_ic50, sep="\t", on_bad_lines='skip')
    ec50 = pd.read_csv(path_ec50, sep="\t", on_bad_lines='skip')

    ki.columns = ["DrugID", "ProteinID", "Ki"]
    kd.columns = ["DrugID", "ProteinID", "Kd"]
    ic50.columns = ["DrugID", "ProteinID", "IC50"]
    ec50.columns = ["DrugID", "ProteinID", "EC50"]

    ki_map = {(r.DrugID, r.ProteinID): safe_float(r.Ki) for _, r in ki.iterrows()}
    kd_map = {(r.DrugID, r.ProteinID): safe_float(r.Kd) for _, r in kd.iterrows()}
    ic50_map = {(r.DrugID, r.ProteinID): safe_float(r.IC50) for _, r in ic50.iterrows()}
    ec50_map = {(r.DrugID, r.ProteinID): safe_float(r.EC50) for _, r in ec50.iterrows()}

    all_keys = set(ki_map.keys()) & set(kd_map.keys()) & set(ic50_map.keys()) & set(ec50_map.keys())

    data_4d = []
    for key in all_keys:
        pk = to_p_nM(ki_map[key])
        pd = to_p_nM(kd_map[key])
        pi = to_p_nM(ic50_map[key])
        pe = to_p_nM(ec50_map[key])
        if None not in (pk, pd, pi, pe):
            data_4d.append([pk, pd, pi, pe])

    data_4d = np.array(data_4d, dtype=np.float32)
    print(f"✓ Loaded {data_4d.shape[0]} points with 4D measurements")
    print(f"  Shape: {data_4d.shape}")

    return data_4d


# Define model architectures
class ProjectionNet4Dto3D(nn.Module):
    """4D→3D model structure."""
    def __init__(self, hidden: int = 64):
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
        self.log_lambda = nn.Parameter(torch.log(torch.tensor(1.0)))
        self.log_alpha = nn.Parameter(torch.log(torch.tensor(0.5)))
        self.log_beta = nn.Parameter(torch.log(torch.tensor(0.5)))
        self.log_gamma = nn.Parameter(torch.log(torch.tensor(1.0)))
        self.log_tau = nn.Parameter(torch.log(torch.tensor(0.1)))
        self.log_kappa = nn.Parameter(torch.log(torch.tensor(0.5)))

    def forward(self, x):
        h = self.encoder(x)
        return (self.head_wxy(h), self.head_wxz(h),
                self.head_wyz(h), self.head_xyz(h))


class ProjectionModel3Dto2D(nn.Module):
    """3D→2D model structure."""
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU()
        )
        self.head_xy = nn.Linear(hidden_dim // 2, 2)
        self.head_yz = nn.Linear(hidden_dim // 2, 2)
        self.head_zx = nn.Linear(hidden_dim // 2, 2)
        self.log_lambda = nn.Parameter(torch.tensor(0.0))
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.log_beta = nn.Parameter(torch.tensor(0.0))
        self.log_gamma = nn.Parameter(torch.tensor(0.0))
        self.log_triplet = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        h = self.encoder(x)
        return self.head_xy(h), self.head_yz(h), self.head_zx(h)


class ProjectionModel1D(nn.Module):
    """2D→1D model structure."""
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU()
        )
        self.head_x = nn.Linear(hidden_dim // 2, 1)
        self.head_y = nn.Linear(hidden_dim // 2, 1)
        self.log_lambda = nn.Parameter(torch.tensor(0.0))
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.log_beta = nn.Parameter(torch.tensor(0.0))
        self.log_gamma = nn.Parameter(torch.tensor(0.0))
        self.log_triplet = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        h = self.encoder(x)
        return self.head_x(h), self.head_y(h)


def main():
    print("\n" + "="*70)
    print("TESTING FULL CASCADE: 4D → 3D → 2D → 1D")
    print("="*70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ===== STAGE 0: Load 4D Data =====
    data_4d = load_4d_data(
        "./data/raw/gf-ki.txt",
        "./data/raw/gf-kd.txt",
        "./data/raw/gf-ic50.txt",
        "./data/raw/gf-ec50.txt"
    )

    # ===== STAGE 1: 4D → 3D =====
    print("\n" + "="*70)
    print("STAGE 1: 4D → 3D")
    print("="*70)

    model_4d_3d_path = "./models/model_4d_to_3d.pth"
    print(f"Loading: {model_4d_3d_path}")

    checkpoint = torch.load(model_4d_3d_path, map_location=device, weights_only=False)
    model_4d_3d = ProjectionNet4Dto3D(hidden=64)
    model_4d_3d.load_state_dict(checkpoint['model'])
    model_4d_3d.to(device)
    model_4d_3d.eval()

    with torch.no_grad():
        data_tensor = torch.tensor(data_4d, dtype=torch.float32).to(device)
        wxy, wxz, wyz, xyz = model_4d_3d(data_tensor)
        proj_xyz = xyz.cpu().numpy()

    print(f"✓ Generated xyz projection: {proj_xyz.shape}")

    # ===== STAGE 2: 3D → 2D (xyz path) =====
    print("\n" + "="*70)
    print("STAGE 2: 3D (xyz) → 2D")
    print("="*70)

    model_3d_2d_path = "./models/model_3d_to_2d_xyz.pth"
    print(f"Loading: {model_3d_2d_path}")

    checkpoint = torch.load(model_3d_2d_path, map_location=device, weights_only=False)
    model_3d_2d = ProjectionModel3Dto2D(hidden_dim=16)
    model_3d_2d.load_state_dict(checkpoint['model_state_dict'])
    model_3d_2d.to(device)
    model_3d_2d.eval()

    with torch.no_grad():
        data_tensor = torch.tensor(proj_xyz, dtype=torch.float32).to(device)
        proj_xy, proj_yz, proj_zx = model_3d_2d(data_tensor)
        proj_xy = proj_xy.cpu().numpy()
        proj_yz = proj_yz.cpu().numpy()
        proj_zx = proj_zx.cpu().numpy()

    print(f"✓ Generated xy projection: {proj_xy.shape}")
    print(f"✓ Generated yz projection: {proj_yz.shape}")
    print(f"✓ Generated zx projection: {proj_zx.shape}")

    # ===== STAGE 3: 2D → 1D (xy plane) =====
    print("\n" + "="*70)
    print("STAGE 3: 2D (xy) → 1D")
    print("="*70)

    model_2d_1d_path = "./models/model_2d_to_1d_xyz_xy.pth"
    print(f"Loading: {model_2d_1d_path}")

    checkpoint = torch.load(model_2d_1d_path, map_location=device, weights_only=False)
    model_2d_1d = ProjectionModel1D(hidden_dim=16)
    model_2d_1d.load_state_dict(checkpoint['model_state_dict'])
    model_2d_1d.to(device)
    model_2d_1d.eval()

    with torch.no_grad():
        data_tensor = torch.tensor(proj_xy, dtype=torch.float32).to(device)
        proj_x, proj_y = model_2d_1d(data_tensor)
        proj_x = proj_x.cpu().numpy()
        proj_y = proj_y.cpu().numpy()

    print(f"✓ Generated x axis: {proj_x.shape}")
    print(f"✓ Generated y axis: {proj_y.shape}")

    # ===== SUMMARY =====
    print("\n" + "="*70)
    print("CASCADE COMPLETE! ✓")
    print("="*70)
    print("\nFull cascade flow:")
    print(f"  4D data:     {data_4d.shape}")
    print(f"    ↓ [model_4d_to_3d.pth]")
    print(f"  3D (xyz):    {proj_xyz.shape}")
    print(f"    ↓ [model_3d_to_2d_xyz.pth]")
    print(f"  2D (xy):     {proj_xy.shape}")
    print(f"    ↓ [model_2d_to_1d_xyz_xy.pth]")
    print(f"  1D (x, y):   {proj_x.shape}, {proj_y.shape}")

    # Save results
    output_path = "./cascade_test_results.npz"
    np.savez(
        output_path,
        data_4d=data_4d,
        proj_xyz_3d=proj_xyz,
        proj_xy_2d=proj_xy,
        proj_yz_2d=proj_yz,
        proj_zx_2d=proj_zx,
        proj_x_1d=proj_x,
        proj_y_1d=proj_y
    )
    print(f"\n✓ All projections saved to: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

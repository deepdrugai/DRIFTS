"""
Extract 3D Projections from 4D→3D Model

This helper script loads the trained 4D→3D model and generates
3D projections that can be used as input for the 3D→2D v2 model.

Usage:
    python cascade/extract_3d_projections.py --output ./data/wxy_projection.npy
"""

import os
import sys
import argparse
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
    print("\n[Loading 4D Data]")

    import pandas as pd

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

    # Find pairs with all 4 measurements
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
    print(f"[4D Data] Loaded {data_4d.shape[0]} points with all 4 measurements")

    return data_4d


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
        # loss weight parameters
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract 3D projections from 4D→3D model")
    parser.add_argument("--ki", default="./data/raw/gf-ki.txt")
    parser.add_argument("--kd", default="./data/raw/gf-kd.txt")
    parser.add_argument("--ic50", default="./data/raw/gf-ic50.txt")
    parser.add_argument("--ec50", default="./data/raw/gf-ec50.txt")
    parser.add_argument("--model", default="./models/model_4d_to_3d.pth",
                       help="Path to trained 4D→3D model")
    parser.add_argument("--projection", default="wxy", choices=["wxy", "wxz", "wyz", "xyz"],
                       help="Which 3D projection to extract")
    parser.add_argument("--output", default="./data/wxy_projection.npy",
                       help="Output path for 3D projection (.npy)")

    args = parser.parse_args(argv)

    # Load 4D data
    data_4d = load_4d_data(args.ki, args.kd, args.ic50, args.ec50)

    # Load trained model
    print(f"\n[Loading Model] {args.model}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    model = ProjectionNet4Dto3D(hidden=64)
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    model.eval()

    # Generate 3D projections
    print(f"[Generating Projections]")
    with torch.no_grad():
        data_tensor = torch.tensor(data_4d, dtype=torch.float32).to(device)
        wxy, wxz, wyz, xyz = model(data_tensor)

        projections = {
            'wxy': wxy.cpu().numpy(),
            'wxz': wxz.cpu().numpy(),
            'wyz': wyz.cpu().numpy(),
            'xyz': xyz.cpu().numpy()
        }

    # Extract requested projection
    proj_3d = projections[args.projection]
    print(f"[Extracted] {args.projection}: shape={proj_3d.shape}")

    # Save
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    np.save(args.output, proj_3d)
    print(f"[Saved] {args.output}")

    # Also save all projections together
    all_output = args.output.replace('.npy', '_all.npz')
    np.savez(all_output, **projections)
    print(f"[Saved All] {all_output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

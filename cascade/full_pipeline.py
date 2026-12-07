"""
Full Dimension Reduction Pipeline: 4D → 3D → 2D → 1D

This script orchestrates the complete cascade of dimensionality reduction
from 4D drug-protein affinity data down to 1D projections.

Pipeline stages:
    4D (pKi, pKd, pIC50, pEC50)
        ↓ [4D→3D model]
    3D projections (wxy, wxz, wyz, xyz)
        ↓ [3D→2D model]
    2D projections (xy, yz, zx per 3D space)
        ↓ [2D→1D model]
    1D projections (x, y per 2D space)

Usage:
    python cascade/full_pipeline.py
    python cascade/full_pipeline.py --plots-dir ./my_results
    python cascade/full_pipeline.py --retrain-all
"""

import os
import sys
import argparse
import numpy as np
import torch
from datetime import datetime

# Import from existing scripts
import importlib.util

# Note: pandas imported inside functions to avoid conflicts


def import_module_from_file(module_name, file_path):
    """Dynamically import a module from a file path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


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
    print("STAGE 0: Loading 4D Data")
    print("="*70)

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
    print(f"[4D Data] Shape: {data_4d.shape} (pKi, pKd, pIC50, pEC50)")

    return data_4d


def run_4d_to_3d(data_4d, model_path, device, force_retrain=False):
    """Run 4D→3D projection."""
    import torch.nn as nn

    print("\n" + "="*70)
    print("STAGE 1: 4D → 3D Projection")
    print("="*70)

    # Define 4D→3D model structure (matches dimension_reduction_4d_fixed_v2.py)
    class ProjectionNet4Dto3D(nn.Module):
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
            # weights for loss terms
            self.log_lambda = nn.Parameter(torch.log(torch.tensor(1.0)))
            self.log_alpha  = nn.Parameter(torch.log(torch.tensor(0.5)))
            self.log_beta   = nn.Parameter(torch.log(torch.tensor(0.5)))
            self.log_gamma  = nn.Parameter(torch.log(torch.tensor(1.0)))
            self.log_tau    = nn.Parameter(torch.log(torch.tensor(0.1)))
            self.log_kappa  = nn.Parameter(torch.log(torch.tensor(0.5)))

        def forward(self, x):
            h = self.encoder(x)
            return (self.head_wxy(h), self.head_wxz(h),
                    self.head_wyz(h), self.head_xyz(h))

    # Check if model exists
    if os.path.exists(model_path) and not force_retrain:
        print(f"[4D→3D] Loading existing model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model = ProjectionNet4Dto3D(hidden=64)
        model.load_state_dict(checkpoint['model'])
        model.to(device)
        model.eval()
    else:
        print("[4D→3D] ERROR: No trained 4D→3D model found!")
        print("[4D→3D] Please train the model first by running:")
        print("[4D→3D]   python cascade/dimension_reduction_4d_fixed_v2.py \\")
        print("[4D→3D]     --ki ./data/raw/gf-ki.txt \\")
        print("[4D→3D]     --kd ./data/raw/gf-kd.txt \\")
        print("[4D→3D]     --ic50 ./data/raw/gf-ic50.txt \\")
        print("[4D→3D]     --ec50 ./data/raw/gf-ec50.txt \\")
        print("[4D→3D]     --plots-dir ./plots_4d_3d")
        print(f"[4D→3D] Model will be saved to: {model_path}")
        print("\n[4D→3D] Exiting pipeline. Train the 4D→3D model first.")
        sys.exit(1)

    # Generate projections
    print("[4D→3D] Generating 3D projections...")
    with torch.no_grad():
        data_tensor = torch.tensor(data_4d, dtype=torch.float32).to(device)
        wxy, wxz, wyz, xyz = model(data_tensor)

        proj_wxy = wxy.cpu().numpy()
        proj_wxz = wxz.cpu().numpy()
        proj_wyz = wyz.cpu().numpy()
        proj_xyz = xyz.cpu().numpy()

    print(f"[4D→3D] Generated 4 3D projections:")
    print(f"  - wxy: {proj_wxy.shape}")
    print(f"  - wxz: {proj_wxz.shape}")
    print(f"  - wyz: {proj_wyz.shape}")
    print(f"  - xyz: {proj_xyz.shape}")

    return {
        'wxy': proj_wxy,
        'wxz': proj_wxz,
        'wyz': proj_wyz,
        'xyz': proj_xyz
    }


def run_3d_to_2d(data_3d, model_path, device, force_retrain=False):
    """Run 3D→2D projection."""
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from sklearn.model_selection import train_test_split

    print("\n" + "="*70)
    print("STAGE 2: 3D → 2D Projection")
    print("="*70)

    # Define 3D→2D model (matches dimension_reduction_3d_to_2d_v2.py)
    class ProjectionModel3Dto2D(nn.Module):
        def __init__(self, hidden_dim: int = 16):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(3, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU()
            )
            self.head_xy = nn.Linear(hidden_dim // 2, 2)
            self.head_yz = nn.Linear(hidden_dim // 2, 2)
            self.head_zx = nn.Linear(hidden_dim // 2, 2)
            # Learnable loss weights
            self.log_lambda = nn.Parameter(torch.tensor(0.0))
            self.log_alpha = nn.Parameter(torch.tensor(0.0))
            self.log_beta = nn.Parameter(torch.tensor(0.0))
            self.log_gamma = nn.Parameter(torch.tensor(0.0))
            self.log_triplet = nn.Parameter(torch.tensor(0.0))

        def forward(self, x):
            h = self.encoder(x)
            return self.head_xy(h), self.head_yz(h), self.head_zx(h)

    # Check if model exists and load it
    if os.path.exists(model_path) and not force_retrain:
        print(f"[3D→2D] Loading existing model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model = ProjectionModel3Dto2D(hidden_dim=16)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
    else:
        print("[3D→2D] ERROR: No trained 3D→2D model found!")
        print("[3D→2D] Please train the model first by running:")
        print("[3D→2D]   # Extract xyz projection")
        print("[3D→2D]   python cascade/extract_3d_projections.py --projection xyz --output ./data/xyz_projection.npy")
        print("[3D→2D]   # Train 3D→2D v2 model")
        print("[3D→2D]   python cascade/dimension_reduction_3d_to_2d_v2.py \\")
        print("[3D→2D]     --input-3d ./data/xyz_projection.npy \\")
        print("[3D→2D]     --model-save-path ./models/model_3d_to_2d_xyz.pth")
        print(f"[3D→2D] Model will be saved to: {model_path}")
        print("\n[3D→2D] Exiting pipeline. Train the 3D→2D model first.")
        sys.exit(1)

    # Generate projections
    print("[3D→2D] Generating 2D projections...")
    model.eval()
    with torch.no_grad():
        data_tensor = torch.tensor(data_3d, dtype=torch.float32).to(device)
        proj_xy, proj_yz, proj_zx = model(data_tensor)

        proj_xy = proj_xy.cpu().numpy()
        proj_yz = proj_yz.cpu().numpy()
        proj_zx = proj_zx.cpu().numpy()

    print(f"[3D→2D] Generated 3 2D projections:")
    print(f"  - xy: {proj_xy.shape}")
    print(f"  - yz: {proj_yz.shape}")
    print(f"  - zx: {proj_zx.shape}")

    return {
        'xy': proj_xy,
        'yz': proj_yz,
        'zx': proj_zx
    }


def run_2d_to_1d(data_2d, plane_name, device, model_path=None, force_retrain=False):
    """Run 2D→1D projection for a single plane."""
    from sklearn.model_selection import train_test_split

    # Import model from 2d_to_1d script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dim_2d_1d = import_module_from_file(
        "dimension_reduction_2d_to_1d",
        os.path.join(script_dir, "dimension_reduction_2d_to_1d.py")
    )

    # Check if we should load existing model
    if model_path and os.path.exists(model_path) and not force_retrain:
        print(f"[2D→1D] Loading existing model for {plane_name} plane from {model_path}")
        model = dim_2d_1d.load_2d_to_1d_model(model_path, device)
        best_val = None  # Already printed in load function
    else:
        print(f"[2D→1D] Training model for {plane_name} plane...")

        train_data, val_data = train_test_split(data_2d, test_size=0.2, random_state=42)

        model, train_hist, val_hist, best_val = dim_2d_1d.train_one_split(
            train_data, val_data,
            seed=42, max_epochs=500, patience=30,
            lr=1e-2, verbose_every=0, device=device,
            model_save_path=model_path
        )

        print(f"[2D→1D] {plane_name}: Best val loss = {best_val:.6f}")

    # Generate 1D projections
    model.eval()
    with torch.no_grad():
        data_tensor = torch.tensor(data_2d, dtype=torch.float32).to(device)
        proj_x, proj_y = model(data_tensor)
        proj_x = proj_x.cpu().numpy()
        proj_y = proj_y.cpu().numpy()

    return {
        'x': proj_x,
        'y': proj_y,
        'model': model,
        'best_val': best_val
    }


def run_full_pipeline(args):
    """Execute the complete 4D→3D→2D→1D pipeline."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Pipeline] Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ===== STAGE 0: Load 4D Data =====
    data_4d = load_4d_data(args.ki, args.kd, args.ic50, args.ec50)

    # ===== STAGE 1: 4D → 3D =====
    model_4d_3d_path = os.path.join(args.models_dir, "model_4d_to_3d.pth")
    projections_3d = run_4d_to_3d(
        data_4d,
        model_4d_3d_path,
        device,
        force_retrain=args.retrain_all or args.retrain_4d_3d
    )

    # ===== STAGE 2: 3D → 2D (for each 3D projection) =====
    # Using xyz projection (can expand to all 4: wxy, wxz, wyz, xyz)
    print("\n[Pipeline] Using 'xyz' 3D projection for 3D→2D stage")
    data_3d = projections_3d['xyz']

    model_3d_2d_path = os.path.join(args.models_dir, "model_3d_to_2d_xyz.pth")
    projections_2d = run_3d_to_2d(
        data_3d,
        model_3d_2d_path,
        device,
        force_retrain=args.retrain_all or args.retrain_3d_2d
    )

    # ===== STAGE 3: 2D → 1D (for each 2D projection) =====
    print("\n" + "="*70)
    print("STAGE 3: 2D → 1D Projection")
    print("="*70)

    # Parse which planes to process
    planes_to_process = [p.strip() for p in args.planes.split(',')]
    print(f"[2D→1D] Processing planes: {', '.join(planes_to_process)}")

    projections_1d = {}
    for plane_name, data_2d in projections_2d.items():
        # Skip planes not in the list
        if plane_name not in planes_to_process:
            print(f"[2D→1D] Skipping {plane_name} plane (not in --planes argument)")
            continue

        # Model naming: model_2d_to_1d_xyz_xy.pth (includes 3D projection source)
        model_2d_1d_path = os.path.join(args.models_dir, f"model_2d_to_1d_xyz_{plane_name}.pth")
        result = run_2d_to_1d(
            data_2d, plane_name, device,
            model_path=model_2d_1d_path,
            force_retrain=args.retrain_all or args.retrain_2d_1d
        )
        projections_1d[plane_name] = result

    # ===== Summary =====
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"\nFinal 1D projections generated:")
    for plane, result in projections_1d.items():
        val_str = f"{result['best_val']:.6f}" if result['best_val'] is not None else "loaded"
        print(f"  {plane}: x={result['x'].shape}, y={result['y'].shape}, val_loss={val_str}")

    # Save results
    results_path = os.path.join(args.output_dir, f"pipeline_results_{timestamp}.npz")
    np.savez(
        results_path,
        data_4d=data_4d,
        **{f"3d_{k}": v for k, v in projections_3d.items()},
        **{f"2d_{k}": v for k, v in projections_2d.items()},
        **{f"1d_{k}_x": v['x'] for k, v in projections_1d.items()},
        **{f"1d_{k}_y": v['y'] for k, v in projections_1d.items()}
    )
    print(f"\n[Pipeline] Results saved to: {results_path}")

    return projections_1d


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Full dimension reduction pipeline: 4D → 3D → 2D → 1D"
    )

    # Data paths
    parser.add_argument("--ki", default="./data/raw/gf-ki.txt")
    parser.add_argument("--kd", default="./data/raw/gf-kd.txt")
    parser.add_argument("--ic50", default="./data/raw/gf-ic50.txt")
    parser.add_argument("--ec50", default="./data/raw/gf-ec50.txt")

    # Output directories
    parser.add_argument("--output-dir", default="./pipeline_results")
    parser.add_argument("--models-dir", default="./models")

    # Training options
    parser.add_argument("--retrain-all", action="store_true",
                       help="Force retrain all models")
    parser.add_argument("--retrain-4d-3d", action="store_true",
                       help="Force retrain 4D→3D model")
    parser.add_argument("--retrain-3d-2d", action="store_true",
                       help="Force retrain 3D→2D model")
    parser.add_argument("--retrain-2d-1d", action="store_true",
                       help="Force retrain 2D→1D models")

    # Plane selection
    parser.add_argument("--planes", default="xy,yz,zx",
                       help="Which 2D planes to process for 2D→1D (comma-separated: xy, yz, zx). Default: all")

    args = parser.parse_args(argv)

    # Create directories
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    run_full_pipeline(args)

    return 0


if __name__ == "__main__":
    sys.exit(main())

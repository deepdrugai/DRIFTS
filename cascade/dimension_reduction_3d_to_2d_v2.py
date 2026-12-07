"""
Dimension Reduction: 3D → 2D (v2 - True Cascade)

This script takes 3D data as input (e.g., from 4D→3D model output) and projects it to 2D.
Unlike the original script, this properly works as part of a cascade pipeline.

Usage:
    # From numpy array
    python cascade/dimension_reduction_3d_to_2d_v2.py --input-3d ./my_3d_data.npy

    # From CSV
    python cascade/dimension_reduction_3d_to_2d_v2.py --input-3d ./my_3d_data.csv
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def _patch_matplotlib(plots_dir: str):
    os.makedirs(plots_dir, exist_ok=True)
    counter = {'i': 0}
    def _save_show(*_args, **_kwargs):
        counter['i'] += 1
        fname = os.path.join(plots_dir, f"figure_{counter['i']:02d}.png")
        plt.savefig(fname, bbox_inches='tight')
        plt.close()
        print(f"[saved plot] {fname}")
    plt.show = _save_show


class Projection3DDataset(Dataset):
    """Dataset for 3D data points."""
    def __init__(self, data_3d: np.ndarray):
        self.data = torch.tensor(data_3d, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


class ProjectionModel3Dto2D(nn.Module):
    """
    3D→2D Projection Model

    Maps 3D points to three 2D planes: XY, YZ, ZX
    """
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
        self.log_lambda  = nn.Parameter(torch.tensor(0.0))
        self.log_alpha   = nn.Parameter(torch.tensor(0.0))
        self.log_beta    = nn.Parameter(torch.tensor(0.0))
        self.log_gamma   = nn.Parameter(torch.tensor(0.0))
        self.log_triplet = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        h = self.encoder(x)
        return self.head_xy(h), self.head_yz(h), self.head_zx(h)


def projection_consistency(proj_xy, proj_yz, proj_zx, idx, jdx, original_batch):
    """Projection consistency loss with per-pair normalization."""
    p_i = original_batch[idx]
    p_j = original_batch[jdx]

    dist_3d = F.pairwise_distance(p_i, p_j, p=2)

    # Compute projected distances for each plane
    dist_xy = F.pairwise_distance(proj_xy[idx], proj_xy[jdx], p=2)
    dist_yz = F.pairwise_distance(proj_yz[idx], proj_yz[jdx], p=2)
    dist_zx = F.pairwise_distance(proj_zx[idx], proj_zx[jdx], p=2)

    # Per-pair normalization: B/A for each pair
    per_pair_loss = (
        (dist_xy.pow(2) + dist_yz.pow(2) + dist_zx.pow(2)) / (dist_3d + 1e-6)
    )
    return per_pair_loss.mean()


def plane_similarity(proj_xy, proj_yz, proj_zx, original_batch):
    """
    Plane similarity loss via normal vector comparison.
    Ensures the learned 2D projections maintain geometric coherence.
    """
    normals_pred = []
    normals_true = []

    for i in range(proj_xy.shape[0]):
        x, y, z = original_batch[i]

        # Predicted plane normals (from projections)
        Q1p = torch.stack([proj_xy[i, 0], proj_xy[i, 1], torch.zeros_like(proj_xy[i, 0])])
        Q2p = torch.stack([torch.zeros_like(proj_yz[i, 0]), proj_yz[i, 0], proj_yz[i, 1]])
        Q3p = torch.stack([proj_zx[i, 0], torch.zeros_like(proj_zx[i, 0]), proj_zx[i, 1]])
        n_pred = torch.cross(Q2p - Q1p, Q3p - Q1p)
        normals_pred.append(F.normalize(n_pred, dim=0, eps=1e-8))

        # True plane normals (from original 3D coordinates)
        Q1t = torch.tensor([x, y, 0.0], device=proj_xy.device)
        Q2t = torch.tensor([0.0, y, z], device=proj_xy.device)
        Q3t = torch.tensor([x, 0.0, z], device=proj_xy.device)
        n_true = torch.cross(Q2t - Q1t, Q3t - Q1t)
        normals_true.append(F.normalize(n_true, dim=0, eps=1e-8))

    normals_pred = torch.stack(normals_pred)
    normals_true = torch.stack(normals_true)

    # Minimize angle between normal vectors
    return 1 - torch.abs(F.cosine_similarity(normals_pred, normals_true, dim=1)).mean()


def contrastive_loss(proj_xy, proj_yz, proj_zx, idx, jdx, label, margin=1.0):
    """Contrastive loss across all three planes."""
    loss = 0
    for proj in [proj_xy, proj_yz, proj_zx]:
        d = F.pairwise_distance(proj[idx], proj[jdx], p=2)
        loss += torch.mean(
            label * d.pow(2) + (1 - label) * F.relu(margin - d).pow(2)
        )
    return loss / 3


def triplet_loss(proj_xy, proj_yz, proj_zx, margin=1.0):
    """Triplet loss across all three planes."""
    def _triplet_single(proj):
        B = proj.shape[0]
        N = (B // 3) * 3
        if N < 3:
            return proj.new_zeros(())

        proj = proj[:N]
        anchor = proj[0:N:3]
        positive = proj[1:N:3]
        negative = proj[2:N:3]

        d_ap = (anchor - positive).pow(2).sum(dim=1)
        d_an = (anchor - negative).pow(2).sum(dim=1)

        return F.relu(d_ap - d_an + margin).mean()

    return (_triplet_single(proj_xy) + _triplet_single(proj_yz) + _triplet_single(proj_zx)) / 3


def reconstruction_loss(proj_xy, proj_yz, proj_zx, original_batch):
    """
    Reconstruction loss: attempt to reconstruct 3D from 2D projections.
    Average the coordinate predictions from different planes.
    """
    # From XY plane: x, y known, z unknown
    # From YZ plane: y, z known, x unknown
    # From ZX plane: z, x known, y unknown

    x_from_xy = proj_xy[:, 0:1]
    x_from_zx = proj_zx[:, 0:1]
    x_recon = (x_from_xy + x_from_zx) / 2

    y_from_xy = proj_xy[:, 1:2]
    y_from_yz = proj_yz[:, 0:1]
    y_recon = (y_from_xy + y_from_yz) / 2

    z_from_yz = proj_yz[:, 1:2]
    z_from_zx = proj_zx[:, 1:2]
    z_recon = (z_from_yz + z_from_zx) / 2

    reconstructed = torch.cat([x_recon, y_recon, z_recon], dim=1)
    return F.mse_loss(reconstructed, original_batch)


def jacobian_loss(model, x):
    """Jacobian regularization for smoothness."""
    x.requires_grad_(True)
    out = model.encoder(x)
    loss = 0.0
    for i in range(out.shape[1]):
        grad = torch.autograd.grad(out[:, i].sum(), x, create_graph=True)[0]
        loss += torch.norm(grad, p='fro')**2
    return loss / x.shape[0]


def _pair_indices(n: int, m: int, device=None):
    i = torch.randint(0, n, (m,), device=device)
    j = torch.randint(0, n, (m,), device=device)
    mask = (i != j)
    while mask.sum() < m:
        j = torch.randint(0, n, (m,), device=device)
        mask = (i != j)
    return i, j


def compute_total_loss(model, batch, rng=None, include_jacobian=True, return_weights=False):
    """Compute total loss."""
    proj_xy, proj_yz, proj_zx = model(batch)

    B = batch.shape[0]
    half = max(1, B // 2)
    if rng is None:
        idx, jdx = _pair_indices(B, half, device=batch.device)
    else:
        idx = torch.tensor(rng.choice(B, half, replace=False), device=batch.device, dtype=torch.long)
        jdx = torch.tensor(rng.choice(B, half, replace=False), device=batch.device, dtype=torch.long)

    lbl = torch.tensor([1 if i % 2 == 0 else 0 for i in range(len(idx))],
                       device=batch.device, dtype=torch.float32)

    loss_proj = projection_consistency(proj_xy, proj_yz, proj_zx, idx, jdx, batch)
    loss_plane = plane_similarity(proj_xy, proj_yz, proj_zx, batch)
    loss_con = contrastive_loss(proj_xy, proj_yz, proj_zx, idx, jdx, lbl)
    loss_recon = reconstruction_loss(proj_xy, proj_yz, proj_zx, batch)
    loss_jac = jacobian_loss(model, batch) if include_jacobian else batch.new_zeros(())
    loss_trip = triplet_loss(proj_xy, proj_yz, proj_zx)

    λ = F.softplus(model.log_lambda)
    α = F.softplus(model.log_alpha)
    β = F.softplus(model.log_beta)
    γ = F.softplus(model.log_gamma)
    τ = F.softplus(model.log_triplet)

    total = loss_proj + λ * loss_con + α * loss_plane + β * loss_recon + γ * loss_jac + τ * loss_trip

    if return_weights:
        return total, (λ.detach(), α.detach(), β.detach(), γ.detach(), τ.detach())
    return total


def train_model(train_data, val_data, device='cpu', max_epochs=1000, patience=50,
                lr=1e-2, verbose_every=0, model_save_path=None):
    """Train 3D→2D model."""
    train_loader = DataLoader(Projection3DDataset(train_data), batch_size=64, shuffle=True)
    val_loader = DataLoader(Projection3DDataset(val_data), batch_size=64, shuffle=False)

    model = ProjectionModel3Dto2D(hidden_dim=16).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)

    best_val = float('inf')
    best_state = None
    no_improve = 0

    train_hist, val_hist = [], []

    if HAS_TQDM and verbose_every == 0:
        pbar = tqdm(range(1, max_epochs + 1), desc="Training", unit="epoch")
    else:
        pbar = range(1, max_epochs + 1)

    for epoch in pbar:
        model.train()
        epoch_train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            total, w = compute_total_loss(model, batch, include_jacobian=True, return_weights=True)
            total.backward()
            opt.step()
            epoch_train_loss += float(total.item())
        epoch_train_loss /= max(1, len(train_loader))
        train_hist.append(epoch_train_loss)

        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            rng = np.random.default_rng(42 + epoch)
            for batch in val_loader:
                batch = batch.to(device)
                total = compute_total_loss(model, batch, rng=rng, include_jacobian=False)
                epoch_val_loss += float(total.item())
        epoch_val_loss /= max(1, len(val_loader))
        val_hist.append(epoch_val_loss)

        if HAS_TQDM and verbose_every == 0:
            pbar.set_postfix({
                'train': f'{epoch_train_loss:.4f}',
                'val': f'{epoch_val_loss:.4f}',
                'best': f'{best_val:.4f}' if best_val < 1e9 else 'inf'
            })

        scheduler.step(epoch_val_loss)

        if epoch_val_loss < best_val - 1e-4:
            best_val = epoch_val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if HAS_TQDM and verbose_every == 0:
                    pbar.close()
                print(f"Early stopping at epoch {epoch}. Best val={best_val:.6f}.")
                break

    if HAS_TQDM and verbose_every == 0 and isinstance(pbar, tqdm):
        pbar.close()

    if best_state is not None:
        model.load_state_dict(best_state)

    if model_save_path is not None:
        os.makedirs(os.path.dirname(model_save_path) if os.path.dirname(model_save_path) else '.', exist_ok=True)
        torch.save({
            'model_state_dict': {k: v.cpu().clone() for k, v in model.state_dict().items()},
            'best_val_loss': best_val,
            'train_hist': train_hist,
            'val_hist': val_hist
        }, model_save_path)
        print(f"[3D→2D] Model saved to: {model_save_path}")

    return model, train_hist, val_hist, best_val


def load_model(model_path, device='cpu'):
    """Load a trained 3D→2D model from checkpoint."""
    checkpoint = torch.load(model_path, map_location=device)
    model = ProjectionModel3Dto2D(hidden_dim=16).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    best_val = checkpoint.get('best_val_loss', None)
    if best_val is not None:
        print(f"[3D→2D] Loaded model with best val loss: {best_val:.6f}")
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description="3D→2D dimension reduction (v2 - cascade)")
    parser.add_argument("--input-3d", required=True,
                       help="Path to 3D input data (.npy or .csv)")
    parser.add_argument("--output-dir", default="./results_3d_2d")
    parser.add_argument("--model-save-path", default="./models/model_3d_to_2d_v2.pth")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)

    args = parser.parse_args(argv)

    # Load 3D data
    print(f"[3D→2D] Loading 3D data from {args.input_3d}")
    if args.input_3d.endswith('.npy'):
        data_3d = np.load(args.input_3d)
    elif args.input_3d.endswith('.csv'):
        import pandas as pd
        data_3d = pd.read_csv(args.input_3d).values
    else:
        raise ValueError("Input must be .npy or .csv file")

    print(f"[3D→2D] Loaded {data_3d.shape[0]} 3D points")
    assert data_3d.shape[1] == 3, f"Expected 3D data, got shape {data_3d.shape}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[3D→2D] Using device: {device}")

    # Split data
    train_data, val_data = train_test_split(data_3d, test_size=0.2, random_state=42)

    # Train
    _patch_matplotlib(args.output_dir)
    model, train_hist, val_hist, best_val = train_model(
        train_data, val_data,
        device=device,
        max_epochs=args.epochs,
        patience=args.patience,
        model_save_path=args.model_save_path
    )

    print(f"\n[3D→2D] Training complete. Best val loss: {best_val:.6f}")

    # Generate projections on full dataset
    model.eval()
    with torch.no_grad():
        data_tensor = torch.tensor(data_3d, dtype=torch.float32).to(device)
        proj_xy, proj_yz, proj_zx = model(data_tensor)
        proj_xy = proj_xy.cpu().numpy()
        proj_yz = proj_yz.cpu().numpy()
        proj_zx = proj_zx.cpu().numpy()

    # Save projections
    output_path = os.path.join(args.output_dir, "projections_2d.npz")
    np.savez(output_path,
             input_3d=data_3d,
             proj_xy=proj_xy,
             proj_yz=proj_yz,
             proj_zx=proj_zx)
    print(f"[3D→2D] Projections saved to: {output_path}")

    # Plot
    plt.figure(figsize=(7, 4))
    plt.plot(train_hist, label='Train')
    plt.plot(val_hist, label='Val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.legend()
    plt.title('3D→2D Training')
    plt.tight_layout()
    plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(main())

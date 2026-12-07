"""
Dimension Reduction: 2D → 1D (Standalone)

This script takes 2D data as input and projects it to 1D.
It does NOT include 3D→2D - that's a separate stage.

Usage:
    # From numpy array
    python cascade/dimension_reduction_2d_to_1d.py --input-2d ./my_2d_data.npy

    # From CSV
    python cascade/dimension_reduction_2d_to_1d.py --input-2d ./my_2d_data.csv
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


def extract_1d_anchors(x_map: dict, y_map: dict):
    """
    Extract 1D anchor points from 2D measurements.

    Args:
        x_map: Dictionary mapping keys to x-dimension values (e.g., {(drug, protein): value})
        y_map: Dictionary mapping keys to y-dimension values

    Returns:
        anchors_x: (N, 1) array of points with only x-dimension measured
        anchors_y: (N, 1) array of points with only y-dimension measured

    Example:
        If measuring alcohol and pH for wine samples:
        - Some samples have only alcohol measured → x-anchors
        - Some samples have only pH measured → y-anchors
    """
    anchors_x, anchors_y = [], []

    # Get all unique keys
    all_keys = set(x_map.keys()) | set(y_map.keys())

    for key in all_keys:
        x_val = x_map.get(key, None)
        y_val = y_map.get(key, None)

        # Anchor X: has x but not y
        if (x_val is not None) and (y_val is None):
            anchors_x.append([x_val])

        # Anchor Y: has y but not x
        if (y_val is not None) and (x_val is None):
            anchors_y.append([y_val])

    anchors_x = np.array(anchors_x, dtype=np.float32) if len(anchors_x) > 0 else np.empty((0, 1), dtype=np.float32)
    anchors_y = np.array(anchors_y, dtype=np.float32) if len(anchors_y) > 0 else np.empty((0, 1), dtype=np.float32)

    print(f"[Anchors] Extracted {anchors_x.shape[0]} x-only anchors, {anchors_y.shape[0]} y-only anchors")

    return anchors_x, anchors_y


class Projection2DDataset(Dataset):
    """Dataset for 2D data points."""
    def __init__(self, data_2d: np.ndarray):
        self.data = torch.tensor(data_2d, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


class ProjectionModel1D(nn.Module):
    """
    2D→1D Projection Model

    Maps 2D points to a single 1D value (not two separate axes).
    """
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU()
        )
        self.head = nn.Linear(hidden_dim // 2, 1)  # Single 1D output

        # Learnable loss weights
        self.log_lambda  = nn.Parameter(torch.tensor(0.0))  # contrastive
        self.log_beta    = nn.Parameter(torch.tensor(0.0))  # pcc distance preservation
        self.log_gamma   = nn.Parameter(torch.tensor(0.0))  # jacobian
        self.log_triplet = nn.Parameter(torch.tensor(0.0))  # triplet
        self.log_anchor  = nn.Parameter(torch.tensor(0.0))  # anchor

    def forward(self, x):
        h = self.encoder(x)
        return self.head(h)  # Returns (B, 1)


def pcc_distance_preservation(proj, original_batch, idx, jdx):
    """
    PCC-based distance preservation loss.

    Computes correlation between distances in original 2D space
    and distances in projected 1D space for sampled pairs.

    Higher PCC = better distance preservation.
    Loss = 1 - PCC (so minimizing loss maximizes PCC).
    """
    # Distances in original 2D space
    p_i = original_batch[idx]
    p_j = original_batch[jdx]
    dist_2d = torch.sqrt(((p_i - p_j) ** 2).sum(dim=1) + 1e-8)  # (N,)

    # Distances in projected 1D space
    proj_i = proj[idx].squeeze()  # (N,)
    proj_j = proj[jdx].squeeze()  # (N,)
    dist_1d = torch.abs(proj_i - proj_j)  # (N,)

    # Compute Pearson correlation
    # PCC = cov(X,Y) / (std(X) * std(Y))
    mean_2d = dist_2d.mean()
    mean_1d = dist_1d.mean()

    centered_2d = dist_2d - mean_2d
    centered_1d = dist_1d - mean_1d

    covariance = (centered_2d * centered_1d).mean()
    std_2d = torch.sqrt((centered_2d ** 2).mean() + 1e-8)
    std_1d = torch.sqrt((centered_1d ** 2).mean() + 1e-8)

    pcc = covariance / (std_2d * std_1d + 1e-8)

    # Return 1 - PCC as loss (want to maximize PCC, i.e., minimize 1-PCC)
    return 1.0 - pcc


def contrastive_loss(proj, idx, jdx, label, margin=1.0):
    """
    Contrastive loss for single 1D projection.

    Args:
        proj: (B, 1) projected values
        idx, jdx: pair indices
        label: 1 for similar pairs, 0 for dissimilar pairs
        margin: margin for dissimilar pairs
    """
    d_sq = (proj[idx] - proj[jdx]).pow(2).squeeze()
    loss = torch.mean(
        label * d_sq + (1 - label) * F.relu(margin**2 - d_sq)
    )
    return loss


def triplet_loss(proj, margin=1.0):
    """
    Triplet loss for single 1D projection.

    Groups samples into triplets (anchor, positive, negative) and ensures
    that anchor-positive distance < anchor-negative distance.
    """
    B = proj.shape[0]
    N = (B // 3) * 3
    if N < 3:
        return proj.new_zeros(())

    proj = proj[:N]
    anchor = proj[0:N:3]
    positive = proj[1:N:3]
    negative = proj[2:N:3]

    d_ap = (anchor - positive).pow(2).squeeze()
    d_an = (anchor - negative).pow(2).squeeze()

    return F.relu(d_ap - d_an + margin**2).mean()


def anchor_loss_1d(proj, true_coords, anchors, sigma=0.5, k=2):
    """
    Anchor loss for 2D→1D projection, matching 3D→2D pattern.

    Args:
        proj: Projected 1D values (B, 1)
        true_coords: Original coordinates in the anchor dimension (B, 1)
        anchors: Known anchor values in that dimension (M, 1)
        sigma: Gaussian kernel width
        k: Number of nearest anchors to use

    Returns:
        Weighted MSE loss
    """
    if anchors is None or anchors.numel() == 0:
        return proj.new_zeros(())

    # Compute distances between input coordinates and anchor coordinates
    dists = torch.cdist(true_coords, anchors, p=2)  # (B, M)

    # Gaussian weighting based on distance in INPUT space
    weights = torch.exp(-(dists ** 2) / (sigma ** 2) + 1e-12)

    # Select k nearest anchors
    k = min(k, anchors.shape[0])
    w_vals, idxs = torch.topk(weights, k=k, dim=1)  # (B, k)

    # Get the k nearest anchor values
    topk_anchors = anchors[idxs]  # (B, k, 1)

    # MSE between projection and each of k nearest anchors
    mse = (proj[:, None, :] - topk_anchors).pow(2).mean(dim=2)  # (B, k)

    # Weighted average
    weighted = (w_vals * mse) / (w_vals.sum(dim=1, keepdim=True) + 1e-12)

    return weighted.mean()


def jacobian_loss(model, x):
    """Jacobian regularization."""
    x.requires_grad_(True)
    out = model.encoder(x)
    loss = 0.0
    for i in range(out.shape[1]):
        grad = torch.autograd.grad(out[:, i].sum(), x, create_graph=True)[0]
        loss += torch.norm(grad, p='fro')**2
    return loss / x.shape[0]


def _pair_indices(n: int, m: int, device=None):
    """
    Sample m pairs of different indices from range [0, n).

    Returns:
        idx, jdx: Two tensors of size m with idx[i] != jdx[i] for all i
    """
    idx = torch.randint(0, n, (m,), device=device)
    jdx = torch.randint(0, n, (m,), device=device)

    # Ensure idx != jdx (we want different points in each pair)
    mask = (idx != jdx)
    while mask.sum() < m:
        jdx = torch.where(mask, jdx, torch.randint(0, n, (m,), device=device))
        mask = (idx != jdx)

    return idx, jdx


def compute_total_loss(model, batch, rng=None, include_jacobian=True, return_weights=False,
                       anchors_x=None, anchors_y=None):
    """
    Compute total loss for 2D→1D projection.

    Args:
        model: ProjectionModel1D
        batch: (B, 2) tensor of input 2D points
        rng: Optional random number generator for reproducibility
        include_jacobian: Whether to include Jacobian regularization
        return_weights: Whether to return learned loss weights
        anchors_x: (M, 1) tensor of x-dimension anchor points (optional)
        anchors_y: (K, 1) tensor of y-dimension anchor points (optional)

    Returns:
        total_loss: Weighted combination of all losses
        weights: (optional) Tuple of learned loss weights
    """
    # Forward pass: 2D → 1D
    proj = model(batch)  # (B, 1)

    B = batch.shape[0]
    half = max(1, B // 2)

    # Sample pairs of points
    if rng is None:
        idx, jdx = _pair_indices(B, half, device=batch.device)
    else:
        idx = torch.tensor(rng.choice(B, half, replace=False), device=batch.device, dtype=torch.long)
        jdx = torch.tensor(rng.choice(B, half, replace=False), device=batch.device, dtype=torch.long)

    # Labels for contrastive loss (alternating similar/dissimilar)
    lbl = torch.tensor([1 if i % 2 == 0 else 0 for i in range(len(idx))],
                       device=batch.device, dtype=torch.float32)

    # Compute individual losses
    loss_pcc = pcc_distance_preservation(proj, batch, idx, jdx)  # PCC distance preservation
    loss_con = contrastive_loss(proj, idx, jdx, lbl)             # Contrastive loss
    loss_jac = jacobian_loss(model, batch) if include_jacobian else batch.new_zeros(())  # Jacobian regularization
    loss_trip = triplet_loss(proj)                               # Triplet loss

    # Anchor loss (matching 3D→2D pattern: separate for each dimension)
    loss_anc_x = batch.new_zeros(())
    loss_anc_y = batch.new_zeros(())

    if anchors_x is not None:
        # Match on x dimension (batch[:, 0])
        loss_anc_x = anchor_loss_1d(
            proj,
            batch[:, 0:1],  # x coordinates (B, 1)
            anchors_x       # x anchors (M, 1)
        )

    if anchors_y is not None:
        # Match on y dimension (batch[:, 1])
        loss_anc_y = anchor_loss_1d(
            proj,
            batch[:, 1:2],  # y coordinates (B, 1)
            anchors_y       # y anchors (K, 1)
        )

    loss_anchor = loss_anc_x + loss_anc_y

    # Learned loss weights (via softplus to ensure positive)
    λ = F.softplus(model.log_lambda)   # contrastive
    β = F.softplus(model.log_beta)     # pcc distance
    γ = F.softplus(model.log_gamma)    # jacobian
    τ = F.softplus(model.log_triplet)  # triplet
    ω = F.softplus(model.log_anchor)   # anchor

    # Total weighted loss
    total = β * loss_pcc + λ * loss_con + γ * loss_jac + τ * loss_trip + ω * loss_anchor

    if return_weights:
        return total, (λ.detach(), β.detach(), γ.detach(), τ.detach(), ω.detach())
    return total


def train_model(train_data, val_data, device='cpu', max_epochs=1000, patience=50,
                lr=1e-2, verbose_every=0, model_save_path=None, anchors_x=None, anchors_y=None):
    """
    Train 2D→1D model, matching 3D→2D pattern with separate anchors.

    Args:
        train_data: (N, 2) array of training samples
        val_data: (M, 2) array of validation samples
        device: Device to train on
        max_epochs: Maximum training epochs
        patience: Early stopping patience
        lr: Learning rate
        verbose_every: Print frequency (0=use tqdm)
        model_save_path: Where to save trained model
        anchors_x: (M, 1) array of x-dimension anchor points (optional)
        anchors_y: (K, 1) array of y-dimension anchor points (optional)
    """
    train_loader = DataLoader(Projection2DDataset(train_data), batch_size=64, shuffle=True)
    val_loader = DataLoader(Projection2DDataset(val_data), batch_size=64, shuffle=False)

    model = ProjectionModel1D(hidden_dim=16).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)

    # Convert anchors to tensors, keeping them separate
    if anchors_x is not None and len(anchors_x) > 0:
        anchors_x_tensor = torch.tensor(anchors_x, dtype=torch.float32).to(device)
    else:
        anchors_x_tensor = None

    if anchors_y is not None and len(anchors_y) > 0:
        anchors_y_tensor = torch.tensor(anchors_y, dtype=torch.float32).to(device)
    else:
        anchors_y_tensor = None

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
            total, w = compute_total_loss(model, batch, include_jacobian=True, return_weights=True,
                                          anchors_x=anchors_x_tensor, anchors_y=anchors_y_tensor)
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
                total = compute_total_loss(model, batch, rng=rng, include_jacobian=False,
                                           anchors_x=anchors_x_tensor, anchors_y=anchors_y_tensor)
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
        print(f"[2D→1D] Model saved to: {model_save_path}")

    return model, train_hist, val_hist, best_val


# Alias for compatibility with full_pipeline.py
train_one_split = train_model


def load_2d_to_1d_model(model_path, device='cpu'):
    """Load a trained 2D→1D model from checkpoint."""
    checkpoint = torch.load(model_path, map_location=device)
    model = ProjectionModel1D(hidden_dim=16).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    best_val = checkpoint.get('best_val_loss', None)
    if best_val is not None:
        print(f"[2D→1D] Loaded model with best val loss: {best_val:.6f}")
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description="2D→1D dimension reduction (standalone)")
    parser.add_argument("--input-2d", required=True,
                       help="Path to 2D input data (.npy or .csv)")
    parser.add_argument("--output-dir", default="./results_2d_1d")
    parser.add_argument("--model-save-path", default="./models/2d_to_1d_standalone.pth")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)

    # NEW: Anchor point support
    parser.add_argument("--anchor-x-csv", default=None,
                       help="Optional: CSV file with x-only measurements (anchor points for x-axis)")
    parser.add_argument("--anchor-y-csv", default=None,
                       help="Optional: CSV file with y-only measurements (anchor points for y-axis)")
    parser.add_argument("--anchor-x-col", default=0, type=int,
                       help="Column index for x values in anchor-x-csv (default: 0)")
    parser.add_argument("--anchor-y-col", default=0, type=int,
                       help="Column index for y values in anchor-y-csv (default: 0)")

    args = parser.parse_args(argv)

    # Load 2D data
    print(f"[2D→1D] Loading 2D data from {args.input_2d}")
    if args.input_2d.endswith('.npy'):
        data_2d = np.load(args.input_2d)
    elif args.input_2d.endswith('.csv'):
        import pandas as pd
        data_2d = pd.read_csv(args.input_2d).values
    else:
        raise ValueError("Input must be .npy or .csv file")

    print(f"[2D→1D] Loaded {data_2d.shape[0]} 2D points")
    assert data_2d.shape[1] == 2, f"Expected 2D data, got shape {data_2d.shape}"

    # Load anchor points if provided
    anchors_x, anchors_y = None, None
    if args.anchor_x_csv:
        import pandas as pd
        if os.path.exists(args.anchor_x_csv):
            print(f"[2D→1D] Loading x-anchors from {args.anchor_x_csv}")
            df_x = pd.read_csv(args.anchor_x_csv)
            if len(df_x) > 0:
                anchors_x = df_x.iloc[:, args.anchor_x_col].values.reshape(-1, 1).astype(np.float32)
                print(f"[2D→1D] Loaded {len(anchors_x)} x-anchor points")
            else:
                print(f"[2D→1D] Warning: {args.anchor_x_csv} is empty, skipping x-anchors")
        else:
            print(f"[2D→1D] Warning: {args.anchor_x_csv} not found, skipping x-anchors")

    if args.anchor_y_csv:
        import pandas as pd
        if os.path.exists(args.anchor_y_csv):
            print(f"[2D→1D] Loading y-anchors from {args.anchor_y_csv}")
            df_y = pd.read_csv(args.anchor_y_csv)
            if len(df_y) > 0:
                anchors_y = df_y.iloc[:, args.anchor_y_col].values.reshape(-1, 1).astype(np.float32)
                print(f"[2D→1D] Loaded {len(anchors_y)} y-anchor points")
            else:
                print(f"[2D→1D] Warning: {args.anchor_y_csv} is empty, skipping y-anchors")
        else:
            print(f"[2D→1D] Warning: {args.anchor_y_csv} not found, skipping y-anchors")

    # Keep anchors separate (matching 3D→2D pattern)
    total_anchors = (len(anchors_x) if anchors_x is not None else 0) + (len(anchors_y) if anchors_y is not None else 0)
    if total_anchors > 0:
        print(f"[2D→1D] Using {total_anchors} total anchors ({len(anchors_x) if anchors_x is not None else 0} x + {len(anchors_y) if anchors_y is not None else 0} y)")
    else:
        print("[2D→1D] No anchor points loaded - training without anchor constraints")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[2D→1D] Using device: {device}")

    # Split data
    train_data, val_data = train_test_split(data_2d, test_size=0.2, random_state=42)

    # Train
    _patch_matplotlib(args.output_dir)
    model, train_hist, val_hist, best_val = train_model(
        train_data, val_data,
        device=device,
        max_epochs=args.epochs,
        patience=args.patience,
        model_save_path=args.model_save_path,
        anchors_x=anchors_x,
        anchors_y=anchors_y
    )

    print(f"\n[2D→1D] Training complete. Best val loss: {best_val:.6f}")

    # Generate projections on full dataset
    model.eval()
    with torch.no_grad():
        data_tensor = torch.tensor(data_2d, dtype=torch.float32).to(device)
        proj = model(data_tensor)
        proj = proj.cpu().numpy()

    # Save projections
    output_path = os.path.join(args.output_dir, "projections_1d.npz")
    np.savez(output_path,
             input_2d=data_2d,
             proj_1d=proj)
    print(f"[2D→1D] Projections saved to: {output_path}")
    print(f"[2D→1D] Projection shape: {proj.shape} (single 1D axis)")

    # Plot
    plt.figure(figsize=(7, 4))
    plt.plot(train_hist, label='Train')
    plt.plot(val_hist, label='Val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.legend()
    plt.title('2D→1D Training')
    plt.tight_layout()
    plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(main())

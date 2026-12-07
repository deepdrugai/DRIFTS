import os
import numpy as np
import pandas as pd
import sys
import csv
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt    
import os, time, math, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from sklearn.model_selection import train_test_split, KFold
from torch.utils.data import Dataset, DataLoader
from mpl_toolkits.mplot3d import Axes3D  


def _patch_matplotlib(plots_dir: str):
    os.makedirs(plots_dir, exist_ok=True)
    saved = set()
    counter = {"i": 0}

    def _save_show(*args, **kwargs):
        counter["i"] += 1
        fname = os.path.join(plots_dir, f"figure_{counter['i']:02d}.png")
        fig = plt.gcf()  
        fig.savefig(fname, bbox_inches="tight")
        saved.add(fig.number)  
        plt.close(fig)
        print(f"[saved plot] {fname}")

    plt.show = _save_show
    return saved


def _save_remaining_figures(plots_dir: str, saved_numbers: set):
    nums = plt.get_fignums()
    extra_idx = 0
    for num in nums:
        if num in saved_numbers:
            continue
        extra_idx += 1
        fig = plt.figure(num)
        fname = os.path.join(plots_dir, f"figure_extra_{extra_idx:02d}.png")
        fig.savefig(fname, bbox_inches="tight")
        plt.close(fig)
        print(f"[saved plot] {fname}")


def run_notebook():

    def safe_float(val):
        try:
            val = str(val).strip().replace("<", "").replace(">", "")
            return float(val)
        except:
            return None

    def to_p(x):
        if x is None or x <= 0:
            return None
        return -np.log10(x / 1e9)

    ki  = pd.read_csv("./data/raw/gf-ki.txt",   sep="\t")
    kd  = pd.read_csv("./data/raw/gf-kd.txt",   sep="\t")
    ic50= pd.read_csv("./data/raw/gf-ic50.txt", sep="\t")
    ec50= pd.read_csv("./data/raw/gf-ec50.txt", sep="\t", on_bad_lines='skip')

    ki.columns   = ["DrugID", "ProteinID", "Ki"]
    kd.columns   = ["DrugID", "ProteinID", "Kd"]
    ic50.columns = ["DrugID", "ProteinID", "IC50"]
    ec50.columns = ["DrugID", "ProteinID", "EC50"]

    ki_map   = {(r.DrugID, r.ProteinID): safe_float(r.Ki)   for _, r in ki.iterrows()}
    kd_map   = {(r.DrugID, r.ProteinID): safe_float(r.Kd)   for _, r in kd.iterrows()}
    ic50_map = {(r.DrugID, r.ProteinID): safe_float(r.IC50) for _, r in ic50.iterrows()}

    pair_counts = defaultdict(int)
    for d in [ki_map, kd_map, ic50_map]:
        for k in d:
            if d[k] is not None:
                pair_counts[k] += 1

    pairs_3d = [k for k in pair_counts if k in ki_map and k in kd_map and k in ic50_map]
    data_records = []
    for k in pairs_3d:
        pk, p_d, pi = to_p(ki_map[k]), to_p(kd_map[k]), to_p(ic50_map[k])
        if None not in (pk, p_d, pi):
            data_records.append([pi, pk, p_d])
    df_3d = pd.DataFrame(data_records, columns=["pIC50", "pKi", "pKd"])

    def extract_anchors():
        xy, yz, zx = [], [], []
        for k in pair_counts:
            pk, p_d, pi = to_p(ki_map.get(k)), to_p(kd_map.get(k)), to_p(ic50_map.get(k))
            if (pk is not None) and (pi is not None) and (p_d is None):
                xy.append([pi, pk])    
            if (pk is not None) and (p_d is not None) and (pi is None):
                yz.append([pk, p_d])   
            if (pi is not None) and (p_d is not None) and (pk is None):
                zx.append([pi, p_d])   
        return np.array(xy), np.array(yz), np.array(zx)

    anchor_xy_np, anchor_yz_np, anchor_zx_np = extract_anchors()

    class AffinityDataset(Dataset):
        def __init__(self, df):
            self.data = torch.tensor(df.values, dtype=torch.float32)
        def __len__(self): return len(self.data)
        def __getitem__(self, i): return self.data[i]

    # model 
    class ProjectionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(3, 16), nn.ReLU(),
                nn.Linear(16, 8), nn.ReLU()
            )
            self.head_xy = nn.Linear(8, 2)
            self.head_yz = nn.Linear(8, 2)
            self.head_zx = nn.Linear(8, 2)
            self.log_lambda  = nn.Parameter(torch.tensor(0.0))
            self.log_alpha   = nn.Parameter(torch.tensor(0.0))
            self.log_beta    = nn.Parameter(torch.tensor(0.0))
            self.log_gamma   = nn.Parameter(torch.tensor(0.0))
            self.log_triplet = nn.Parameter(torch.tensor(0.0))

        def forward(self, x):
            h = self.encoder(x)
            return self.head_xy(h), self.head_yz(h), self.head_zx(h)

    #  losses 
    def projection_consistency(px, py, pz, idx, jdx, original_batch):
        p_i = original_batch[idx]
        p_j = original_batch[jdx]
        dist3d = F.pairwise_distance(p_i, p_j)
        loss = F.mse_loss(px[idx], px[jdx]) + F.mse_loss(py[idx], py[jdx]) + F.mse_loss(pz[idx], pz[jdx])
        return loss / (dist3d.mean() + 1e-6)

    def plane_similarity(px, py, pz, original_batch):
        normals_pred, normals_true = [], []
        for i in range(px.shape[0]):
            x, y, z = original_batch[i]
            Q1p = torch.stack([px[i,0], px[i,1], torch.tensor(0.0, device=px.device)])
            Q2p = torch.stack([torch.tensor(0.0, device=px.device), py[i,0], py[i,1]])
            Q3p = torch.stack([pz[i,0], torch.tensor(0.0, device=px.device), pz[i,1]])
            n_pred = torch.cross(Q2p - Q1p, Q3p - Q1p)
            normals_pred.append(F.normalize(n_pred, dim=0))

            Q1t = torch.tensor([x, y, 0.0], device=px.device)
            Q2t = torch.tensor([0.0, y, z], device=px.device)
            Q3t = torch.tensor([x, 0.0, z], device=px.device)
            n_true = torch.cross(Q2t - Q1t, Q3t - Q1t)
            normals_true.append(F.normalize(n_true, dim=0))

        normals_pred = torch.stack(normals_pred)
        normals_true = torch.stack(normals_true)
        return 1 - torch.abs(F.cosine_similarity(normals_pred, normals_true, dim=1)).mean()

    def contrastive_all(px, py, pz, idx, jdx, label, margin=1.0):
        loss = 0
        for proj in [px, py, pz]:
            d = F.pairwise_distance(proj[idx], proj[jdx])
            loss += torch.mean(label * d**2 + (1 - label) * F.relu(margin - d)**2)
        return loss / 3

    def triplet_loss_all(px, py, pz, margin=1.0):
        def _triplet(proj):
            B = proj.shape[0]
            N = (B // 3) * 3
            if N < 3:
                return proj.new_zeros(())
            proj = proj[:N]
            anchor   = proj[0:N:3]
            positive = proj[1:N:3]
            negative = proj[2:N:3]
            d_ap = (anchor - positive).pow(2).sum(dim=1)   # ||a-p||^2
            d_an = (anchor - negative).pow(2).sum(dim=1)   # ||a-n||^2
            return F.relu(d_ap - d_an + margin).sum()      # SUM over triplets
        return (_triplet(px) + _triplet(py) + _triplet(pz)) / 3.0

    def jacobian_loss(model, x):
        x.requires_grad_(True)
        out = model.encoder(x)
        loss = 0.0
        for i in range(out.shape[1]):
            grad = torch.autograd.grad(out[:, i].sum(), x, create_graph=True)[0]
            loss += torch.norm(grad, p='fro')**2
        return loss / x.shape[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def to_torch_2d(a):
        if a is None or len(a) == 0: return None
        return torch.tensor(a, dtype=torch.float32, device=device)

    anchor_xy = to_torch_2d(anchor_xy_np)
    anchor_yz = to_torch_2d(anchor_yz_np)
    anchor_zx = to_torch_2d(anchor_zx_np)

    def compute_total_loss(model, batch, rng=None, include_jacobian=True, return_weights=False):
        px, py, pz = model(batch)  

        B = batch.shape[0]
        half = max(1, B // 2)
        if rng is None:
            idx = np.random.choice(B, half, replace=False)
            jdx = np.random.choice(B, half, replace=False)
        else:
            idx = rng.choice(B, half, replace=False)
            jdx = rng.choice(B, half, replace=False)
        idx = torch.tensor(idx, device=batch.device, dtype=torch.long)
        jdx = torch.tensor(jdx, device=batch.device, dtype=torch.long)
        lbl = torch.tensor([1 if i % 2 == 0 else 0 for i in range(len(idx))],
                           device=batch.device, dtype=torch.float32)

        loss_proj   = projection_consistency(px, py, pz, idx, jdx, batch)
        loss_plane  = plane_similarity(px, py, pz, batch)
        loss_con    = contrastive_all(px, py, pz, idx, jdx, lbl)
        loss_anchor = (anchor_loss(px, batch[:, [0, 1]], anchor_xy) +
                       anchor_loss(py, batch[:, [1, 2]], anchor_yz) +
                       anchor_loss(pz, batch[:, [0, 2]], anchor_zx))
        loss_jac    = jacobian_loss(model, batch) if include_jacobian else batch.new_zeros(())
        loss_trip   = triplet_loss_all(px, py, pz)

        λ = F.softplus(model.log_lambda)
        α = F.softplus(model.log_alpha)
        β = F.softplus(model.log_beta)
        γ = F.softplus(model.log_gamma)
        τ = F.softplus(model.log_triplet)

        total = loss_proj + λ * loss_con + α * loss_anchor + β * loss_plane + γ * loss_jac + τ * loss_trip
        if return_weights:
            return total, (λ.detach(), α.detach(), β.detach(), γ.detach(), τ.detach())
        return total

    def anchor_loss(proj, true_pairs, anchors, sigma=0.0005, k=2):
        if anchors is None or anchors.numel() == 0:
            return proj.new_zeros(())
        dists = torch.cdist(true_pairs, anchors, p=2)              
        weights = torch.exp(-(dists ** 2) / (sigma ** 2) + 1e-12)  
        k = min(k, anchors.shape[0])
        w_vals, idxs = torch.topk(weights, k=k, dim=1)             
        topk_anchors = anchors[idxs]                               
        mse = (proj[:, None, :] - topk_anchors).pow(2).mean(dim=2) 
        weighted = (w_vals * mse) / (w_vals.sum(dim=1, keepdim=True) + 1e-12)
        return weighted.mean()

    def train_one_split(train_df, val_df, seed=42, max_epochs=5000, patience=50,
                        min_delta=1e-4, lr=1e-2, verbose_every=25):
        train_loader = DataLoader(AffinityDataset(train_df), batch_size=64, shuffle=True,  drop_last=False)
        val_loader   = DataLoader(AffinityDataset(val_df),   batch_size=64, shuffle=False, drop_last=False)

        model = ProjectionModel().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5,
                                                               patience=10, verbose=False)

        best_val = float('inf')
        best_state = None
        no_improve = 0

        train_hist, val_hist = [], []

        for epoch in range(1, max_epochs + 1):
            model.train()
            epoch_train_loss = 0.0
            for batch in train_loader:
                batch = batch.to(device)
                opt.zero_grad()
                total, w = compute_total_loss(model, batch, include_jacobian=True, return_weights=True)
                lam, alpha, beta, gamma, tau = [float(x.item()) for x in w]
                total.backward()
                opt.step()
                epoch_train_loss += float(total.item())
            epoch_train_loss /= max(1, len(train_loader))
            train_hist.append(epoch_train_loss)

            model.eval()
            epoch_val_loss = 0.0
            with torch.no_grad():
                rng = np.random.default_rng(seed + epoch)
                for batch in val_loader:
                    batch = batch.to(device)
                    total = compute_total_loss(model, batch, rng=rng, include_jacobian=False, return_weights=False)
                    epoch_val_loss += float(total.item())
            epoch_val_loss /= max(1, len(val_loader))
            val_hist.append(epoch_val_loss)

            scheduler.step(epoch_val_loss)

            if verbose_every and (epoch % verbose_every == 0 or epoch == 1):
                print(
                    f"[Epoch {epoch:4d}] train={epoch_train_loss:.4f} | val={epoch_val_loss:.4f} "
                    f"| best={best_val if best_val<1e9 else float('nan'):.4f} "
                    f"| λ={lam:.4f} α={alpha:.4f} β={beta:.4f} γ={gamma:.4f} τ={tau:.4f}"
                )

            if epoch_val_loss < best_val - min_delta:
                best_val = epoch_val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch}. Best val={best_val:.6f}.")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        return model, train_hist, val_hist, best_val

    train_df, val_df = train_test_split(df_3d, test_size=0.2, random_state=42)
    model_single, train_history, val_history, best_val = train_one_split(train_df, val_df, seed=123)

    print(f"Single-split best val loss: {best_val:.6f}")

    # Save the trained model
    model_save_path = "./models/model_3d_to_2d.pth"
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save({
        'model': model_single.state_dict(),
        'best_val_loss': best_val,
        'train_hist': train_history,
        'val_hist': val_history
    }, model_save_path)
    print(f"[3D→2D] Model saved to: {model_save_path}")

    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    cv_val_histories = []
    cv_best_vals = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(df_3d), start=1):
        tr_df = df_3d.iloc[train_idx].reset_index(drop=True)
        va_df = df_3d.iloc[val_idx].reset_index(drop=True)
        _, tr_hist_f, va_hist_f, best_val_f = train_one_split(tr_df, va_df, seed=100 + fold, verbose_every=0)
        cv_val_histories.append(va_hist_f)
        cv_best_vals.append(best_val_f)
        print(f"Fold {fold}: best val loss = {best_val_f:.6f}, epochs = {len(va_hist_f)}")

    plt.figure(figsize=(7.2, 4.5))
    plt.plot(train_history, label="Train loss")
    plt.plot(val_history,   label="Val loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training vs Validation (single split)")
    plt.legend(); plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7.2, 4.5))
    plt.plot(train_history, label="Train loss (single split)", linewidth=2)
    for f, va_hist in enumerate(cv_val_histories, start=1):
        plt.plot(va_hist, label=f"CV fold {f} val loss", alpha=0.9)
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training loss with 3-fold CV validation losses")
    plt.legend(); plt.tight_layout()
    plt.show()

    model = model_single          
    model.eval()
    device = next(model.parameters()).device
    eval_df = val_df             
    eval_dataset = AffinityDataset(eval_df)
    all_data = torch.stack([eval_dataset[i] for i in range(len(eval_dataset))]).to(device)

    with torch.no_grad():
        out_xy, out_yz, out_zx = model(all_data)

    original_3d = all_data.detach().cpu().numpy()
    proj_xy_np  = out_xy.detach().cpu().numpy()
    proj_yz_np  = out_yz.detach().cpu().numpy()
    proj_zx_np  = out_zx.detach().cpu().numpy()

    def _to_np_anchor(arr):
        if arr is None:
            return np.zeros((0, 2), dtype=np.float32)
        if isinstance(arr, np.ndarray):
            return arr
        try:
            import torch as _torch
            if isinstance(arr, _torch.Tensor):
                return arr.detach().cpu().numpy()
        except Exception:
            pass
        return np.asarray(arr)

    anchor_xy_np = _to_np_anchor(anchor_xy_np)
    anchor_yz_np = _to_np_anchor(anchor_yz_np)
    anchor_zx_np = _to_np_anchor(anchor_zx_np)

    selected_idx = [3, 17, 42]  # adjust as needed
    sel = np.asarray(selected_idx, dtype=int)

    n_points = proj_xy_np.shape[0]
    if np.any(sel < 0) or np.any(sel >= n_points):
        raise ValueError(f"selected_idx contains out-of-range idx (0..{n_points-1})")

    rows = []
    for ii, i in enumerate(sel):
        for j in sel[ii + 1:]:
            dist_3d = np.linalg.norm(original_3d[i] - original_3d[j])
            dist_xy = np.linalg.norm(proj_xy_np[i] - proj_xy_np[j])
            dist_yz = np.linalg.norm(proj_yz_np[i] - proj_yz_np[j])
            dist_zx = np.linalg.norm(proj_zx_np[i] - proj_zx_np[j])
            rows.append([
                int(i), int(j),
                tuple(original_3d[i]), tuple(original_3d[j]),
                tuple(proj_xy_np[i]), tuple(proj_xy_np[j]),
                tuple(proj_yz_np[i]), tuple(proj_yz_np[j]),
                tuple(proj_zx_np[i]), tuple(proj_zx_np[j]),
                float(dist_3d), float(dist_xy), float(dist_yz), float(dist_zx),
                float(dist_xy/(dist_3d+1e-8)), float(dist_yz/(dist_3d+1e-8)), float(dist_zx/(dist_3d+1e-8))
            ])

    def plot_selected_plane(proj_points, anchors, selected_idx, title, xlabel, ylabel,
                            k=2, point_color='red', anchor_color='black', draw_lines=False):
        sel = np.asarray(selected_idx, dtype=int)
        pts = proj_points[sel]  

        plt.scatter(pts[:, 0], pts[:, 1], s=60, c=point_color, label="Selected projections")

        if anchors is not None and len(anchors) > 0:
            k = min(k, len(anchors))
            sel_anchor_ids = set()
            for p in pts:
                d = np.linalg.norm(anchors - p, axis=1)
                topk = np.argsort(d)[:k]
                sel_anchor_ids.update(topk)
                if draw_lines:
                    for j in topk:
                        plt.plot([p[0], anchors[j, 0]], [p[1], anchors[j, 1]],
                                 '--', lw=1, color='gray', alpha=0.7)
            sel_anchors = anchors[sorted(sel_anchor_ids)]
            plt.scatter(sel_anchors[:, 0], sel_anchors[:, 1],
                        marker='x', s=90, c=anchor_color, label=f"Anchors (top-{k})")

        plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel); plt.legend()

    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    plot_selected_plane(
        proj_xy_np, anchor_xy_np, selected_idx,
        title="Selected: pIC50 vs pKi", xlabel="pIC50", ylabel="pKi",
        k=2, point_color='blue', anchor_color='red', draw_lines=False
    )

    plt.subplot(1, 3, 2)
    plot_selected_plane(
        proj_yz_np, anchor_yz_np, selected_idx,
        title="Selected: pKi vs pKd", xlabel="pKi", ylabel="pKd",
        k=2, point_color='blue', anchor_color='red', draw_lines=False
    )

    plt.subplot(1, 3, 3)
    plot_selected_plane(
        proj_zx_np, anchor_zx_np, selected_idx,
        title="Selected: pIC50 vs pKd", xlabel="pIC50", ylabel="pKd",
        k=2, point_color='blue', anchor_color='red', draw_lines=False
    )

    plt.tight_layout()
    plt.show()

    # 3D original points 
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(original_3d[:, 0], original_3d[:, 1], original_3d[:, 2], s=10, alpha=0.6)
    ax.set_xlabel('pIC50'); ax.set_ylabel('pKi'); ax.set_zlabel('pKd')
    ax.set_title("Original 3D Points: (pIC50, pKi, pKd)")
    plt.show()

    # naive 2D projections from original 3D 
    plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1); plt.scatter(original_3d[:, 0], original_3d[:, 1], s=10); plt.title("Naive: pIC50 vs pKi"); plt.xlabel("pIC50"); plt.ylabel("pKi")
    plt.subplot(1, 3, 2); plt.scatter(original_3d[:, 1], original_3d[:, 2], s=10); plt.title("Naive: pKi vs pKd");   plt.xlabel("pKi");   plt.ylabel("pKd")
    plt.subplot(1, 3, 3); plt.scatter(original_3d[:, 0], original_3d[:, 2], s=10); plt.title("Naive: pIC50 vs pKd"); plt.xlabel("pIC50"); plt.ylabel("pKd")
    plt.tight_layout(); plt.show()

    # learned projected points
    plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1); plt.scatter(proj_xy_np[:, 0], proj_xy_np[:, 1], s=10, label="Projected"); plt.title("After Projection: pIC50 vs pKi"); plt.xlabel("pIC50"); plt.ylabel("pKi"); plt.legend()
    plt.subplot(1, 3, 2); plt.scatter(proj_yz_np[:, 0], proj_yz_np[:, 1], s=10, label="Projected"); plt.title("After Projection: pKi vs pKd");   plt.xlabel("pKi");   plt.ylabel("pKd");   plt.legend()
    plt.subplot(1, 3, 3); plt.scatter(proj_zx_np[:, 0], proj_zx_np[:, 1], s=10, label="Projected"); plt.title("After Projection: pIC50 vs pKd"); plt.xlabel("pIC50"); plt.ylabel("pKd");   plt.legend()
    plt.tight_layout(); plt.show()

    # projected points + anchor
    plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1); plt.scatter(proj_xy_np[:, 0], proj_xy_np[:, 1], s=10, label="Projected")
    if anchor_xy_np is not None and len(anchor_xy_np) > 0:
        plt.scatter(anchor_xy_np[:, 0], anchor_xy_np[:, 1], marker='x', s=20, label="Anchors")
    plt.title("After Projection: pIC50 vs pKi"); plt.xlabel("pIC50"); plt.ylabel("pKi"); plt.legend()

    plt.subplot(1, 3, 2); plt.scatter(proj_yz_np[:, 0], proj_yz_np[:, 1], s=10, label="Projected")
    if anchor_yz_np is not None and len(anchor_yz_np) > 0:
        plt.scatter(anchor_yz_np[:, 0], anchor_yz_np[:, 1], marker='x', s=20, label="Anchors")
    plt.title("After Projection: pKi vs pKd"); plt.xlabel("pKi"); plt.ylabel("pKd"); plt.legend()

    plt.subplot(1, 3, 3); plt.scatter(proj_zx_np[:, 0], proj_zx_np[:, 1], s=10, label="Projected")
    if anchor_zx_np is not None and len(anchor_zx_np) > 0:
        plt.scatter(anchor_zx_np[:, 0], anchor_zx_np[:, 1], marker='x', s=20, label="Anchors")
    plt.title("After Projection: pIC50 vs pKd"); plt.xlabel("pIC50"); plt.ylabel("pKd"); plt.legend()

    plt.tight_layout(); plt.show()

    sample_indices = [0, 1, 2]   
    model = model_single         
    model.eval()
    device = next(model.parameters()).device

    eval_df = val_df
    eval_dataset = AffinityDataset(eval_df)

    all_data = torch.stack([eval_dataset[i] for i in range(len(eval_dataset))]).to(device)

    with torch.no_grad():
        proj_xy_t, proj_yz_t, proj_zx_t = model(all_data)

    proj_xy_np = proj_xy_t.detach().cpu().numpy()
    proj_yz_np = proj_yz_t.detach().cpu().numpy()
    proj_zx_np = proj_zx_t.detach().cpu().numpy()
    original_3d = all_data.detach().cpu().numpy()

    def to_np_anchors(a):
        if a is None:
            return np.zeros((0, 2), dtype=np.float32)
        if isinstance(a, np.ndarray):
            return a
        if torch.is_tensor(a):
            return a.detach().cpu().numpy()
        return np.asarray(a)

    anchor_xy_np = to_np_anchors(anchor_xy_np)
    anchor_yz_np = to_np_anchors(anchor_yz_np)
    anchor_zx_np = to_np_anchors(anchor_zx_np)

    n_points = original_3d.shape[0]
    if any(i < 0 or i >= n_points for i in sample_indices):
        raise ValueError(f"sample_indices must be in range [0, {n_points-1}]")

    

    def _kl_divergence_2d(orig2d, proj2d, bins=40, smooth=1e-9, clip_percentiles=None):
        """
        Estimate KL(orig || proj) on a 2D plane via aligned 2D histograms.
        Returns (KL(P||Q), KL(Q||P), JS).
        """
        orig2d = np.asarray(orig2d, dtype=float)
        proj2d = np.asarray(proj2d, dtype=float)

        if clip_percentiles is not None:
            both = np.vstack([orig2d, proj2d])
            lo = np.percentile(both, clip_percentiles[0], axis=0)
            hi = np.percentile(both, clip_percentiles[1], axis=0)
            orig2d = np.clip(orig2d, lo, hi)
            proj2d = np.clip(proj2d, lo, hi)

        both = np.vstack([orig2d, proj2d])
        x_edges = np.histogram_bin_edges(both[:, 0], bins=bins)
        y_edges = np.histogram_bin_edges(both[:, 1], bins=bins)

        P, _, _ = np.histogram2d(orig2d[:, 0], orig2d[:, 1], bins=[x_edges, y_edges])
        Q, _, _ = np.histogram2d(proj2d[:, 0], proj2d[:, 1], bins=[x_edges, y_edges])

        P = P.astype(float) + smooth
        Q = Q.astype(float) + smooth
        P /= P.sum()
        Q /= Q.sum()

        kl_pq = float(np.sum(P * (np.log(P) - np.log(Q))))
        kl_qp = float(np.sum(Q * (np.log(Q) - np.log(P))))
        M = 0.5 * (P + Q)
        js = 0.5 * np.sum(P * (np.log(P) - np.log(M))) + 0.5 * np.sum(Q * (np.log(Q) - np.log(M)))
        return kl_pq, kl_qp, float(js)

    orig_xy = original_3d[:, [0, 1]]  
    orig_yz = original_3d[:, [1, 2]]  
    orig_zx = original_3d[:, [0, 2]]  

    BINS = 40
    SMOOTH = 1e-9
    CLIP = None  # e.g., (1, 99) to clip to [1st, 99th] percentile

    kl_xy, rkl_xy, js_xy = _kl_divergence_2d(orig_xy, proj_xy_np, bins=BINS, smooth=SMOOTH, clip_percentiles=CLIP)
    kl_yz, rkl_yz, js_yz = _kl_divergence_2d(orig_yz, proj_yz_np, bins=BINS, smooth=SMOOTH, clip_percentiles=CLIP)
    kl_zx, rkl_zx, js_zx = _kl_divergence_2d(orig_zx, proj_zx_np, bins=BINS, smooth=SMOOTH, clip_percentiles=CLIP)

    print(f"[KL] XY:  KL(P||Q)={kl_xy:.6f}  KL(Q||P)={rkl_xy:.6f}  JS={js_xy:.6f}")
    print(f"[KL] YZ:  KL(P||Q)={kl_yz:.6f}  KL(Q||P)={rkl_yz:.6f}  JS={js_yz:.6f}")
    print(f"[KL] ZX:  KL(P||Q)={kl_zx:.6f}  KL(Q||P)={rkl_zx:.6f}  JS={js_zx:.6f}")

    kl_out = pd.DataFrame({
        "plane":   ["XY", "YZ", "ZX"],
        "KL_P||Q": [kl_xy, kl_yz, kl_zx],
        "KL_Q||P": [rkl_xy, rkl_yz, rkl_zx],
        "JS":      [js_xy, js_yz, js_zx],
        "bins":    [BINS, BINS, BINS],
        "smooth":  [SMOOTH, SMOOTH, SMOOTH]
    })
    kl_path = "./outputs/3d_to_2d/plots/kl_divergence_marginal_vs_projection.csv"
    os.makedirs(os.path.dirname(kl_path), exist_ok=True)
    kl_out.to_csv(kl_path, index=False)
    print(f"Saved KL/JS metrics to: {kl_path}")
    


    

    def plot_projection(sample_indices, proj_points, anchor_points, title, xlabel, ylabel):
        sel = np.asarray(sample_indices, dtype=int)
        selected_proj = proj_points[sel]

        plt.scatter(selected_proj[:, 0], selected_proj[:, 1], c='blue', s=50, label="Projected Samples")

        if anchor_points is not None and len(anchor_points) > 0:
            added_label = False
            for p in selected_proj:
                dists = np.linalg.norm(anchor_points - p, axis=1)
                top2_idx = np.argsort(dists)[:2]
                plt.scatter(
                    anchor_points[top2_idx, 0], anchor_points[top2_idx, 1],
                    c='red', marker='x', s=60,
                    label=("Top-2 Anchors" if not added_label else None)
                )
                added_label = True

        plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel); plt.legend()

    plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1)
    plot_projection(sample_indices, proj_xy_np, anchor_xy_np, "Projection: pIC50 vs pKi", "pIC50", "pKi")

    plt.subplot(1, 3, 2)
    plot_projection(sample_indices, proj_yz_np, anchor_yz_np, "Projection: pKi vs pKd", "pKi", "pKd")

    plt.subplot(1, 3, 3)
    plot_projection(sample_indices, proj_zx_np, anchor_zx_np, "Projection: pIC50 vs pKd", "pIC50", "pKd")

    plt.tight_layout(); plt.show()

    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111, projection='3d')
    sel = np.asarray(sample_indices, dtype=int)
    ax.scatter(
        original_3d[sel, 0], original_3d[sel, 1], original_3d[sel, 2],
        c='blue', s=30, label="Selected samples"
    )
    ax.set_xlabel('pIC50'); ax.set_ylabel('pKi'); ax.set_zlabel('pKd', labelpad=1)
    ax.set_title("Original 3D Coordinates (selected)")
    ax.legend()
    plt.tight_layout(); plt.show()

    def distances_and_corr_for_plane(original_3d, proj2d, anchors2d, plane_name, top_k=2, do_plot=False):

        if anchors2d is None or len(anchors2d) == 0:
            print(f"[WARN] No anchors for plane {plane_name.upper()}, skipping.")
            return None, np.nan

        original_3d = np.asarray(original_3d, dtype=float)
        proj2d      = np.asarray(proj2d, dtype=float)
        anchors2d   = np.asarray(anchors2d, dtype=float)

        if plane_name == "xy":        
            orig2d = original_3d[:, [0, 1]]
            xlab, ylab = "pIC50", "pKi"
        elif plane_name == "yz":      
            orig2d = original_3d[:, [1, 2]]
            xlab, ylab = "pKi", "pKd"
        elif plane_name == "zx":      
            orig2d = original_3d[:, [0, 2]]
            xlab, ylab = "pIC50", "pKd"
        else:
            raise ValueError("plane_name must be one of {'xy','yz','zx'}")

        N = orig2d.shape[0]
        M = anchors2d.shape[0]
        k = int(min(max(top_k, 0), M))
        if k <= 0:
            print(f"[WARN] top_k <= 0 or no anchors for {plane_name.upper()}, skipping.")
            return None, np.nan

        D_orig = np.linalg.norm(orig2d[:, None, :] - anchors2d[None, :, :], axis=2)
        D_proj = np.linalg.norm(proj2d[:,  None, :] - anchors2d[None, :, :], axis=2)

        nn_idx = np.argpartition(D_orig, kth=k-1, axis=1)[:, :k]  
        order = np.take_along_axis(D_orig, nn_idx, axis=1).argsort(axis=1)
        nn_idx = np.take_along_axis(nn_idx, order, axis=1)

        rows, col_orig, col_proj = [], [], []
        for i in range(N):
            for j in nn_idx[i]:
                rows.append([
                    i, int(j),
                    orig2d[i, 0], orig2d[i, 1],
                    proj2d[i, 0], proj2d[i, 1],
                    anchors2d[j, 0], anchors2d[j, 1],
                    D_orig[i, j], D_proj[i, j]
                ])
                col_orig.append(D_orig[i, j])
                col_proj.append(D_proj[i, j])

        df = pd.DataFrame(
            rows,
            columns=[
                "point_idx", "anchor_idx",
                f"orig_{xlab}", f"orig_{ylab}",
                "proj_x", "proj_y",
                "anchor_x", "anchor_y",
                "dist_orig_masked", "dist_proj"
            ],
        )

        # Pearson correlation
        if len(col_orig) > 1 and np.std(col_orig) > 0 and np.std(col_proj) > 0:
            r = float(np.corrcoef(col_orig, col_proj)[0, 1])
        else:
            r = np.nan

        print(f"[{plane_name.upper()}] PCC (masked-original→anchor vs projected→anchor): {r:.4f}")

        if do_plot:
            plt.figure(figsize=(4.4, 4.2))
            plt.scatter(col_orig, col_proj, s=14, alpha=0.7)
            plt.xlabel("Distance (masked original ↔ anchor)")
            plt.ylabel("Distance (projected ↔ anchor)")
            plt.title(f"{plane_name.upper()} distances: r={r:.3f}")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

        return df, r

    TOP_K = 2

    def to_np_anchors(a):
        import numpy as np, torch
        if a is None: return np.zeros((0,2), dtype=np.float32)
        if isinstance(a, np.ndarray): return a
        if torch.is_tensor(a): return a.detach().cpu().numpy()
        return np.asarray(a, dtype=float)

    ax_xy = to_np_anchors(anchor_xy)  
    ax_yz = to_np_anchors(anchor_yz)  
    ax_zx = to_np_anchors(anchor_zx)  

    df_xy_corr, r_xy = distances_and_corr_for_plane(
        original_3d, proj_xy_np, ax_xy, plane_name="xy", top_k=TOP_K, do_plot=True
    )
    df_yz_corr, r_yz = distances_and_corr_for_plane(
        original_3d, proj_yz_np, ax_yz, plane_name="yz", top_k=TOP_K, do_plot=True
    )
    df_zx_corr, r_zx = distances_and_corr_for_plane(
        original_3d, proj_zx_np, ax_zx, plane_name="zx", top_k=TOP_K, do_plot=True
    )

    dfs_to_save = []
    if df_xy_corr is not None: dfs_to_save.append(df_xy_corr.assign(plane="xy"))
    if df_yz_corr is not None: dfs_to_save.append(df_yz_corr.assign(plane="yz"))
    if df_zx_corr is not None: dfs_to_save.append(df_zx_corr.assign(plane="zx"))

    if dfs_to_save:
        df_all = pd.concat(dfs_to_save, ignore_index=True)
        csv_path_corr = "./outputs/3d_to_2d/early_stop_masked_vs_projected_anchor_distances_sigma_6*10^-7.csv"
        os.makedirs(os.path.dirname(csv_path_corr), exist_ok=True)
        df_all.to_csv(csv_path_corr, index=False)
        print(f"Saved masked_vs_projected_anchor_distances to: {csv_path_corr}")

    print(f"PCC xy={r_xy:.4f}, yz={r_yz:.4f}, zx={r_zx:.4f}")

    def _masked2d(original_3d, plane):
        if plane == "xy":      
            return original_3d[:, [0, 1]], "pIC50", "pKi"
        elif plane == "yz":    
            return original_3d[:, [1, 2]], "pKi", "pKd"
        elif plane == "zx":    
            return original_3d[:, [0, 2]], "pIC50", "pKd"
        else:
            raise ValueError("plane must be 'xy', 'yz', or 'zx'")

    def _has_label(ax, label):
        return label in ax.get_legend_handles_labels()[1]

    def _to_np_anchors(a):
        if a is None:
            return np.zeros((0, 2), dtype=float)
        if isinstance(a, np.ndarray):
            return a
        if torch.is_tensor(a):
            return a.detach().cpu().numpy()
        return np.asarray(a, dtype=float)

    def plot_samples_with_anchors_and_masked(ax, original_3d, proj2d, anchors2d, plane,
                                             sample_indices, top_k=2, title_prefix="",
                                             nearest_by="proj",  # "proj" or "mask"
                                             proj_color="red", anchor_color="black"):
        anchors2d = _to_np_anchors(anchors2d)
        if anchors2d is None or len(anchors2d) == 0:
            ax.set_title(f"{title_prefix}{plane.upper()} (no anchors)")
            ax.set_xlabel(""); ax.set_ylabel("")
            return

        masked2d, xl, yl = _masked2d(original_3d, plane)

        sel = np.asarray(sample_indices, dtype=int)
        n = masked2d.shape[0]
        if np.any(sel < 0) or np.any(sel >= n):
            raise ValueError(f"sample_indices out of range [0, {n-1}]")

        for si in sel:
            p_mask = masked2d[si]       
            p_proj = proj2d[si]         

            base = p_proj if nearest_by == "proj" else p_mask
            dists = np.linalg.norm(anchors2d - base, axis=1)
            k = int(min(top_k, len(anchors2d)))
            top_idx = np.argsort(dists)[:k] if k > 0 else []

            ax.scatter([p_proj[0]], [p_proj[1]], c=proj_color, s=60,
                       label="Projected" if not _has_label(ax, "Projected") else None)

            if k > 0:
                ax.scatter(anchors2d[top_idx, 0], anchors2d[top_idx, 1],
                           c=anchor_color, marker="x", s=60,
                           label=f"Top-{k} anchors" if not _has_label(ax, f"Top-{k} anchors") else None)

        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(f"{title_prefix}{plane.upper()} plane")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

    SAMPLE_INDICES = [0, 1, 2]
    TOP_K = 2

    anchor_xy_np = _to_np_anchors(anchor_xy)  
    anchor_yz_np = _to_np_anchors(anchor_yz)
    anchor_zx_np = _to_np_anchors(anchor_zx)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plot_samples_with_anchors_and_masked(
        axes[0], original_3d, proj_xy_np, anchor_xy_np, plane="xy",
        sample_indices=SAMPLE_INDICES, top_k=TOP_K, title_prefix="pIC50–pKi: ",
        nearest_by="proj", proj_color="red", anchor_color="black"
    )
    plot_samples_with_anchors_and_masked(
        axes[1], original_3d, proj_yz_np, anchor_yz_np, plane="yz",
        sample_indices=SAMPLE_INDICES, top_k=TOP_K, title_prefix="pKi–pKd: ",
        nearest_by="proj", proj_color="red", anchor_color="black"
    )
    plot_samples_with_anchors_and_masked(
        axes[2], original_3d, proj_zx_np, anchor_zx_np, plane="zx",
        sample_indices=SAMPLE_INDICES, top_k=TOP_K, title_prefix="pIC50–pKd: ",
        nearest_by="proj", proj_color="red", anchor_color="black"
    )
    plt.tight_layout()
    plt.show()

    def _pairwise_upper_dists(X: np.ndarray) -> np.ndarray:
        """
        Fast, vectorized pairwise Euclidean distances.
        Returns the upper-triangular distances (i<j) as a 1D vector.
        """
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
        a -= a.mean(); b -= b.mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12
        return float(a.dot(b) / denom)

    def _condensed_indices(n: int):
        """Return i,j indices (i<j) matching the condensed order of upper-triangular distances."""
        ii, jj = [], []
        for i in range(n - 1):
            for j in range(i + 1, n):
                ii.append(i); jj.append(j)
        return np.asarray(ii, dtype=np.int32), np.asarray(jj, dtype=np.int32)

    d_3d  = _pairwise_upper_dists(original_3d)
    d_xy  = _pairwise_upper_dists(proj_xy_np)
    d_yz  = _pairwise_upper_dists(proj_yz_np)
    d_zx  = _pairwise_upper_dists(proj_zx_np)


    r_xy = _pearson_r(d_3d, d_xy)
    r_yz = _pearson_r(d_3d, d_yz)
    r_zx = _pearson_r(d_3d, d_zx)

    print(f"PCC(3D distances, XY distances) = {r_xy:.4f}")
    print(f"PCC(3D distances, YZ distances) = {r_yz:.4f}")
    print(f"PCC(3D distances, ZX distances) = {r_zx:.4f}")


    L = len(d_3d)
    assert L == len(d_xy) == len(d_yz) == len(d_zx), "All distance vectors must have equal length."

    n = int((1 + (1 + 8 * L) ** 0.5) // 2)
    if n * (n - 1) // 2 != L:
        raise ValueError(f"Invalid condensed length {L}; cannot infer n.")

    i_idx, j_idx = _condensed_indices(n)

    df = pd.DataFrame({
        "i":   i_idx,
        "j":   j_idx,
        "d_3d": d_3d,
        "d_xy": d_xy,
        "d_yz": d_yz,
        "d_zx": d_zx,
    })

    out_path = "./outputs/3d_to_2d/pairwise_distances_between_3D_and_projections_sigma_6*10^-7.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} pair rows to {out_path}")



def main(argv=None):
    parser = argparse.ArgumentParser(description="Run converted notebook as a script and save plots.")
    parser.add_argument(
        "--plots-dir",
        default="./outputs/3d_to_2d/plots",
        help="Directory to save plots (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    saved_numbers = _patch_matplotlib(args.plots_dir)

    run_notebook()

    _save_remaining_figures(args.plots_dir, saved_numbers)
    return 0


if __name__ == "__main__":
    sys.exit(main())

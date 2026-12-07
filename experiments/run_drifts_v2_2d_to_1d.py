#!/usr/bin/env python3
"""2D -> 1D experiments with the DRIFTS-v2 benchmark implementation.

The model, losses, optimizer, schedule, early stopping and head selection are
taken unchanged from drifts/drifts9_v2_highbest.py, with the benchmark settings
of drifts/cover_analysis_common.py (res_scale=1.0, 350 epochs, lr=2e-3,
patience 50, benchmark loss-weight initialization). The only adaptations are:

* one stage (2D -> 1D) instead of four;
* mini-batch training when a pair has more than FULL_BATCH_MAX training rows
  (smaller pairs train full batch, exactly as in the benchmark);
* an explicit held-out test set, created before any training.

Held-out test set
-----------------
Drug pairs are split by drug: 20% of the complete rows, chosen by whole drugs,
form the test set, and every row of a test drug (complete or single-assay) is
excluded from training, validation and anchors. Iris, Wine and Diabetes are
split by row: 20% of the complete rows form the test set. One seed controls
the masking, the split and the model initialization, and every run asserts
that no test row (or test drug) reaches training, validation or anchors.

Usage (from the repository root):
    python experiments/run_drifts_v2_2d_to_1d.py --dataset all --workers 6
    python experiments/run_drifts_v2_2d_to_1d.py --summarize
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "outputs" / "drifts_v2_2d_to_1d"
RESULTS = OUTDIR / "results.jsonl"
CACHE = OUTDIR / "drug_cache"

SEEDS = [0, 1, 2, 3, 4]
TEST_FRACTION = 0.2
MASK_RATIO = 0.3            # Iris, Wine, Diabetes: fraction of rows with one hidden value
MASK_SPLIT = (0.75, 0.25)   # of masked rows: keep only x / keep only y
MAX_ANCHORS = 5000          # real single-measurement rows sampled per head (drug pairs)
FULL_BATCH_MAX = 2048       # train full batch at or below this many training rows
BATCH_SIZE = 1024
MAX_VAL_ROWS = 3000         # validation rows scored per epoch (fixed seeded subset)
MAX_EVAL_ROWS = 5000        # test rows used for pairwise-distance PCC (fixed seeded subset)
EPOCHS, PATIENCE, LR, RES_SCALE = 350, 50, 2e-3, 1.0

DRUG_PAIRS = [("ic50", "ki"), ("ic50", "kd"), ("ic50", "ec50"),
              ("ki", "kd"), ("ki", "ec50"), ("kd", "ec50")]
DRUG_NAMES = {"ki": "pKI", "kd": "pKD", "ic50": "pIC50", "ec50": "pEC50"}
IRIS_FEATURES = ["sepal length", "sepal width", "petal length", "petal width"]
DIABETES_FEATURES = ["age", "sex", "BMI", "blood pressure", "S1", "S2", "S3", "S4", "S5", "S6"]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def build_drug_cache():
    """Complete pairs and single-assay rows per assay pair, with drug IDs."""
    CACHE.mkdir(parents=True, exist_ok=True)
    if all((CACHE / f"{x}_{y}.npz").exists() for x, y in DRUG_PAIRS):
        return
    sys.path.insert(0, str(ROOT / "experiments"))
    from prepare_drug_2d_with_anchors import load_measurements  # same parsing as before
    maps = {t: load_measurements(str(ROOT / "data" / "raw" / f"gf-{t}.txt"), t.upper())
            for t in ["ki", "kd", "ic50", "ec50"]}
    for x, y in DRUG_PAIRS:
        xm, ym = maps[x], maps[y]
        comp, xo, yo = [], [], []
        for key in set(xm) | set(ym):
            xv, yv = xm.get(key), ym.get(key)
            if xv is not None and yv is not None:
                comp.append((key[0], xv, yv))
            elif xv is not None:
                xo.append((key[0], xv))
            else:
                yo.append((key[0], yv))
        c, a, b = np.array(comp, dtype=object), np.array(xo, dtype=object), np.array(yo, dtype=object)
        np.savez(CACHE / f"{x}_{y}.npz",
                 comp_drug=c[:, 0].astype(str), comp_X=c[:, 1:].astype(np.float32),
                 xonly_drug=a[:, 0].astype(str), xonly_val=a[:, 1].astype(np.float32),
                 yonly_drug=b[:, 0].astype(str), yonly_val=b[:, 1].astype(np.float32))
        print(f"[cache] {x}-{y}: complete={len(c)} x-only={len(a)} y-only={len(b)}", flush=True)


def load_uci(dataset, f1, f2):
    if dataset == "iris":
        from sklearn.datasets import load_iris
        X, names = load_iris().data, IRIS_FEATURES
    elif dataset == "diabetes":
        from sklearn.datasets import load_diabetes
        X, names = load_diabetes().data, DIABETES_FEATURES
    else:
        frame = pd.read_csv(ROOT / "data" / "wine_quality" / "winequality-red.csv", sep=";")
        X, names = frame.values, list(frame.columns)
    return X[:, [f1, f2]].astype(np.float32), names[f1], names[f2]


def make_task_data(task):
    """Return a dict with training-side rows, anchors and the held-out test set (raw units)."""
    rng = np.random.default_rng(task["seed"])
    if task["dataset"] == "drug":
        d = np.load(CACHE / f"{task['x']}_{task['y']}.npz")
        comp_drug, comp_X = d["comp_drug"], d["comp_X"]
        # Split by drug: shuffle drugs, take whole drugs until >= 20% of complete rows.
        drugs, counts = np.unique(comp_drug, return_counts=True)
        order = rng.permutation(len(drugs))
        cum = np.cumsum(counts[order])
        n_test_drugs = int(np.searchsorted(cum, TEST_FRACTION * len(comp_X)) + 1)
        test_drugs = set(drugs[order[:n_test_drugs]])
        is_test = np.array([g in test_drugs for g in comp_drug])
        train_X, test_X = comp_X[~is_test], comp_X[is_test]
        keep_x = np.array([g not in test_drugs for g in d["xonly_drug"]])
        keep_y = np.array([g not in test_drugs for g in d["yonly_drug"]])
        xonly, yonly = d["xonly_val"][keep_x], d["yonly_val"][keep_y]
        # Per-column missing fraction over all training-side rows (true data rates).
        n_side = len(train_X) + len(xonly) + len(yonly)
        rate = [len(yonly) / n_side, len(xonly) / n_side]   # x missing, y missing
        # Cap anchors with real rows sampled at random.
        if len(xonly) > MAX_ANCHORS:
            xonly = xonly[rng.choice(len(xonly), MAX_ANCHORS, replace=False)]
        if len(yonly) > MAX_ANCHORS:
            yonly = yonly[rng.choice(len(yonly), MAX_ANCHORS, replace=False)]
        audit = {"train_drugs": set(np.unique(comp_drug[~is_test])),
                 "anchor_drugs": set(d["xonly_drug"][keep_x]) | set(d["yonly_drug"][keep_y]),
                 "test_drugs": test_drugs}
        names = (DRUG_NAMES[task["x"]], DRUG_NAMES[task["y"]])
        extra = {"n_test_drugs": len(test_drugs), "n_drugs": int(len(drugs))}
    else:
        X, n1, n2 = load_uci(task["dataset"], task["f1"], task["f2"])
        n = len(X)
        n_mask = int(n * MASK_RATIO)
        masked = rng.choice(n, n_mask, replace=False)
        keep_dim = rng.choice([0, 1], size=n_mask, p=list(MASK_SPLIT))
        complete = np.setdiff1d(np.arange(n), masked)
        perm = rng.permutation(complete)
        n_test = int(round(TEST_FRACTION * len(complete)))
        test_idx, train_idx = perm[:n_test], perm[n_test:]
        train_X, test_X = X[train_idx], X[test_idx]
        xonly = X[masked[keep_dim == 0], 0]   # x observed, y hidden
        yonly = X[masked[keep_dim == 1], 1]   # y observed, x hidden
        n_side = len(train_X) + len(xonly) + len(yonly)
        rate = [len(yonly) / n_side, len(xonly) / n_side]
        audit = {"train_rows": set(train_idx.tolist()),
                 "anchor_rows": set(masked.tolist()), "test_rows": set(test_idx.tolist())}
        names = (n1, n2)
        extra = {}
    return {"train_X": train_X, "test_X": test_X, "xonly": xonly, "yonly": yonly,
            "rate": rate, "audit": audit, "names": names, "extra": extra}


def assert_no_leakage(task, data):
    a = data["audit"]
    if task["dataset"] == "drug":
        assert not (a["test_drugs"] & a["train_drugs"]), "test drug in training rows"
        assert not (a["test_drugs"] & a["anchor_drugs"]), "test drug in anchor rows"
    else:
        assert not (a["test_rows"] & a["train_rows"]), "test row in training rows"
        assert not (a["test_rows"] & a["anchor_rows"]), "test row in anchor rows"


# ----------------------------------------------------------------------------
# DRIFTS-v2, one stage, benchmark settings
# ----------------------------------------------------------------------------

def load_benchmark_drifts():
    sys.path.insert(0, str(ROOT / "drifts"))
    from cover_analysis_common import load_drifts
    return load_drifts(ROOT / "data" / "unused.csv")   # V2 with benchmark loss-weight init


def train_stage_2d(D, C, anchors, rate, seed):
    """drifts9_v2_highbest.train_stage for m=2, with optional mini-batches."""
    import torch
    D.seed_all(seed)
    n, m = C.shape
    eligible = [0, 1]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    nv = max(25, round(.2 * n))
    vi, ti = perm[:nv], perm[nv:]
    vi_eval = vi if len(vi) <= MAX_VAL_ROWS else np.sort(rng.choice(vi, MAX_VAL_ROWS, replace=False))
    model = D.V2(m, res_scale=RES_SCALE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=.5, patience=12)
    Ct = torch.tensor(C, dtype=torch.float32)
    G = Ct   # reference geometry: the 2D input itself
    med = Ct[ti].median(0).values
    full_batch = len(ti) <= FULL_BATCH_MAX
    best, state, bep, no = -9, None, 0, 0

    def predict(rows_X, s):
        xf = rows_X.clone()
        mask = torch.ones_like(xf, dtype=torch.bool)
        mask[:, s] = False
        xf[:, s] = med[s]
        return model.one(xf, mask, s)

    for ep in range(1, EPOCHS + 1):
        model.train()
        batches = [ti] if full_batch else np.array_split(
            np.random.default_rng(seed * 7919 + ep).permutation(ti),
            int(np.ceil(len(ti) / BATCH_SIZE)))
        for step, b in enumerate(batches):
            opt.zero_grad()
            D.PCC_GUARD_CONTEXT = {"phase": "train"}
            totals = [D.loss_head(model, s, Ct[b], G[b], eligible, rate[1 - s],
                                  seed * 100000 + ep * 100 + s + step * 1000003, anchors[s])[0]
                      for s in eligible]
            torch.stack(totals).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        model.eval()
        with torch.no_grad():
            D.PCC_GUARD_CONTEXT = {"phase": "validation"}
            dg = D.upper(torch.cdist(G[vi_eval], G[vi_eval]))
            vals = [float(D.corr_t(dg, D.upper(torch.cdist(y, y))))
                    for y in (predict(Ct[vi_eval], s) for s in eligible)]
        score = max(vals)
        sched.step(score)
        if score > best + 1e-4:
            best, bep, no = score, ep, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no += 1
        if no >= PATIENCE:
            break
    if state:
        model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        dg = D.upper(torch.cdist(G[vi_eval], G[vi_eval]))
        scores = [float(D.corr_t(dg, D.upper(torch.cdist(y, y))))
                  for y in (predict(Ct[vi_eval], s) for s in eligible)]
    sel = max(eligible, key=lambda s: scores[s])
    return {"predict": predict, "sel": sel, "val_scores": scores, "best_epoch": bep,
            "epochs_run": ep, "n_train": int(len(ti)), "n_val": int(len(vi)),
            "full_batch": full_batch, "train_idx": ti, "val_idx": vi}


def pcc_rows(A, B, rng):
    from scipy.spatial.distance import pdist
    from scipy.stats import pearsonr
    idx = np.arange(len(A)) if len(A) <= MAX_EVAL_ROWS else rng.choice(len(A), MAX_EVAL_ROWS, replace=False)
    return float(pearsonr(pdist(A[idx]), pdist(B[idx])).statistic)


def run_task(task):
    import torch
    t0 = time.time()
    D = load_benchmark_drifts()
    torch.set_num_threads(2)
    data = make_task_data(task)
    assert_no_leakage(task, data)
    # Standardize with training-side complete rows only.
    mu = data["train_X"].mean(0)
    sd = np.where(data["train_X"].std(0) < 1e-8, 1.0, data["train_X"].std(0))
    Ctr = ((data["train_X"] - mu) / sd).astype(np.float32)
    Cte = ((data["test_X"] - mu) / sd).astype(np.float32)
    # Anchors for head s: rows missing coordinate s, value of the retained coordinate.
    ax = ((data["xonly"] - mu[0]) / sd[0]).astype(np.float32).reshape(-1, 1)
    ay = ((data["yonly"] - mu[1]) / sd[1]).astype(np.float32).reshape(-1, 1)
    anchors = {0: torch.tensor(ay) if len(ay) >= 2 else None,   # head 0 drops x, keeps y
               1: torch.tensor(ax) if len(ax) >= 2 else None}   # head 1 drops y, keeps x
    res = train_stage_2d(D, Ctr, anchors, data["rate"], task["seed"])
    s, k = res["sel"], 1 - res["sel"]
    with torch.no_grad():
        y_test = res["predict"](torch.tensor(Cte), s).numpy()
    # 1D PCA fit on training-side complete rows.
    Xc = Ctr - Ctr.mean(0)
    pc = np.linalg.svd(Xc, full_matrices=False)[2][0]
    erng = np.random.default_rng(task["seed"] + 12345)
    eval_idx = np.arange(len(Cte)) if len(Cte) <= MAX_EVAL_ROWS else erng.choice(len(Cte), MAX_EVAL_ROWS, replace=False)
    T = Cte[eval_idx]
    p = lambda B: pcc_rows(T, B, np.random.default_rng(0))
    out = {
        **{k_: v for k_, v in task.items()},
        "feature_1": data["names"][0], "feature_2": data["names"][1],
        "dropped": data["names"][s], "kept": data["names"][k],
        "pcc_drifts": p(y_test[eval_idx]),
        "pcc_kept_feature": p(T[:, [k]]),
        "pcc_pca_1d": p(((T - Ctr.mean(0)) @ pc)[:, None]),
        "val_scores": res["val_scores"], "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
        "n_train": res["n_train"], "n_val": res["n_val"], "n_test": int(len(Cte)),
        "n_anchor_x": int(len(ax)), "n_anchor_y": int(len(ay)), "rate_missing": data["rate"],
        "full_batch": res["full_batch"], "guard_events": len(D.PCC_GUARD_EVENTS),
        "leakage_check": "passed", "runtime_s": round(time.time() - t0, 1), **data["extra"],
    }
    return out


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def all_tasks(dataset):
    tasks = []
    if dataset in ("drug", "all"):
        tasks += [{"dataset": "drug", "x": x, "y": y, "seed": s} for x, y in DRUG_PAIRS for s in SEEDS]
    for name, nf in [("iris", 4), ("wine", 11), ("diabetes", 10)]:
        if dataset in (name, "all"):
            tasks += [{"dataset": name, "f1": a, "f2": b, "seed": s}
                      for a, b in itertools.combinations(range(nf), 2) for s in SEEDS]
    return tasks


def task_key(t):
    return json.dumps({k: t[k] for k in ("dataset", "x", "y", "f1", "f2", "seed") if k in t}, sort_keys=True)


def summarize():
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    frame = pd.DataFrame(rows)
    frame["pair"] = frame["feature_1"] + " x " + frame["feature_2"]
    for name, g in frame.groupby("dataset"):
        agg = g.groupby("pair").agg(
            seeds=("seed", "count"),
            pcc_drifts_mean=("pcc_drifts", "mean"), pcc_drifts_sd=("pcc_drifts", "std"),
            pcc_kept_feature_mean=("pcc_kept_feature", "mean"),
            pcc_pca_1d_mean=("pcc_pca_1d", "mean"),
            kept_feature=("kept", lambda v: v.value_counts().to_dict()),
            n_train=("n_train", "mean"), n_test=("n_test", "mean"),
        ).sort_values("pcc_drifts_mean", ascending=False)
        agg.to_csv(OUTDIR / f"summary_{name}.csv")
        print(f"\n=== {name} ({len(agg)} pairs) ===")
        print(agg[["seeds", "pcc_drifts_mean", "pcc_drifts_sd", "pcc_kept_feature_mean", "pcc_pca_1d_mean"]]
              .round(4).to_string())
        print(f"mean over pairs: DRIFTS={agg.pcc_drifts_mean.mean():.4f}  kept feature="
              f"{agg.pcc_kept_feature_mean.mean():.4f}  PCA-1D={agg.pcc_pca_1d_mean.mean():.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["drug", "iris", "wine", "diabetes", "all"], default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="run only the first N pending tasks (smoke test)")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize()
        return
    if args.dataset in ("drug", "all"):
        build_drug_cache()
    done = set()
    if RESULTS.exists():
        done = {task_key(json.loads(line)) for line in RESULTS.read_text().splitlines() if line.strip()}
    pending = [t for t in all_tasks(args.dataset) if task_key(t) not in done]
    if args.limit:
        pending = pending[:args.limit]
    print(f"[run] {len(pending)} pending tasks ({len(done)} already done), workers={args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, open(RESULTS, "a") as fh:
        futures = {pool.submit(run_task, t): t for t in pending}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:  # record and continue
                print(f"[fail] {task_key(t)}: {type(exc).__name__}: {exc}", flush=True)
                continue
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"[{i}/{len(pending)}] {r['dataset']} {r['feature_1']} x {r['feature_2']} seed {r['seed']}: "
                  f"DRIFTS={r['pcc_drifts']:.4f} kept={r['pcc_kept_feature']:.4f} PCA={r['pcc_pca_1d']:.4f} "
                  f"({r['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()

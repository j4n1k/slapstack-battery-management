"""Train and evaluate the three probe ablations on labeled branch costs.

Reads ``wepa_pt{pt}_labeled.npz`` (produced by ``label_branches.py``),
normalizes each decision's legal-action costs to [0, 1] (min-max per
decision), splits chronologically by decision index (70/15/15), and trains
handcrafted / flattened-entities / deepsets-entities models on identical
data, seeds, and batch order.

Primary metric: masked MSE on normalized costs.  Secondary: masked top-1
optimal-action accuracy (argmin predicted vs argmin true cost over legal
actions), R^2, and predicted-vs-actual Pearson correlation over legal
actions.
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(
    osp.abspath(__file__)))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.rl.representation_probe.models import build_model

SEEDS = [0, 1, 2]
LR = 1e-3
EPOCHS = 300
PATIENCE = 20
BATCH = 16


def load_labeled(path):
    d = np.load(path)
    c = torch.tensor(d["contexts"], dtype=torch.float32)
    a = torch.tensor(d["agv_feats"], dtype=torch.float32)
    cs = torch.tensor(d["cs_feats"], dtype=torch.float32)
    mask = torch.tensor(d["masks"].astype(np.float32), dtype=torch.float32)
    cost = torch.tensor(d["costs"], dtype=torch.float32)
    steps = torch.tensor(d["sampled_steps"], dtype=torch.int64)
    order = torch.argsort(steps)
    return (c[order], a[order], cs[order], mask[order], cost[order], steps[order])


def normalize_costs(cost, mask):
    """Per-decision min-max normalization over legal actions -> [0, 1]."""
    eps = 1e-8
    legal = mask.bool()
    c_masked = cost.clone()
    c_masked[~legal] = float("inf")
    mn = c_masked.min(dim=1, keepdim=True).values
    c_masked[~legal] = float("-inf")
    mx = c_masked.max(dim=1, keepdim=True).values
    return (cost - mn) / (mx - mn + eps)


def split_indices(n, train=0.7, val=0.15):
    if n < 3:
        return np.arange(n), np.arange(0), np.arange(0)
    n_val = n_test = max(1, int(round(n * val)))
    n_train = n - n_val - n_test
    return (np.arange(n_train),
            np.arange(n_train, n_train + n_val),
            np.arange(n_train + n_val, n))


def masked_mse(pred, target, mask):
    m = mask.bool()
    diff = (pred[m] - target[m]) ** 2
    return diff.mean() if diff.numel() else torch.zeros((), dtype=pred.dtype)


def metrics(pred, target, mask):
    m = mask.bool()
    diff = (pred[m] - target[m]) ** 2
    mse = diff.mean().item()
    ss_tot = ((target[m] - target[m].mean()) ** 2).sum()
    r2 = 1.0 - diff.sum() / ss_tot.clamp(min=1e-12)
    r2 = r2.item()
    legal_pred = pred.clone()
    legal_pred[~m] = float("inf")
    pred_best = legal_pred.argmin(dim=1)
    target_best = target.clone()
    target_best[~m] = float("inf")
    true_best = target_best.argmin(dim=1)
    acc = (pred_best == true_best).float().mean().item()
    corr = np.corrcoef(pred[m].numpy(), target[m].numpy())[0, 1]
    return {"mse": mse, "rmse": mse ** 0.5, "r2": r2,
            "optimal_action_acc": acc, "corr": corr}


def train_model(name, tensors, seed):
    c, a, cs, mask, cost, steps = tensors
    norm = normalize_costs(cost, mask)
    n = len(steps)
    tr, va, te = split_indices(n)
    datasets = {
        "train": TensorDataset(c[tr], a[tr], cs[tr], mask[tr], norm[tr]),
        "val": TensorDataset(c[va], a[va], cs[va], mask[va], norm[va]),
        "test": TensorDataset(c[te], a[te], cs[te], mask[te], norm[te]),
    }
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=BATCH, shuffle=True,
                            generator=g),
        "val": DataLoader(datasets["val"], batch_size=64, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=64, shuffle=False),
    }
    model = build_model(name)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_val, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(EPOCHS):
        model.train()
        for cb, ab, csb, mb, nb in loaders["train"]:
            opt.zero_grad()
            out = model(cb, ab, csb)
            loss = masked_mse(out, nb, mb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_pred, val_tgt, val_msk = [], [], []
            for cb, ab, csb, mb, nb in loaders["val"]:
                val_pred.append(model(cb, ab, csb))
                val_tgt.append(nb)
                val_msk.append(mb)
            val_pred = torch.cat(val_pred)
            val_tgt = torch.cat(val_tgt)
            val_msk = torch.cat(val_msk)
            val_mse = masked_mse(val_pred, val_tgt, val_msk).item()
        if val_mse < best_val - 1e-6:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred, test_tgt, test_msk = [], [], []
        for cb, ab, csb, mb, nb in loaders["test"]:
            test_pred.append(model(cb, ab, csb))
            test_tgt.append(nb)
            test_msk.append(mb)
        test_pred = torch.cat(test_pred)
        test_tgt = torch.cat(test_tgt)
        test_msk = torch.cat(test_msk)
    res = metrics(test_pred, test_tgt, test_msk)
    res["val_mse"] = best_val
    res["best_epoch"] = best_epoch
    return res


def run(path, out_dir, seeds=None):
    tensors = load_labeled(path)
    n = len(tensors[5])
    print(f"labeled decisions: {n}; seeds: {seeds or SEEDS}")
    results = {}
    for name in ["handcrafted", "flattened", "deepsets"]:
        per_seed = []
        for seed in seeds or SEEDS:
            r = train_model(name, tensors, seed)
            per_seed.append(r)
            print(f"  {name} seed {seed}: "
                  f"mse={r['mse']:.5f} r2={r['r2']:.3f} "
                  f"acc={r['optimal_action_acc']:.3f} corr={r['corr']:.3f}")
        summary = {k: float(np.mean([s[k] for s in per_seed]))
                   for k in per_seed[0]}
        results[name] = {"per_seed": per_seed, "mean": summary}
    os.makedirs(out_dir, exist_ok=True)
    out_path = osp.join(out_dir, "probe_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nwrote {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    t0 = time.time()
    run(args.labeled, args.out_dir, [int(s) for s in args.seeds.split(",")])
    print(f"wall={time.time() - t0:.1f}s")

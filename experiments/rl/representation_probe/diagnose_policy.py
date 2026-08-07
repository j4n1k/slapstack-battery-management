"""Policy downtime diagnostic for the FixedTh(20,max) charging policy.

Trains the handcrafted downtime predictor on the 200 labeled decisions
(seed 0, identical protocol to ``train_probe.py``), predicts normalized
downtime vectors for all 37,134 recorded decisions, and analyzes the 823
decisions where the fixed policy actually charged (always to the top WEPA
target, 80%; ``actual_actions == 5``; battery 17.4-20.0; work is illegal at
every one of these decisions, so the AMR must charge).

Reports, in normalized (per-decision) units:

  - the immediate-downtime gap of the chosen target (80) vs the cheapest
    legal charge target (40) and vs the model's predicted best legal action;
  - how the gap splits across workload regimes (utilization, CS queue,
    free-CS availability);
  - agreement with the model's predicted best action.

Interpretation caveats (stated in the output JSON and in docs): the true
normalized chosen-vs-best gap is 1.0 BY CONSTRUCTION at these must-charge
decisions (legal set = charge targets only; downtime monotone in target;
labels min-max normalized over legal actions), so the reported 0.37-0.40
numbers are the model's biased-low extrapolation at a battery regime with a
single training label, NOT a measured cost.  The regime buckets are in-sample
model behavior, not a validated effect.  Only the absolute-second penalties
from the labels (908 s completed / 234 s interrupted for 80-vs-40, and the
36/61 interrupt-truncation signature) are label-verified.

Caveat (stated in the output and in docs): the downtime label is the focal
AMR's IMMEDIATE out-of-service time after the injected action. It does not
count the future recharging events a lower charge target implies (charge to
40 leaves ~4x less headroom than charge to 80). The gap is therefore an
upper bound on the true cost of the fixed policy's choices, not a verdict
that charging to 80 is wrong.

Read-only except for a JSON summary under ``experiments/outputs/``.
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch

_REPO_ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(
    osp.abspath(__file__)))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.rl.representation_probe.train_probe import (  # noqa: E402
    load_labeled, normalize_costs, train_model,
)

SEED = 0
# context column indices (experiments/diagnose_tradeoff.FEATURES)
C_UTILIZATION = 5
C_QUEUE_CS = 4
C_FREE_CS = 14
C_WORKING = 2


def _predict_all(model, tensors, all_decisions):
    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, len(all_decisions["masks"]), 2048):
            sl = slice(i, i + 2048)
            c = torch.tensor(all_decisions["contexts"][sl],
                             dtype=torch.float32)
            a = torch.tensor(all_decisions["agv_feats"][sl],
                             dtype=torch.float32)
            cs = torch.tensor(all_decisions["cs_feats"][sl],
                              dtype=torch.float32)
            preds.append(model(c, a, cs).numpy())
    return np.concatenate(preds)


def _tercile_buckets(x, y):
    """Mean of y in three equal-count buckets sorted by x."""
    order = np.argsort(x, kind="stable")
    n = len(order)
    cut = n // 3
    out = {}
    for name, sel in [("low", order[:cut]), ("mid", order[cut:2 * cut]),
                      ("high", order[2 * cut:])]:
        out[name] = (float(np.mean(y[sel])), int(len(sel))) if len(sel) else None
    return out


def _interrupt_truncation_signature(lab):
    """Labeled evidence for the interrupt-truncation mechanism.

    In the interrupt regime (battery >= 50 + queued orders sends the charging
    AMR back to work, core.py:423), any charge target >= 50 that is interrupted
    stops at 50.  Across the labeled decisions where charge targets 40..80 are
    all legal, targets 50/60/70/80 then yield identical downtime.  Reports how
    often that holds and the absolute 80-vs-40 downtime penalty in seconds for
    truncated vs completed charges.
    """
    dt = lab["down_times"]
    m = lab["masks"].astype(bool)
    full = m[:, 1:].all(1)
    sub = dt[full]
    sig = np.all(np.abs(sub[:, 2:5] - sub[:, 2:3]) < 1e-6, axis=1)
    n_trunc = int(sig.sum())
    n_full = int(full.sum())
    pen_trunc = float(np.median(sub[sig, 2] - sub[sig, 1])) if n_trunc else None
    pen_full = float(np.median(sub[~sig, 5] - sub[~sig, 1])) if n_full - n_trunc else None
    return {
        "n_decisions_charge_40_to_80_legal": n_full,
        "n_targets_50plus_identical_interrupt_truncated": n_trunc,
        "penalty_80_vs_40_seconds_interrupted_median": pen_trunc,
        "penalty_80_vs_40_seconds_completed_median": pen_full,
    }


def run(labeled_path, decisions_path, out_dir):
    dec = np.load(decisions_path)
    c, a, cs, mask, target, steps = load_labeled(labeled_path)
    tensors = (c, a, cs, mask, target, steps)
    # Train handcrafted predictor on the labeled decisions (seed 0 only).
    result, model = train_model("handcrafted", tensors, SEED,
                                return_model=True)
    print(f"handcrafted seed {SEED}: all r2={result['all']['r2']:.3f} "
          f"charge r2={result['charge']['r2']:.3f}")

    pred = _predict_all(model, tensors, dec)

    legal = dec["masks"].astype(bool)
    chosen = dec["actual_actions"]
    chg = chosen > 0
    n_chg = int(chg.sum())
    print(f"charge decisions: {n_chg} (targets "
          f"{np.unique(chosen[chg]).tolist()})")

    # predicted best legal action, and gap of chosen vs best / vs cheapest
    # legal charge (action 1 = target 40).
    pred_best = np.where(legal, pred, np.inf).argmin(1)
    gap_best = pred[np.arange(len(pred)), chosen] \
        - pred[np.arange(len(pred)), pred_best]
    cheapest_charge = np.where(legal & (np.arange(6)[None, :] > 0),
                               pred, np.inf).argmin(1)
    gap_charge = pred[np.arange(len(pred)), chosen] \
        - pred[np.arange(len(pred)), cheapest_charge]

    g = gap_charge[chg]
    gb = gap_best[chg]
    pb = pred_best[chg]
    agree = float((pb == chosen[chg]).mean())
    best_dist = {int(k): int((pb == k).sum()) for k in np.unique(pb)}
    print(f"agreement chosen==predicted-best: {agree:.2%}")
    print(f"gap chosen(80) vs cheapest legal charge (normalized): "
          f"mean={g.mean():.3f} median={np.median(g):.3f} "
          f"p90={np.percentile(g, 90):.3f}")
    print(f"gap chosen(80) vs predicted-best legal: "
          f"mean={gb.mean():.3f} median={np.median(gb):.3f}")
    print(f"predicted-best action distribution: {best_dist}")

    ctx = dec["contexts"]
    regime = {
        "utilization": _tercile_buckets(ctx[chg, C_UTILIZATION], g),
        "queue_len_charging_station":
            _tercile_buckets(ctx[chg, C_QUEUE_CS], g),
        "free_cs_available": _tercile_buckets(ctx[chg, C_FREE_CS], g),
        "n_working_agvs": _tercile_buckets(ctx[chg, C_WORKING], g),
    }
    for name, buckets in regime.items():
        print(f"gap by {name}: " + ", ".join(
            f"{k}={v[0]:.3f} (n={v[1]})" if v else f"{k}=n/a"
            for k, v in buckets.items()))

    # Validation on the labeled overlap: labeled decisions in the same
    # must-charge regime (work illegal, chosen charge action) have a true
    # downtime vector, so the true chosen-vs-cheapest gap can be compared
    # against the model's prediction for the same decisions.
    lab = np.load(labeled_path)
    trunc = _interrupt_truncation_signature(lab)
    print(f"interrupt truncation on labels: {trunc['n_targets_50plus_identical_interrupt_truncated']}/"
          f"{trunc['n_decisions_charge_40_to_80_legal']} decisions truncated at 50; "
          f"penalty 80-vs-40 (s) interrupted~={trunc['penalty_80_vs_40_seconds_interrupted_median']:.0f} "
          f"completed~={trunc['penalty_80_vs_40_seconds_completed_median']:.0f}")
    samp = lab["sampled_steps"]
    lab_work_illegal = ~lab["masks"][:, 0].astype(bool)
    lab_chg = lab_work_illegal & (lab["actual_actions"] > 0)
    yt = normalize_costs(torch.tensor(lab["down_times"]),
                         torch.tensor(lab["masks"].astype(np.float32))).numpy()
    tp = []
    for j in np.flatnonzero(lab_chg):
        i = int(np.flatnonzero(dec["steps"] == samp[j])[0])
        l = lab["masks"][j].astype(bool)
        # cheapest legal charge target in the true labels and in predictions
        chg_cand = np.flatnonzero(l & (np.arange(6) > 0))
        true_cheap = float(yt[j, chg_cand].min())
        pred_cheap = float(pred[i, chg_cand].min())
        tp.append((float(yt[j, int(lab["actual_actions"][j])]) - true_cheap,
                   float(pred[i, int(lab["actual_actions"][j])]) - pred_cheap))
    if tp:
        t_arr = np.array([t[0] for t in tp]); p_arr = np.array([t[1] for t in tp])
        err = np.abs(t_arr - p_arr)
        corr = float(np.corrcoef(t_arr, p_arr)[0, 1]) if len(tp) > 2 else None
        print(f"labeled-overlap must-charge decisions: {len(tp)}; "
              f"true-vs-pred gap MAE={err.mean():.3f} "
              f"median={np.median(err):.3f} r={corr}")
    else:
        err = np.array([])

    os.makedirs(out_dir, exist_ok=True)
    out_path = osp.join(out_dir, "policy_downtime_diagnostic.json")
    with open(out_path, "w") as f:
        json.dump({
            "seed": SEED,
            "handcrafted_test": {k: result[k] for k in ("all", "charge")},
            "n_charge_decisions": n_chg,
            "agreement_chosen_is_pred_best": agree,
            "gap_chosen_vs_cheapest_charge_mean": float(g.mean()),
            "gap_chosen_vs_cheapest_charge_median": float(np.median(g)),
            "gap_chosen_vs_cheapest_charge_p90": float(np.percentile(g, 90)),
            "gap_chosen_vs_pred_best_mean": float(gb.mean()),
            "predicted_best_action_dist": best_dist,
            "gap_by_regime": regime,
            "interrupt_truncation_signature": trunc,
            "caveat": "normalized gap numbers are the model's extrapolation at "
                      "battery<=20 (1 training label); the true normalized "
                      "chosen-vs-best gap at must-charge decisions is 1.0 by "
                      "construction (legal set = charge targets only, downtime "
                      "monotone in target). Label-verified numbers: absolute "
                      "80-vs-40 penalty 908 s completed / 234 s interrupted; "
                      "36/61 truncation signature.",
            "labeled_overlap": {
                "n": len(tp),
                "mae": float(np.mean(err)) if len(tp) else None,
            },
        }, f, indent=2, default=float)
    print(f"\nwrote {out_path}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labeled", default=None)
    ap.add_argument("--decisions-path", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or osp.join(_REPO_ROOT, "experiments", "outputs",
                                       "representation_probe")
    default = osp.join(out_dir, "wepa_pt3_labeled.npz")
    dec_path = args.decisions_path or osp.join(
        out_dir, "wepa_pt3_decisions.npz")
    t0 = time.time()
    run(args.labeled or default, dec_path, out_dir)
    print(f"wall={time.time() - t0:.1f}s")

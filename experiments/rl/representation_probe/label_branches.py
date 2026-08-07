"""Phase B: compute exact continuation-cost labels via branch replay.

For a stratified sample of ``charging_check`` decisions recorded by
``record_decisions.py``, each legal action of each sampled decision is
evaluated by a **from-scratch replay with action injection**: a fresh
deterministic episode runs the fixed continuation policy
(``diagnose_tradeoff.fixed_threshold_20_to_max``) up to the sampled decision,
takes the injected action at that decision, then continues under the policy.

This deliberately avoids deep-copying the simulator state at the decision
point.  ``deepcopy`` of the WEPAStacks env is not faithful: it does not
preserve the ordering of equal-priority heap/set structures that the
event-driven simulation processes, so a copied env diverges from the original
at later decisions (observed even for a single copy at a late decision).
From-scratch replay is bit-identical instead: the nominal-action branch
reproduces the nominal episode's ``flow_time_area`` exactly, which is asserted
for every sampled decision.

Labels are measured, not estimated: ``cost(i,a) = sum_{j>=0} gamma^j r_{i+j}``
where ``r_k`` is the reward_setting=8 flow-time incremental reward
(``-delta_flow_time_area / n_orders``) at decision ``k``.  These are
*continuation* costs of the fixed policy, never optimal Q-values.

Output: ``experiments/outputs/representation_probe/wepa_pt{pt}_labeled.npz``.
"""
import argparse
import fcntl
import os
import os.path as osp
import sys
import time
import tempfile
import multiprocessing as mp

import numpy as np

_ENV_BUILD_LOCK_PATH = osp.join(tempfile.gettempdir(),
                                "slapstack_env_build.lock")

_REPO_ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(
    osp.abspath(__file__)))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.diagnose_tradeoff import (
    fixed_threshold_20_to_max, make_env, make_wepastacks_params,
)

GAMMA = 0.99

# Per legal-count stratum, how many decisions to sample (total ~100).
STRATUM_COUNTS = {
    "lc1": 5,      # battery >= 80: only "work" is legal
    "lc23": 25,    # battery ~60-70
    "lc45": 40,    # battery ~40-50
    "lc6": 30,     # battery < 40 (incl. the depleted/forced-charge regime)
}


def _make_env(partition):
    # SimulationParameters.__init__ regenerates the partition order/fill-level
    # JSON files on every construction.  Serialize construction across worker
    # processes so concurrent writers cannot truncate a file another worker is
    # reading.
    with open(_ENV_BUILD_LOCK_PATH, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        params = make_wepastacks_params(partition=partition, n_partitions=14)
        env = make_env(params, partition, reward_setting=8)
        fcntl.flock(lock, fcntl.LOCK_UN)
    return env


def _branch_task(task):
    """From-scratch replay injecting ``action`` at decision ``step_idx``.

    Returns (step_idx, action, cost, n_continuation_steps, flow, avg_st)
    where ``cost`` is the discounted flow-time continuation cost of taking
    ``action`` at that decision and then following the continuation policy.
    """
    partition, step_idx, action = task
    env = _make_env(partition)
    obs, _ = env.reset()
    rewards = []
    n = 0
    done = False
    while not done:
        a = action if n == step_idx else fixed_threshold_20_to_max(obs, env)
        obs, r, done, _, _ = env.step(a)
        rewards.append(r)
        n += 1
    t = env.core_env.state.trackers
    cost = 0.0
    g = 1.0
    for r in rewards[step_idx:]:
        cost += g * r
        g *= GAMMA
    return (step_idx, action, float(cost), n - step_idx,
            float(t.flow_time_area), float(t.average_service_time))


def _stratified_sample(mask, counts):
    """Deterministic strided (systematic) sample per legal-count stratum."""
    legal_counts = mask.sum(axis=1)
    strata = [
        ("lc1", legal_counts == 1),
        ("lc23", (legal_counts >= 2) & (legal_counts <= 3)),
        ("lc45", (legal_counts >= 4) & (legal_counts <= 5)),
        ("lc6", legal_counts >= 6),
    ]
    selected = []
    for key, cond in strata:
        idx = np.flatnonzero(cond)
        want = min(counts[key], len(idx))
        stride = len(idx) / want if want > 0 else 0
        selected.extend(int(idx[int((j + 0.5) * stride)]) for j in range(want))
    return sorted(selected)


def compute_labels(partition, decisions_path, out_path, sampled, workers=1):
    dec = np.load(decisions_path)
    mask = dec["masks"]
    tasks = []
    for i in sampled:
        for a in np.flatnonzero(mask[i]):
            tasks.append((partition, int(i), int(a)))

    results = {}
    if workers <= 1:
        for task in tasks:
            step_idx, action, cost, n_steps, flow, avg_st = _branch_task(task)
            results[(step_idx, action)] = (cost, n_steps, flow, avg_st)
    else:
        with mp.Pool(workers) as pool:
            for step_idx, action, cost, n_steps, flow, avg_st in \
                    pool.imap_unordered(_branch_task, tasks, chunksize=1):
                results[(step_idx, action)] = (cost, n_steps, flow, avg_st)

    return _assemble(dec, sampled, results, out_path)


def _assemble(dec, sampled, results, out_path):
    sampled = list(sampled)
    n_actions = dec["masks"].shape[1]
    costs = np.full((len(sampled), n_actions), np.nan)
    branch_flows = np.full((len(sampled), n_actions), np.nan)
    branch_avg_st = np.full((len(sampled), n_actions), np.nan)
    branch_steps = np.full((len(sampled), n_actions), np.nan, dtype=np.int64)
    max_deviation = 0.0
    for j, i in enumerate(sampled):
        mask = dec["masks"][i]
        for a in np.flatnonzero(mask):
            cost, n_steps, flow, avg_st = results[(i, int(a))]
            costs[j, int(a)] = cost
            branch_flows[j, int(a)] = flow
            branch_avg_st[j, int(a)] = avg_st
            branch_steps[j, int(a)] = n_steps
        a_nom = int(dec["actual_actions"][i])
        dev = abs(branch_flows[j, a_nom] - float(dec["flow_time_area"]))
        max_deviation = max(max_deviation, dev)
        if dev != 0.0:
            raise RuntimeError(
                f"decision {i}: nominal-action branch flow "
                f"{branch_flows[j, a_nom]:.3f} != nominal "
                f"{float(dec['flow_time_area']):.3f}")

    def _take(name, dtype=np.float32):
        return np.asarray([dec[name][i] for i in sampled], dtype=dtype)

    data = {
        "sampled_steps": np.asarray(sampled, np.int64),
        "contexts": _take("contexts"),
        "agv_feats": _take("agv_feats"),
        "cs_feats": _take("cs_feats"),
        "masks": _take("masks", bool),
        "costs": costs,
        "branch_flows": branch_flows,
        "branch_avg_st": branch_avg_st,
        "branch_steps": branch_steps,
        "times": _take("times", np.float64),
        "focal_ids": _take("focal_ids", np.int64),
        "actual_actions": _take("actual_actions", np.int64),
        "batteries": _take("batteries", np.float64),
        "nominal_flow_time_area": np.float64(dec["flow_time_area"]),
        "nominal_avg_st": np.float64(dec["average_service_time"]),
        "n_orders": np.int64(dec["n_orders"]),
        "thresholds": np.asarray(dec["thresholds"], np.float64),
        "gamma": np.float64(GAMMA),
        "partition": np.int64(dec["partition"]),
        "seed": np.int64(dec["seed"]),
        "max_replay_deviation": np.float64(max_deviation),
    }
    os.makedirs(osp.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, **data)
    return out_path


def run(partition, decisions_path, out_dir, n_decisions=100, workers=1,
        limit=None):
    out_dir = out_dir or osp.join(_REPO_ROOT, "experiments", "outputs",
                                  "representation_probe")
    dec = np.load(decisions_path)
    mask = dec["masks"]

    if limit is not None:
        sampled = list(range(min(limit, len(mask))))
    else:
        counts = dict(STRATUM_COUNTS)
        if n_decisions is not None and n_decisions != 100:
            scale = n_decisions / 100.0
            counts = {k: max(1, int(round(v * scale))) for k, v in counts.items()}
        sampled = _stratified_sample(mask, counts)
        print(f"sampled {len(sampled)} decisions: "
              f"strata={ {k: int(v) for k, v in counts.items()} }")

    t0 = time.time()
    out_path = osp.join(out_dir, f"wepa_pt{partition}_labeled.npz")
    compute_labels(partition, decisions_path, out_path, sampled, workers)
    n_branches = sum(len(np.flatnonzero(mask[i])) for i in sampled)
    print(f"labeled {len(sampled)} decisions ({n_branches} branches) -> "
          f"{out_path} wall={time.time() - t0:.1f}s")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=int, default=3)
    parser.add_argument("--decisions-path", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--n-decisions", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None,
                        help="single-process slice validation: first N sampled "
                             "decisions, exact-reproduction asserted")
    args = parser.parse_args()
    if args.decisions_path is None:
        out_dir = osp.join(_REPO_ROOT, "experiments", "outputs",
                           "representation_probe")
        args.decisions_path = osp.join(
            out_dir, f"wepa_pt{args.partition}_decisions.npz")
    run(args.partition, args.decisions_path, args.out_dir,
        args.n_decisions, args.workers, args.limit)

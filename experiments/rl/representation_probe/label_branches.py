"""Phase B: compute local downtime labels via truncated branch replay.

For a stratified sample of ``charging_check`` decisions recorded by
``record_decisions.py``, each legal action of each sampled decision is
evaluated by a **from-scratch replay with action injection**: a fresh
deterministic episode runs the fixed continuation policy
(``diagnose_tradeoff.fixed_threshold_20_to_max``) up to the sampled decision,
takes the injected action at that decision, and stops when the decision's
focal AMR is back in service (free or working).

Replays run with ``interrupt_charging_mode=True`` (as in Phase A): a charging
AGV is sent back to work once queued orders are waiting and its battery has
reached the interrupt threshold (>= 50).  The downtime label is therefore the
workload-driven time until the focal AMR is back in service -- for an
interrupted charge this is the sim's "time until the AMR was interrupted",
and for a charge that completes to target it is the full charge duration (no
censoring).

This deliberately avoids deep-copying the simulator state at the decision
point.  ``deepcopy`` of the WEPAStacks env is not faithful: it does not
preserve the ordering of equal-priority heap/set structures, so a copied env
diverges from the original even for short continuations (observed flow
deviation ~4e3 over 300 steps from a mid-episode copy).  From-scratch replay
is bit-identical instead.  Because the replay-to-decision prefix dominates
the cost, every branch pays it once; the work action needs no continuation
(downtime is 0 by definition) but still replays the prefix.

Labels: ``down_time(i, a)`` = sim-time during which the focal AMR is out of
service (charging, traveling to charge, or depleted) after taking action ``a``
at decision ``i``; 0 for the work action (the AMR never leaves service).
Measured at decision boundaries, not event granularity.

Exactness is enforced per nominal-action branch: the truncated branch's
cumulative ``flow_time_area`` at its stop decision must equal the recorded
nominal flow trajectory at that same decision index (``max_replay_deviation
== 0`` in the output).  Non-nominal branches share the identical replay
mechanism and are not independently checkable.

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

from experiments.diagnose_tradeoff import (  # noqa: E402
    fixed_threshold_20_to_max, make_env, make_wepastacks_params,
)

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
        params.interrupt_charging_mode = True
        env = make_env(params, partition, reward_setting=8)
        fcntl.flock(lock, fcntl.LOCK_UN)
    return env


def _focal_back_in_service(env, focal_id):
    agv = env.core_env.state.agv_manager.agv_index[focal_id]
    return (not bool(agv.charging)) and (not bool(agv.charging_needed))


def _branch_task(task):
    """From-scratch replay injecting ``action`` at decision ``step_idx``.

    Returns (step_idx, action, down_time, n_total, flow_at_stop), where
    ``down_time`` is the focal AMR's out-of-service time (sim-seconds) caused
    by the action (0 for the work action) and ``flow_at_stop`` is the
    cumulative flow-time area when the replay stopped.  ``n_total`` is the
    number of decisions replayed (index into the nominal flow trajectory).

    With ``task[3] == True`` the replay runs to episode end and returns the
    final flow (legacy full-episode mode used by the exactness regression
    test; ``down_time`` is 0).
    """
    partition, step_idx, action, full = task
    env = _make_env(partition)
    obs, _ = env.reset()
    n = 0
    done = False
    focal_id = None
    t0 = None
    while not done:
        if n == step_idx:
            state = env.core_env.state
            focal_id = state.current_agv
            t0 = float(state.time)
            a = action
        else:
            a = fixed_threshold_20_to_max(obs, env)
        obs, r, done, _, _ = env.step(a)
        n += 1
        if not full and n >= step_idx + 1:
            if _focal_back_in_service(env, focal_id):
                break
    flow = env.core_env.state.trackers.flow_time_area
    if full:
        return (step_idx, action, 0.0, n, float(flow))
    if n == step_idx + 1:
        # In service immediately after the injected action: no downtime.
        down_time = 0.0
    else:
        down_time = env.core_env.state.time - t0
    return (step_idx, action, float(down_time), n, float(flow))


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
            tasks.append((partition, int(i), int(a), False))

    results = {}
    if workers <= 1:
        for task in tasks:
            step_idx, action, down_time, n_total, flow = _branch_task(task)
            results[(step_idx, action)] = (down_time, n_total, flow)
    else:
        with mp.Pool(workers) as pool:
            for step_idx, action, down_time, n_total, flow in \
                    pool.imap_unordered(_branch_task, tasks, chunksize=1):
                results[(step_idx, action)] = (down_time, n_total, flow)

    return _assemble(dec, sampled, results, out_path)


def _assemble(dec, sampled, results, out_path):
    sampled = list(sampled)
    n_actions = dec["masks"].shape[1]
    down_times = np.full((len(sampled), n_actions), np.nan)
    branch_flows = np.full((len(sampled), n_actions), np.nan)
    branch_n_steps = np.full((len(sampled), n_actions), -1, dtype=np.int64)
    if "flow_trajectory" not in dec:
        raise RuntimeError(
            "decisions file missing 'flow_trajectory'; re-run record_decisions")
    flow_traj = dec["flow_trajectory"]
    max_deviation = 0.0
    for j, i in enumerate(sampled):
        mask = dec["masks"][i]
        for a in np.flatnonzero(mask):
            down_time, n_total, flow = results[(i, int(a))]
            down_times[j, int(a)] = down_time
            branch_flows[j, int(a)] = flow
            branch_n_steps[j, int(a)] = n_total
        a_nom = int(dec["actual_actions"][i])
        n_total = int(branch_n_steps[j, a_nom])
        expected = (float(dec["flow_time_area"])
                    if n_total >= len(flow_traj) else float(flow_traj[n_total]))
        dev = abs(branch_flows[j, a_nom] - expected)
        max_deviation = max(max_deviation, dev)
        if dev != 0.0:
            raise RuntimeError(
                f"decision {i}: nominal-action branch flow "
                f"{branch_flows[j, a_nom]:.3f} != nominal "
                f"{expected:.3f} at stop decision {n_total}")

    def _take(name, dtype=np.float32):
        return np.asarray([dec[name][i] for i in sampled], dtype=dtype)

    data = {
        "sampled_steps": np.asarray(sampled, np.int64),
        "contexts": _take("contexts"),
        "agv_feats": _take("agv_feats"),
        "cs_feats": _take("cs_feats"),
        "masks": _take("masks", bool),
        "down_times": down_times,
        "branch_flows": branch_flows,
        "branch_n_steps": branch_n_steps,
        "times": _take("times", np.float64),
        "focal_ids": _take("focal_ids", np.int64),
        "actual_actions": _take("actual_actions", np.int64),
        "batteries": _take("batteries", np.float64),
        "nominal_flow_time_area": np.float64(dec["flow_time_area"]),
        "nominal_avg_st": np.float64(dec["average_service_time"]),
        "n_orders": np.int64(dec["n_orders"]),
        "thresholds": np.asarray(dec["thresholds"], np.float64),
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

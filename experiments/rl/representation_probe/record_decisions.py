"""Phase A: record every ``charging_check`` decision on a WEPA partition.

Runs one nominal episode under the fixed continuation policy
(``diagnose_tradeoff.fixed_threshold_20_to_max``) with
``interrupt_charging_mode=True`` and writes, for every decision: the
handcrafted context features (the RL ``feature_list``), the entity feature
tensors, the action mask, the actual action, and metadata.

The environment, partition parameters, and continuation policy come verbatim
from ``experiments/diagnose_tradeoff.py`` so the probe reproduces the
canonical WEPAStacks setup (seed 56513, ``FixedTh(20,max)``); only
``interrupt_charging_mode`` is enabled, so charging AGVs are sent back to
work when orders queue up and their battery has reached the interrupt
threshold.  This is a documented variant regime (see
``docs/rl/wepastacks_battery_management.md``), not the canonical
``interrupt_charging_mode=False`` RL environment; the local downtime labels
therefore measure the workload-driven time until the focal AMR is back in
service (the interruption time for interrupted charges).

Output: ``experiments/outputs/representation_probe/wepa_pt{pt}_decisions.npz``.
"""
import argparse
import os
import os.path as osp
import sys
import time

import numpy as np

_REPO_ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(
    osp.abspath(__file__)))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.diagnose_tradeoff import (
    FEATURES, fixed_threshold_20_to_max, make_env, make_wepastacks_params,
)
from experiments.rl.representation_probe.entity_features import (
    compute_entity_features,
)
from slapstack_controls.output_converters import FeatureConverterCharging

DEFAULT_OUT_DIR = osp.join(_REPO_ROOT, "experiments", "outputs",
                           "representation_probe")
SEED = 56513


def record_decisions(partition=3, out_dir=None, max_decisions=None):
    out_dir = out_dir or DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    params = make_wepastacks_params(partition=partition, n_partitions=14)
    params.interrupt_charging_mode = True
    env = make_env(params, partition, reward_setting=8)
    # The 16 handcrafted features are deterministic functions of the state, so
    # a probe-local converter instance reads them identically to the env's.
    context_converter = FeatureConverterCharging(
        FEATURES, reward_setting=8, decision_mode="charging_check")
    obs, _ = env.reset()

    steps, times, focal_ids, actual_actions, batteries = [], [], [], [], []
    flow_trajectory = []
    contexts, masks = [], []
    agv_feats_all, cs_feats_all = [], []
    done = False
    n = 0
    t0 = time.time()
    while not done:
        state = env.core_env.state
        if state.current_agv is None:
            break
        context = np.asarray(context_converter.modify_state(state),
                             dtype=np.float32)
        agv_feats, cs_feats = compute_entity_features(state)
        mask = np.asarray(env.valid_action_mask(), dtype=bool)
        focal = state.current_agv
        agv = state.agv_manager.agv_index[focal]
        action = fixed_threshold_20_to_max(obs, env)

        contexts.append(context)
        masks.append(mask)
        agv_feats_all.append(agv_feats)
        cs_feats_all.append(cs_feats)
        steps.append(n)
        times.append(float(state.time))
        focal_ids.append(focal)
        actual_actions.append(action)
        batteries.append(float(agv.battery))
        # Cumulative flow-time area up to this decision point (before its
        # step); branch replays are validated against this trajectory.
        flow_trajectory.append(float(state.trackers.flow_time_area))

        obs, r, done, _, _ = env.step(action)
        n += 1
        if max_decisions is not None and n >= max_decisions:
            break

    st = env.core_env.state.trackers
    data = {
        "steps": np.asarray(steps, np.int64),
        "times": np.asarray(times, np.float64),
        "flow_trajectory": np.asarray(flow_trajectory, np.float64),
        "focal_ids": np.asarray(focal_ids, np.int64),
        "actual_actions": np.asarray(actual_actions, np.int64),
        "batteries": np.asarray(batteries, np.float64),
        "contexts": np.stack(contexts),
        "masks": np.stack(masks),
        "agv_feats": np.stack(agv_feats_all),
        "cs_feats": np.stack(cs_feats_all),
        "n_orders": np.int64(params.n_orders),
        "flow_time_area": np.float64(st.flow_time_area),
        "average_service_time": np.float64(st.average_service_time),
        "wall_s": np.float64(time.time() - t0),
        "thresholds": np.asarray(params.charging_thresholds, np.float64),
        "partition": np.int64(partition),
        "seed": np.int64(SEED),
        "n_decisions": np.int64(n),
    }
    out_path = osp.join(out_dir, f"wepa_pt{partition}_decisions.npz")
    np.savez_compressed(out_path, **data)
    print(f"recorded n={n} decisions -> {out_path} "
          f"wall={time.time() - t0:.1f}s flow={st.flow_time_area:.1f} "
          f"avg_st={st.average_service_time:.1f}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=int, default=3)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--max-decisions", type=int, default=None)
    args = parser.parse_args()
    record_decisions(args.partition, args.out_dir, args.max_decisions)

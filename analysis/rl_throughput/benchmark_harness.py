"""Stage 2-4 benchmark harness for the puffer-python-runtime study.

Replicates the RL environment construction from
``experiments/rl/trainer.py::get_env`` (strategy config 9, FeatureConverterCharging,
reward_setting 8, charging thresholds [0,30,40,50,60,70,80,90,100]) and drives
deterministic valid actions through ``env.step``. Measures end-to-end wall time over
a decision window and optionally collects per-step fingerprints for
semantic-equivalence checks between baseline and candidate variants.

The measured unit is one ``env.step`` at a ``charging_check`` decision (the only
decision point the RL agent controls in config 9). BLAS/OpenMP thread pools are
pinned to 1 before numpy is imported; run each block in a fresh process.

Run from the repository root, e.g.:
  uv run python analysis/rl_throughput/benchmark_harness.py \
      --workload crossstacks_bm --warmup 1000 --measured 5000 --tag smoke
"""
import argparse
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters, SlapLogger
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import (
    ClosestOpenLocation, BatchFIFO, ConstantTimeGreedyPolicy)
from slapstack_controls.charging_policies import FixedChargePolicy

FEATURE_LIST = [
    "n_depleted_agvs", "n_free_agv", "n_working_agvs", "avg_battery_working",
    "queue_len_charging_station", "utilization", "global_fill_level",
    "curr_agv_battery", "dist_to_cs", "queue_len_retrieval_orders",
    "queue_len_delivery_orders", "hour_sin", "hour_cos", "day_of_week",
    "free_cs_available", "avg_entropy",
]
CHARGING_THRESHOLDS = [0, 30, 40, 50, 60, 70, 80, 90, 100]

WORKLOADS = {
    "crossstacks_bm": {
        "partition": 0,
        "sim": dict(
            use_case="crossstacks_bm",
            use_case_n_partitions=2,
            use_case_partition_to_use=0,
            partition_by_week=True,
            partition_by_day=False,
            n_agvs=7,
            n_cs=4,
            generate_orders=False,
            verbose=False,
            resetting=True,
            initial_pallets_storage_strategy="ClosestOpenLocation",
            pure_lanes=False,
            agv_speed=1.2,
            unit_distance=1.1,
            pallet_shift_penalty_factor=90,
            compute_feature_trackers=True,
            n_levels=1,
            charge_during_breaks=False,
            battery_capacity=100,
            interrupt_charging_mode=False,
            door_to_door=True,
            material_handling_time=45,
        ),
    },
    "wepastacks_bm": {
        "partition": 1,
        "sim": dict(
            use_case="wepastacks_bm",
            use_case_n_partitions=14,
            use_case_partition_to_use=0,
            partition_by_week=True,
            partition_by_day=False,
            n_agvs=40,
            n_cs=3,
            generate_orders=False,
            verbose=False,
            resetting=False,
            initial_pallets_storage_strategy="ConstantTimeGreedyPolicy",
            pure_lanes=True,
            agv_speed=2.0,
            unit_distance=1.4,
            pallet_shift_penalty_factor=20,
            compute_feature_trackers=True,
            n_levels=3,
            charge_during_breaks=False,
            battery_capacity=52,
            interrupt_charging_mode=False,
            door_to_door=False,
            material_handling_time=15,
        ),
    },
}


class NullLogger(SlapLogger):
    """No-op logger; per-event behavior matches ExperimentLogger(enabled=False)."""

    def __init__(self, dirpath="."):
        super().__init__(dirpath)

    def log_state(self):
        pass


def _storage_strategy(name):
    if name == "ClosestOpenLocation":
        return ClosestOpenLocation()
    return ConstantTimeGreedyPolicy()


def build_env(workload, seeds):
    spec = WORKLOADS[workload]
    sim = dict(spec["sim"])
    sim["initial_pallets_storage_strategy"] = _storage_strategy(
        sim["initial_pallets_storage_strategy"])
    params = SimulationParameters(**sim, charging_thresholds=list(CHARGING_THRESHOLDS))
    return SlapEnv(
        params,
        seeds,
        [spec["partition"]],
        logger=NullLogger(),
        state_converter=FeatureConverterCharging(
            list(FEATURE_LIST), reward_setting=8, decision_mode="charging_check"),
        action_converters=[
            BatchFIFO(),
            ClosestOpenLocation(very_greedy=False),
            FixedChargePolicy(100),
        ],
    )


def default_action(env):
    """Deterministic valid action at charging_check using the action mask.

    Keep working (action 0) unless the mask forbids it (current AGV battery at or
    below 20), in which case charge to the highest allowed threshold (index 8).
    """
    mask = env.valid_action_mask()
    if mask[0]:
        return 0
    valid = np.nonzero(mask)[0]
    if valid.size == 0:
        return 0
    return int(valid[-1])


def _read_counters(env):
    s = env.core_env.state
    return s.time, s.n_steps, s.n_silent_steps


def _episode_route_checksum(env):
    import hashlib
    rm = env.core_env.state.agv_manager.router
    data = rm.distance_matrix.tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def _fingerprint(env, action, obs, reward, done, route_cs):
    s = env.core_env.state
    am = s.agv_manager
    agv_id = s.current_agv
    battery = am.agv_index[agv_id].battery if agv_id is not None else None
    return {
        "decision_mode": env.core_env.decision_mode,
        "action": int(action),
        "obs": [float(x) for x in obs],
        "mask": [bool(x) for x in env.valid_action_mask()],
        "reward": float(reward),
        "done": bool(done),
        "sim_time": float(s.time),
        "n_steps": int(s.n_steps),
        "n_silent_steps": int(s.n_silent_steps),
        "n_queued_delivery": int(s.trackers.n_queued_delivery_orders),
        "n_queued_retrieval": int(s.trackers.n_queued_retrieval_orders),
        "n_active_orders": int(s.trackers.n_active_orders),
        "n_finished": int(len(s.trackers.finished_orders)),
        "current_agv": agv_id,
        "agv_battery": battery,
        "total_distance_traveled": float(
            s.trackers.travel_event_statistics.total_distance_traveled),
        "avg_battery": float(np.mean([a.battery for a in am.agv_index.values()])),
        "route_checksum": route_cs,
    }


def drive(env, n_decisions, action_fn, collect=False):
    """Drive ``n_decisions`` env.step calls across episode boundaries.

    Returns (summary dict, fingerprints list or None). Wall time covers resets,
    the action rule, and per-step counters — identical overhead in every variant.
    """
    t0 = time.perf_counter()
    n_episodes = 0
    total_events = 0
    total_sim_time = 0.0
    fingerprints = [] if collect else None
    route_cs = None

    env.reset()
    done = False
    sim_time_prev, n_steps_prev, n_sil_prev = _read_counters(env)

    for _ in range(n_decisions):
        if done:
            env.reset()
            done = False
            n_episodes += 1
            sim_time_prev, n_steps_prev, n_sil_prev = _read_counters(env)
        if collect and route_cs is None:
            route_cs = _episode_route_checksum(env)
        action = action_fn(env)
        obs, reward, terminated, truncated, info = env.step(action)
        sim_time_1, n_steps_1, n_sil_1 = _read_counters(env)
        total_events += (n_steps_1 - n_steps_prev) + (n_sil_1 - n_sil_prev)
        total_sim_time += sim_time_1 - sim_time_prev
        sim_time_prev, n_steps_prev, n_sil_prev = sim_time_1, n_steps_1, n_sil_1
        done = bool(terminated or truncated)
        if collect:
            fingerprints.append(
                _fingerprint(env, action, obs, reward, done, route_cs))

    wall = time.perf_counter() - t0
    summary = {
        "n_decisions": n_decisions,
        "n_episodes": n_episodes,
        "total_events": total_events,
        "events_per_decision": total_events / n_decisions if n_decisions else None,
        "total_sim_time": total_sim_time,
        "wall_seconds": wall,
        "decisions_per_second": n_decisions / wall if wall > 0 else None,
    }
    return summary, fingerprints


def _git_rev():
    try:
        return subprocess.run(
            ["git", "-C", _REPO_ROOT, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _load_variant(name):
    import variants
    return variants.apply_variant(name)


def _compare_fingerprints(other_path, this_path):
    def _rows(path):
        with open(path) as fh:
            return [json.loads(line) for line in fh if line.strip()]

    other = _rows(other_path)
    this = _rows(this_path)
    if len(other) != len(this):
        print(f"MISMATCH: length {len(other)} (baseline) vs {len(this)} (candidate)")
        return 1
    mismatches = 0
    for i, (a, b) in enumerate(zip(other, this)):
        if a != b:
            mismatches += 1
            if mismatches <= 5:
                keys = sorted(set(a) | set(b))
                diffs = [k for k in keys if a.get(k) != b.get(k)]
                print(f"first mismatch at index {i}: {diffs}")
    if mismatches:
        print(f"MISMATCH: {mismatches}/{len(this)} fingerprints differ")
        return 1
    print(f"MATCH: all {len(this)} fingerprints identical")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workload", choices=sorted(WORKLOADS), required=True)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--measured", type=int, default=1000)
    ap.add_argument("--seeds", default=",".join(str(56513 + i) for i in range(32)))
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default=".benchmark-results/puffer-python-runtime")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--variant", default="baseline",
                    help="candidate implementation variant (variants.py)")
    ap.add_argument("--compare", metavar="OTHER_JSONL",
                    help="compare this run's fingerprints against OTHER_JSONL "
                         "(baseline fingerprint file) and exit with a report")
    args = ap.parse_args()

    variant = _load_variant(args.variant)

    seeds = [int(s) for s in args.seeds.split(",")]
    env = build_env(args.workload, seeds)

    if args.warmup > 0:
        drive(env, args.warmup, default_action, collect=False)

    summary, fingerprints = drive(env, args.measured, default_action,
                                  collect=args.verify)

    result = {
        "tag": args.tag,
        "workload": args.workload,
        "variant": args.variant,
        "variant_note": variant,
        "git": _git_rev(),
        "threads": 1,
        "warmup_decisions": args.warmup,
        "measured": summary,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    fp_path = os.path.join(args.out_dir, f"fingerprints_{args.tag}.jsonl")
    with open(os.path.join(args.out_dir, f"result_{args.tag}.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    if fingerprints is not None:
        with open(fp_path, "w") as fh:
            for fp in fingerprints:
                fh.write(json.dumps(fp) + "\n")
    if args.compare:
        print(f"comparing {args.compare} (baseline) vs {fp_path} (candidate)")
        sys.exit(_compare_fingerprints(args.compare, fp_path))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

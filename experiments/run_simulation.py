"""Canonical sequential simulation runner (Stage 3).

Runs one deterministic battery-management simulation episode with fixed
heuristics (no RL model, no WandB, no multiprocessing) and prints a structured
summary as JSON.

Example:
    python experiments/run_simulation.py --use-case minislap --seed 56513 \
        --charging-strategy low_th --max-decisions 50

The runner uses strategy configuration 4 (fixed storage + fixed retrieval +
fixed go-charging, with the charging-duration decision handled here by the
selected charging policy). Delivery/retrieval/charging_check are autoplayed by
the environment; only the charging-duration decision is surfaced and answered
by this runner.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

# Make the repository root importable when this script is run directly
# (e.g. `python experiments/run_simulation.py`), so that `slapstack`,
# `slapstack_controls` resolve from the installed package and `experiments.*`
# resolves from the source tree.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SlapLogger, SimulationParameters
from slapstack_controls.charging_policies import (
    CombinedChargingPolicy,
    FixedChargePolicy,
    HighLow,
    LowTHChargePolicy,
    Opportunistic,
    RandomChargePolicy,
)
from slapstack_controls.storage_policies import (
    BatchFIFO,
    ClosestOpenLocation,
    ConstantTimeGreedyPolicy,
)


class _NullLogger(SlapLogger):
    """A SlapLogger that performs no IO, for headless runs."""

    def __init__(self):
        super().__init__("")

    def log_state(self):
        pass

    def write_logs(self):
        pass

    def get_log(self):
        return None

    def set_logfile_name(self, name):
        pass


@dataclass
class RunSummary:
    status: str = "running"
    failure_reason: Optional[str] = None
    simulated_time: float = 0.0
    processed_orders: int = 0
    total_orders: int = 0
    decisions: dict = field(default_factory=dict)
    n_steps: int = 0
    n_silent_steps: int = 0
    charging_events: int = 0
    min_battery: Optional[float] = None
    max_battery: Optional[float] = None
    remaining_events: int = 0
    kpis: dict = field(default_factory=dict)
    wall_time_seconds: float = 0.0


def _build_charging_strategies(name: str, lower_th: float, upper_th: float,
                               charging_thresholds, seed: int):
    """Return (go_charging_strategy, charging_strategy) for a named policy.

    go_charging_strategy answers the 'should the AGV go charge?' decision
    (autoplayed in config 4); charging_strategy answers the 'how long to
    charge?' decision (surfaced to this runner in config 4).
    """
    if name == "low_th":
        return LowTHChargePolicy(lower_th), FixedChargePolicy(upper_th)
    if name == "fixed":
        return LowTHChargePolicy(lower_th), FixedChargePolicy(upper_th)
    if name == "combined":
        return CombinedChargingPolicy(lower_th, upper_th), FixedChargePolicy(upper_th)
    if name == "opportunistic":
        return Opportunistic(lower_th, upper_th), FixedChargePolicy(upper_th)
    if name == "highlow":
        return HighLow(lower_th, upper_th), FixedChargePolicy(upper_th)
    if name == "random":
        return LowTHChargePolicy(lower_th), RandomChargePolicy(
            charging_thresholds or [40, 60, 80], seed)
    raise ValueError(f"unknown charging strategy: {name}")


def build_params(args) -> SimulationParameters:
    return SimulationParameters(
        use_case=args.use_case,
        use_case_n_partitions=args.n_partitions,
        use_case_partition_to_use=args.partition,
        partition_by_week=args.partition_by_week,
        partition_by_day=args.partition_by_day,
        n_agvs=args.n_agvs,
        n_cs=args.n_cs,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True,
        n_levels=args.n_levels,
        agv_speed=2,
        unit_distance=1.4,
        pallet_shift_penalty_factor=20,
        compute_feature_trackers=True,
        charging_thresholds=args.charging_thresholds,
        battery_capacity=args.battery_capacity,
        charge_during_breaks=args.charge_during_breaks,
        interrupt_charging_mode=args.interrupt_charging_mode,
    )


def run_simulation(args) -> RunSummary:
    start = time.time()
    params = build_params(args)
    go_charging_strategy, charging_strategy = _build_charging_strategies(
        args.charging_strategy, args.lower_threshold, args.upper_threshold,
        args.charging_thresholds, args.seed)
    storage_strategy = ClosestOpenLocation(very_greedy=False)
    retrieval_strategy = BatchFIFO()

    env = SlapEnv(
        params,
        seeds=[args.seed],
        logger=_NullLogger(),
        action_converters=[
            retrieval_strategy,
            storage_strategy,
            go_charging_strategy,
            charging_strategy,
        ],
    )

    summary = RunSummary(
        total_orders=env.core_env.orders.n_orders,
        decisions={"delivery": 0, "retrieval": 0,
                   "charging_check": 0, "charging": 0},
    )
    min_b, max_b = None, None

    def _track_battery():
        nonlocal min_b, max_b
        for agv in env.core_env.state.agv_manager.agv_index.values():
            b = float(agv.battery)
            if min_b is None or b < min_b:
                min_b = b
            if max_b is None or b > max_b:
                max_b = b

    env.reset()
    _track_battery()

    trace = args.trace
    n_decisions = 0
    done = False
    while not done:
        mode = env.core_env.decision_mode
        prev = env.core_env.previous_event
        if mode == "charging":
            agv_id = getattr(prev, "agv_id", None)
            action = charging_strategy.get_action(env.core_env.state, agv_id=agv_id)
        elif mode == "charging_check":
            agv = getattr(prev, "agv", None)
            agv_id = agv.id if agv is not None else None
            action = go_charging_strategy.get_action(env.core_env.state, agv_id=agv_id)
        elif mode == "delivery":
            action = storage_strategy.get_action(env.core_env.state)
        elif mode == "retrieval":
            action = retrieval_strategy.get_action(env.core_env.state)
        else:
            raise RuntimeError(f"unknown decision_mode: {mode}")

        summary.decisions[mode] = summary.decisions.get(mode, 0) + 1
        n_decisions += 1
        if trace:
            am = env.core_env.state.agv_manager
            bats = [round(float(a.battery), 1) for a in am.agv_index.values()]
            print(f"[{n_decisions:4d}] mode={mode:14s} t={env.core_env.state.time:10.1f} "
                  f"bat={bats} done={done}", file=sys.stderr)
        _, _, done, _, _ = env.step(action)
        _track_battery()
        if args.max_decisions and n_decisions >= args.max_decisions:
            break

    state = env.core_env.state
    ev = env.core_env.events
    am = state.agv_manager
    tes = state.trackers.travel_event_statistics
    summary.simulated_time = float(state.time)
    summary.processed_orders = len(state.trackers.finished_orders)
    summary.n_steps = state.n_steps
    summary.n_silent_steps = state.n_silent_steps
    summary.charging_events = am.get_n_charging_events()
    summary.min_battery = min_b
    summary.max_battery = max_b
    summary.remaining_events = len(ev.running)
    summary.kpis = {
        "average_service_time": float(state.trackers.average_service_time),
        "n_queued_retrieval_orders": int(state.trackers.n_queued_retrieval_orders),
        "n_queued_delivery_orders": int(state.trackers.n_queued_delivery_orders),
        "fill_level": float(state.trackers.get_fill_level()),
        "n_pallet_shifts": int(state.trackers.number_of_pallet_shifts),
        "average_travel_distance": float(tes.average_travel_distance()),
        "average_travel_time": float(tes.average_travel_time()),
        "total_distance_traveled": float(tes.total_distance_traveled),
        "avg_battery": float(am.get_average_agv_battery()),
        "n_depleted_agvs": int(am.get_n_depleted_agvs()),
        "n_free_agvs": int(am.get_n_free_agvs()),
    }
    summary.wall_time_seconds = time.time() - start

    if done and ev.all_orders_complete():
        summary.status = "completed"
    elif args.max_decisions and n_decisions >= args.max_decisions and not done:
        summary.status = "max_decisions_reached"
    elif done:
        summary.status = "terminated_prematurely"
        summary.failure_reason = (
            "warehouse overfull / unservicable orders (see simulator WARNING)")
    else:
        summary.status = "running"
    return summary


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Run one deterministic battery-management simulation episode.")
    p.add_argument("--use-case", default="minislap",
                   choices=["minislap", "wepastacks", "wepastacks_bm",
                            "crossstacks", "crossstacks_bm"])
    p.add_argument("--n-partitions", type=int, default=1)
    p.add_argument("--partition", type=int, default=0)
    p.add_argument("--partition-by-week", action="store_true")
    p.add_argument("--partition-by-day", action="store_true")
    p.add_argument("--n-agvs", type=int, default=3)
    p.add_argument("--n-cs", type=int, default=0)
    p.add_argument("--n-levels", type=int, default=3)
    p.add_argument("--seed", type=int, default=56513)
    p.add_argument("--max-decisions", type=int, default=0,
                   help="0 = run to completion; else stop after N agent decisions")
    p.add_argument("--charging-strategy", default="low_th",
                   choices=["low_th", "fixed", "combined", "opportunistic",
                            "highlow", "random"])
    p.add_argument("--lower-threshold", type=float, default=20.0)
    p.add_argument("--upper-threshold", type=float, default=100.0)
    p.add_argument("--charging-thresholds", type=float, nargs="*",
                   default=None, help="e.g. 40 50 60 70 80 (for random strategy)")
    p.add_argument("--battery-capacity", type=float, default=10.0)
    p.add_argument("--charge-during-breaks", action="store_true")
    p.add_argument("--interrupt-charging-mode", action="store_true")
    p.add_argument("--trace", action="store_true",
                   help="print per-decision trace to stderr")
    p.add_argument("--output", default=None,
                   help="write JSON summary to this path (default: stdout)")
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.charging_thresholds is None:
        args.charging_thresholds = [40, 50, 60, 70, 80]
    summary = run_simulation(args)
    payload = asdict(summary)
    text = json.dumps(payload, indent=2, default=str)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text)
    else:
        print(text)
    return 0 if summary.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())

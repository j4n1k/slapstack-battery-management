"""Controlled partition experiments using experiment_commons.run_episode.

This uses the SAME heuristic (LowTHChargePolicy(20) + FixedChargePolicy(100))
that produced 2097s on crossstacks, ensuring fair comparison.
"""
import sys
import os
import time
import json
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.slap_comparison.experiment_commons import (
    run_episode, ExperimentLogger, LoopControl, count_charging_stations
)
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.storage_policies import ClosestOpenLocation
from slapstack_controls.charging_policies import FixedChargePolicy, LowTHChargePolicy


SEED = 56513


def make_params(use_case='crossstacks_bm', n_partitions=1, partition_to_use=0,
                partition_by_week=True, partition_by_day=False,
                n_agvs=7, n_cs=4, battery_capacity=100,
                generate_orders=False):
    return SimulationParameters(
        use_case=use_case,
        use_case_n_partitions=n_partitions,
        use_case_partition_to_use=partition_to_use,
        partition_by_week=partition_by_week,
        partition_by_day=partition_by_day,
        n_agvs=n_agvs,
        n_cs=n_cs,
        generate_orders=generate_orders,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False,
        agv_speed=1.2,
        unit_distance=1.1,
        pallet_shift_penalty_factor=90,
        material_handling_time=45,
        compute_feature_trackers=True,
        n_levels=1,
        battery_capacity=battery_capacity,
        charging_thresholds=[40, 50, 60, 70, 80],
        charge_during_breaks=False,
        interrupt_charging_mode=False,
        door_to_door=True,
        agv_forks=1,
    )


def run_experiment(label, use_case, n_partitions, partition_to_use,
                   partition_by_week, n_agvs=7, n_cs=4, battery_capacity=100,
                   disable_battery=False):
    print(f"\n{'='*90}")
    print(f"EXPERIMENT: {label}")
    print(f"{'='*90}")

    if disable_battery:
        battery_capacity = 9999
        charging_thresholds_param = [0]
    else:
        battery_capacity = battery_capacity
        charging_thresholds_param = [40, 50, 60, 70, 80]

    params = SimulationParameters(
        use_case=use_case,
        use_case_n_partitions=n_partitions,
        use_case_partition_to_use=partition_to_use,
        partition_by_week=partition_by_week,
        partition_by_day=False,
        n_agvs=n_agvs,
        n_cs=n_cs,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False,
        agv_speed=1.2,
        unit_distance=1.1,
        pallet_shift_penalty_factor=90,
        material_handling_time=45,
        compute_feature_trackers=True,
        n_levels=1,
        battery_capacity=battery_capacity,
        charging_thresholds=charging_thresholds_param,
        charge_during_breaks=False,
        interrupt_charging_mode=False,
        door_to_door=True,
        agv_forks=1,
    )

    # Report partition info before running
    order_list = params.order_list
    n_orders = len(order_list)
    if n_orders > 0:
        first_arrival = order_list[0][2]
        last_arrival = order_list[-1][2]
    else:
        first_arrival = last_arrival = 0

    # Count CS in layout
    layout = params.layout
    n_cs_layout = len(np.argwhere(layout == -6))
    n_cs_cfg = n_cs

    print(f"  use_case             = {use_case}")
    print(f"  n_partitions         = {n_partitions}")
    print(f"  partition_to_use     = {partition_to_use}")
    print(f"  partition_by_week    = {partition_by_week}")
    print(f"  n_agvs               = {n_agvs}")
    print(f"  n_cs (cfg)           = {n_cs_cfg}")
    print(f"  n_cs (layout -6)     = {n_cs_layout}")
    print(f"  order_count          = {n_orders}")
    print(f"  first_arrival        = {first_arrival} s ({first_arrival/3600:.2f} h)")
    print(f"  last_arrival         = {last_arrival} s ({last_arrival/3600:.2f} h)")
    print(f"  battery_capacity     = {battery_capacity}")
    print(f"  layout_shape         = {layout.shape}")

    start = time.time()
    run_episode(
        simulation_parameters=params,
        storage_strategy=ClosestOpenLocation(),
        charging_strategy=FixedChargePolicy(100),
        charging_check_strategy=LowTHChargePolicy(20) if not disable_battery else LowTHChargePolicy(0),
        print_freq=0,
        stop_condition=False,
        log_dir='./temp/'
    )
    elapsed = time.time() - start
    print(f"  wall_clock           = {elapsed:.1f} s")

    return {
        'label': label,
        'use_case': use_case,
        'n_partitions': n_partitions,
        'partition_to_use': partition_to_use,
        'n_orders': n_orders,
        'first_arrival': first_arrival,
        'last_arrival': last_arrival,
        'n_cs_cfg': n_cs_cfg,
        'n_cs_layout': n_cs_layout,
        'wall_clock': elapsed,
    }


def main():
    results = []

    # --- Reference baselines on crossstacks (no _bm) ---
    # E1: crossstacks, 8 AGVs, no battery (paper baseline)
    r = run_experiment(
        "E1: crossstacks, 8 AGV, no battery (paper baseline)",
        use_case='crossstacks', n_partitions=1, partition_to_use=0,
        partition_by_week=False, n_agvs=8, disable_battery=True
    )
    results.append(r)

    # E2: crossstacks, 7 AGVs, no battery
    r = run_experiment(
        "E2: crossstacks, 7 AGV, no battery",
        use_case='crossstacks', n_partitions=1, partition_to_use=0,
        partition_by_week=False, n_agvs=7, disable_battery=True
    )
    results.append(r)

    # E3: crossstacks, 7 AGVs, battery=100, heuristic
    r = run_experiment(
        "E3: crossstacks, 7 AGV, battery=100, heuristic",
        use_case='crossstacks', n_partitions=1, partition_to_use=0,
        partition_by_week=False, n_agvs=7, battery_capacity=100
    )
    results.append(r)

    # E4: crossstacks, 7 AGVs, battery=52, heuristic (paper battery cap)
    r = run_experiment(
        "E4: crossstacks, 7 AGV, battery=52, heuristic",
        use_case='crossstacks', n_partitions=1, partition_to_use=0,
        partition_by_week=False, n_agvs=7, battery_capacity=52
    )
    results.append(r)

    # --- crossstacks_bm experiments ---
    # A: Full unpartitioned crossstacks_bm
    r = run_experiment(
        "A: crossstacks_bm full, 7 AGV, battery=100, heuristic",
        use_case='crossstacks_bm', n_partitions=1, partition_to_use=0,
        partition_by_week=False, n_agvs=7, battery_capacity=100
    )
    results.append(r)

    # A2: Full unpartitioned crossstacks_bm, no battery
    r = run_experiment(
        "A2: crossstacks_bm full, 7 AGV, no battery",
        use_case='crossstacks_bm', n_partitions=1, partition_to_use=0,
        partition_by_week=False, n_agvs=7, disable_battery=True
    )
    results.append(r)

    # A3: Full unpartitioned crossstacks_bm, 8 AGVs, no battery
    r = run_experiment(
        "A3: crossstacks_bm full, 8 AGV, no battery",
        use_case='crossstacks_bm', n_partitions=1, partition_to_use=0,
        partition_by_week=False, n_agvs=8, disable_battery=True
    )
    results.append(r)

    # B: crossstacks_bm partition 0 (by_week = week 1)
    r = run_experiment(
        "B: crossstacks_bm pt=0 (by_week), 7 AGV, battery=100",
        use_case='crossstacks_bm', n_partitions=2, partition_to_use=0,
        partition_by_week=True, n_agvs=7, battery_capacity=100
    )
    results.append(r)

    # C: crossstacks_bm partition 1 (by_week = week 2)
    r = run_experiment(
        "C: crossstacks_bm pt=1 (by_week), 7 AGV, battery=100",
        use_case='crossstacks_bm', n_partitions=2, partition_to_use=1,
        partition_by_week=True, n_agvs=7, battery_capacity=100
    )
    results.append(r)

    # D: crossstacks_bm partition 0 (equal-count, NOT by_week)
    r = run_experiment(
        "D: crossstacks_bm pt=0 (equal-count), 7 AGV, battery=100",
        use_case='crossstacks_bm', n_partitions=2, partition_to_use=0,
        partition_by_week=False, n_agvs=7, battery_capacity=100
    )
    results.append(r)

    print("\n\nDone. See Avg ST values above for each experiment.")


if __name__ == "__main__":
    main()

"""Run 5 reference cases on crossstacks_bm and wepastacks_bm with corrected layouts.

Reports: loaded layout shape, CS count, completed orders, avg service time, terminal status.
"""
import sys
import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.slap_comparison.experiment_commons import run_episode
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.charging_policies import FixedChargePolicy, LowTHChargePolicy
from slapstack_controls.storage_policies import ClosestOpenLocation
import numpy as np


def run_ref(label, use_case, n_agvs, n_partitions=1, partition_to_use=0,
            partition_by_week=False, disable_battery=False, battery_capacity=100):
    print(f"\n>>> {label}")
    bc = 9999 if disable_battery else battery_capacity
    ct = [0] if disable_battery else [40, 50, 60, 70, 80]
    params = SimulationParameters(
        use_case=use_case, use_case_n_partitions=n_partitions,
        use_case_partition_to_use=partition_to_use,
        partition_by_week=partition_by_week,
        n_agvs=n_agvs, n_cs=4 if 'crossstacks' in use_case else 3,
        generate_orders=False, verbose=False, resetting=False,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False, agv_speed=1.2, unit_distance=1.1,
        pallet_shift_penalty_factor=90, material_handling_time=45,
        compute_feature_trackers=True, n_levels=1,
        battery_capacity=bc, charging_thresholds=ct,
        door_to_door=True, agv_forks=1,
        charge_during_breaks=False, interrupt_charging_mode=False,
    )
    layout = params.layout
    n_cs_layout = len(np.argwhere(layout == -6))
    n_orders = len(params.order_list)
    print(f"  layout_shape={layout.shape}  n_cs={n_cs_layout}  n_orders={n_orders}")
    run_episode(
        simulation_parameters=params,
        storage_strategy=ClosestOpenLocation(),
        charging_strategy=FixedChargePolicy(100),
        charging_check_strategy=LowTHChargePolicy(20) if not disable_battery else LowTHChargePolicy(0),
        print_freq=0, stop_condition=False, log_dir='./temp/')


def main():
    print("=" * 80)
    print("CROSSSTACKS_BM REFERENCE CASES (corrected layout)")
    print("=" * 80)

    run_ref("8 AMRs, battery disabled", 'crossstacks_bm', n_agvs=8, disable_battery=True)
    run_ref("7 AMRs, battery disabled", 'crossstacks_bm', n_agvs=7, disable_battery=True)
    run_ref("7 AMRs, heuristic charging", 'crossstacks_bm', n_agvs=7, battery_capacity=100)
    run_ref("Partition 0, heuristic charging", 'crossstacks_bm', n_agvs=7,
            n_partitions=2, partition_to_use=0, partition_by_week=True)
    run_ref("Partition 1, heuristic charging", 'crossstacks_bm', n_agvs=7,
            n_partitions=2, partition_to_use=1, partition_by_week=True)

    print("\n" + "=" * 80)
    print("WEPASTACKS_BM REFERENCE CASES (corrected layout)")
    print("=" * 80)

    run_ref("40 AMRs, battery disabled", 'wepastacks_bm', n_agvs=40, disable_battery=True)
    run_ref("40 AMRs, heuristic charging", 'wepastacks_bm', n_agvs=40, battery_capacity=100)


if __name__ == "__main__":
    main()

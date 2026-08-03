"""Controlled partition experiments for CrossStacks service-time diagnosis.

Tests 4 configurations on crossstacks_bm with identical AGVs, CS, storage,
charging heuristic and seed. Reports per-episode metrics.
"""
import sys
import os
import time
import json
import numpy as np
from collections import defaultdict

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy, LowTHChargePolicy


SEED = 56513
N_AGVS = 7
N_CS = 4
BATTERY_CAPACITY = 100
CHARGING_THRESHOLDS = [0, 30, 40, 50, 60, 70, 80, 90, 100]


def make_params(use_case='crossstacks_bm', n_partitions=1, partition_to_use=0,
                partition_by_week=True, partition_by_day=False,
                generate_orders=False):
    return SimulationParameters(
        use_case=use_case,
        use_case_n_partitions=n_partitions,
        use_case_partition_to_use=partition_to_use,
        partition_by_week=partition_by_week,
        partition_by_day=partition_by_day,
        n_agvs=N_AGVS,
        n_cs=N_CS,
        generate_orders=generate_orders,
        verbose=False,
        resetting=True,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False,
        agv_speed=1.2,
        unit_distance=1.1,
        pallet_shift_penalty_factor=90,
        material_handling_time=45,
        compute_feature_trackers=True,
        n_levels=1,
        battery_capacity=BATTERY_CAPACITY,
        charging_thresholds=CHARGING_THRESHOLDS,
        charge_during_breaks=False,
        interrupt_charging_mode=False,
        door_to_door=True,
        agv_forks=1,
    )


def run_heuristic_episode(params, partition=None, seed=SEED, label=""):
    """Run one episode with FixedChargePolicy(100) + LowTHChargePolicy(20)
    heuristic and collect detailed metrics."""
    print(f"\n{'='*90}")
    print(f"EXPERIMENT: {label}")
    print(f"{'='*90}")

    env = SlapEnv(
        params,
        seeds=[seed],
        partitions=[partition] if partition is not None else [None],
        logger='',
        action_converters=[
            BatchFIFO(),
            ClosestOpenLocation(very_greedy=False),
            FixedChargePolicy(100),
        ],
    )

    state = env.core_env.state
    am = state.agv_manager

    # Report partition info
    order_list = env.core_env.inpt.params.order_list
    n_orders = len(order_list)
    if n_orders > 0:
        first_arrival = order_list[0][2]
        last_arrival = order_list[-1][2]
    else:
        first_arrival = last_arrival = 0

    selected_partition = partition if partition is not None else "none (full)"
    print(f"  selected_partition = {selected_partition}")
    print(f"  order_count        = {n_orders}")
    print(f"  first_arrival      = {first_arrival} s ({first_arrival/3600:.2f} h)")
    print(f"  last_arrival       = {last_arrival} s ({last_arrival/3600:.2f} h)")

    # Count CS in initialized state
    n_cs_layout = len(np.argwhere(state.params.layout == -6))
    n_cs_registered = am.n_charging_stations
    n_cs_cfg = N_CS
    print(f"  n_cs (cfg)          = {n_cs_cfg}")
    print(f"  n_cs (layout -6)    = {n_cs_layout}")
    print(f"  n_cs (registered)   = {n_cs_registered}")
    cs_coords = list(am.charging_stations)
    print(f"  cs_coords           = {cs_coords}")

    # Track service times per order
    service_times = []
    max_delivery_queue = 0
    max_retrieval_queue = 0
    n_decisions = 0
    start_time = time.time()

    obs, _ = env.reset()
    done = False
    step_count = 0

    while not done:
        # Heuristic action: action 0 = don't charge (threshold 0)
        # But we use FixedChargePolicy which charges to 100% when battery < threshold
        # The LowTHChargePolicy(20) decides WHEN to go charge
        # In config 9, the action is a threshold index
        # Use action 0 (threshold=0, meaning don't charge) for "never charge"
        # For heuristic, use action that matches LowTHChargePolicy(20)
        action = 0  # FixedChargePolicy handles it
        obs, reward, done, info, _ = env.step(action)
        n_decisions += 1
        step_count += 1

        s = env.core_env.state
        dq = len(s.delivery_orders) if hasattr(s, 'delivery_orders') else 0
        rq = len(s.retrieval_orders) if hasattr(s, 'retrieval_orders') else 0
        if hasattr(s.trackers, 'n_queued_delivery_orders'):
            dq = s.trackers.n_queued_delivery_orders
        if hasattr(s.trackers, 'n_queued_retrieval_orders'):
            rq = s.trackers.n_queued_retrieval_orders
        max_delivery_queue = max(max_delivery_queue, dq)
        max_retrieval_queue = max(max_retrieval_queue, rq)

    elapsed = time.time() - start_time
    s = env.core_env.state
    st_tracker = s.trackers

    avg_st = st_tracker.average_service_time
    completed = st_tracker.n_completed_orders if hasattr(st_tracker, 'n_completed_orders') else "N/A"

    # Get individual service times if available
    if hasattr(st_tracker, 'service_times') and st_tracker.service_times:
        st_list = list(st_tracker.service_times)
        median_st = float(np.median(st_list))
        p90_st = float(np.percentile(st_list, 90))
    else:
        median_st = "N/A"
        p90_st = "N/A"

    print(f"\n  RESULTS:")
    print(f"    simulated_duration    = {s.time} s ({s.time/3600:.2f} h)")
    print(f"    completed_orders      = {completed}")
    print(f"    avg_service_time      = {avg_st:.2f} s ({avg_st/60:.1f} min)")
    print(f"    median_service_time   = {median_st} s")
    print(f"    p90_service_time      = {p90_st} s")
    print(f"    max_delivery_queue    = {max_delivery_queue}")
    print(f"    max_retrieval_queue   = {max_retrieval_queue}")
    print(f"    n_decisions           = {n_decisions}")
    print(f"    wall_clock_time       = {elapsed:.1f} s")
    print(f"    terminal_status       = {'COMPLETED' if done else 'INCOMPLETE'}")

    # Battery stats
    batteries = [agv.battery for agv in am.agv_index.values()]
    print(f"    final_batteries       = {[round(b, 1) for b in batteries]}")

    # env.core_env.logger.write_logs()  # disabled - MatrixLogger has no write_logs

    return {
        'label': label,
        'partition': selected_partition,
        'n_orders': n_orders,
        'first_arrival': first_arrival,
        'last_arrival': last_arrival,
        'sim_duration': s.time,
        'completed': completed,
        'avg_st': avg_st,
        'median_st': median_st,
        'p90_st': p90_st,
        'max_del_q': max_delivery_queue,
        'max_ret_q': max_retrieval_queue,
        'n_decisions': n_decisions,
        'n_cs_cfg': n_cs_cfg,
        'n_cs_layout': n_cs_layout,
        'n_cs_registered': n_cs_registered,
        'cs_coords': cs_coords,
    }


def main():
    results = []

    # Experiment A: Full unpartitioned order stream
    params_A = make_params(
        use_case='crossstacks_bm',
        n_partitions=1,
        partition_to_use=0,
        partition_by_week=False,
        generate_orders=False,
    )
    rA = run_heuristic_episode(params_A, partition=None,
                               label="A: Full unpartitioned crossstacks_bm (n_partitions=1)")
    results.append(rA)

    # Experiment B: Partition 0 only (with partition_by_week=True matching RL config)
    params_B = make_params(
        use_case='crossstacks_bm',
        n_partitions=2,
        partition_to_use=0,
        partition_by_week=True,
        generate_orders=False,
    )
    rB = run_heuristic_episode(params_B, partition=0,
                                label="B: Partition 0 only (by_week, week 1)")
    results.append(rB)

    # Experiment C: Partition 1 only (with partition_by_week=True matching RL config)
    params_C = make_params(
        use_case='crossstacks_bm',
        n_partitions=2,
        partition_to_use=1,
        partition_by_week=True,
        generate_orders=False,
    )
    rC = run_heuristic_episode(params_C, partition=1,
                                label="C: Partition 1 only (by_week, week 2)")
    results.append(rC)

    # Experiment D: Exact RL config partition 0 (same as B but verified)
    params_D = make_params(
        use_case='crossstacks_bm',
        n_partitions=2,
        partition_to_use=0,
        partition_by_week=True,
        generate_orders=False,
    )
    rD = run_heuristic_episode(params_D, partition=0,
                                label="D: Exact RL config (pt=0, by_week=True)")
    results.append(rD)

    # Summary table
    print("\n\n" + "="*120)
    print("CONTROLLED EXPERIMENT RESULTS TABLE")
    print("="*120)
    header = (f"{'Label':<55} {'Pt':<5} {'Orders':<8} {'Duration_h':<12} "
              f"{'Avg_ST_s':<12} {'MaxDQ':<8} {'MaxRQ':<8} {'nCS':<5}")
    print(header)
    print("-"*120)
    for r in results:
        row = (f"{r['label']:<55} {str(r['partition']):<5} {r['n_orders']:<8} "
               f"{r['sim_duration']/3600:<12.2f} {r['avg_st']:<12.1f} "
               f"{r['max_del_q']:<8} {r['max_ret_q']:<8} {r['n_cs_registered']:<5}")
        print(row)
    print("="*120)


if __name__ == "__main__":
    main()

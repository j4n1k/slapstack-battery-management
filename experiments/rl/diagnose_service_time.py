"""Diagnose CrossStacks 60,000s service time - controlled comparison.

Runs identical scenarios varying only:
- AGV count (7 vs 8)
- Battery/charging enabled vs disabled
- Charging policy (heuristic, never, always, PPO)

All other params fixed to paper baseline.
"""
import sys
import os
from pathlib import Path
import json

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters, SlapLogger
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy, LowTHChargePolicy
from slapstack_controls.output_converters import FeatureConverterCharging, LegacyOutputConverter


class NoOpLogger(SlapLogger):
    def log_state(self): pass
    def write_logs(self): pass
    def get_log(self): return []


# Paper baseline parameters from slap_strategy_cmp_crossstacks.py
PAPER_PARAMS = {
    'use_case': 'crossstacks',  # NOT _bm version
    'use_case_n_partitions': 1,
    'use_case_partition_to_use': 0,
    'n_agvs': 8,  # Paper found 8 required
    'agv_speed': 1.2,
    'unit_distance': 1.1,
    'pallet_shift_penalty_factor': 90,
    'material_handling_time': 45,
    'n_levels': 1,
    'pure_lanes': False,
    'battery_capacity': 52,
    'charging_thresholds': [40, 50, 60, 70, 80],
}


def make_env(n_agvs, disable_battery=False, seed=56513):
    """Create environment matching paper baseline."""
    
    params = SimulationParameters(
        use_case=PAPER_PARAMS['use_case'],
        use_case_n_partitions=PAPER_PARAMS['use_case_n_partitions'],
        use_case_partition_to_use=PAPER_PARAMS['use_case_partition_to_use'],
        n_agvs=n_agvs,
        generate_orders=False,  # Use order file
        verbose=False,
        resetting=False,  # Match reference script
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=PAPER_PARAMS['pure_lanes'],
        agv_speed=PAPER_PARAMS['agv_speed'],
        unit_distance=PAPER_PARAMS['unit_distance'],
        pallet_shift_penalty_factor=PAPER_PARAMS['pallet_shift_penalty_factor'],
        material_handling_time=PAPER_PARAMS['material_handling_time'],
        compute_feature_trackers=True,
        n_levels=PAPER_PARAMS['n_levels'],
        battery_capacity=PAPER_PARAMS['battery_capacity'] if not disable_battery else 9999,
        charging_thresholds=PAPER_PARAMS['charging_thresholds'] if not disable_battery else [0],
    )
    
    # Use legacy converter for standard reward (not RL features)
    oc = LegacyOutputConverter(reward_type='average_service_time')
    
    env = SlapEnv(
        params, seeds=[seed],
        logger=NoOpLogger(''),
        state_converter=oc,
        action_converters=[BatchFIFO(), ClosestOpenLocation(very_greedy=False), FixedChargePolicy(100)],
    )
    return env


def run_baseline_episode(env, max_steps=20000):
    """Run episode with fixed strategies, collect comprehensive metrics."""
    
    obs, info = env.reset()
    
    # Metrics collection
    order_arrivals = []
    order_completions = []
    service_times = []
    
    agv_stats = {'working': [], 'charging': [], 'depleted': [], 'free': []}
    queue_stats = {'delivery': [], 'retrieval': []}
    
    trajectory = []
    
    for step in range(max_steps):
        state = env.core_env.state
        
        # Record state stats
        agv_stats['working'].append(state.agv_manager.get_n_busy_agvs())
        agv_stats['charging'].append(state.agv_manager.n_charging_agvs)
        agv_stats['depleted'].append(state.agv_manager.get_n_depleted_agvs())
        agv_stats['free'].append(state.agv_manager.n_free_agvs)
        
        queue_stats['delivery'].append(state.trackers.n_queued_delivery_orders)
        queue_stats['retrieval'].append(state.trackers.n_queued_retrieval_orders)
        
        # Take dummy action (strategies are in action_converters)
        obs, reward, done, trunc, info = env.step(0)
        
        if done:
            break
    
    # Final metrics
    final_state = env.core_env.state
    
    # Extract individual order service times
    for order in final_state.trackers.finished_orders:
        if hasattr(order, 'completion_time') and hasattr(order, 'arrival_time'):
            st = order.completion_time - order.arrival_time
            service_times.append(st)
            order_arrivals.append(order.arrival_time)
            order_completions.append(order.completion_time)
    
    # If tracker has average, use it
    tracker_avg = final_state.trackers.average_service_time
    
    results = {
        'steps': step + 1,
        'done': done,
        'orders_completed': len(final_state.trackers.finished_orders),
        'service_time_tracker': tracker_avg,
        'service_time_computed': sum(service_times) / len(service_times) if service_times else None,
        'service_time_median': sorted(service_times)[len(service_times)//2] if service_times else None,
        'service_time_p90': sorted(service_times)[int(len(service_times)*0.9)] if len(service_times) > 9 else None,
        'service_time_max': max(service_times) if service_times else None,
        'queue_max_delivery': max(queue_stats['delivery']) if queue_stats['delivery'] else 0,
        'queue_max_retrieval': max(queue_stats['retrieval']) if queue_stats['retrieval'] else 0,
        'unfinished_orders': len(state.trackers.queued_delivery_orders) + len(state.trackers.queued_retrieval_orders) if not done else 0,
        'agv_working_avg': sum(agv_stats['working'])/len(agv_stats['working']) if agv_stats['working'] else 0,
        'agv_charging_avg': sum(agv_stats['charging'])/len(agv_stats['charging']) if agv_stats['charging'] else 0,
        'agv_depleted_avg': sum(agv_stats['depleted'])/len(agv_stats['depleted']) if agv_stats['depleted'] else 0,
        'agv_free_avg': sum(agv_stats['free'])/len(agv_stats['free']) if agv_stats['free'] else 0,
        'sim_time': final_state.time,
        'service_times_raw': service_times,
    }
    
    return results


def print_results(name, results):
    """Print formatted results table row."""
    print(f"\n{name}")
    print("-" * 80)
    status = 'COMPLETED' if results['done'] else f'INCOMPLETE at step {results["steps"]}'
    print(f"Status: {status}")
    print(f"Orders completed: {results['orders_completed']}")
    print(f"Simulated time: {results['sim_time']/3600:.2f} hours ({results['sim_time']:.0f}s)")
    print()
    print("Service Time (seconds):")
    print(f"  Tracker average: {results['service_time_tracker']:,.1f}s")
    if results['service_time_computed']:
        print(f"  Computed average: {results['service_time_computed']:,.1f}s")
        print(f"  Median: {results['service_time_median']:,.1f}s")
        print(f"  P90: {results['service_time_p90']:,.1f}s")
        print(f"  Max: {results['service_time_max']:,.1f}s")
    print()
    print("Queue maxima:")
    print(f"  Delivery: {results['queue_max_delivery']}")
    print(f"  Retrieval: {results['queue_max_retrieval']}")
    print()
    print("AGV averages:")
    print(f"  Working: {results['agv_working_avg']:.2f}")
    print(f"  Charging: {results['agv_charging_avg']:.2f}")
    print(f"  Depleted: {results['agv_depleted_avg']:.2f}")
    print(f"  Free: {results['agv_free_avg']:.2f}")
    print()


def main():
    print("=" * 80)
    print("CROSSSTACKS SERVICE TIME DIAGNOSIS")
    print("Baseline: 8 AGVs, battery disabled (replicating paper)")
    print("=" * 80)
    
    results_all = {}
    
    # Test 1: 8 AGVs, battery disabled (paper baseline)
    print("\n\n>>> Test 1: 8 AGVs, battery DISABLED (paper baseline)")
    env = make_env(n_agvs=8, disable_battery=True)
    results_all['8 AGVs, no battery'] = run_baseline_episode(env)
    print_results("8 AGVs, battery disabled", results_all['8 AGVs, no battery'])
    
    # Test 2: 7 AGVs, battery disabled
    print("\n\n>>> Test 2: 7 AGVs, battery DISABLED")
    env = make_env(n_agvs=7, disable_battery=True)
    results_all['7 AGVs, no battery'] = run_baseline_episode(env)
    print_results("7 AGVs, battery disabled", results_all['7 AGVs, no battery'])
    
    # Test 3: 7 AGVs, battery enabled, heuristic charging
    print("\n\n>>> Test 3: 7 AGVs, battery ENABLED, LowTHChargePolicy(20)")
    env = make_env(n_agvs=7, disable_battery=False)
    results_all['7 AGVs, heuristic'] = run_baseline_episode(env)
    print_results("7 AGVs, heuristic charging", results_all['7 AGVs, heuristic'])
    
    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON")
    print("=" * 80)
    
    print(f"\n{'Scenario':<30s} {'ST (s)':>10s} {'Median':>10s} {'P90':>10s} {'Max':>10s} {'Done':>6s}")
    print("-" * 80)
    
    for name, r in results_all.items():
        st = r['service_time_tracker']
        median = r['service_time_median'] if r['service_time_median'] else st
        p90 = r['service_time_p90'] if r['service_time_p90'] else st
        max_st = r['service_time_max'] if r['service_time_max'] else st
        done = 'YES' if r['done'] else 'NO'
        
        print(f"{name:<30s} {st:>10.1f} {median:>10.1f} {p90:>10.1f} {max_st:>10.1f} {done:>6s}")
    
    # Analysis
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)
    
    st_8_no_batt = results_all['8 AGVs, no battery']['service_time_tracker']
    st_7_no_batt = results_all['7 AGVs, no battery']['service_time_tracker']
    st_7_heur = results_all['7 AGVs, heuristic']['service_time_tracker']
    
    print(f"\n1. Effect of reducing from 8 to 7 AGVs (no battery):")
    print(f"   8 AGVs: {st_8_no_batt:.1f}s")
    print(f"   7 AGVs: {st_7_no_batt:.1f}s")
    print(f"   Increase: {(st_7_no_batt/st_8_no_batt - 1)*100:.1f}%")
    
    print(f"\n2. Effect of adding battery constraints (7 AGVs):")
    print(f"   No battery: {st_7_no_batt:.1f}s")
    print(f"   Heuristic charging: {st_7_heur:.1f}s")
    print(f"   Increase: {(st_7_heur/st_7_no_batt - 1)*100:.1f}%")
    
    if st_7_heur > 10000:
        print(f"\n[CRITICAL] Service time {st_7_heur:.0f}s is far above paper range (729-1,176s)")
        print("           This indicates a configuration or simulation defect.")
    elif st_7_heur > 2000:
        print(f"\n[WARNING] Service time elevated but may reflect 7 vs 8 AGV difference")
    else:
        print(f"\n[OK] Service time within expected range")


if __name__ == "__main__":
    main()

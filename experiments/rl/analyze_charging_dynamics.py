"""Understand CrossStacks charging dynamics: why does never-charge win?"""
import sys
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters, SlapLogger
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy
from slapstack_controls.charging_policies import LowTHChargePolicy
from slapstack_controls.output_converters import FeatureConverterCharging


class NoOpLogger(SlapLogger):
    def log_state(self): pass
    def write_logs(self): pass
    def get_log(self): return []


def run_and_report(policy_name, policy_fn, seed=56513):
    """Run episode and report detailed charging/depletion dynamics."""
    
    params = SimulationParameters(
        use_case='crossstacks_bm', 
        use_case_n_partitions=2,
        use_case_partition_to_use=0, 
        n_agvs=7, 
        n_cs=4,
        generate_orders=False, 
        verbose=False, 
        resetting=True,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False, 
        n_levels=1, 
        agv_speed=1.2, 
        unit_distance=1.1,
        pallet_shift_penalty_factor=90, 
        compute_feature_trackers=True,
        charging_thresholds=[0, 30, 40, 50, 60, 70, 80, 90, 100],
        battery_capacity=100, 
        partition_by_week=True,
    )
    
    FEATURE_LIST = ["curr_agv_battery", "n_depleted_agvs"]
    oc = FeatureConverterCharging(FEATURE_LIST, reward_setting=7, decision_mode='charging_check')
    env = SlapEnv(
        params, seeds=[seed], partitions=[0, 1],
        logger=NoOpLogger(''), state_converter=oc,
        action_converters=[BatchFIFO(), ClosestOpenLocation(very_greedy=False), FixedChargePolicy(100)],
    )
    
    obs, info = env.reset()
    
    # Track charging station occupancy vs depletion
    cs_occupancy_steps = 0
    depleted_steps = 0
    blocked_orders = 0
    
    battery_readings = []
    
    for step in range(10000):
        state = env.core_env.state
        
        # Action from policy
        action = policy_fn(state, obs, step)
        
        # Track BEFORE step
        n_at_chargers = state.agv_manager.n_charging_agvs
        n_depleted = state.agv_manager.get_n_depleted_agvs()
        n_free = state.agv_manager.n_free_agvs
        
        if n_at_chargers > 0:
            cs_occupancy_steps += n_at_chargers
        if n_depleted > 0:
            depleted_steps += n_depleted
        
        # Check if orders are blocked (no free AGVs available)
        if n_free == 0 and state.trackers.n_queued_retrieval_orders > 0:
            blocked_orders += 1
        
        # Sample battery distribution every 100 steps
        if step % 100 == 0:
            batteries = [agv.battery for agv in state.agv_manager.agv_index.values()]
            battery_readings.append({
                'step': step,
                'mean': sum(batteries)/len(batteries),
                'min': min(batteries),
                'below_20': sum(1 for b in batteries if b < 20),
            })
        
        obs, reward, done, trunc, info = env.step(action)
        
        if done:
            break
    
    final_state = env.core_env.state
    
    print(f"\n{'='*70}")
    print(f"{policy_name}")
    print(f"{'='*70}")
    print(f"Service time:     {final_state.trackers.average_service_time:,.0f}s ({final_state.trackers.average_service_time/3600:.2f} hours)")
    print(f"Orders completed: {len(final_state.trackers.finished_orders)}")
    print(f"Total decisions:  {step+1}")
    print()
    print(f"AGV time at chargers:   {cs_occupancy_steps:,} AGV-steps")
    print(f"AGV time depleted:      {depleted_steps:,} AGV-steps")
    print(f"Steps with blocked orders: {blocked_orders:,}")
    print()
    print("Battery evolution (sampled every 100 steps):")
    for br in battery_readings[:10]:
        print(f"  Step {br['step']:5d}: mean={br['mean']:5.1f}%, min={br['min']:5.1f}%, below_20%: {br['below_20']}")
    if len(battery_readings) > 10:
        print(f"  ... ({len(battery_readings)-10} more samples)")
        print(f"  Final: mean={battery_readings[-1]['mean']:5.1f}%, min={battery_readings[-1]['min']:5.1f}%, below_20%: {battery_readings[-1]['below_20']}")
    
    return {
        'service_time': final_state.trackers.average_service_time,
        'orders': len(final_state.trackers.finished_orders),
        'cs_occupancy': cs_occupancy_steps,
        'depleted': depleted_steps,
        'blocked': blocked_orders,
    }


def main():
    print("=" * 70)
    print("CHARGING DYNAMICS ANALYSIS: Why does never-charge have best ST?")
    print("=" * 70)
    
    results = {}
    
    # Policy 1: Heuristic charge at 30%
    def heuristic_30(state, obs, step):
        agv_id = state.current_agv
        if agv_id is None: return 0
        agv = state.agv_manager.agv_index[agv_id]
        return 1 if agv.battery < 30 else 0
    
    results['Heuristic (charge <30%)'] = run_and_report("Heuristic (charge when battery <30%)", heuristic_30)
    
    # Policy 2: Never charge
    def never_charge(state, obs, step):
        return 0
    
    results['Never charge'] = run_and_report("Never charge (action=0 always)", never_charge)
    
    # Policy 3: Charge at 10% (more conservative)
    def heuristic_10(state, obs, step):
        agv_id = state.current_agv
        if agv_id is None: return 0
        agv = state.agv_manager.agv_index[agv_id]
        return 1 if agv.battery < 10 else 0
    
    results['Heuristic (charge <10%)'] = run_and_report("Heuristic (charge when battery <10%)", heuristic_10)
    
    # Comparison
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    print(f"\n{'Policy':<30s} {'ST (hours)':>12s} {'CS time':>10s} {'Depl.':>8s} {'Blocked':>8s}")
    print("-" * 70)
    
    for name, r in results.items():
        st_hours = r['service_time'] / 3600
        print(f"{name:<30s} {st_hours:>12.2f} {r['cs_occupancy']:>10,d} {r['depleted']:>8,d} {r['blocked']:>8,d}")
    
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    
    # Compare CS occupancy vs depletion
    heuristic_cs = results['Heuristic (charge <30%)']['cs_occupancy']
    never_depl = results['Never charge']['depleted']
    
    print(f"\nHeuristic spends {heuristic_cs:,} AGV-steps at chargers")
    print(f"Never-charge has {never_depl:,} AGV-steps depleted")
    print()
    
    if heuristic_cs > never_depl * 2:
        print("[OBSERVATION] Heuristic charging causes MORE unavailability than depletion!")
        print("              This explains why never-charge has better service time.")
        print()
        print("              Charging an AGV removes it from service for extended periods.")
        print("              Depletion may be rare/brief in this specific scenario.")
    else:
        print("[OBSERVATION] Depletion causes comparable or more unavailability than charging.")


if __name__ == "__main__":
    main()

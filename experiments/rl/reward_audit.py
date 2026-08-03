"""Reward audit: compare multiple policies on identical CrossStacks scenario.

Tests: heuristic, never-charge, always-charge, random, learned-PPO

Reports: service time, cumulative reward, charging metrics, queue metrics.
Detects reward hacking: pathological policy beats sensible heuristic.
"""
import sys
import os
from pathlib import Path
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters, SlapLogger
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy, LowTHChargePolicy
from slapstack_controls.output_converters import FeatureConverterCharging


class NoOpLogger(SlapLogger):
    def log_state(self): pass
    def write_logs(self): pass
    def get_log(self): return []


FEATURE_LIST = [
    "n_depleted_agvs", "n_free_agv", "n_working_agvs",
    "avg_battery_working", "queue_len_charging_station",
    "utilization", "global_fill_level", "curr_agv_battery",
    "dist_to_cs", "queue_len_retrieval_orders",
    "queue_len_delivery_orders", "hour_sin", "hour_cos", 
    "day_of_week", "free_cs_available", "avg_entropy",
]


def make_env(seed=56513):
    """Create identical environment for all policy comparisons."""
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
    
    oc = FeatureConverterCharging(FEATURE_LIST, reward_setting=7, decision_mode='charging_check')
    env = SlapEnv(
        params, seeds=[seed], partitions=[0, 1],
        logger=NoOpLogger(''), state_converter=oc,
        action_converters=[BatchFIFO(), ClosestOpenLocation(very_greedy=False), FixedChargePolicy(100)],
    )
    return env


def run_policy(env, policy_fn, max_steps=10000):
    """Run episode with given policy, collect comprehensive metrics."""
    obs, info = env.reset()
    
    total_reward = 0
    charge_actions = 0
    work_actions = 0
    charging_time_steps = 0
    depleted_time_steps = 0
    queue_time_area = 0  # Sum of queue lengths over time
    last_time = env.core_env.state.time
    
    trajectory = []  # For detailed analysis
    
    for step in range(max_steps):
        state = env.core_env.state
        
        # Get action from policy
        action = policy_fn(state, obs, step)
        
        # Track metrics BEFORE step
        n_charging = state.agv_manager.n_charging_agvs
        n_depleted = state.agv_manager.get_n_depleted_agvs()
        queue_len = (state.trackers.n_queued_retrieval_orders + 
                     state.trackers.n_queued_delivery_orders)
        
        if action == 1:
            charge_actions += 1
        else:
            work_actions += 1
        
        charging_time_steps += n_charging
        depleted_time_steps += n_depleted
        queue_time_area += queue_len
        
        # Take step
        obs, reward, done, trunc, info = env.step(action)
        total_reward += reward
        
        trajectory.append({
            'step': step,
            'action': action,
            'reward': reward,
            'battery': state.agv_manager.agv_index[state.current_agv].battery if state.current_agv else 0,
            'n_charging': n_charging,
            'n_depleted': n_depleted,
            'queue_len': queue_len,
            'service_time': state.trackers.average_service_time,
        })
        
        if done:
            break
    
    # Final metrics
    final_state = env.core_env.state
    final_service_time = final_state.trackers.average_service_time
    final_finished = len(final_state.trackers.finished_orders)
    total_steps = len(trajectory)
    
    return {
        'service_time': final_service_time,
        'orders_completed': final_finished,
        'total_reward': total_reward,
        'charge_share': charge_actions / max(charge_actions + work_actions, 1),
        'charging_time_steps': charging_time_steps,
        'depleted_time_steps': depleted_time_steps,
        'queue_time_area': queue_time_area,
        'total_steps': total_steps,
        'trajectory': trajectory,
    }


# Policy definitions
def heuristic_policy(state, obs, step):
    """Low-threshold charging: charge if battery < 30%."""
    agv_id = state.current_agv
    if agv_id is None:
        return 0
    agv = state.agv_manager.agv_index[agv_id]
    return 1 if agv.battery < 30 else 0


def never_charge_policy(state, obs, step):
    """Never send to charging - pathological baseline."""
    return 0


def always_charge_policy(state, obs, step):
    """Always send to charging - pathological baseline."""
    return 1


def random_policy(state, obs, step):
    """Random actions - untrained baseline."""
    return np.random.randint(0, 2)


def load_ppo_policy(model_path):
    """Load trained PPO model and return policy function."""
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    
    model = MaskablePPO.load(model_path)
    
    # Need to wrap env for prediction
    def ppo_policy(state, obs, step):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    
    return ppo_policy


def main():
    print("=" * 80)
    print("REWARD AUDIT: CrossStacks RL Policy Comparison")
    print("=" * 80)
    
    # Find best model
    logs_dir = Path(REPO_ROOT) / "experiments" / "rl" / "logs"
    best_models = list(logs_dir.rglob("best_model.zip"))
    
    policies = {
        'Heuristic (threshold=30%)': heuristic_policy,
        'Never charge': never_charge_policy,
        'Always charge': always_charge_policy,
        'Random': random_policy,
    }
    
    if best_models:
        model_path = str(sorted(best_models)[-1])
        print(f"\nLoading PPO model: {model_path}")
        policies['Learned PPO'] = load_ppo_policy(model_path)
    else:
        print("\n[!] No trained PPO model found, skipping learned policy")
    
    results = {}
    
    for name, policy_fn in policies.items():
        print(f"\n{'='*80}")
        print(f"Running: {name}")
        print(f"{'='*80}")
        
        env = make_env(seed=56513)  # Same seed for all
        result = run_policy(env, policy_fn)
        results[name] = result
        
        print(f"Service time:      {result['service_time']:8.1f}s ({result['service_time']/60:.1f} min)")
        print(f"Orders completed:  {result['orders_completed']}")
        print(f"Cumulative reward: {result['total_reward']:8.2f}")
        print(f"Charge share:      {result['charge_share']*100:5.1f}%")
        print(f"Charging time-steps: {result['charging_time_steps']}")
        print(f"Depleted time-steps: {result['depleted_time_steps']}")
        print(f"Queue time-area:   {result['queue_time_area']}")
    
    # Comparison table
    print("\n" + "=" * 80)
    print("COMPARISON TABLE")
    print("=" * 80)
    
    print(f"\n{'Policy':<25s} {'ST (min)':>10s} {'Reward':>10s} {'Charge%':>8s} {'Depl.':>8s} {'Queue':>10s}")
    print("-" * 80)
    
    for name, result in results.items():
        st_min = result['service_time'] / 60
        reward = result['total_reward']
        charge_pct = result['charge_share'] * 100
        depl = result['depleted_time_steps']
        queue = result['queue_time_area']
        
        print(f"{name:<25s} {st_min:>10.1f} {reward:>10.2f} {charge_pct:>7.1f}% {depl:>8d} {queue:>10d}")
    
    # Detect reward hacking
    print("\n" + "=" * 80)
    print("REWARD HACKING DETECTION")
    print("=" * 80)
    
    heuristic_st = results['Heuristic (threshold=30%)']['service_time']
    heuristic_reward = results['Heuristic (threshold=30%)']['total_reward']
    
    for name, result in results.items():
        if name == 'Heuristic (threshold=30%)':
            continue
        
        # Reward hacking: worse ST but better reward
        if result['service_time'] > heuristic_st * 1.5 and result['total_reward'] > heuristic_reward:
            print(f"\n[FAIL] {name}:")
            print(f"       Service time {result['service_time']/60:.0f}min vs heuristic {heuristic_st/60:.0f}min "
                  f"({result['service_time']/heuristic_st*100:.0f}%)")
            print(f"       BUT reward {result['total_reward']:.2f} > heuristic {heuristic_reward:.2f}")
            print(f"       => REWARD FUNCTION IS EXPLOITABLE")
        elif result['service_time'] < heuristic_st and result['total_reward'] > heuristic_reward:
            print(f"\n[OK] {name}: Better ST and better reward (aligned objectives)")
        elif result['service_time'] > heuristic_st and result['total_reward'] < heuristic_reward:
            print(f"\n[OK] {name}: Worse ST and worse reward (aligned objectives)")
    
    # Detailed trajectory analysis for pathological policies
    print("\n" + "=" * 80)
    print("TRAJECTORY ANALYSIS: Never-Charge Policy")
    print("=" * 80)
    
    if 'Never charge' in results:
        traj = results['Never charge']['trajectory']
        
        # Sample every 1000 steps
        print("\nStep | Action | Battery | Reward  | n_chg | n_depl | ST")
        print("-" * 60)
        for i in range(0, len(traj), 1000):
            t = traj[i]
            print(f"{t['step']:5d}| {t['action']:7d}| {t['battery']:8.1f} | {t['reward']:8.4f} | "
                  f"{t['n_charging']:5d} | {t['n_depleted']:6d} | {t['service_time']:7.1f}")
        
        # Analyze reward composition
        rewards = np.array([t['reward'] for t in traj])
        shaping_rewards = rewards[:-1]  # All but last
        terminal_reward = rewards[-1] if len(rewards) > 0 else 0
        
        print(f"\nReward breakdown:")
        print(f"  Shaping (steps 0-{len(shaping_rewards)}): mean={np.mean(shaping_rewards):.6f}, sum={np.sum(shaping_rewards):.4f}")
        print(f"  Terminal (final step): {terminal_reward:.4f}")
        print(f"  Ratio shaping/total: {np.sum(shaping_rewards)/np.sum(rewards)*100:.1f}%")
    
    print("\n" + "=" * 80)
    print("AUDIT COMPLETE")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    main()

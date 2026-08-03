"""Quick CrossStacks RL training test with metric tracking."""
import sys
import os
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters, SlapLogger
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy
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


def run_training_simulation(n_steps_total=50000, n_steps_buffer=8192):
    """Simulate PPO training loop to verify learning signal reaches the model."""
    
    params = SimulationParameters(
        use_case='crossstacks_bm', use_case_n_partitions=2,
        use_case_partition_to_use=0, n_agvs=7, n_cs=4,
        generate_orders=False, verbose=False, resetting=True,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False, n_levels=1, agv_speed=1.2, unit_distance=1.1,
        pallet_shift_penalty_factor=90, compute_feature_trackers=True,
        charging_thresholds=[0, 30, 40, 50, 60, 70, 80, 90, 100],
        battery_capacity=100, partition_by_week=True,
    )

    oc = FeatureConverterCharging(FEATURE_LIST, reward_setting=7, decision_mode='charging_check')
    env = SlapEnv(
        params, seeds=[56513], partitions=[0, 1],
        logger=NoOpLogger(''), state_converter=oc,
        action_converters=[BatchFIFO(), ClosestOpenLocation(very_greedy=False), FixedChargePolicy(100)],
    )

    obs, info = env.reset()
    
    # Tracking metrics like PPO would see them
    all_rewards = []
    buffer_rewards = []
    terminal_rewards_seen = 0
    episodes_completed = 0
    entropy_like_values = []
    
    print(f"Running {n_steps_total} steps with n_steps_buffer={n_steps_buffer}")
    print(f"Expected ~{n_steps_total / 7210:.1f} full episodes")
    print("-" * 70)
    
    for step in range(n_steps_total):
        # Random policy (like early PPO)
        action = np.random.randint(0, 2)
        obs, reward, done, trunc, info = env.step(action)
        
        all_rewards.append(reward)
        buffer_rewards.append(reward)
        
        # Track entropy-like metric (variance of recent rewards indicates learning potential)
        if len(all_rewards) >= 100:
            recent_std = np.std(all_rewards[-100:])
            entropy_like_values.append(recent_std)
        
        # Check if buffer is full (PPO update point)
        if len(buffer_rewards) >= n_steps_buffer:
            # Analyze what PPO sees at update time
            buffer_has_terminal = any(abs(r) > 5 for r in buffer_rewards)
            if buffer_has_terminal:
                terminal_rewards_seen += 1
            
            buffer_rewards = []
        
        if done:
            episodes_completed += 1
            print(f"Step {step:5d}: Episode {episodes_completed} complete | "
                  f"ST={env.core_env.state.trackers.average_service_time/60:.1f}min | "
                  f"Last reward={reward:.4f}")
            
            # Reset for next episode (like PPO's reset)
            obs, info = env.reset()
    
    # Final analysis
    print("\n" + "=" * 70)
    print("TRAINING SIGNAL ANALYSIS")
    print("=" * 70)
    
    all_rewards = np.array(all_rewards)
    print(f"\nReward Statistics:")
    print(f"  Mean: {np.mean(all_rewards):.6f}")
    print(f"  Std:  {np.std(all_rewards):.6f}")
    print(f"  Min:  {np.min(all_rewards):.4f}")
    print(f"  Max:  {np.max(all_rewards):.4f}")
    
    sig_rewards = np.sum(np.abs(all_rewards) > 1)
    print(f"  Significant rewards (|r|>1): {sig_rewards} ({sig_rewards/len(all_rewards)*100:.2f}%)")
    
    print(f"\nEpisodes & Terminal Rewards:")
    print(f"  Episodes completed: {episodes_completed}")
    print(f"  Buffers with terminal reward: {terminal_rewards_seen}")
    print(f"  Terminal capture rate: {terminal_rewards_seen/max(1,episodes_completed)*100:.1f}%")
    
    print(f"\nLearning Signal Quality:")
    if len(entropy_like_values) > 0:
        print(f"  Reward variance (proxy for entropy): {np.mean(entropy_like_values):.4f} +/- {np.std(entropy_like_values):.4f}")
        if np.mean(entropy_like_values) > 0.1:
            print(f"  [OK] Sufficient variance for learning")
        else:
            print(f"  [WARN] Variance too low - policy may not learn")
    
    # Critical check: does buffer size capture episodes?
    avg_ep_length = n_steps_total / max(1, episodes_completed)
    capture_rate = min(1.0, n_steps_buffer / avg_ep_length)
    print(f"\nBuffer Configuration:")
    print(f"  Average episode length: {avg_ep_length:.0f} steps")
    print(f"  Buffer size: {n_steps_buffer} steps")
    print(f"  Episodes per buffer: {capture_rate:.2f}")
    if capture_rate >= 1.0:
        print(f"  [OK] Buffer captures full episodes")
    else:
        print(f"  [WARN] Buffer truncates episodes - terminal rewards may be missed!")
    
    return {
        'reward_mean': np.mean(all_rewards),
        'reward_std': np.std(all_rewards),
        'episodes': episodes_completed,
        'terminal_capture': terminal_rewards_seen,
        'variance': np.mean(entropy_like_values) if entropy_like_values else 0,
    }


if __name__ == "__main__":
    print("=" * 70)
    print("CROSSSTACKS RL TRAINING SIGNAL TEST")
    print("=" * 70)
    
    results = run_training_simulation(n_steps_total=20000, n_steps_buffer=8192)
    
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    
    if results['terminal_capture'] > 0 and results['variance'] > 0.1:
        print("[OK] Learning signal SHOULD reach PPO - training should work")
    else:
        print("[WARN] Learning signal TOO WEAK - adjust n_steps or reward shaping")
    
    print(f"\nRecommended config for CrossStacks:")
    print(f"  model: ppo_cross (n_steps=8192)")
    print(f"  sim_params: 4cs-7agv-2pt-cross")

"""Evaluate trained RL model and analyze charging behavior.

This script runs a full episode with a trained model and tracks:
- When the agent decides to charge each AGV
- Battery levels at charging decisions
- Service time progression
- Fleet statistics over time

Usage:
    uv run python experiments/rl/evaluate_and_analyze.py \
        --model-path ./logs/agv_charging_rl_PPO_20260802_154658_4cs-7agv-2-crossstacks_bm_1/best_model.zip

Or with defaults (uses latest best_model.zip):
    uv run python experiments/rl/evaluate_and_analyze.py
"""
import sys
import os
import argparse
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters, SlapLogger
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy
from slapstack_controls.output_converters import FeatureConverterCharging
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker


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


def mask_fn(env: SlapEnv):
    return env.valid_action_mask()


def evaluate_model(model_path: str, output_dir: str = None):
    """Run full episode evaluation and analyze charging behavior."""
    
    if output_dir is None:
        output_dir = os.path.join(REPO_ROOT, "experiments", "rl", "evaluations")
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("=" * 80)
    print("RL MODEL EVALUATION - CHARGING BEHAVIOR ANALYSIS")
    print("=" * 80)
    print(f"\nModel: {model_path}")
    print(f"Output directory: {output_dir}")
    
    # Load model
    print("\nLoading model...")
    model = MaskablePPO.load(model_path)
    print("Model loaded successfully")
    
    # Create environment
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
    base_env = SlapEnv(
        params, seeds=[56513], partitions=[0, 1],
        logger=NoOpLogger(''), state_converter=oc,
        action_converters=[BatchFIFO(), ClosestOpenLocation(very_greedy=False), FixedChargePolicy(100)],
    )
    env = ActionMasker(base_env, mask_fn)
    slap_env = base_env  # Keep reference to access core_env
    
    # Tracking data structures
    charging_decisions = []
    step_data = []
    battery_histogram = []
    
    obs, info = env.reset()
    
    print("\n" + "=" * 80)
    print("RUNNING EPISODE")
    print("=" * 80)
    
    total_reward = 0
    charge_actions = 0
    work_actions = 0
    
    for step in range(10000):
        # Get model prediction
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        
        # Track current state before step
        state = slap_env.core_env.state
        agv_id = state.current_agv
        agv = state.agv_manager.agv_index.get(agv_id) if agv_id is not None else None
        
        battery = agv.battery if agv else 0
        n_depleted = state.agv_manager.get_n_depleted_agvs()
        n_charging = state.agv_manager.n_charging_agvs
        n_free = state.agv_manager.n_free_agvs
        service_time = state.trackers.average_service_time
        n_finished = len(state.trackers.finished_orders)
        
        # Record charging decision
        if action == 1:  # Charge action
            charge_actions += 1
            charging_decisions.append({
                'step': step,
                'agv_id': agv_id,
                'battery': battery,
                'n_depleted': n_depleted,
                'n_charging': n_charging,
                'n_free': n_free,
                'service_time': service_time,
                'n_finished': n_finished,
                'time': state.time,
            })
            
            # Print notable charging decisions
            if battery > 50:
                print(f"  Step {step:5d}: AGV {agv_id} charging at HIGH battery ({battery:.1f}%)")
            elif battery < 20:
                print(f"  Step {step:5d}: AGV {agv_id} charging at LOW battery ({battery:.1f}%) - possibly depleted")
        else:
            work_actions += 1
        
        # Record step data
        step_data.append({
            'step': step,
            'action': action,
            'battery': battery,
            'n_depleted': n_depleted,
            'n_charging': n_charging,
            'n_free': n_free,
            'service_time': service_time,
            'n_finished': n_finished,
            'time': state.time,
            'reward': 0,  # Will update after step
        })
        
        # Battery histogram every 100 steps
        if step % 100 == 0:
            batteries = [agv.battery for agv in state.agv_manager.agv_index.values()]
            battery_histogram.append({
                'step': step,
                'mean': np.mean(batteries),
                'std': np.std(batteries),
                'min': np.min(batteries),
                'max': np.max(batteries),
                'below_30': sum(1 for b in batteries if b < 30),
                'below_50': sum(1 for b in batteries if b < 50),
                'above_80': sum(1 for b in batteries if b > 80),
            })
        
        # Take step
        obs, reward, done, trunc, info = env.step(action)
        step_data[-1]['reward'] = reward
        total_reward += reward
        
        # Progress reporting
        if step % 500 == 0:
            print(f"Step {step:5d}: ST={service_time:8.1f}s, Finished={n_finished:4d}, "
                  f"Depleted={n_depleted}, Charging={n_charging}, Free={n_free}")
        
        if done:
            print(f"\nEpisode completed at step {step}!")
            break
    
    # Final state
    final_state = slap_env.core_env.state
    final_service_time = final_state.trackers.average_service_time
    final_finished = len(final_state.trackers.finished_orders)
    
    print("\n" + "=" * 80)
    print("EPISODE SUMMARY")
    print("=" * 80)
    print(f"Total steps: {len(step_data)}")
    print(f"Final service time: {final_service_time:.1f}s ({final_service_time/60:.1f} min)")
    print(f"Orders completed: {final_finished}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Charge actions: {charge_actions} ({charge_actions/(charge_actions+work_actions)*100:.1f}%)")
    print(f"Work actions: {work_actions} ({work_actions/(charge_actions+work_actions)*100:.1f}%)")
    
    # Analyze charging behavior
    print("\n" + "=" * 80)
    print("CHARGING BEHAVIOR ANALYSIS")
    print("=" * 80)
    
    if charging_decisions:
        df_charge = pd.DataFrame(charging_decisions)
        
        print(f"\nTotal charging decisions: {len(df_charge)}")
        print(f"\nBattery distribution at charging:")
        print(f"  Mean: {df_charge['battery'].mean():.1f}%")
        print(f"  Std:  {df_charge['battery'].std():.1f}%")
        print(f"  Min:  {df_charge['battery'].min():.1f}%")
        print(f"  Max:  {df_charge['battery'].max():.1f}%")
        
        print(f"\nCharging by battery range:")
        bins = [0, 20, 40, 60, 80, 100]
        labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
        df_charge['battery_bin'] = pd.cut(df_charge['battery'], bins=bins, labels=labels, right=False)
        bin_counts = df_charge['battery_bin'].value_counts().sort_index()
        for label, count in bin_counts.items():
            pct = count / len(df_charge) * 100
            bar = '█' * int(pct / 2)
            print(f"  {label:10s}: {count:4d} ({pct:5.1f}%) {bar}")
        
        print(f"\nContext at charging decisions:")
        print(f"  Avg depleted AGVs: {df_charge['n_depleted'].mean():.2f}")
        print(f"  Avg AGVs already charging: {df_charge['n_charging'].mean():.2f}")
        print(f"  Avg free AGVs: {df_charge['n_free'].mean():.2f}")
        print(f"  Avg service time: {df_charge['service_time'].mean():.1f}s")
        
        # Early vs late charging
        mid_point = len(df_charge) // 2
        early_battery = df_charge.iloc[:mid_point]['battery'].mean()
        late_battery = df_charge.iloc[mid_point:]['battery'].mean()
        print(f"\nLearning effect (early vs late in episode):")
        print(f"  Early avg battery at charge: {early_battery:.1f}%")
        print(f"  Late avg battery at charge: {late_battery:.1f}%")
        if late_battery > early_battery + 5:
            print(f"  [!] Agent learned to charge EARLIER (more proactive)")
        elif late_battery < early_battery - 5:
            print(f"  [!] Agent learned to charge LATER (more aggressive)")
        else:
            print(f"  [OK] Consistent charging threshold throughout")
    
    # Battery evolution
    print("\n" + "=" * 80)
    print("BATTERY FLEET EVOLUTION")
    print("=" * 80)
    
    if battery_histogram:
        df_batt = pd.DataFrame(battery_histogram)
        print(f"\nBattery statistics over time:")
        print(f"  Start - Mean: {df_batt.iloc[0]['mean']:.1f}%, Below 30%: {df_batt.iloc[0]['below_30']}")
        print(f"  End   - Mean: {df_batt.iloc[-1]['mean']:.1f}%, Below 30%: {df_batt.iloc[-1]['below_30']}")
        
        # Check for depletion events
        high_depletion_steps = df_batt[df_batt['below_30'] > 2]
        if len(high_depletion_steps) > 0:
            print(f"\n  [!] {len(high_depletion_steps)} time steps with 2+ AGVs below 30% battery")
            print(f"      This indicates poor charging coordination")
    
    # Save results
    results = {
        'timestamp': timestamp,
        'model_path': model_path,
        'summary': {
            'total_steps': len(step_data),
            'final_service_time': final_service_time,
            'orders_completed': final_finished,
            'total_reward': total_reward,
            'charge_actions': charge_actions,
            'work_actions': work_actions,
        },
        'charging_analysis': {
            'total_charging_decisions': len(charging_decisions),
            'mean_battery_at_charge': float(df_charge['battery'].mean()) if charging_decisions else None,
            'std_battery_at_charge': float(df_charge['battery'].std()) if charging_decisions else None,
            'battery_distribution': {str(k): int(v) for k, v in bin_counts.items()},
        } if charging_decisions else {},
    }
    
    # Save detailed data
    eval_file = os.path.join(output_dir, f"eval_{timestamp}.json")
    with open(eval_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save CSV for detailed analysis
    csv_file = os.path.join(output_dir, f"eval_{timestamp}_details.csv")
    pd.DataFrame(step_data).to_csv(csv_file, index=False)
    
    print(f"\n" + "=" * 80)
    print(f"RESULTS SAVED")
    print("=" * 80)
    print(f"Summary JSON: {eval_file}")
    print(f"Detailed CSV: {csv_file}")
    
    # Verdict
    print(f"\n" + "=" * 80)
    print("VERDICT")
    print("=" * 80)
    
    if final_service_time > 50000:
        print(f"[FAIL] Service time ({final_service_time/60:.0f} min) is unacceptably high")
        print("       Policy has NOT learned effective charging strategy")
        
        if charging_decisions and df_charge['battery'].mean() > 60:
            print("\n       Diagnosis: Agent charges TOO EARLY (high battery levels)")
            print("                  Wastes time on unnecessary charging trips")
        elif charging_decisions and df_charge['battery'].mean() < 30:
            print("\n       Diagnosis: Agent charges TOO LATE (low battery levels)")
            print("                  AGVs likely depleting before reaching chargers")
        else:
            print("\n       Diagnosis: Reward function may not align with service time objective")
    elif final_service_time > 20000:
        print(f"[PARTIAL] Service time ({final_service_time/60:.0f} min) improved but still suboptimal")
        print("          Policy is learning but needs more training or reward tuning")
    else:
        print(f"[PASS] Service time ({final_service_time/60:.0f} min) is reasonable")
        print("       Policy has learned effective charging strategy")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RL model charging behavior")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to trained model .zip file")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for evaluation results")
    
    args = parser.parse_args()
    
    # Find latest model if not specified
    if args.model_path is None:
        logs_dir = os.path.join(REPO_ROOT, "experiments", "rl", "logs")
        best_models = list(Path(logs_dir).rglob("best_model.zip"))
        if best_models:
            args.model_path = str(sorted(best_models)[-1])
            print(f"Using latest model: {args.model_path}")
        else:
            print("ERROR: No best_model.zip found. Specify --model-path")
            sys.exit(1)
    
    evaluate_model(args.model_path, args.output_dir)

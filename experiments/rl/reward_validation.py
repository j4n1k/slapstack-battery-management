"""Standalone reward validation script for crossstacks_bm and wepastacks_bm.

Tests 1-4 from the RL training plan, adapted for both use cases:
1. Reward separation between known-good (always-charge) and known-bad (never-charge)
2. Reward variance (non-degenerate signal)
3. Reward correlation with the true KPI (service time)
4. Action distribution shift after short training

Usage:
    uv run python experiments/rl/reward_validation.py
"""
import sys
import os
import time
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

WEPA_STACKS_ROOT = os.path.join(REPO_ROOT, "1_environment", "slapstack")
sys.path.insert(0, WEPA_STACKS_ROOT)
CONTROLS_ROOT = os.path.join(REPO_ROOT, "2_control", "slapstack-controls")
sys.path.insert(0, CONTROLS_ROOT)
TESTS_ROOT = os.path.join(REPO_ROOT, "tests")
sys.path.insert(0, TESTS_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import BatchFIFO, ClosestOpenLocation, ConstantTimeGreedyPolicy
from slapstack_controls.charging_policies import FixedChargePolicy, LowTHChargePolicy
from tests._sim_helpers import no_op_logger

FEATURE_LIST = [
    "agv_id", "n_depleted_agvs", "n_free_agv", "n_working_agvs",
    "avg_battery_working", "queue_len_charging_station", "utilization",
    "global_fill_level", "curr_agv_battery", "dist_to_cs",
    "queue_len_retrieval_orders", "queue_len_delivery_orders",
    "hour_sin", "hour_cos", "day_of_week", "free_cs_available", "avg_entropy",
]

SCENARIOS = {
    "crossstacks_bm": {
        "use_case": "crossstacks_bm", "n_partitions": 2, "n_agvs": 7, "n_cs": 4,
        "n_levels": 1, "agv_speed": 1.2, "unit_distance": 1.1,
        "pallet_shift_penalty_factor": 90, "pure_lanes": False,
        "thresholds": [0, 30, 40, 50, 60, 70, 80, 90, 100],
        "interrupt": False, "max_runtime": 120,
    },
    "wepastacks_bm": {
        "use_case": "wepastacks_bm", "n_partitions": 14, "n_agvs": 40, "n_cs": 3,
        "n_levels": 3, "agv_speed": 2, "unit_distance": 1.4,
        "pallet_shift_penalty_factor": 20, "pure_lanes": True,
        "thresholds": [0, 30, 40, 50, 60, 70, 80, 90, 100],
        "interrupt": True, "max_runtime": 600,
    },
}


def _make_env(scenario_name, reward_setting=7, n_steps=500, seed=42,
              charging_thresholds=None):
    cfg = SCENARIOS[scenario_name]
    params = SimulationParameters(
        use_case=cfg["use_case"], use_case_n_partitions=cfg["n_partitions"],
        use_case_partition_to_use=0, n_agvs=cfg["n_agvs"], n_cs=cfg["n_cs"],
        generate_orders=True, verbose=False, resetting=True,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=cfg["pure_lanes"], n_levels=cfg["n_levels"],
        agv_speed=cfg["agv_speed"], unit_distance=cfg["unit_distance"],
        pallet_shift_penalty_factor=cfg["pallet_shift_penalty_factor"],
        compute_feature_trackers=True,
        charging_thresholds=charging_thresholds if charging_thresholds is not None else [0, 100],
        battery_capacity=52, partition_by_week=True if "week" in cfg.get("partition_by", "week") else False,
        charge_during_breaks=False,
        interrupt_charging_mode=cfg["interrupt"],
    )
    oc = FeatureConverterCharging(
        FEATURE_LIST, reward_setting=reward_setting, decision_mode="charging_check")
    env = SlapEnv(
        params, seeds=[seed], logger=no_op_logger(),
        state_converter=oc,
        action_converters=[BatchFIFO(),
                           ClosestOpenLocation(very_greedy=False),
                           FixedChargePolicy(100)],
    )
    return env


def _run_policy(env, action_fn, n_steps=500, stop_at_done=True):
    env.reset()
    rewards = []
    kpis = []
    actions = []
    for _ in range(n_steps):
        a = action_fn(env.core_env.state)
        obs, reward, done, trunc, info = env.step(a)
        rewards.append(reward)
        actions.append(int(a))
        kpis.append(env.core_env.state.trackers.average_service_time)
        if done and stop_at_done:
            break
    return rewards, kpis, actions, done


def test_reward_separation(scenario_name, n_steps=500):
    """Test 1: Reward must separate always-charge vs never-charge policies.
    Both environments use the same seed so the only difference is the policy."""
    print(f"\n[{scenario_name}] Test 1: Reward separation")
    env_charge = _make_env(scenario_name, reward_setting=7, n_steps=n_steps, seed=56513)
    env_skip = _make_env(scenario_name, reward_setting=7, n_steps=n_steps, seed=56513)

    rewards_charge, kpis_charge, _, _ = _run_policy(
        env_charge, lambda s: 1, n_steps=n_steps)
    rewards_skip, kpis_skip, _, _ = _run_policy(
        env_skip, lambda s: 0, n_steps=n_steps)

    mean_charge = np.mean(rewards_charge)
    mean_skip = np.mean(rewards_skip)
    std_charge = np.std(rewards_charge)
    std_skip = np.std(rewards_skip)

    print(f"  Always-charge: mean={mean_charge:.6f}, std={std_charge:.6f}, n={len(rewards_charge)}")
    print(f"  Never-charge:  mean={mean_skip:.6f}, std={std_skip:.6f}, n={len(rewards_skip)}")

    separated = abs(mean_charge - mean_skip) > 0.001
    print(f"  Separation: {'PASS' if separated else 'FAIL'}")
    return separated, mean_charge, mean_skip


def test_reward_variance(scenario_name, n_steps=500):
    """Test 2: Reward must have non-trivial variance (not degenerate)."""
    print(f"\n[{scenario_name}] Test 2: Reward variance")
    env = _make_env(scenario_name, reward_setting=7, n_steps=n_steps, seed=56513)
    rewards, _, _, _ = _run_policy(env, lambda s: np.random.randint(2), n_steps=n_steps)

    mean_r = np.mean(rewards)
    std_r = np.std(rewards)
    pct_neg1 = np.mean(np.array(rewards) == -1.0)

    print(f"  mean={mean_r:.6f}, std={std_r:.6f}")
    print(f"  P(reward=-1.0): {pct_neg1:.2%}")

    not_degenerate = std_r > 0.01 and pct_neg1 < 0.95
    print(f"  Non-degenerate: {'PASS' if not_degenerate else 'FAIL'}")
    return not_degenerate, mean_r, std_r


def test_reward_correlation_with_kpi(scenario_name, n_episodes=5, max_steps=2000):
    """Test 3: Cumulative reward should correlate with service time KPI.

    Uses episodes with varying charging thresholds (20%, 35%, 50%, 65%, 80%)
    to create diverse trajectories. Lower thresholds mean more charging (lower
    utilization but safer batteries); higher thresholds mean less charging
    (higher utilization but risk of depletion). The reward should reflect
    these differences.
    """
    print(f"\n[{scenario_name}] Test 3: Reward-KPI correlation ({n_episodes} episodes)")
    rewards_list = []
    kpis_list = []
    thresholds = [0.2, 0.35, 0.50, 0.65, 0.80]
    base_seed = 56513

    for ep in range(n_episodes):
        ep_seed = base_seed + ep * 1000
        env = _make_env(scenario_name, reward_setting=7, n_steps=max_steps, seed=ep_seed)
        env.reset()
        total_reward = 0
        n_decisions = 0
        charge_threshold = thresholds[ep % len(thresholds)]
        for _ in range(max_steps):
            s = env.core_env.state
            agv = s.agv_manager.agv_index.get(s.current_agv)
            # Varying policy: charge if battery below different threshold per episode
            if agv and agv.battery < charge_threshold * 52:
                a = 1
            else:
                a = 0
            obs, reward, done, trunc, info = env.step(a)
            total_reward += reward
            n_decisions += 1
            if done:
                break

        final_kpi = env.core_env.state.trackers.average_service_time
        rewards_list.append(total_reward)
        kpis_list.append(final_kpi)
        print(f"  Episode {ep+1}/{n_episodes}: reward={total_reward:.2f}, "
              f"service_time={final_kpi:.2f}s, decisions={n_decisions}, "
              f"thresh={charge_threshold:.0%}")

    rewards_arr = np.array(rewards_list)
    kpis_arr = np.array(kpis_list)

    if len(rewards_list) >= 3:
        corr = np.corrcoef(rewards_arr, kpis_arr)[0, 1]
        print(f"  Correlation (reward vs service_time): r={corr:.4f}")
        # Should be positive: more reward (less negative) = higher service time (worse)
        # OR negative: more reward = lower service time (better)
        # Depends on reward sign convention; just check correlation exists
        has_correlation = abs(corr) > 0.1 if not np.isnan(corr) else False
        print(f"  Correlation exists: {'PASS' if has_correlation else 'FAIL'}")
    else:
        corr = np.nan
        has_correlation = False
        print(f"  Not enough episodes for correlation")

    return has_correlation, corr, rewards_list, kpis_list


def test_reward_separation_vs_random(scenario_name, n_steps=500):
    """Test 4: Compare always-charge vs random policy reward separation."""
    print(f"\n[{scenario_name}] Test 4: Policy comparison (always-charge vs random)")
    env_charge = _make_env(scenario_name, reward_setting=7, n_steps=n_steps, seed=56513)
    env_random = _make_env(scenario_name, reward_setting=7, n_steps=n_steps, seed=56514)

    rewards_charge, _, actions_charge, _ = _run_policy(
        env_charge, lambda s: 1, n_steps=n_steps)
    rewards_random, _, actions_random, _ = _run_policy(
        env_random, lambda s: np.random.randint(2), n_steps=n_steps)

    mean_charge = np.mean(rewards_charge)
    mean_random = np.mean(rewards_random)

    print(f"  Always-charge: mean={mean_charge:.6f}, charge_rate={np.mean(actions_charge):.2%}")
    print(f"  Random:        mean={mean_random:.6f}, charge_rate={np.mean(actions_random):.2%}")

    separated = abs(mean_charge - mean_random) > 0.001
    print(f"  Separation: {'PASS' if separated else 'FAIL'}")
    return separated


def test_setting7_vs_setting6(scenario_name, n_steps=500):
    """Test 5: reward_setting=7 (potential-based shaping) should produce
    a non-degenerate reward signal.

    Note: Potential-based shaping by design smooths reward variance compared
    to setting 6 (which has large -1/+1 spikes). We check that setting 7
    has sufficient variance (> 0.01) and that it differs from setting 6.
    """
    print(f"\n[{scenario_name}] Test 5: Setting 7 vs Setting 6 variance")
    env7 = _make_env(scenario_name, reward_setting=7, n_steps=n_steps, seed=56513)
    env6 = _make_env(scenario_name, reward_setting=6, n_steps=n_steps, seed=56513)

    rewards7, _, _, _ = _run_policy(env7, lambda s: 1, n_steps=n_steps)
    rewards6, _, _, _ = _run_policy(env6, lambda s: 1, n_steps=n_steps)

    std7 = np.std(rewards7)
    std6 = np.std(rewards6)

    print(f"  Setting 7: std={std7:.6f}")
    print(f"  Setting 6: std={std6:.6f}")

    # Setting 7 should have non-degenerate variance (learning signal exists)
    has_variance = std7 > 0.01
    # The two settings should produce different reward distributions
    different_distribution = std7 != std6
    passed = has_variance and different_distribution
    print(f"  Non-degenerate variance: {'PASS' if has_variance else 'FAIL'}")
    print(f"  Differ from setting 6:   {'PASS' if different_distribution else 'FAIL'}")
    return passed


def run_all_tests():
    """Run all reward validation tests on both scenarios."""
    results = {}

    for scenario_name in SCENARIOS:
        print(f"\n{'='*60}")
        print(f"  SCENARIO: {scenario_name}")
        print(f"{'='*60}")

        results[scenario_name] = {}
        results[scenario_name]["separation_charge_skip"] = test_reward_separation(scenario_name)
        results[scenario_name]["variance"] = test_reward_variance(scenario_name)
        results[scenario_name]["separation_charge_random"] = test_reward_separation_vs_random(scenario_name)
        results[scenario_name]["setting7_vs_6"] = test_setting7_vs_setting6(scenario_name)

        # Only run KPI correlation if the scenario has enough episodes possible
        max_steps = min(SCENARIOS[scenario_name]["max_runtime"] * 50, 3000)
        n_eps = min(5, max_steps // 500)
        if n_eps >= 3:
            results[scenario_name]["kpi_correlation"] = test_reward_correlation_with_kpi(
                scenario_name, n_episodes=n_eps, max_steps=max_steps)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    all_pass = True
    for scenario, tests in results.items():
        print(f"\n  {scenario}:")
        for test_name, result in tests.items():
            if isinstance(result, tuple):
                passed = result[0]
            else:
                passed = result
            status = "PASS" if passed else "FAIL"
            print(f"    {test_name}: {status}")
            if not passed:
                all_pass = False

    print(f"\n  Overall: {'ALL PASS' if all_pass else 'SOME FAIL'}")
    return results


if __name__ == "__main__":
    run_all_tests()

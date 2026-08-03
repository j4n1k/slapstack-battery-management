"""Reward audit on corrected crossstacks_bm layout.

Evaluates 4 fixed policies with the flow-time reward (setting=8).
Reports per-policy: completed orders, service time, charge-action share,
undiscounted reward, discounted return (gamma=0.99 and gamma=1.0).
Validates: sum(rewards) == -average_service_time.
Compares reward ranking vs service-time ranking for both gamma values.
"""
import os
import sys
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy
from slapstack_controls.output_converters import FeatureConverterCharging

SEED = 56513
FEATURES = [
    "n_depleted_agvs", "n_free_agv", "n_working_agvs",
    "avg_battery_working", "queue_len_charging_station",
    "utilization", "global_fill_level", "curr_agv_battery",
    "dist_to_cs", "queue_len_retrieval_orders", "queue_len_delivery_orders",
    "hour_sin", "hour_cos", "day_of_week", "free_cs_available", "avg_entropy",
]
THRESHOLDS = [0, 30, 40, 50, 60, 70, 80, 90, 100]


def make_params():
    return SimulationParameters(
        use_case='crossstacks_bm',
        use_case_n_partitions=2,
        use_case_partition_to_use=0,
        partition_by_week=True,
        n_agvs=7, n_cs=4,
        generate_orders=False, verbose=False, resetting=True,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False, agv_speed=1.2, unit_distance=1.1,
        pallet_shift_penalty_factor=90, material_handling_time=45,
        compute_feature_trackers=True, n_levels=1,
        battery_capacity=100, charging_thresholds=THRESHOLDS,
        door_to_door=True, agv_forks=1,
        charge_during_breaks=False, interrupt_charging_mode=False,
    )


def make_env(params, reward_setting=8):
    return SlapEnv(
        params, seeds=[SEED], partitions=[0],
        logger='',
        state_converter=FeatureConverterCharging(
            FEATURES, reward_setting=reward_setting, decision_mode="charging_check"),
        action_converters=[
            BatchFIFO(),
            ClosestOpenLocation(very_greedy=False),
            FixedChargePolicy(100),
        ],
    )


def run_policy(env, policy_fn, gamma=0.99):
    """Run one episode with a given policy_fn(obs, env) -> action.

    Returns dict with metrics.
    """
    obs, _ = env.reset()
    done = False
    rewards = []
    n_charge_actions = 0
    n_total_actions = 0

    while not done:
        action = policy_fn(obs, env)
        obs, reward, done, info, _ = env.step(action)
        rewards.append(reward)
        n_total_actions += 1
        if action > 0:
            n_charge_actions += 1

    s = env.core_env.state
    st = s.trackers
    avg_st = st.average_service_time
    completed = len(st.finished_orders)

    undiscounted = sum(rewards)
    discounted_99 = 0.0
    for r in reversed(rewards):
        discounted_99 = r + 0.99 * discounted_99
    discounted_100 = 0.0
    for r in reversed(rewards):
        discounted_100 = r + 1.0 * discounted_100

    return {
        'completed': completed,
        'avg_st': avg_st,
        'n_actions': n_total_actions,
        'charge_share': n_charge_actions / max(1, n_total_actions),
        'undiscounted_reward': undiscounted,
        'discounted_99': discounted_99,
        'discounted_100': discounted_100,
        'n_rewards': len(rewards),
        'n_nonzero_rewards': sum(1 for r in rewards if r != 0),
        'flow_time_area': st.flow_time_area,
        'total_service_time': st.total_service_time,
    }


def main():
    print("=" * 90)
    print("REWARD AUDIT: FLOW-TIME REWARD (setting=8) on crossstacks_bm partition 0")
    print("=" * 90)

    policies_results = {}

    # 1. Heuristic charging (action = threshold index matching LowTH(20))
    print("\n>>> 1. Heuristic charging (LowTH=20)")
    params = make_params()
    env = make_env(params, reward_setting=8)
    def heuristic_policy(obs, env):
        agv = env.core_env.state.agv_manager.agv_index[
            env.core_env.state.current_agv]
        if agv.battery < 20:
            for i, th in enumerate(THRESHOLDS):
                if th > agv.battery:
                    return i
        return 0
    r1 = run_policy(env, heuristic_policy)
    policies_results['Heuristic'] = r1
    print(f"  completed={r1['completed']}  avg_st={r1['avg_st']:.1f}s  "
          f"charge_share={r1['charge_share']:.3f}  "
          f"undisc={r1['undiscounted_reward']:.4f}  "
          f"disc_99={r1['discounted_99']:.4f}  "
          f"disc_100={r1['discounted_100']:.4f}  "
          f"n_rewards={r1['n_rewards']}  n_nonzero={r1['n_nonzero_rewards']}")
    print(f"  flow_time_area={r1['flow_time_area']:.2f}  "
          f"total_service_time={r1['total_service_time']:.2f}  "
          f"diff={r1['flow_time_area'] - r1['total_service_time']:.6f}")

    # 2. Never charge (action = 0 always)
    print("\n>>> 2. Never charge (action=0)")
    params = make_params()
    env = make_env(params, reward_setting=8)
    r2 = run_policy(env, lambda obs, env: 0)
    policies_results['Never-charge'] = r2
    print(f"  completed={r2['completed']}  avg_st={r2['avg_st']:.1f}s  "
          f"charge_share={r2['charge_share']:.3f}  "
          f"undisc={r2['undiscounted_reward']:.4f}  "
          f"disc_99={r2['discounted_99']:.4f}  "
          f"disc_100={r2['discounted_100']:.4f}")

    # 3. Always charge (action = highest threshold index)
    print("\n>>> 3. Always charge (action=max threshold)")
    params = make_params()
    env = make_env(params, reward_setting=8)
    always_action = len(THRESHOLDS) - 1
    r3 = run_policy(env, lambda obs, env: always_action)
    policies_results['Always-charge'] = r3
    print(f"  completed={r3['completed']}  avg_st={r3['avg_st']:.1f}s  "
          f"charge_share={r3['charge_share']:.3f}  "
          f"undisc={r3['undiscounted_reward']:.4f}  "
          f"disc_99={r3['discounted_99']:.4f}  "
          f"disc_100={r3['discounted_100']:.4f}")

    # 4. Random charging
    print("\n>>> 4. Random charging")
    params = make_params()
    env = make_env(params, reward_setting=8)
    rng = np.random.default_rng(42)
    def random_policy(obs, env):
        mask = env.valid_action_mask()
        valid = np.where(mask)[0]
        return int(rng.choice(valid))
    r4 = run_policy(env, random_policy)
    policies_results['Random'] = r4
    print(f"  completed={r4['completed']}  avg_st={r4['avg_st']:.1f}s  "
          f"charge_share={r4['charge_share']:.3f}  "
          f"undisc={r4['undiscounted_reward']:.4f}  "
          f"disc_99={r4['discounted_99']:.4f}  "
          f"disc_100={r4['discounted_100']:.4f}")

    # Summary table
    print("\n" + "=" * 120)
    print("SUMMARY TABLE (reward_setting=8, flow-time reward)")
    print("=" * 120)
    header = (f"{'Policy':<18} {'Completed':<10} {'AvgST(s)':<10} "
              f"{'Charge%':<8} {'UndiscR':<12} {'Disc(0.99)':<14} {'Disc(1.0)':<14}")
    print(header)
    print("-" * 120)
    for name, r in policies_results.items():
        print(f"{name:<18} {r['completed']:<10} {r['avg_st']:<10.1f} "
              f"{r['charge_share']*100:<8.1f} "
              f"{r['undiscounted_reward']:<12.4f} "
              f"{r['discounted_99']:<14.4f} "
              f"{r['discounted_100']:<14.4f}")
    print("=" * 120)

    # Reward validation: sum(rewards) == -avg_st
    print("\n" + "=" * 90)
    print("FLOW-TIME REWARD VALIDATION: sum(rewards) == -average_service_time")
    print("=" * 90)
    for name, r in policies_results.items():
        expected = -r['avg_st']
        diff = r['undiscounted_reward'] - expected
        print(f"  {name:<18} sum={r['undiscounted_reward']:.6f}  "
              f"-avg_st={expected:.6f}  diff={diff:.6f}")

    # Ranking comparison
    print("\n" + "=" * 90)
    print("RANKING COMPARISON")
    print("=" * 90)
    policies = list(policies_results.items())

    by_st = sorted(policies, key=lambda x: x[1]['avg_st'])
    by_undisc = sorted(policies, key=lambda x: x[1]['undiscounted_reward'], reverse=True)
    by_disc99 = sorted(policies, key=lambda x: x[1]['discounted_99'], reverse=True)
    by_disc100 = sorted(policies, key=lambda x: x[1]['discounted_100'], reverse=True)

    def print_ranking(title, ranked, value_key, fmt):
        print(f"\n{title}:")
        for i, (name, r) in enumerate(ranked):
            print(f"  {i+1}. {name:<18} {fmt.format(r[value_key])}")

    print_ranking("By service time (lower is better)", by_st, 'avg_st', "ST={:.1f}s")
    print_ranking("By undiscounted reward (higher is better)", by_undisc,
                  'undiscounted_reward', "R={:.6f}")
    print_ranking("By discounted return gamma=0.99 (higher is better)", by_disc99,
                  'discounted_99', "R={:.6f}")
    print_ranking("By discounted return gamma=1.0 (higher is better)", by_disc100,
                  'discounted_100', "R={:.6f}")

    st_rank = [name for name, _ in by_st]
    undisc_rank = [name for name, _ in by_undisc]
    disc99_rank = [name for name, _ in by_disc99]
    disc100_rank = [name for name, _ in by_disc100]

    print(f"\nUndiscounted reward aligns with ST ranking: {st_rank == undisc_rank}")
    print(f"Discounted (0.99) aligns with ST ranking:    {st_rank == disc99_rank}")
    print(f"Discounted (1.0) aligns with ST ranking:    {st_rank == disc100_rank}")
    print(f"Discounted (0.99) == Discounted (1.0) rank: {disc99_rank == disc100_rank}")

    if st_rank != disc99_rank:
        print("\n*** GAMMA MISMATCH: gamma=0.99 changes the ranking! ***")
        for i, (s, d) in enumerate(zip(st_rank, disc99_rank)):
            if s != d:
                print(f"  Position {i+1}: ST={s}, Disc99={d}")


if __name__ == "__main__":
    main()

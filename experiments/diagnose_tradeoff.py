"""Diagnostic: characterize battery-management trade-off for both use cases.

Evaluates fixed policies on CrossStacks and WEPAStacks partitions.
Reports all required metrics per episode.

Two evaluation modes are supported:

1. **RL mode** (run_episode): Uses RL action indices (0=don't charge,
   i>0=charge to charging_thresholds[i]).  The env runs with a
   FeatureConverterCharging state_converter, which computes the flow-time
   reward (setting=8).  Use this mode for reward validation.

2. **Strategy mode** (run_episode_with_strategy): Uses actual
   ChargingStrategy classes (FixedThreshold, HighLow, FixedChargePolicy)
   that return charging durations directly.  The env runs without a
   state_converter (non-RL mode).  The flow-time metric is read from
   state.trackers.average_service_time.  Use this mode for baseline
   comparisons with the actual charging strategies.

ChargingStrategy classes (used in strategy mode):
  FixedThreshold(20, 40)  charge to 40 when battery <= 20
  FixedThreshold(20, 100) charge to 100 when battery <= 20
  HighLow(20, 40)         charge to 40 when queue>0, to 100 when queue=0
  FixedChargePolicy(100)  always charge to 100 (always-charge baseline)

RL action-index policies (used in RL mode):
  emergency_only       action 0 always (charge only when battery < 20, forced by sim)
  always_charge       action = max threshold index (charge to max)
  fixed_threshold_20  charge to max when battery <= 20
  highlow_20_40       charge to 40 when queue>0, to max when queue=0
"""
import os
import sys
import time
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO, ConstantTimeGreedyPolicy
from slapstack_controls.charging_policies import (FixedChargePolicy,
                                                   FixedThreshold, HighLow)
from slapstack_controls.output_converters import FeatureConverterCharging

SEED = 56513
FEATURES = [
    "n_depleted_agvs", "n_free_agv", "n_working_agvs",
    "avg_battery_working", "queue_len_charging_station",
    "utilization", "global_fill_level", "curr_agv_battery",
    "dist_to_cs", "queue_len_retrieval_orders", "queue_len_delivery_orders",
    "hour_sin", "hour_cos", "day_of_week", "free_cs_available", "avg_entropy",
]
# CrossStacks: action 0 = don't charge (threshold=0), actions 1-8 = charge to 30..100
THRESHOLDS = [0, 30, 40, 50, 60, 70, 80, 90, 100]
# WEPAStacks: action 0 = don't charge (threshold=0), actions 1-5 = charge to 40..80
# The 0 prefix is required so valid_action_mask always allows action 0
# (mask = (thresholds == 0) | (thresholds > battery)).  Without it, the agent
# would be forced to charge when battery >= thresholds[0].
WEPA_THRESHOLDS = [0, 40, 50, 60, 70, 80]


def make_crossstacks_params(partition=0, n_partitions=2, battery_capacity=100):
    return SimulationParameters(
        use_case='crossstacks_bm',
        use_case_n_partitions=n_partitions,
        use_case_partition_to_use=partition,
        partition_by_week=True,
        n_agvs=7, n_cs=4,
        generate_orders=False, verbose=False, resetting=True,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False, agv_speed=1.2, unit_distance=1.1,
        pallet_shift_penalty_factor=90, material_handling_time=45,
        compute_feature_trackers=True, n_levels=1,
        battery_capacity=battery_capacity, charging_thresholds=THRESHOLDS,
        door_to_door=True, agv_forks=1,
        charge_during_breaks=False, interrupt_charging_mode=False,
    )


def make_wepastacks_params(partition=0, n_partitions=14):
    return SimulationParameters(
        use_case='wepastacks_bm',
        use_case_n_partitions=n_partitions,
        use_case_partition_to_use=partition,
        partition_by_week=True,
        n_agvs=40, n_cs=3,
        generate_orders=False, verbose=False, resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True, agv_speed=2, unit_distance=1.4,
        pallet_shift_penalty_factor=20,
        compute_feature_trackers=True, n_levels=3,
        battery_capacity=52, charging_thresholds=WEPA_THRESHOLDS,
        charge_during_breaks=False, interrupt_charging_mode=False,
    )


def make_env(params, partition, reward_setting=8):
    return SlapEnv(
        params, seeds=[SEED], partitions=[partition],
        logger='',
        state_converter=FeatureConverterCharging(
            FEATURES, reward_setting=reward_setting, decision_mode="charging_check"),
        action_converters=[
            BatchFIFO(),
            ClosestOpenLocation(very_greedy=False),
            FixedChargePolicy(100),
        ],
    )


def make_env_non_rl(params, partition):
    """Create env without state_converter (non-RL mode) for use with
    actual ChargingStrategy classes that return charging durations."""
    return SlapEnv(
        params, seeds=[SEED], partitions=[partition],
        logger='',
        action_converters=[
            BatchFIFO(),
            ClosestOpenLocation(very_greedy=False),
            FixedChargePolicy(100),
        ],
    )


def fixed_threshold_20_to_40(obs, env):
    """Maps to FixedThreshold(20, 40): charge to ≥40 when battery ≤ 20.
    Action 0 universally means 'don't charge' (interface.py:544), so we
    skip index 0.  For CrossStacks (thresholds=[0,30,40,...]) this finds
    index 2 (threshold=40).  For WEPAStacks (thresholds=[40,50,60,70,80])
    this finds index 1 (threshold=50), the closest available target ≥40."""
    thresholds = env.core_env.state.params.charging_thresholds
    agv = env.core_env.state.agv_manager.agv_index[
        env.core_env.state.current_agv]
    if agv.battery <= 20:
        for i, th in enumerate(thresholds):
            if i > 0 and th >= 40:
                return i
        return len(thresholds) - 1
    return 0


def fixed_threshold_20_to_max(obs, env):
    """Maps to FixedThreshold(20, max): charge to max when battery ≤ 20.
    This is the paper's WORST heuristic (charge to full)."""
    thresholds = env.core_env.state.params.charging_thresholds
    agv = env.core_env.state.agv_manager.agv_index[
        env.core_env.state.current_agv]
    if agv.battery <= 20:
        return len(thresholds) - 1
    return 0


def highlow_20_40(obs, env):
    """Maps to HighLow(20, 40): charge to ≥40 when queue>0, to max when queue=0.
    Action 0 universally means 'don't charge' (interface.py:544), so we
    skip index 0 when searching for a charge target."""
    thresholds = env.core_env.state.params.charging_thresholds
    state = env.core_env.state
    agv = state.agv_manager.agv_index[state.current_agv]
    if agv.battery <= 20:
        queue = (state.trackers.n_queued_retrieval_orders
                 + state.trackers.n_queued_delivery_orders)
        if queue > 0:
            target = 40
        else:
            target = 100
        for i, th in enumerate(thresholds):
            if i > 0 and th >= target:
                return i
        return len(thresholds) - 1
    return 0


def run_episode(env, policy_fn, label=""):
    """Run one episode and collect all required metrics."""
    obs, _ = env.reset()
    done = False
    rewards = []
    n_charge_actions = 0
    n_total_actions = 0
    total_charging_time = 0.0
    depleted_time = 0.0
    max_delivery_queue = 0
    max_retrieval_queue = 0
    sum_available = 0
    sum_working = 0
    sum_charging = 0
    sum_depleted = 0
    n_snapshots = 0
    min_battery = 100.0
    final_batteries = {}
    t0 = time.time()

    while not done:
        state = env.core_env.state
        am = state.agv_manager
        t = state.trackers

        max_delivery_queue = max(max_delivery_queue, t.n_queued_delivery_orders)
        max_retrieval_queue = max(max_retrieval_queue, t.n_queued_retrieval_orders)
        sum_available += am.get_n_free_agvs()
        sum_working += am.get_n_busy_agvs()
        sum_charging += getattr(am, 'n_charging_agvs', 0)
        sum_depleted += am.get_n_depleted_agvs()
        n_snapshots += 1
        for agv in am.agv_index.values():
            min_battery = min(min_battery, agv.battery)

        action = policy_fn(obs, env)
        obs, reward, done, info, _ = env.step(action)
        rewards.append(reward)
        n_total_actions += 1
        if action > 0:
            n_charge_actions += 1

    wall_time = time.time() - t0
    s = env.core_env.state
    st = s.trackers
    am = s.agv_manager

    for aid, agv in sorted(am.agv_index.items()):
        final_batteries[aid] = float(agv.battery)

    return {
        'label': label,
        'order_count': st.n_active_orders + len(st.finished_orders),
        'completed': len(st.finished_orders),
        'sim_time': s.time,
        'avg_st': st.average_service_time,
        'n_rl_decisions': n_total_actions,
        'charge_share': n_charge_actions / max(1, n_total_actions),
        'total_charging_time': sum(
            len(q) for q in am.queued_charging_events.values()),
        'min_battery': min_battery,
        'final_batteries': final_batteries,
        'depleted_agvs': am.get_n_depleted_agvs(),
        'max_delivery_queue': max_delivery_queue,
        'max_retrieval_queue': max_retrieval_queue,
        'avg_available': sum_available / max(1, n_snapshots),
        'avg_working': sum_working / max(1, n_snapshots),
        'avg_charging': sum_charging / max(1, n_snapshots),
        'avg_depleted': sum_depleted / max(1, n_snapshots),
        'wall_time': wall_time,
        'undiscounted_reward': sum(rewards),
        'flow_time_area': st.flow_time_area,
        'total_service_time': st.total_service_time,
        'n_active_orders': st.n_active_orders,
    }


def run_episode_with_strategy(env, charging_strategy, label="",
                              max_decisions=None):
    """Run an episode using an actual ChargingStrategy class (non-RL mode).

    Unlike run_episode (which uses RL action indices), this runs the env
    without a state_converter and passes charging durations directly from
    the ChargingStrategy.get_action() method.  The flow-time reward is
    computed from trackers (sum(rewards) == -avg_st, already validated).
    """
    obs, _ = env.reset()
    done = False
    n_charge_actions = 0
    n_total_actions = 0
    max_delivery_queue = 0
    max_retrieval_queue = 0
    sum_available = 0
    sum_working = 0
    sum_charging = 0
    sum_depleted = 0
    n_snapshots = 0
    min_battery = 100.0
    final_batteries = {}
    t0 = time.time()

    while not done:
        if max_decisions is not None and n_total_actions >= max_decisions:
            break
        state = env.core_env.state
        decision_mode = env.core_env.decision_mode

        if decision_mode == "charging_check" or decision_mode == "charging":
            prev_event = env.core_env.previous_event
            agv_id = prev_event.agv_id if hasattr(prev_event, 'agv_id') else prev_event.agv.id
            action = charging_strategy.get_action(state, agv_id=agv_id)

            am = state.agv_manager
            t = state.trackers
            max_delivery_queue = max(max_delivery_queue, t.n_queued_delivery_orders)
            max_retrieval_queue = max(max_retrieval_queue, t.n_queued_retrieval_orders)
            sum_available += am.get_n_free_agvs()
            sum_working += am.get_n_busy_agvs()
            sum_charging += getattr(am, 'n_charging_agvs', 0)
            sum_depleted += am.get_n_depleted_agvs()
            n_snapshots += 1
            for agv in am.agv_index.values():
                min_battery = min(min_battery, agv.battery)
        else:
            raise ValueError(f"Unexpected decision mode: {decision_mode}")

        _, _, done, _, _ = env.step(action)
        n_total_actions += 1
        if action != 0 and action > 0:
            n_charge_actions += 1

    wall_time = time.time() - t0
    s = env.core_env.state
    st = s.trackers
    am = s.agv_manager

    for aid, agv in sorted(am.agv_index.items()):
        final_batteries[aid] = float(agv.battery)

    return {
        'label': label,
        'order_count': st.n_active_orders + len(st.finished_orders),
        'completed': len(st.finished_orders),
        'sim_time': s.time,
        'avg_st': st.average_service_time,
        'n_rl_decisions': n_total_actions,
        'charge_share': n_charge_actions / max(1, n_total_actions),
        'total_charging_time': sum(
            len(q) for q in am.queued_charging_events.values()),
        'min_battery': min_battery,
        'final_batteries': final_batteries,
        'depleted_agvs': am.get_n_depleted_agvs(),
        'max_delivery_queue': max_delivery_queue,
        'max_retrieval_queue': max_retrieval_queue,
        'avg_available': sum_available / max(1, n_snapshots),
        'avg_working': sum_working / max(1, n_snapshots),
        'avg_charging': sum_charging / max(1, n_snapshots),
        'avg_depleted': sum_depleted / max(1, n_snapshots),
        'wall_time': wall_time,
        'undiscounted_reward': -st.average_service_time,
        'flow_time_area': st.flow_time_area,
        'total_service_time': st.total_service_time,
        'n_active_orders': st.n_active_orders,
    }


def print_metrics(r):
    print(f"\n{'='*80}")
    print(f"  {r['label']}")
    print(f"{'='*80}")
    print(f"  Orders: {r['completed']}/{r['order_count']}  "
          f"Sim horizon: {r['sim_time']:.0f}s ({r['sim_time']/3600:.1f}h)")
    print(f"  Avg ST: {r['avg_st']:.1f}s")
    print(f"  RL decisions: {r['n_rl_decisions']}")
    print(f"  Charge share: {r['charge_share']:.3f}")
    print(f"  Min battery: {r['min_battery']:.1f}")
    fb = r['final_batteries']
    fb_str = ", ".join(f"AGV{i}:{v:.1f}" for i, v in
                       sorted(fb.items())[:7])
    print(f"  Final batteries: {fb_str}{'...' if len(fb) > 7 else ''}")
    print(f"  Max delivery Q: {r['max_delivery_queue']}")
    print(f"  Max retrieval Q: {r['max_retrieval_queue']}")
    print(f"  Avg available/working/charging/depleted: "
          f"{r['avg_available']:.1f}/{r['avg_working']:.1f}/"
          f"{r['avg_charging']:.1f}/{r['avg_depleted']:.1f}")
    print(f"  Wall time: {r['wall_time']:.1f}s")
    print(f"  Reward: {r['undiscounted_reward']:.4f}  "
          f"(expected: {-r['avg_st']:.4f})")
    print(f"  n_active_orders: {r['n_active_orders']}")


def main():
    # ========================================
    # CROSSSTACKS: partitions 0, 1, 2 + full
    # ========================================
    print("#" * 80)
    print("# CROSSSTACKS")
    print("#" * 80)

    cs_policies = [
        ("FixedTh(20,max)", fixed_threshold_20),
        ("Emergency-only", lambda obs, env: 0),
        ("Always-charge", lambda obs, env: len(env.core_env.state.params.charging_thresholds) - 1),
    ]

    cs_results = {}
    for pt in range(3):
        for pname, pfn in cs_policies:
            label = f"CrossStacks pt={pt} {pname}"
            print(f"\n>>> {label}")
            params = make_crossstacks_params(partition=pt, n_partitions=3)
            env = make_env(params, pt)
            r = run_episode(env, pfn, label)
            print_metrics(r)
            cs_results[label] = r

    # Full unpartitioned stream (no partition_by_week, single partition)
    for pname, pfn in cs_policies:
        label = f"CrossStacks FULL {pname}"
        print(f"\n>>> {label}")
        params = SimulationParameters(
            use_case='crossstacks_bm',
            use_case_n_partitions=1,
            use_case_partition_to_use=0,
            partition_by_week=False,
            n_agvs=7, n_cs=4, generate_orders=False, verbose=False,
            resetting=True,
            initial_pallets_storage_strategy=ClosestOpenLocation(),
            pure_lanes=False, agv_speed=1.2, unit_distance=1.1,
            pallet_shift_penalty_factor=90, material_handling_time=45,
            compute_feature_trackers=True, n_levels=1,
            battery_capacity=100, charging_thresholds=THRESHOLDS,
            door_to_door=True, agv_forks=1,
            charge_during_breaks=False, interrupt_charging_mode=False,
        )
        env = make_env(params, 0)
        r = run_episode(env, pfn, label)
        print_metrics(r)
        cs_results[label] = r

    # ========================================
    # WEPASTACKS: selected partitions
    # ========================================
    print("\n\n" + "#" * 80)
    print("# WEPASTACKS")
    print("#" * 80)

    wepa_policies = [
        ("FixedTh(20,max)", fixed_threshold_20),
        ("Emergency-only", lambda obs, env: 0),
        ("Always-charge", lambda obs, env: len(env.core_env.state.params.charging_thresholds) - 1),
    ]

    wepa_results = {}
    # The paper used weeks 3,4,6,13 for training. Evaluate a subset for time.
    for pt in [0, 3, 6, 12]:
        for pname, pfn in wepa_policies:
            label = f"WEPAStacks pt={pt} {pname}"
            print(f"\n>>> {label}")
            try:
                params = make_wepastacks_params(partition=pt, n_partitions=13)
                env = make_env(params, pt)
                r = run_episode(env, pfn, label)
                print_metrics(r)
                wepa_results[label] = r
            except Exception as e:
                print(f"  ERROR: {e}")
                wepa_results[label] = {'label': label, 'error': str(e)}

    # Summary tables
    print("\n\n" + "=" * 120)
    print("CROSSSTACKS SUMMARY")
    print("=" * 120)
    print(f"{'Episode':<35} {'Policy':<15} {'Orders':<8} {'AvgST':<10} "
          f"{'Charge%':<8} {'RLdec':<8} {'WallT':<8}")
    print("-" * 120)
    for label, r in cs_results.items():
        if 'error' in r:
            continue
        parts = label.split()
        ep = " ".join(parts[:-1])
        pol = parts[-1]
        print(f"{ep:<35} {pol:<15} {r['completed']:<8} "
              f"{r['avg_st']:<10.1f} {r['charge_share']*100:<8.1f} "
              f"{r['n_rl_decisions']:<8} {r['wall_time']:<8.1f}")

    print("\n" + "=" * 120)
    print("WEPASTACKS SUMMARY")
    print("=" * 120)
    print(f"{'Episode':<35} {'Policy':<15} {'Orders':<8} {'AvgST':<10} "
          f"{'Charge%':<8} {'RLdec':<8} {'WallT':<8}")
    print("-" * 120)
    for label, r in wepa_results.items():
        if 'error' in r:
            print(f"{label:<50} ERROR: {r['error']}")
            continue
        parts = label.split()
        ep = " ".join(parts[:-1])
        pol = parts[-1]
        print(f"{ep:<35} {pol:<15} {r['completed']:<8} "
              f"{r['avg_st']:<10.1f} {r['charge_share']*100:<8.1f} "
              f"{r['n_rl_decisions']:<8} {r['wall_time']:<8.1f}")

    # Reward validation
    print("\n\n" + "=" * 80)
    print("REWARD VALIDATION: sum(rewards) == -avg_st")
    print("=" * 80)
    for label, r in {**cs_results, **wepa_results}.items():
        if 'error' in r:
            continue
        diff = r['undiscounted_reward'] + r['avg_st']
        print(f"  {label:<50} diff={diff:.6f}")


if __name__ == "__main__":
    main()

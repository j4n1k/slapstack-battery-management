"""Run CrossStacks diagnostic: all partitions + full stream, 4 policies."""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.diagnose_tradeoff import (
    make_crossstacks_params, make_env, run_episode, print_metrics,
    fixed_threshold_20_to_40, fixed_threshold_20_to_max, highlow_20_40,
    SEED, FEATURES,
)
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack import SlapEnv


def make_env_full(params, reward_setting=8):
    return SlapEnv(
        params, seeds=[SEED], partitions=[None],
        logger="",
        state_converter=FeatureConverterCharging(
            FEATURES, reward_setting=reward_setting, decision_mode="charging_check"),
        action_converters=[
            BatchFIFO(),
            ClosestOpenLocation(very_greedy=False),
            FixedChargePolicy(100),
        ],
    )


def main():
    cs_policies = [
        ("FixedTh(20,40)", fixed_threshold_20_to_40),
        ("FixedTh(20,max)", fixed_threshold_20_to_max),
        ("Emergency-only", lambda obs, env: 0),
        ("Always-charge",
         lambda obs, env: len(env.core_env.state.params.charging_thresholds) - 1),
        ("HighLow(20,40)", highlow_20_40),
    ]

    cs_results = {}
    for pt in range(3):
        for pname, pfn in cs_policies:
            label = f"CrossStacks pt={pt} {pname}"
            print(f">>> {label}")
            params = make_crossstacks_params(partition=pt, n_partitions=3)
            env = make_env(params, pt)
            r = run_episode(env, pfn, label)
            print_metrics(r)
            cs_results[label] = r

    for pname, pfn in cs_policies:
        label = f"CrossStacks FULL {pname}"
        print(f">>> {label}")
        params = SimulationParameters(
            use_case="crossstacks_bm", use_case_n_partitions=1,
            use_case_partition_to_use=0, partition_by_week=False,
            n_agvs=7, n_cs=4, generate_orders=False, verbose=False,
            resetting=True,
            initial_pallets_storage_strategy=ClosestOpenLocation(),
            pure_lanes=False, agv_speed=1.2, unit_distance=1.1,
            pallet_shift_penalty_factor=90, material_handling_time=45,
            compute_feature_trackers=True, n_levels=1,
            battery_capacity=100,
            charging_thresholds=[0, 30, 40, 50, 60, 70, 80, 90, 100],
            door_to_door=True, agv_forks=1,
            charge_during_breaks=False, interrupt_charging_mode=False)
        env = make_env_full(params, reward_setting=8)
        r = run_episode(env, pfn, label)
        print_metrics(r)
        cs_results[label] = r

    print()
    print("=" * 130)
    print("CROSSSTACKS SUMMARY")
    print("=" * 130)
    hdr = (f"{'Episode':<30} {'Policy':<18} {'Orders':<8} {'AvgST':<10} "
           f"{'Charge%':<8} {'RLdec':<8} {'WallT':<8} {'MinBatt':<8}")
    print(hdr)
    print("-" * 130)
    for label, r in cs_results.items():
        parts = label.rsplit(" ", 1)
        ep = parts[0]
        pol = parts[1] if len(parts) > 1 else ""
        print(f"{ep:<30} {pol:<18} {r['completed']:<8} "
              f"{r['avg_st']:<10.1f} {r['charge_share']*100:<8.1f} "
              f"{r['n_rl_decisions']:<8} {r['wall_time']:<8.1f} "
              f"{r['min_battery']:<8.1f}")

    print("\n" + "=" * 80)
    print("REWARD VALIDATION")
    print("=" * 80)
    for label, r in cs_results.items():
        diff = r["undiscounted_reward"] + r["avg_st"]
        print(f"  {label:<50} diff={diff:.6f}")


if __name__ == "__main__":
    main()

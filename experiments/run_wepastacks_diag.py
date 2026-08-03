"""Run WEPAStacks diagnostic: selected partitions, 4 policies."""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.diagnose_tradeoff import (
    make_wepastacks_params, make_env, run_episode, print_metrics,
    fixed_threshold_20_to_40, fixed_threshold_20_to_max, highlow_20_40,
)


def main():
    wepa_policies = [
        ("FixedTh(20,40)", fixed_threshold_20_to_40),
        ("FixedTh(20,max)", fixed_threshold_20_to_max),
        ("Emergency-only", lambda obs, env: 0),
        ("Always-charge",
         lambda obs, env: len(env.core_env.state.params.charging_thresholds) - 1),
        ("HighLow(20,40)", highlow_20_40),
    ]

    wepa_results = {}
    for pt in [0, 3, 6, 12]:
        for pname, pfn in wepa_policies:
            label = f"WEPAStacks pt={pt} {pname}"
            print(f">>> {label}")
            try:
                params = make_wepastacks_params(partition=pt, n_partitions=14)
                env = make_env(params, pt)
                r = run_episode(env, pfn, label)
                print_metrics(r)
                wepa_results[label] = r
            except Exception as e:
                print(f"  ERROR: {e}")
                wepa_results[label] = {"label": label, "error": str(e)}

    print()
    print("=" * 130)
    print("WEPASTACKS SUMMARY")
    print("=" * 130)
    hdr = (f"{'Episode':<30} {'Policy':<18} {'Orders':<8} {'AvgST':<10} "
           f"{'Charge%':<8} {'RLdec':<8} {'WallT':<8} {'MinBatt':<8}")
    print(hdr)
    print("-" * 130)
    for label, r in wepa_results.items():
        if "error" in r:
            print(f"{label:<50} ERROR: {r['error']}")
            continue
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
    for label, r in wepa_results.items():
        if "error" in r:
            continue
        diff = r["undiscounted_reward"] + r["avg_st"]
        print(f"  {label:<50} diff={diff:.6f}")


if __name__ == "__main__":
    main()

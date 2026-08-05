"""Run the canonical charging-policy heuristics (non-RL strategy mode).

This is the single canonical way to run the implemented charging
heuristics for the battery-management use cases.  It runs the ACTUAL
``ChargingStrategy`` classes from ``slapstack_controls/charging_policies``
(``FixedThreshold``, ``HighLow``, ``FixedChargePolicy``, ``Opportunistic``)
through the non-RL simulation loop
(``diagnose_tradeoff.run_episode_with_strategy``), so the results reflect the
implemented strategies rather than any reimplementation of their logic.

The environment uses the established per-use-case parameters
(``diagnose_tradeoff.make_wepastacks_params`` / ``make_crossstacks_params``);
only the charging control differs (canonical strategy instead of the RL
agent), so service time and charging behavior are directly comparable with
the RL model's deterministic evaluations (``trainer.py`` / its
``eval_results.jsonl`` output).

Usage::

    uv run python experiments/rl/charging_strategy_compare.py \
        --use-case wepastacks_bm --partitions 2 4 6 8 10 12

The optional ``--max-decisions`` cap is for smoke tests only.
"""
import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from slapstack_controls.charging_policies import (
    FixedChargePolicy, FixedThreshold, HighLow, Opportunistic)

from experiments.diagnose_tradeoff import (
    make_crossstacks_params, make_env_non_rl, make_wepastacks_params,
    run_episode_with_strategy)


def make_strategies():
    return [
        ("FixedThreshold(20,40)", FixedThreshold(20, 40)),
        ("FixedThreshold(20,60)", FixedThreshold(20, 60)),
        ("FixedThreshold(20,80)", FixedThreshold(20, 80)),
        ("FixedThreshold(20,100)", FixedThreshold(20, 100)),
        ("HighLow(20,40)", HighLow(20, 40)),
        ("FixedChargePolicy(100)", FixedChargePolicy(100)),
        ("Opportunistic(20,40)", Opportunistic(20, 40)),
    ]


def make_params(use_case, partition, n_partitions):
    if use_case == "wepastacks_bm":
        return make_wepastacks_params(partition=partition,
                                      n_partitions=n_partitions)
    if use_case == "crossstacks_bm":
        return make_crossstacks_params(partition=partition,
                                       n_partitions=n_partitions)
    raise ValueError(f"Unknown use case: {use_case}")


def print_row(r):
    print(f"  orders={r['completed']}/{r['order_count']} "
          f"avg_st={r['avg_st']:.1f}s "
          f"charge%={r['charge_share']*100:.1f} "
          f"charge_s={r['total_charging_time']:.0f} "
          f"depleted_s={r['depleted_agvs']:.0f} "
          f"wall={r['wall_time']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--use-case", type=str, default="wepastacks_bm",
                        choices=["wepastacks_bm", "crossstacks_bm"])
    parser.add_argument("--partitions", type=int, nargs="+",
                        default=[2, 4, 6, 8, 10, 12])
    parser.add_argument("--n-partitions", type=int, default=14)
    parser.add_argument("--max-decisions", type=int, default=None,
                        help="Optional cap on decisions per episode "
                             "(smoke tests only)")
    args = parser.parse_args()

    summary = []
    for pt in args.partitions:
        params = make_params(args.use_case, pt, args.n_partitions)
        for label, strategy in make_strategies():
            print(f"\n>>> {label} pt={pt} ...", flush=True)
            env = make_env_non_rl(params, pt)
            r = run_episode_with_strategy(
                env, strategy, label=label, max_decisions=args.max_decisions)
            print_row(r)
            summary.append({"partition": pt, "policy": label, **r})

    print(f"\n{'=' * 88}\n  SUMMARY\n{'=' * 88}")
    hdr = (f"{'pt':<4} {'policy':<22} {'orders':<10} {'avg_st':<10} "
           f"{'charge%':<9} {'charge_s':<10} {'depleted':<10} {'wall':<8}")
    print(hdr)
    print("-" * len(hdr))
    for r in summary:
        print(f"{r['partition']:<4} {r['policy']:<22} "
              f"{str(r['completed']):<10} {r['avg_st']:<10.1f} "
              f"{r['charge_share']*100:<9.1f} "
              f"{r['total_charging_time']:<10.0f} "
              f"{r['depleted_agvs']:<10.0f} "
              f"{r['wall_time']:<8.1f}")


if __name__ == "__main__":
    main()

"""Analyze trained RL model charging behavior across partitions.

Runs full episodes with a trained PPO model and collects per-decision
telemetry to answer:
  1. When and how often does the model charge?
  2. How does behavior differ across partitions (e.g. pt=3 vs pt=6)?
  3. Why does proactive charging help on some partitions but not others?

Usage:
  uv run python experiments/rl/analyze_model_behavior.py \
      --model-path experiments/rl/logs/20260803_114033_3cs-40agv-14-wepastacks_bm/PPO/best_model.zip \
      --use-case wepastacks_bm \
      --partitions 3 6 12

Outputs per-partition analysis tables and a cross-partition comparison.
Saves a CSV with per-decision telemetry for post-hoc analysis.
"""
import argparse
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.diagnose_tradeoff import make_wepastacks_params, make_crossstacks_params, make_env
from sb3_contrib import MaskablePPO


def load_model(model_path: str, device: str = "cpu") -> MaskablePPO:
    return MaskablePPO.load(model_path, device=device)


def make_params(use_case: str, partition: int, n_partitions: int):
    if use_case == "wepastacks_bm":
        return make_wepastacks_params(partition=partition, n_partitions=n_partitions)
    elif use_case == "crossstacks_bm":
        return make_crossstacks_params(partition=partition, n_partitions=n_partitions)
    else:
        raise ValueError(f"Unknown use case: {use_case}")


def run_diagnostic_episode(env, model, thresholds, label=""):
    """Run one full episode with the PPO model, collecting per-decision telemetry.

    Returns:
        decisions_df: per-decision DataFrame
        fleet_samples: fleet battery stats sampled every 500 steps
        summary: dict with episode-level metrics
    """
    obs, _ = env.reset()
    done = False
    rewards = []

    decisions = []
    fleet_samples = []
    n_emergency = 0
    n_charge = 0
    n_total = 0
    t0 = time.time()

    step = 0
    while not done:
        state = env.core_env.state
        am = state.agv_manager
        t = state.trackers

        agv_id = state.current_agv
        agv = am.agv_index.get(agv_id) if agv_id is not None else None
        battery = float(agv.battery) if agv else 0.0

        all_batteries = [float(a.battery) for a in am.agv_index.values()]
        batt_mean = float(np.mean(all_batteries)) if all_batteries else 0.0
        batt_std = float(np.std(all_batteries)) if all_batteries else 0.0
        batt_min = float(np.min(all_batteries)) if all_batteries else 0.0
        batt_max = float(np.max(all_batteries)) if all_batteries else 0.0
        n_below_20 = sum(1 for b in all_batteries if b < 20)
        n_below_30 = sum(1 for b in all_batteries if b < 30)

        n_depleted = am.get_n_depleted_agvs()
        n_charging = am.n_charging_agvs
        n_free = am.get_n_free_agvs()
        n_busy = am.get_n_busy_agvs()
        n_queued_delivery = t.n_queued_delivery_orders
        n_queued_retrieval = t.n_queued_retrieval_orders

        masks = env.valid_action_mask()
        action, _ = model.predict(obs, action_masks=masks, deterministic=True)
        action = int(action)

        is_emergency = (action == 0 and battery < 20)
        if is_emergency:
            n_emergency += 1
        if action > 0:
            n_charge += 1
        n_total += 1

        decisions.append({
            "step": step,
            "sim_time": state.time,
            "action": action,
            "threshold": thresholds[action] if action < len(thresholds) else None,
            "battery": battery,
            "is_emergency": is_emergency,
            "n_depleted": n_depleted,
            "n_charging": n_charging,
            "n_free": n_free,
            "n_busy": n_busy,
            "n_queued_delivery": n_queued_delivery,
            "n_queued_retrieval": n_queued_retrieval,
            "batt_mean": batt_mean,
            "batt_std": batt_std,
            "batt_min": batt_min,
            "batt_max": batt_max,
            "n_below_20": n_below_20,
            "n_below_30": n_below_30,
            "avg_st": t.average_service_time,
            "n_finished": len(t.finished_orders),
        })

        if step % 500 == 0:
            fleet_samples.append({
                "step": step,
                "sim_time": state.time,
                "batt_mean": batt_mean,
                "batt_std": batt_std,
                "batt_min": batt_min,
                "batt_max": batt_max,
                "n_below_20": n_below_20,
                "n_below_30": n_below_30,
                "n_depleted": n_depleted,
                "n_charging": n_charging,
                "n_free": n_free,
                "n_busy": n_busy,
                "n_queued_delivery": n_queued_delivery,
                "n_queued_retrieval": n_queued_retrieval,
                "avg_st": t.average_service_time,
                "n_finished": len(t.finished_orders),
            })

        obs, reward, done, info, _ = env.step(action)
        rewards.append(reward)
        step += 1

    wall_time = time.time() - t0
    s = env.core_env.state
    st = s.trackers

    decisions_df = pd.DataFrame(decisions)
    fleet_df = pd.DataFrame(fleet_samples)

    summary = {
        "label": label,
        "completed": len(st.finished_orders),
        "order_count": st.n_active_orders + len(st.finished_orders),
        "sim_time": s.time,
        "avg_st": st.average_service_time,
        "n_decisions": n_total,
        "n_charge": n_charge,
        "n_emergency": n_emergency,
        "charge_share": n_charge / max(1, n_total),
        "emergency_share": n_emergency / max(1, n_total),
        "undiscounted_reward": sum(rewards),
        "wall_time": wall_time,
        "min_battery": float(decisions_df["battery"].min()) if len(decisions_df) else 0,
    }

    return decisions_df, fleet_df, summary


def analyze_partition(decisions_df, fleet_df, summary, thresholds, label):
    """Print detailed analysis for one partition."""
    print(f"\n{'=' * 90}")
    print(f"  {label}")
    print(f"{'=' * 90}")

    print(f"\n  Episode: {summary['completed']}/{summary['order_count']} orders, "
          f"Avg ST = {summary['avg_st']:.1f}s, "
          f"sim time = {summary['sim_time']/3600:.1f}h, "
          f"wall = {summary['wall_time']:.1f}s")
    print(f"  Reward validation: sum(R) = {summary['undiscounted_reward']:.4f} "
          f"(expected {-summary['avg_st']:.4f}, "
          f"diff = {summary['undiscounted_reward'] + summary['avg_st']:.6f})")

    print(f"\n  --- Action distribution ---")
    action_counts = Counter(decisions_df["action"])
    total = len(decisions_df)
    print(f"  {'Action':<10} {'Threshold':<12} {'Count':<8} {'Share':<8} {'Mean batt':<12} {'Mean ST':<12}")
    print(f"  {'-'*10} {'-'*12} {'-'*8} {'-'*8} {'-'*12} {'-'*12}")
    for a in sorted(action_counts.keys()):
        subset = decisions_df[decisions_df["action"] == a]
        thr = thresholds[a] if a < len(thresholds) else "?"
        count = action_counts[a]
        share = count / total * 100
        mean_batt = subset["battery"].mean()
        mean_st = subset["avg_st"].mean()
        print(f"  {a:<10} {str(thr):<12} {count:<8} {share:<8.2f} {mean_batt:<12.1f} {mean_st:<12.1f}")

    print(f"\n  --- Battery at decision time ---")
    charge_decisions = decisions_df[decisions_df["action"] > 0]
    dont_charge = decisions_df[decisions_df["action"] == 0]
    emergency = decisions_df[decisions_df["is_emergency"]]

    print(f"  Don't-charge (action=0):  n={len(dont_charge):<6d} mean_batt={dont_charge['battery'].mean():.1f}%  "
          f"min={dont_charge['battery'].min():.1f}%  max={dont_charge['battery'].max():.1f}%")
    if len(charge_decisions) > 0:
        print(f"  Charge (action>0):         n={len(charge_decisions):<6d} mean_batt={charge_decisions['battery'].mean():.1f}%  "
              f"min={charge_decisions['battery'].min():.1f}%  max={charge_decisions['battery'].max():.1f}%")
    else:
        print(f"  Charge (action>0):         n=0")
    print(f"  Emergency (act=0,batt<20): n={len(emergency):<6d} mean_batt={emergency['battery'].mean() if len(emergency) else 0:.1f}%")

    print(f"\n  --- Battery bins at charge decisions ---")
    if len(charge_decisions) > 0:
        bins = [0, 20, 30, 40, 50, 60, 80, 100]
        labels = ["<20", "20-30", "30-40", "40-50", "50-60", "60-80", "80+"]
        charge_decisions = charge_decisions.copy()
        charge_decisions["batt_bin"] = pd.cut(charge_decisions["battery"], bins=bins, labels=labels, right=False)
        bin_counts = charge_decisions["batt_bin"].value_counts().sort_index()
        for blabel, count in bin_counts.items():
            pct = count / len(charge_decisions) * 100
            bar = "#" * int(pct / 2)
            print(f"  {str(blabel):<10}: {count:<5d} ({pct:5.1f}%) {bar}")

    print(f"\n  --- Timing: when do charges happen? ---")
    if len(charge_decisions) > 0 and summary["sim_time"] > 0:
        charge_decisions_copy = charge_decisions.copy()
        total_sim_time = summary["sim_time"]
        charge_decisions_copy["time_frac"] = charge_decisions_copy["sim_time"] / total_sim_time
        time_bins = [0, 0.25, 0.5, 0.75, 1.01]
        time_labels = ["0-25%", "25-50%", "50-75%", "75-100%"]
        charge_decisions_copy["time_bin"] = pd.cut(charge_decisions_copy["time_frac"],
                                                    bins=time_bins, labels=time_labels, right=False)
        time_counts = charge_decisions_copy["time_bin"].value_counts().sort_index()
        for tlabel, count in time_counts.items():
            pct = count / len(charge_decisions) * 100
            print(f"  {tlabel:<10}: {count:<5d} ({pct:5.1f}%)")

    print(f"\n  --- Workload context at decisions ---")
    print(f"  {'Decision':<20} {'Mean queue ret':<16} {'Mean queue del':<16} {'Mean free':<12} {'Mean depleted':<14} {'Mean charging':<14}")
    print(f"  {'-'*20} {'-'*16} {'-'*16} {'-'*12} {'-'*14} {'-'*14}")
    if len(charge_decisions) > 0:
        print(f"  {'Charge (act>0)':<20} {charge_decisions['n_queued_retrieval'].mean():<16.1f} "
              f"{charge_decisions['n_queued_delivery'].mean():<16.1f} "
              f"{charge_decisions['n_free'].mean():<12.1f} "
              f"{charge_decisions['n_depleted'].mean():<14.1f} "
              f"{charge_decisions['n_charging'].mean():<14.1f}")
    dc_label = "Don't charge"
    print(f"  {dc_label:<20} {dont_charge['n_queued_retrieval'].mean():<16.1f} "
          f"{dont_charge['n_queued_delivery'].mean():<16.1f} "
          f"{dont_charge['n_free'].mean():<12.1f} "
          f"{dont_charge['n_depleted'].mean():<14.1f} "
          f"{dont_charge['n_charging'].mean():<14.1f}")

    print(f"\n  --- Fleet battery evolution (sampled every 500 steps) ---")
    if len(fleet_df) > 0:
        n_show = min(len(fleet_df), 12)
        step_stride = max(1, len(fleet_df) // n_show)
        print(f"  {'Step':<8} {'SimT(h)':<10} {'Batt mean':<12} {'Batt min':<12} {'Below20':<10} {'Below30':<10} {'Charging':<10} {'Depleted':<10} {'Avg ST':<12}")
        print(f"  {'-'*8} {'-'*10} {'-'*12} {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")
        for _, row in fleet_df.iloc[::step_stride].iterrows():
            print(f"  {int(row['step']):<8} {row['sim_time']/3600:<10.1f} "
                  f"{row['batt_mean']:<12.1f} {row['batt_min']:<12.1f} "
                  f"{int(row['n_below_20']):<10} {int(row['n_below_30']):<10} "
                  f"{row['n_charging']:<10.1f} {row['n_depleted']:<10.1f} "
                  f"{row['avg_st']:<12.1f}")

    print(f"\n  --- Depletion pressure ---")
    if len(fleet_df) > 0:
        print(f"  Mean batt (episode avg):  {fleet_df['batt_mean'].mean():.1f}%")
        print(f"  Min batt (episode min):   {fleet_df['batt_min'].min():.1f}%")
        print(f"  Max AGVs below 20 at once: {int(fleet_df['n_below_20'].max())}")
        print(f"  Max AGVs below 30 at once: {int(fleet_df['n_below_30'].max())}")
        print(f"  Max AGVs charging at once: {fleet_df['n_charging'].max():.0f}")
        print(f"  Max AGVs depleted at once:  {fleet_df['n_depleted'].max():.0f}")
        print(f"  Max retrieval queue:        {fleet_df['n_queued_retrieval'].max():.0f}")
        print(f"  Max delivery queue:         {fleet_df['n_queued_delivery'].max():.0f}")

    return summary


def compare_partitions(all_summaries, all_decisions, all_fleet, thresholds, use_case):
    """Print cross-partition comparison to explain behavioral differences."""
    print(f"\n{'=' * 90}")
    print(f"  CROSS-PARTITION COMPARISON ({use_case})")
    print(f"{'=' * 90}")

    print(f"\n  --- Summary ---")
    print(f"  {'Partition':<12} {'Orders':<10} {'Avg ST':<10} {'Charge%':<10} {'Emerg%':<10} {'SimT(h)':<10} {'Min batt':<10}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for s in all_summaries:
        print(f"  {s['label']:<12} {s['completed']:<10} {s['avg_st']:<10.1f} "
              f"{s['charge_share']*100:<10.2f} {s['emergency_share']*100:<10.2f} "
              f"{s['sim_time']/3600:<10.1f} {s['min_battery']:<10.1f}")

    print(f"\n  --- Workload intensity ---")
    print(f"  {'Partition':<12} {'Orders':<10} {'SimT(h)':<10} {'Orders/h':<12} {'Max ret Q':<12} {'Max del Q':<12}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*12} {'-'*12} {'-'*12}")
    for s, fleet in zip(all_summaries, all_fleet):
        if len(fleet) > 0:
            orders_per_h = s["completed"] / (s["sim_time"] / 3600)
            print(f"  {s['label']:<12} {s['completed']:<10} {s['sim_time']/3600:<10.1f} "
                  f"{orders_per_h:<12.1f} {fleet['n_queued_retrieval'].max():<12.0f} "
                  f"{fleet['n_queued_delivery'].max():<12.0f}")

    print(f"\n  --- Depletion pressure comparison ---")
    print(f"  {'Partition':<12} {'Batt mean':<12} {'Batt min':<12} {'Max below20':<14} {'Max depleted':<14} {'Max charging':<14}")
    print(f"  {'-'*12} {'-'*12} {'-'*12} {'-'*14} {'-'*14} {'-'*14}")
    for s, fleet in zip(all_summaries, all_fleet):
        if len(fleet) > 0:
            print(f"  {s['label']:<12} {fleet['batt_mean'].mean():<12.1f} "
                  f"{fleet['batt_min'].min():<12.1f} "
                  f"{int(fleet['n_below_20'].max()):<14} "
                  f"{fleet['n_depleted'].max():<14.0f} "
                  f"{fleet['n_charging'].max():<14.0f}")

    print(f"\n  --- Action distribution comparison ---")
    print(f"  {'Partition':<12}", end="")
    for a in range(len(thresholds)):
        print(f" act={a}({thresholds[a]})", end="")
        if a < len(thresholds) - 1:
            print(f"  ", end="")
    print()
    for s, dec in zip(all_summaries, all_decisions):
        print(f"  {s['label']:<12}", end="")
        action_counts = Counter(dec["action"])
        total = len(dec)
        for a in range(len(thresholds)):
            share = action_counts.get(a, 0) / total * 100
            print(f" {share:>6.1f}%", end="")
        print()

    print(f"\n  --- Battery at charge decisions ---")
    print(f"  {'Partition':<12} {'n_charge':<10} {'Mean batt':<12} {'Median batt':<14} {'Min batt':<12} {'Max batt':<12}")
    print(f"  {'-'*12} {'-'*10} {'-'*12} {'-'*14} {'-'*12} {'-'*12}")
    for s, dec in zip(all_summaries, all_decisions):
        charge_dec = dec[dec["action"] > 0]
        if len(charge_dec) > 0:
            print(f"  {s['label']:<12} {len(charge_dec):<10} "
                  f"{charge_dec['battery'].mean():<12.1f} "
                  f"{charge_dec['battery'].median():<14.1f} "
                  f"{charge_dec['battery'].min():<12.1f} "
                  f"{charge_dec['battery'].max():<12.1f}")
        else:
            print(f"  {s['label']:<12} {0:<10}  (no charge decisions)")

    print(f"\n  --- Emergency charging ---")
    print(f"  {'Partition':<12} {'n_emergency':<14} {'Emerg%':<10} {'Mean batt at emerg':<18}")
    print(f"  {'-'*12} {'-'*14} {'-'*10} {'-'*18}")
    for s, dec in zip(all_summaries, all_decisions):
        emerg = dec[dec["is_emergency"]]
        if len(emerg) > 0:
            print(f"  {s['label']:<12} {len(emerg):<14} "
                  f"{s['emergency_share']*100:<10.2f} "
                  f"{emerg['battery'].mean():<18.1f}")
        else:
            print(f"  {s['label']:<12} {0:<14} {0:<10.2f} {'n/a':<18}")


def main():
    parser = argparse.ArgumentParser(description="Analyze trained RL model charging behavior")
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to trained model .zip file")
    parser.add_argument("--use-case", type=str, default="wepastacks_bm",
                        choices=["wepastacks_bm", "crossstacks_bm"],
                        help="Use case to evaluate")
    parser.add_argument("--partitions", type=int, nargs="+", default=[3, 6, 12],
                        help="Partitions to evaluate")
    parser.add_argument("--n-partitions", type=int, default=14,
                        help="Total number of partitions (for partition_by_week)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for CSV files (default: no save)")
    args = parser.parse_args()

    print("=" * 90)
    print("  RL MODEL BEHAVIOR ANALYSIS")
    print("=" * 90)
    print(f"  Model: {args.model_path}")
    print(f"  Use case: {args.use_case}")
    print(f"  Partitions: {args.partitions}")

    model = load_model(args.model_path)

    if args.use_case == "wepastacks_bm":
        thresholds = [0, 40, 50, 60, 70, 80]
    else:
        thresholds = [0, 30, 40, 50, 60, 70, 80, 90, 100]

    all_summaries = []
    all_decisions = []
    all_fleet = []

    for pt in args.partitions:
        label = f"pt={pt}"
        print(f"\n>>> Running {label}...")
        params = make_params(args.use_case, partition=pt, n_partitions=args.n_partitions)
        env = make_env(params, pt, reward_setting=8)
        decisions_df, fleet_df, summary = run_diagnostic_episode(
            env, model, thresholds, label=label)
        analyze_partition(decisions_df, fleet_df, summary, thresholds, label)
        all_summaries.append(summary)
        all_decisions.append(decisions_df)
        all_fleet.append(fleet_df)

        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            decisions_df.to_csv(
                os.path.join(args.output_dir, f"decisions_{args.use_case}_pt{pt}.csv"),
                index=False)
            fleet_df.to_csv(
                os.path.join(args.output_dir, f"fleet_{args.use_case}_pt{pt}.csv"),
                index=False)

    if len(all_summaries) > 1:
        compare_partitions(all_summaries, all_decisions, all_fleet, thresholds, args.use_case)

    print(f"\n{'=' * 90}")
    print("  DONE")
    print(f"{'=' * 90}")


if __name__ == "__main__":
    main()

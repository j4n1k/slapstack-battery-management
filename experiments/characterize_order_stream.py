"""Characterize the raw order stream and weekly partitions of a use case.

Read-only, deterministic statistics over the real order data used to build
partitioned episodes: order volume and delivery/retrieval split, the arrival
process (inter-arrival gaps, hourly dispersion), intra-week periodicity,
SKU and source/sink structure, batch-id structure, and the consistency of
the partition fill-level snapshots with the order stream.

Purpose: inform data-generation and train/validation design (see the
"Order-stream characterization" section of docs/rl/wepastacks_battery_management.md).
It is a standalone analysis script - not a test and not part of the RL suite.

Order schema (6-field): [type, sku, arrival_time, source_sink, batch, period].
``batch`` is a batch *identifier*, not a quantity: the simulation moves one
pallet per order (see core.py create_orders_from_list and core_events.py), so
the fill-level replay of delivery +1 / retrieval -1 is consistent with the
simulation.

Usage::

    uv run python experiments/characterize_order_stream.py --use-case wepastacks_bm
    uv run python experiments/characterize_order_stream.py --use-case crossstacks_bm

Writes a JSON summary to experiments/outputs/order_stream_stats/<use-case>.json
(regenerable, gitignored) and prints a human-readable report to stdout.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np


def _use_case_root(use_case):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(
        here, "1_environment", "slapstack", "slapstack",
        "use_cases", use_case)


def load_orders(use_case):
    with open(os.path.join(_use_case_root(use_case), "2_orders.json")) as f:
        return json.load(f)


def load_partitions(use_case):
    root = os.path.join(_use_case_root(use_case), "partitions")
    files = sorted(int(p.split("_")[0]) for p in os.listdir(root)
                   if p.endswith("_partition_orders.json"))
    return {pt: json.load(open(os.path.join(root, f"{pt}_partition_orders.json")))
            for pt in files}


def load_fills(use_case):
    root = os.path.join(_use_case_root(use_case), "partitions")
    files = sorted(int(p.split("_")[0]) for p in os.listdir(root)
                   if p.endswith("_partition_fill_lvl.json"))
    fills = {}
    for k in files:
        with open(os.path.join(root, f"{k}_partition_fill_lvl.json")) as f:
            fills[k] = {int(sku): v for sku, v in json.load(f).items()}
    return fills


def quantiles(a, ps=(0.25, 0.5, 0.75, 0.9)):
    return {f"p{int(100 * p)}": float(np.quantile(a, p)) for p in ps}


def inter_arrival_stats(orders):
    ts = sorted(float(o[2]) for o in orders)
    gaps = np.diff(np.asarray(ts))
    n_zero = int((gaps == 0).sum())
    nz = gaps[gaps > 0]
    n = len(gaps)
    nonzero_mean = float(nz.mean()) if len(nz) else 0.0
    out = {
        "n_gaps": n,
        "zero_gap_fraction": float(n_zero / n) if n else 0.0,
        "gap_mean_s": float(gaps.mean()) if n else 0.0,
        "gap_std_s": float(gaps.std()) if n else 0.0,
        "gap_cv": float(gaps.std() / gaps.mean()) if n and gaps.mean() else 0.0,
        "gap_median_s": float(np.median(gaps)) if n else 0.0,
        "gap_p90_s": float(np.quantile(gaps, 0.9)) if n else 0.0,
        "nonzero_gap_mean_s": nonzero_mean,
        "nonzero_gap_cv": float(nz.std() / nz.mean()) if len(nz) and nz.mean() else 0.0,
    }
    return out


def period_summary(orders, period):
    ts = [float(o[2]) for o in orders]
    n_del = sum(1 for o in orders if o[0] == "delivery")
    n_ret = len(orders) - n_del
    span = max(ts) - min(ts) if ts else 0.0
    return {
        "period": period,
        "n_orders": len(orders),
        "n_delivery": n_del,
        "n_retrieval": n_ret,
        "span_days": span / 86400.0,
        "orders_per_day": len(orders) / (span / 86400.0) if span else 0.0,
        "full_week": span >= 6.5 * 86400,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-case", default="wepastacks_bm",
                        help="use case directory name under 1_environment/.../use_cases/")
    args = parser.parse_args()

    use_case = args.use_case
    orders = load_orders(use_case)
    parts = load_partitions(use_case)
    fills = load_fills(use_case)

    stats = {"use_case": use_case,
             "generated_by": "experiments/characterize_order_stream.py"}

    n_del = sum(1 for o in orders if o[0] == "delivery")
    ts = [float(o[2]) for o in orders]
    skus = set(o[1] for o in orders)
    del_sources = set(o[3] for o in orders if o[0] == "delivery")
    ret_sinks = set(o[3] for o in orders if o[0] == "retrieval")
    stats["full_stream"] = {
        "n_orders": len(orders),
        "n_delivery": n_del,
        "n_retrieval": len(orders) - n_del,
        "span_days": (max(ts) - min(ts)) / 86400.0,
        "n_skus": len(skus),
        "sku_min": min(skus),
        "sku_max": max(skus),
        "n_sources": len(del_sources),
        "n_sinks": len(ret_sinks),
        "period_min": min(o[-1] for o in orders),
        "period_max": max(o[-1] for o in orders),
    }

    parts_by_period = {}
    for pt, porders in parts.items():
        period = pt + 1
        parts_by_period[period] = period_summary(porders, period)
    stats["partitions"] = parts_by_period

    stream_period_counts = Counter(o[-1] for o in orders)
    counts_match = all(
        stream_period_counts.get(period, 0) == s["n_orders"]
        for period, s in parts_by_period.items()) and \
        sum(s["n_orders"] for s in parts_by_period.values()) == len(orders)
    stats["partition_consistency"] = {
        "partition_count_sum": sum(s["n_orders"] for s in parts_by_period.values()),
        "stream_count": len(orders),
        "counts_match": counts_match,
    }

    full_period_orders = [o for period, s in parts_by_period.items()
                          for o in parts[period - 1] if s["full_week"]]
    stats["arrival"] = inter_arrival_stats(orders)
    stats["arrival"]["full_week_mean_orders"] = (
        len(full_period_orders) / max(1, sum(
            1 for s in parts_by_period.values() if s["full_week"])))

    hour_counts = defaultdict(int)
    day_counts = defaultdict(int)
    hour_of_day = defaultdict(int)
    for period, s in parts_by_period.items():
        if not s["full_week"]:
            continue
        porders = parts[period - 1]
        t0 = min(float(o[2]) for o in porders)
        for o in porders:
            hi = int((float(o[2]) - t0) // 3600)
            hour_counts[hi] += 1
            day_counts[hi // 24] += 1
            hour_of_day[hi % 24] += 1
    hour_vals = np.asarray([hour_counts[h] for h in range(24 * 7)], dtype=float)
    hod = {str(h): hour_of_day[h] for h in range(24)}
    peak_hour = max(range(24), key=lambda h: hour_of_day[h])
    trough_hour = min(range(24), key=lambda h: hour_of_day[h])
    stats["temporal"] = {
        "hour_of_day_orders": hod,
        "day_of_week_orders": {str(d): day_counts[d] for d in range(7)},
        "peak_hour": peak_hour,
        "trough_hour": trough_hour,
        "peak_over_trough": (
            hour_of_day[peak_hour] / hour_of_day[trough_hour]
            if hour_of_day[trough_hour] else 0.0),
        "hourly_mean": float(hour_vals.mean()),
        "hourly_var": float(hour_vals.var()),
        "hourly_dispersion": float(hour_vals.var() / hour_vals.mean())
        if hour_vals.mean() else 0.0,
    }

    sku_freq = Counter(o[1] for o in orders)
    del_freq = Counter(o[1] for o in orders if o[0] == "delivery")
    ret_freq = Counter(o[1] for o in orders if o[0] == "retrieval")
    freq = np.asarray(sorted(sku_freq.values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(freq) + 1)
    slope, intercept = np.polyfit(np.log(ranks), np.log(freq), 1)
    pred = slope * np.log(ranks) + intercept
    ss_res = float(((np.log(freq) - pred) ** 2).sum())
    ss_tot = float(((np.log(freq) - np.log(freq).mean()) ** 2).sum())
    top10_share = float(sum(sorted(sku_freq.values(), reverse=True)[:10]) / len(orders))
    del_set, ret_set = set(del_freq), set(ret_freq)
    stats["sku"] = {
        "n": len(sku_freq),
        "top10_share": top10_share,
        "zipf_slope": float(slope),
        "zipf_r2": 1.0 - ss_res / ss_tot if ss_tot else 0.0,
        "delivery_only_n": len(del_set - ret_set),
        "retrieval_only_n": len(ret_set - del_set),
        "both_n": len(del_set & ret_set),
    }

    src_freq = Counter(o[3] for o in orders if o[0] == "delivery")
    sink_freq = Counter(o[3] for o in orders if o[0] == "retrieval")
    stats["locations"] = {
        "n_sources": len(src_freq),
        "top_source_share": float(max(src_freq.values()) / n_del),
        "n_sinks": len(sink_freq),
        "top_sink_share": float(max(sink_freq.values()) / (len(orders) - n_del)),
    }

    batch_freq = Counter(o[4] for o in orders)
    bfp = np.asarray(list(batch_freq.values()), dtype=float)
    stats["batch_ids"] = {
        "n": len(batch_freq),
        "orders_per_batch_mean": float(bfp.mean()),
        "orders_per_batch_median": float(np.median(bfp)),
        "orders_per_batch_max": float(bfp.max()),
    }

    max_disc = 0
    n_bad_boundaries = 0
    bad_examples = []
    for pt in sorted(parts):
        net = defaultdict(int)
        for o in parts[pt]:
            net[o[1]] += 1 if o[0] == "delivery" else -1
        before = fills.get(pt, {})
        after = fills.get(pt + 1, {})
        for sku in set(before) | set(after) | set(net):
            expected = before.get(sku, 0) + net.get(sku, 0)
            got = after.get(sku, 0)
            if expected != got:
                n_bad_boundaries += 1
                max_disc = max(max_disc, abs(expected - got))
                if len(bad_examples) < 5:
                    bad_examples.append({
                        "boundary": pt + 1, "sku": sku,
                        "before": before.get(sku, 0),
                        "net_orders": net.get(sku, 0),
                        "fill_after": got, "expected": expected})
    stats["inventory_consistency"] = {
        "overall_ok": n_bad_boundaries == 0,
        "mismatched_sku_boundaries": n_bad_boundaries,
        "max_discrepancy": max_disc,
        "examples": bad_examples,
    }

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "outputs", "order_stream_stats")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{use_case}.json")
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2, sort_keys=True)

    _print_report(stats)
    print(f"\nJSON summary written to {out_path}")


def _print_report(s):
    fs = s["full_stream"]
    print(f"=== {s['use_case']}: order-stream characterization ===")
    print(f"orders={fs['n_orders']} (delivery {fs['n_delivery']}, "
          f"retrieval {fs['n_retrieval']}), span={fs['span_days']:.1f} d")
    print(f"skus={fs['n_skus']} ({fs['sku_min']}-{fs['sku_max']}), "
          f"sources={fs['n_sources']}, sinks={fs['n_sinks']}, "
          f"periods={fs['period_min']}-{fs['period_max']}")

    print("\npartitions:")
    print(f"  {'period':>6} {'orders':>8} {'del':>8} {'ret':>8} "
          f"{'span_d':>7} {'ord/d':>8} {'week':>5}")
    for period, p in sorted(s["partitions"].items()):
        print(f"  {period:>6} {p['n_orders']:>8} {p['n_delivery']:>8} "
              f"{p['n_retrieval']:>8} {p['span_days']:>7.1f} "
              f"{p['orders_per_day']:>8.0f} "
              f"{'full' if p['full_week'] else 'part':>5}")
    cons = s["partition_consistency"]
    print(f"  partition/stream counts match: {cons['counts_match']}")

    a = s["arrival"]
    print(f"\narrival process (inter-arrival gaps, s):")
    print(f"  mean={a['gap_mean_s']:.0f} std={a['gap_std_s']:.0f} "
          f"cv={a['gap_cv']:.2f} med={a['gap_median_s']:.0f} "
          f"p90={a['gap_p90_s']:.0f} zero_frac={a['zero_gap_fraction']:.3f}")
    print(f"  nonzero gaps: mean={a['nonzero_gap_mean_s']:.0f} cv={a['nonzero_gap_cv']:.2f}")

    t = s["temporal"]
    print(f"\ntemporal (full weeks only):")
    print(f"  hourly dispersion var/mean={t['hourly_dispersion']:.2f} "
          f"(hourly mean={t['hourly_mean']:.0f}, var={t['hourly_var']:.0f})")
    print(f"  peak hour={t['peak_hour']} trough hour={t['trough_hour']} "
          f"peak/trough={t['peak_over_trough']:.2f}")
    dwo = t["day_of_week_orders"]
    active_days = {d: v for d, v in dwo.items() if v > 0}
    max_d = max(active_days, key=active_days.get)
    min_d = min(active_days, key=active_days.get)
    print(f"  day-of-week share: min day {min_d} ({dwo[min_d]}), "
          f"max day {max_d} ({dwo[max_d]}), "
          f"max/min={active_days[max_d]/active_days[min_d]:.2f}")

    k = s["sku"]
    print(f"\nsku structure:")
    print(f"  n={k['n']} top10 share={k['top10_share']:.3f} "
          f"zipf slope={k['zipf_slope']:.2f} (r2={k['zipf_r2']:.2f}) "
          f"del-only={k['delivery_only_n']} ret-only={k['retrieval_only_n']} "
          f"both={k['both_n']}")

    l = s["locations"]
    print(f"locations: top source share={l['top_source_share']:.3f}, "
          f"top sink share={l['top_sink_share']:.3f}")

    b = s["batch_ids"]
    print(f"batch ids: n={b['n']} orders/batch mean={b['orders_per_batch_mean']:.1f} "
          f"median={b['orders_per_batch_median']:.0f} max={b['orders_per_batch_max']:.0f}")

    inv = s["inventory_consistency"]
    print(f"\ninventory consistency (fill after = fill before + net orders): "
          f"overall_ok={inv['overall_ok']} "
          f"mismatched={inv['mismatched_sku_boundaries']} "
          f"max_disc={inv['max_discrepancy']}")
    for ex in inv["examples"]:
        print(f"  boundary={ex['boundary']} sku={ex['sku']} "
              f"before={ex['before']} net={ex['net_orders']} "
              f"fill_after={ex['fill_after']} expected={ex['expected']}")


if __name__ == "__main__":
    main()

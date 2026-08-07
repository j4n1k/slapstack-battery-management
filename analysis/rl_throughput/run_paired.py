"""Paired-block benchmark driver for the puffer-python-runtime study.

Each block runs baseline -> candidate -> baseline as three fresh processes on
the same seed (identical simulation trajectory), takes the mean of the two
baseline rates as the block baseline, and records the candidate's speedup.
Median speedup across blocks is the headline statistic.

The harness measures only the ``--measured`` decision window (warm-up excluded).
All BLAS/OpenMP thread pools are pinned to 1 in a fresh process per block, so
any interleaved machine noise affects the two flanking baseline runs and the
candidate equally.

Run from the repository root, e.g.:
  uv run python analysis/rl_throughput/run_paired.py \
      --workload crossstacks_bm --candidate e3 --blocks 10
"""
import argparse
import json
import os
import statistics
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
_HARNESS = os.path.join(_HERE, "benchmark_harness.py")
RESULTS = os.path.join(_HERE, "puffer_python_results.json")

DEFAULT_WINDOWS = {
    "crossstacks_bm": dict(warmup=1000, measured=5000),
    "wepastacks_bm": dict(warmup=100, measured=1000),
}
DEFAULT_SEEDS = [56513, 56514, 56515, 56516, 56517]


def run_once(workload, warmup, measured, seed, candidate, tag, out_dir):
    cmd = [sys.executable, _HARNESS, "--workload", workload,
           "--warmup", str(warmup), "--measured", str(measured),
           "--seeds", str(seed), "--tag", tag, "--out-dir", out_dir,
           "--variant", candidate]
    subprocess.run(cmd, check=True, cwd=_REPO_ROOT, capture_output=True)
    with open(os.path.join(out_dir, f"result_{tag}.json")) as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workload", choices=sorted(DEFAULT_WINDOWS), required=True)
    ap.add_argument("--candidate", required=True,
                    help="variant name from variants.py")
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--measured", type=int, default=None)
    ap.add_argument("--out-dir",
                    default=".benchmark-results/puffer-python-runtime")
    args = ap.parse_args()

    warmup = args.warmup or DEFAULT_WINDOWS[args.workload]["warmup"]
    measured = args.measured or DEFAULT_WINDOWS[args.workload]["measured"]

    rows = []
    for i in range(1, args.blocks + 1):
        seed = DEFAULT_SEEDS[(i - 1) % len(DEFAULT_SEEDS)]
        b1 = run_once(args.workload, warmup, measured, seed, "baseline",
                      f"paired_{args.workload}_b1_{i}", args.out_dir)
        c = run_once(args.workload, warmup, measured, seed, args.candidate,
                     f"paired_{args.workload}_c_{i}", args.out_dir)
        b2 = run_once(args.workload, warmup, measured, seed, "baseline",
                      f"paired_{args.workload}_b2_{i}", args.out_dir)
        b_rate = statistics.mean([
            b1["measured"]["decisions_per_second"],
            b2["measured"]["decisions_per_second"]])
        c_rate = c["measured"]["decisions_per_second"]
        rows.append({
            "block": i,
            "seed": seed,
            "baseline_dps": b_rate,
            "candidate_dps": c_rate,
            "speedup": c_rate / b_rate,
            "baseline_runs_dps": [
                b1["measured"]["decisions_per_second"],
                b2["measured"]["decisions_per_second"]],
            "events_per_decision_baseline": [
                b1["measured"]["events_per_decision"],
                b2["measured"]["events_per_decision"]],
            "events_per_decision_candidate":
                c["measured"]["events_per_decision"],
        })

    speedups = [r["speedup"] for r in rows]
    wins = sum(1 for s in speedups if s > 1.0)
    losses = sum(1 for s in speedups if s < 1.0)
    entry = {
        "experiment": args.candidate,
        "workload": args.workload,
        "blocks": args.blocks,
        "warmup_decisions": warmup,
        "measured_decisions": measured,
        "seeds": [r["seed"] for r in rows],
        "median_speedup": statistics.median(speedups),
        "mean_speedup": statistics.mean(speedups),
        "min_speedup": min(speedups),
        "max_speedup": max(speedups),
        "blocks_won": wins,
        "blocks_lost": losses,
        "blocks_tied": args.blocks - wins - losses,
        "rows": rows,
    }
    print(json.dumps(entry, indent=2))

    with open(RESULTS) as fh:
        data = json.load(fh)
    data.setdefault("paired_runs", []).append(entry)
    with open(RESULTS, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()

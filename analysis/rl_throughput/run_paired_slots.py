"""Paired-block timing driver for the E6 (__slots__) source change.

``__slots__`` cannot be applied or removed at runtime, so unlike the runtime
variants this driver toggles the two modified source files between runs:

* baseline (E6 off)  = worktree at HEAD for core_events.py/helpers.py
  (E3-only source; slots change stashed by checkout);
* candidate (E6 on)  = worktree with the slots change applied.

Each block runs baseline -> candidate -> baseline as three fresh processes on
the same seed; the block baseline is the mean of the two flanking runs. The
harness variant is ``e3`` for every run so the retained E3 source change stays
active in both arms and only the slots change differs.

The slots versions of the two files are backed up under the out-dir before
toggling and restored in a ``finally`` block, so the worktree is left with the
slots change applied even if a run fails.

Run from the repository root, e.g.:
  uv run python analysis/rl_throughput/run_paired_slots.py \
      --workload crossstacks_bm --blocks 10
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
_HARNESS = os.path.join(_HERE, "benchmark_harness.py")
RESULTS = os.path.join(_HERE, "puffer_python_results.json")

SLOTS_FILES = [
    os.path.join(_REPO_ROOT, "1_environment", "slapstack", "slapstack",
                 "core_events.py"),
    os.path.join(_REPO_ROOT, "1_environment", "slapstack", "slapstack",
                 "helpers.py"),
]

DEFAULT_WINDOWS = {
    "crossstacks_bm": dict(warmup=1000, measured=5000),
    "wepastacks_bm": dict(warmup=100, measured=1000),
}
DEFAULT_SEEDS = [56513, 56514, 56515, 56516, 56517]


def _git_show(rel_path, out_path):
    with open(out_path, "wb") as fh:
        subprocess.run(
            ["git", "-C", _REPO_ROOT, "show",
             "HEAD:" + rel_path.replace(os.sep, "/")],
            check=True, stdout=fh)


def run_once(workload, warmup, measured, seed, tag, out_dir):
    cmd = [sys.executable, _HARNESS, "--workload", workload,
           "--warmup", str(warmup), "--measured", str(measured),
           "--seeds", str(seed), "--tag", tag, "--out-dir", out_dir,
           "--variant", "e3"]
    subprocess.run(cmd, check=True, cwd=_REPO_ROOT, capture_output=True)
    with open(os.path.join(out_dir, f"result_{tag}.json")) as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workload", choices=sorted(DEFAULT_WINDOWS), required=True)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--measured", type=int, default=None)
    ap.add_argument("--out-dir",
                    default=".benchmark-results/puffer-python-runtime")
    args = ap.parse_args()

    warmup = args.warmup or DEFAULT_WINDOWS[args.workload]["warmup"]
    measured = args.measured or DEFAULT_WINDOWS[args.workload]["measured"]

    os.makedirs(args.out_dir, exist_ok=True)
    scratch = os.path.join(args.out_dir, "slots_toggle")
    slots_dir = os.path.join(scratch, "slots")
    e3only_dir = os.path.join(scratch, "e3only")
    os.makedirs(slots_dir, exist_ok=True)
    os.makedirs(e3only_dir, exist_ok=True)

    rel_names = [os.path.basename(p) for p in SLOTS_FILES]
    rel_paths = [os.path.relpath(p, _REPO_ROOT) for p in SLOTS_FILES]

    # Backup the slots versions (current worktree state).
    slots_backups = []
    for p, name in zip(SLOTS_FILES, rel_names):
        dst = os.path.join(slots_dir, name)
        shutil.copyfile(p, dst)
        slots_backups.append(dst)
    # Materialize the E3-only (HEAD) versions.
    e3only_backups = []
    for rel, name in zip(rel_paths, rel_names):
        dst = os.path.join(e3only_dir, name)
        _git_show(rel, dst)
        e3only_backups.append(dst)

    def apply(source_dir):
        for p, name in zip(SLOTS_FILES, rel_names):
            shutil.copyfile(os.path.join(source_dir, name), p)

    rows = []
    try:
        for i in range(1, args.blocks + 1):
            seed = DEFAULT_SEEDS[(i - 1) % len(DEFAULT_SEEDS)]
            apply(e3only_dir)
            b1 = run_once(args.workload, warmup, measured, seed,
                          f"paired_e6_{args.workload}_b1_{i}", args.out_dir)
            apply(slots_dir)
            c = run_once(args.workload, warmup, measured, seed,
                         f"paired_e6_{args.workload}_c_{i}", args.out_dir)
            apply(e3only_dir)
            b2 = run_once(args.workload, warmup, measured, seed,
                          f"paired_e6_{args.workload}_b2_{i}", args.out_dir)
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
            print(f"block {i}: speedup {rows[-1]['speedup']:.3f}", flush=True)
    finally:
        apply(slots_dir)

    speedups = [r["speedup"] for r in rows]
    wins = sum(1 for s in speedups if s > 1.0)
    losses = sum(1 for s in speedups if s < 1.0)
    entry = {
        "experiment": "e6_slots",
        "workload": args.workload,
        "baseline_note": "E3-only source (core_events.py/helpers.py at HEAD)",
        "candidate_note": "E3 + __slots__ on Event family + slots-aware "
                          "faster_deepcopy",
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

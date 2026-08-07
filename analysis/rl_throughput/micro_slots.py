"""Isolated microbenchmark of the E6 (__slots__) event-family change.

Toggles core_events.py/helpers.py between E3-only (HEAD) and E3+slots (worktree)
and measures the operations that the RL step path performs on the event family:
construction, attribute read/write, faster_deepcopy (classes with __deepcopy__)
and default copy.deepcopy (Order/Event). Same operations and iteration counts in
both arms; only the two source files differ.
"""
import copy
import os
import shutil
import statistics
import subprocess
import sys
import timeit

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))

SLOTS_FILES = [
    os.path.join(_REPO_ROOT, "1_environment", "slapstack", "slapstack",
                 "core_events.py"),
    os.path.join(_REPO_ROOT, "1_environment", "slapstack", "slapstack",
                 "helpers.py"),
]


def _git_show(rel_path, out_path):
    with open(out_path, "wb") as fh:
        subprocess.run(
            ["git", "-C", _REPO_ROOT, "show",
             "HEAD:" + rel_path.replace(os.sep, "/")],
            check=True, stdout=fh)


def main():
    out_dir = os.path.join(_REPO_ROOT, ".benchmark-results",
                           "puffer-python-runtime", "slots_toggle")
    slots_dir = os.path.join(out_dir, "slots")
    e3only_dir = os.path.join(out_dir, "e3only")
    rel_names = [os.path.basename(p) for p in SLOTS_FILES]
    rel_paths = [os.path.relpath(p, _REPO_ROOT) for p in SLOTS_FILES]
    for p, name in zip(SLOTS_FILES, rel_names):
        shutil.copyfile(p, os.path.join(slots_dir, name))
    for rel, name in zip(rel_paths, rel_names):
        _git_show(rel, os.path.join(e3only_dir, name))

    def apply(source_dir):
        for p, name in zip(SLOTS_FILES, rel_names):
            shutil.copyfile(os.path.join(source_dir, name), p)

    def bench(arm, src):
        apply(src)
        setup = """
import copy, gc
from slapstack.core_events import Delivery, Order
delv = Delivery(1.0, 7, 123, False, 3, batch_id=5, destination=9)
ordr = Order(1.0, 7, 124, 5, False)
gc.collect()
"""
        N = 100_000
        results = {}
        results["build_delivery"] = statistics.median(timeit.repeat(
            "Delivery(1.0, 7, 123, False, 3, batch_id=5, destination=9)",
            setup=setup, number=N, repeat=3)) / N * 1e6
        results["build_order"] = statistics.median(timeit.repeat(
            "Order(1.0, 7, 123, 5, False)", setup=setup, number=N,
            repeat=3)) / N * 1e6
        results["attr_read"] = statistics.median(timeit.repeat(
            "d = delv.SKU + delv.source + delv.order_number",
            setup=setup, number=5 * N, repeat=3)) / N / 5 * 1e6
        results["attr_write"] = statistics.median(timeit.repeat(
            "delv.completion_time = 5.0", setup=setup, number=5 * N,
            repeat=3)) / N / 5 * 1e6
        results["faster_deepcopy_delivery"] = statistics.median(timeit.repeat(
            "copy.deepcopy(delv)", setup=setup, number=N, repeat=3)) / N * 1e6
        results["deepcopy_order"] = statistics.median(timeit.repeat(
            "copy.deepcopy(ordr)", setup=setup, number=N, repeat=3)) / N * 1e6
        results["setattr_read_hasattr"] = statistics.median(timeit.repeat(
            "getattr(delv, 'retrieval_actions', None)",
            setup=setup, number=5 * N, repeat=3)) / N / 5 * 1e6
        print(f"===== {arm} =====")
        for k, v in results.items():
            print(f"{k}: {v:.3f} us/op")
        return results

    try:
        e3 = bench("e3_only", e3only_dir)
        slots = bench("e6_slots", slots_dir)
    finally:
        apply(slots_dir)

    print("===== ratio (slots / e3_only) =====")
    for k in e3:
        print(f"{k}: {slots[k] / e3[k]:.3f}")


if __name__ == "__main__":
    main()

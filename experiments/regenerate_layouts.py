"""Regenerate crossstacks_bm and wepastacks_bm layouts via the normal code path.

Mimics the trainer's layout generation logic (trainer.py lines 293-306).
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
from experiments.slap_comparison.experiment_commons import (
    gen_charging_stations, gen_charging_stations_left,
    count_charging_stations, delete_prec_dima, get_layout_path)
from slapstack.interface_templates import UseCasePartition
import numpy as np


def regenerate(use_case, n_cs_total, gen_func):
    print(f"\n{'='*70}")
    print(f"Regenerating {use_case} (target: {n_cs_total} CS total)")
    print(f"{'='*70}")

    layout_path = get_layout_path(use_case)
    use_case_base = use_case.split("_")[0]
    layout_base_path = get_layout_path(use_case_base)

    delete_prec_dima(_REPO_ROOT, use_case)

    layout_base = pd.read_csv(layout_base_path, header=None, delimiter=",")
    n_cs_existing = count_charging_stations(layout_base)
    n_cs_to_add = n_cs_total - n_cs_existing
    print(f"  Base layout {use_case_base}: {n_cs_existing} existing CS")
    print(f"  Adding {n_cs_to_add} new CS (target total: {n_cs_total})")

    layout_new = gen_func(layout_base, n_cs_to_add)
    layout_new.to_csv(layout_path, header=None, index=False)

    n_cs_new = count_charging_stations(layout_new)
    print(f"  Saved layout CSV: {layout_path}")
    print(f"  CSV shape: {layout_new.shape}, CS in CSV: {n_cs_new}")

    loaded = UseCasePartition.get_layout(str(layout_path))
    n_cs_loaded = len(np.argwhere(loaded == -6))
    print(f"  Loaded layout shape: {loaded.shape}")
    print(f"  Loaded CS count: {n_cs_loaded}")
    cs_coords = np.argwhere(loaded == -6).tolist()
    print(f"  CS coordinates: {cs_coords}")
    return loaded, n_cs_loaded


def main():
    # crossstacks_bm: 4 total CS (1 existing + 3 new)
    cs_layout, cs_n = regenerate(
        "crossstacks_bm", 4, gen_charging_stations_left)
    assert cs_layout.shape == (90, 62), f"Wrong shape: {cs_layout.shape}"
    assert cs_n == 4, f"Wrong CS count: {cs_n}"

    # wepastacks_bm: 3 total CS (0 existing + 3 new)
    wepa_layout, wepa_n = regenerate(
        "wepastacks_bm", 3, gen_charging_stations)
    assert wepa_layout.shape == (78, 124), f"Wrong shape: {wepa_layout.shape}"
    assert wepa_n == 3, f"Wrong CS count: {wepa_n}"

    print("\n\nBoth layouts regenerated and validated successfully.")
    print(f"  crossstacks_bm:  shape={cs_layout.shape}, CS={cs_n}")
    print(f"  wepastacks_bm:   shape={wepa_layout.shape}, CS={wepa_n}")


if __name__ == "__main__":
    main()

"""Benchmark SlapEnv/SlapCore construction and reset costs.

Measures wall-clock time of each lifecycle stage to identify repeated and
expensive operations.  Run from the repo root:

    python experiments/bench_lifecycle.py
"""
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from slapstack import SlapEnv
from slapstack.core import SlapCore
from slapstack.interface_input import Input
from slapstack.interface_templates import SimulationParameters, SlapLogger
from slapstack_controls.charging_policies import FixedChargePolicy, LowTHChargePolicy
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import (
    BatchFIFO, ClosestOpenLocation, ConstantTimeGreedyPolicy,
)

sys.path.insert(0, os.path.join(_REPO_ROOT, "tests"))
from _sim_helpers import no_op_logger


def _fmt(seconds):
    return f"{seconds * 1000:8.1f} ms"


def bench_minislap():
    """Benchmark the minislap use case (small layout)."""
    print("=" * 70)
    print("BENCH: minislap (small use case)")
    print("=" * 70)

    params = SimulationParameters(
        use_case="minislap",
        use_case_n_partitions=1,
        use_case_partition_to_use=0,
        n_agvs=3,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True,
        n_levels=3,
        agv_speed=2,
        unit_distance=1.4,
        compute_feature_trackers=True,
        charging_thresholds=[40, 50, 60, 70, 80],
        battery_capacity=10,
    )
    converters = [
        BatchFIFO(),
        ClosestOpenLocation(very_greedy=False),
        FixedChargePolicy(100),
        LowTHChargePolicy(20),
    ]

    # --- Stage 1: SlapEnv.__init__ (includes construction + first reset) ---
    t0 = time.perf_counter()
    env = SlapEnv(
        params,
        seeds=[56513],
        logger=no_op_logger(),
        state_converter=FeatureConverterCharging(
            ["curr_agv_battery"], reward_setting=1,
            decision_mode="charging_check"),
        action_converters=converters,
    )
    t_init = time.perf_counter() - t0
    print(f"  SlapEnv.__init__ (construct + 1st reset): {_fmt(t_init)}")

    # --- Stage 2: SlapEnv.reset (subsequent reset) ---
    t0 = time.perf_counter()
    env.reset()
    t_reset = time.perf_counter() - t0
    print(f"  SlapEnv.reset  (subsequent):              {_fmt(t_reset)}")

    # --- Stage 3: SlapCore.__init__ cost alone ---
    inpt = Input(params, seed=56513, partition=0)
    logger = no_op_logger()
    t0 = time.perf_counter()
    core = SlapCore(inpt, logger)
    t_core_init = time.perf_counter() - t0
    print(f"  SlapCore.__init__ alone:                 {_fmt(t_core_init)}")

    # --- Stage 4: SlapCore.reset cost (calls self.__init__ again) ---
    t0 = time.perf_counter()
    core.reset(None)
    t_core_reset = time.perf_counter() - t0
    print(f"  SlapCore.reset alone (re-inits):         {_fmt(t_core_reset)}")

    print()
    return env


def bench_crossstacks():
    """Benchmark the crossstacks_bm use case (RL trainer's actual use case)."""
    print("=" * 70)
    print("BENCH: crossstacks_bm (RL trainer use case)")
    print("=" * 70)

    params = SimulationParameters(
        use_case="crossstacks_bm",
        use_case_n_partitions=1,
        use_case_partition_to_use=0,
        n_agvs=3,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True,
        n_levels=3,
        agv_speed=2,
        unit_distance=1.4,
        compute_feature_trackers=True,
        charging_thresholds=[40, 50, 60, 70, 80],
        battery_capacity=52,
    )
    converters = [
        BatchFIFO(),
        ClosestOpenLocation(very_greedy=False),
        FixedChargePolicy(100),
    ]

    # --- Stage 1: SlapEnv.__init__ ---
    t0 = time.perf_counter()
    env = SlapEnv(
        params,
        seeds=[56513],
        logger=no_op_logger(),
        state_converter=FeatureConverterCharging(
            ["curr_agv_battery"], reward_setting=1,
            decision_mode="charging_check"),
        action_converters=converters,
    )
    t_init = time.perf_counter() - t0
    print(f"  SlapEnv.__init__ (construct + 1st reset): {_fmt(t_init)}")

    # --- Stage 2: SlapEnv.reset ---
    t0 = time.perf_counter()
    env.reset()
    t_reset = time.perf_counter() - t0
    print(f"  SlapEnv.reset  (subsequent):              {_fmt(t_reset)}")

    # --- Stage 3: SlapCore.__init__ alone ---
    inpt = Input(params, seed=56513, partition=0)
    logger = no_op_logger()
    t0 = time.perf_counter()
    core = SlapCore(inpt, logger)
    t_core_init = time.perf_counter() - t0
    print(f"  SlapCore.__init__ alone:                 {_fmt(t_core_init)}")

    # --- Stage 4: SlapCore.reset alone ---
    t0 = time.perf_counter()
    core.reset(None)
    t_core_reset = time.perf_counter() - t0
    print(f"  SlapCore.reset alone (re-inits):         {_fmt(t_core_reset)}")

    print()
    return env


def bench_repeated_resets(n=5):
    """Measure variance/costr of repeated resets."""
    print("=" * 70)
    print(f"BENCH: repeated resets (n={n}) — minislap")
    print("=" * 70)

    params = SimulationParameters(
        use_case="minislap",
        use_case_n_partitions=1,
        use_case_partition_to_use=0,
        n_agvs=3,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True,
        n_levels=3,
        agv_speed=2,
        unit_distance=1.4,
        compute_feature_trackers=True,
        charging_thresholds=[40, 50, 60, 70, 80],
        battery_capacity=10,
    )
    converters = [
        BatchFIFO(),
        ClosestOpenLocation(very_greedy=False),
        FixedChargePolicy(100),
        LowTHChargePolicy(20),
    ]
    env = SlapEnv(
        params,
        seeds=[56513],
        logger=no_op_logger(),
        state_converter=FeatureConverterCharging(
            ["curr_agv_battery"], reward_setting=1,
            decision_mode="charging_check"),
        action_converters=converters,
    )
    for i in range(n):
        t0 = time.perf_counter()
        env.reset()
        dt = time.perf_counter() - t0
        print(f"  reset #{i + 1}: {_fmt(dt)}")
    print()


if __name__ == "__main__":
    bench_minislap()
    bench_crossstacks()
    bench_repeated_resets()

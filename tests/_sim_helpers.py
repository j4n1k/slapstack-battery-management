"""Shared helpers for battery-management simulation tests.

Keeps test env construction DRY without introducing a framework. Used by the
Stage 4 characterization tests (and reusable by later stages). No production
code depends on this module.
"""
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters, SlapLogger
from slapstack_controls.charging_policies import (
    FixedChargePolicy, LowTHChargePolicy,
)
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import (
    BatchFIFO, ClosestOpenLocation, ConstantTimeGreedyPolicy,
)


def no_op_logger():
    class _Null(SlapLogger):
        def __init__(self):
            super().__init__("")
        def log_state(self): pass
        def write_logs(self): pass
        def get_log(self): return None
        def set_logfile_name(self, name): pass
    return _Null()


def make_minislap_env(
        converters,
        thresholds=None,
        battery_capacity=10,
        seed=56513,
        n_agvs=3,
        with_converter=False,
        reward_setting=1,
        decision_mode="charging_check"):
    """Build a minislap SlapEnv. If with_converter, attach a
    FeatureConverterCharging (the RL path) so action conversion goes through
    __transform_a_fixed_storage_fixed_retrieval."""
    params = SimulationParameters(
        use_case="minislap",
        use_case_n_partitions=1,
        use_case_partition_to_use=0,
        n_agvs=n_agvs,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True,
        n_levels=3,
        agv_speed=2,
        unit_distance=1.4,
        pallet_shift_penalty_factor=20,
        compute_feature_trackers=True,
        charging_thresholds=thresholds or [40, 50, 60, 70, 80],
        battery_capacity=battery_capacity,
    )
    state_converter = None
    if with_converter:
        state_converter = FeatureConverterCharging(
            ["curr_agv_battery"], reward_setting=reward_setting,
            decision_mode=decision_mode)
    return SlapEnv(
        params,
        seeds=[seed],
        logger=no_op_logger(),
        state_converter=state_converter,
        action_converters=converters,
    )


def config4_converters(upper=100, lower=20):
    """The trainer's converter set: 1 retrieval + 1 storage + 1 charging +
    1 go_charging -> strategy_configuration 4."""
    return [
        BatchFIFO(),
        ClosestOpenLocation(very_greedy=False),
        FixedChargePolicy(upper),
        LowTHChargePolicy(lower),
    ]


@dataclass
class TraceRecord:
    step: int
    mode: str
    time: float
    batteries: list
    action: object
    terminated: bool


@dataclass
class EventTrace:
    """Optional structured event trace. Captures per-decision records; never
    prints unless ``dump()`` is called (no unconditional printing)."""
    records: list = field(default_factory=list)

    def record(self, env, step, action, terminated):
        am = env.core_env.state.agv_manager
        bats = [round(float(a.battery), 4) for a in am.agv_index.values()]
        self.records.append(TraceRecord(
            step=step,
            mode=env.core_env.decision_mode,
            time=float(env.core_env.state.time),
            batteries=bats,
            action=action,
            terminated=terminated,
        ))

    def dump(self, file=None):
        for r in self.records:
            print(f"[{r.step:4d}] mode={r.mode:14s} t={r.time:10.1f} "
                  f"bat={r.batteries} action={r.action} done={r.terminated}",
                  file=file)


def drive_config4(env, max_decisions=500, trace: Optional[EventTrace] = None):
    """Drive a config-4 env with FixedChargePolicy until done or max steps.

    In config 4 (no output_converter) the charging-duration decision is
    surfaced; FixedChargePolicy(100) answers it. Returns (n_decisions, done).
    """
    env.reset()
    n = 0
    done = False
    while not done and n < max_decisions:
        mode = env.core_env.decision_mode
        if mode == "charging":
            a = FixedChargePolicy(100).get_action(
                env.core_env.state,
                agv_id=env.core_env.previous_event.agv_id)
        elif mode == "charging_check":
            a = LowTHChargePolicy(20).get_action(
                env.core_env.state,
                agv_id=env.core_env.previous_event.agv.id)
        else:
            raise RuntimeError(f"unexpected mode in config4 drive: {mode}")
        _, _, done, _, _ = env.step(a)
        if trace is not None:
            trace.record(env, n + 1, a, done)
        n += 1
    return n, done

"""Tests for the flow-time (service-time area) reward (reward_setting=8).

Verifies that:
  * Trackers.flow_time_area == total_service_time for completed episodes
  * sum(rewards) == -average_service_time for completed episodes
  * n_active_orders tracks the number of in-flight orders correctly
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _no_op_logger():
    from slapstack.interface_templates import SlapLogger

    class _NoOpLogger(SlapLogger):
        def __init__(self):
            super().__init__("")
        def log_state(self):
            pass
        def write_logs(self):
            pass
        def get_log(self):
            return None
        def set_logfile_name(self, name):
            pass

    return _NoOpLogger()


def _make_minislap_env(reward_setting=8):
    from slapstack import SlapEnv
    from slapstack.interface_templates import SimulationParameters
    from slapstack_controls.charging_policies import FixedChargePolicy
    from slapstack_controls.output_converters import FeatureConverterCharging
    from slapstack_controls.storage_policies import (
        BatchFIFO, ClosestOpenLocation, ConstantTimeGreedyPolicy,
    )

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
        pallet_shift_penalty_factor=20,
        compute_feature_trackers=True,
        charging_thresholds=[40, 50, 60, 70, 80],
        battery_capacity=10,
    )
    feature_list = [
        "n_depleted_agvs", "avg_battery", "curr_agv_battery",
        "queue_len_retrieval_orders", "queue_len_delivery_orders",
    ]
    return SlapEnv(
        params,
        seeds=[56513],
        logger=_no_op_logger(),
        state_converter=FeatureConverterCharging(
            feature_list, reward_setting=reward_setting,
            decision_mode="charging_check"),
        action_converters=[
            BatchFIFO(),
            ClosestOpenLocation(very_greedy=False),
            FixedChargePolicy(100),
        ],
    )


def test_flow_time_area_equals_total_service_time():
    """Trackers.flow_time_area == total_service_time for a completed episode."""
    env = _make_minislap_env()
    env.reset()
    done = False
    action = 0
    while not done:
        _, _, done, _, _ = env.step(action)
    trackers = env.core_env.state.trackers
    assert trackers.n_active_orders == 0, \
        f"n_active_orders should be 0 after completion, got {trackers.n_active_orders}"
    assert trackers.flow_time_area == pytest.approx(
        trackers.total_service_time, abs=1e-6), \
        f"flow_time_area={trackers.flow_time_area} != " \
        f"total_service_time={trackers.total_service_time}"
    assert len(trackers.finished_orders) > 0, "no orders were completed"


def test_flow_time_reward_sums_to_negative_avg_service_time():
    """sum(rewards) == -average_service_time for a completed episode."""
    env = _make_minislap_env(reward_setting=8)
    env.reset()
    done = False
    rewards = []
    action = 0
    while not done:
        _, reward, done, _, _ = env.step(action)
        rewards.append(reward)
    trackers = env.core_env.state.trackers
    total_reward = sum(rewards)
    expected = -trackers.average_service_time
    assert total_reward == pytest.approx(expected, abs=1e-4), \
        f"sum(rewards)={total_reward} != -avg_st={expected} " \
        f"(avg_st={trackers.average_service_time}, n_orders={len(trackers.finished_orders)})"


def test_n_active_orders_never_negative():
    """n_active_orders should never go negative during a simulation."""
    env = _make_minislap_env()
    env.reset()
    done = False
    action = 0
    max_active = 0
    while not done:
        _, _, done, _, _ = env.step(action)
        n_active = env.core_env.state.trackers.n_active_orders
        assert n_active >= 0, f"n_active_orders went negative: {n_active}"
        max_active = max(max_active, n_active)
    assert max_active > 0, "n_active_orders was never positive"


def test_termination_does_not_finish_while_order_in_progress():
    """Regression test: the simulation must not terminate while an order
    has been started (n_active_orders > 0) but not yet completed.

    This was the CrossStacks partition 1 defect where the last delivery
    order was assigned to an AGV, the AGV arrived at the dock, but the
    simulation terminated before the placement decision was made.
    """
    env = _make_minislap_env()
    env.reset()
    done = False
    action = 0
    while not done:
        state = env.core_env.state
        n_active = state.trackers.n_active_orders
        n_finished = len(state.trackers.finished_orders)
        # If the sim claims all_orders_complete but n_active > 0,
        # it would be a premature termination.
        if env.core_env.events.all_orders_complete():
            assert n_active == 0, (
                f"all_orders_complete()=True but n_active_orders={n_active} "
                f"(finished={n_finished}) — premature termination")
        _, _, done, _, _ = env.step(action)
    # After completion, all orders must be finished
    trackers = env.core_env.state.trackers
    assert trackers.n_active_orders == 0
    assert len(trackers.finished_orders) > 0

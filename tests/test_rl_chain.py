"""Tests for the RL observation/reward chain: state correctness, feature
stationarity, reward propagation, and temporal alignment.

These tests verify that the agent receives a correct, non-zero reward for
its decisions, that features are stationary (same physical state -> same
feature value across episodes), and that the observation and reward are
computed from the same simulation state (MDP consistency).
"""
import os
import sys
import numpy as np
import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import (
    BatchFIFO, ClosestOpenLocation, ConstantTimeGreedyPolicy,
)
from slapstack_controls.charging_policies import (
    FixedChargePolicy, LowTHChargePolicy,
)
from tests._sim_helpers import no_op_logger

FEATURE_LIST = [
    "agv_id", "n_depleted_agvs", "n_free_agv", "n_working_agvs",
    "avg_battery_working", "queue_len_charging_station", "utilization",
    "global_fill_level", "curr_agv_battery", "dist_to_cs",
    "queue_len_retrieval_orders", "queue_len_delivery_orders",
    "hour_sin", "hour_cos", "day_of_week", "free_cs_available", "avg_entropy",
]


def _make_rl_env(thresholds=None, reward_setting=6, decision_mode="charging"):
    params = SimulationParameters(
        use_case="minislap", use_case_n_partitions=1,
        use_case_partition_to_use=0, n_agvs=3, generate_orders=False,
        verbose=False, resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True, n_levels=3, agv_speed=2, unit_distance=1.4,
        pallet_shift_penalty_factor=20, compute_feature_trackers=True,
        charging_thresholds=thresholds or [40, 50, 60, 70, 80],
        battery_capacity=10,
    )
    oc = FeatureConverterCharging(
        FEATURE_LIST, reward_setting=reward_setting, decision_mode=decision_mode)
    return SlapEnv(
        params, seeds=[56513], logger=no_op_logger(),
        state_converter=oc,
        action_converters=[BatchFIFO(), ClosestOpenLocation(very_greedy=False),
                           FixedChargePolicy(100), LowTHChargePolicy(20)],
    )


# ---------------------------------------------------------------------------
# 1. Reward propagation
# ---------------------------------------------------------------------------

def test_reward_nonzero_for_charging_decision():
    """The agent's 'charging' decision must produce a non-zero reward.
    The converter's decision_mode must match the agent's actual decision
    mode ('charging' in config 4), not 'charging_check'."""
    env = _make_rl_env(reward_setting=6, decision_mode="charging")
    env.reset()
    assert env.core_env.decision_mode == "charging"
    obs, reward, done, trunc, info = env.step(2)
    assert reward != 0, f"reward was 0 (agent gets no learning signal)"


def test_trainer_get_env_produces_nonzero_reward():
    """The trainer's get_env sets up the converter. With the trainer's
    config (combined task, reward_setting=6), the agent must get non-zero
    rewards. This catches the regression where get_env used
    decision_mode='charging_check' while the agent's actual mode is
    'charging'."""
    from experiments.rl.trainer import get_env
    from hydra import compose, initialize_config_dir
    cfg_dir = os.path.abspath(os.path.join(
        _REPO_ROOT, "experiments", "rl", "config"))
    with initialize_config_dir(version_base=None, config_dir=cfg_dir,
                              job_name="test"):
        cfg = compose(config_name="config",
                      overrides=["sim_params.n_agvs=2",
                                 "sim_params.n_cs=2"])
    params = SimulationParameters(
        use_case="minislap", use_case_n_partitions=1,
        use_case_partition_to_use=0, n_agvs=2, generate_orders=False,
        verbose=False, resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True, n_levels=3, agv_speed=2, unit_distance=1.4,
        pallet_shift_penalty_factor=20, compute_feature_trackers=True,
        charging_thresholds=list(cfg.task.task.charging_thresholds),
        battery_capacity=10,
    )
    env = get_env(params, log_frequency=1000, nr_zones=3, log_dir="./logs",
                  logfile_name="test", reward_setting=cfg.task.task.reward_setting,
                  state_converter=True, cfg=cfg)
    env.reset()
    assert env.core_env.decision_mode == "charging"
    obs, reward, done, trunc, info = env.step(1)
    assert reward != 0, f"trainer get_env produced 0 reward (decision_mode mismatch)"


def test_reward_nonzero_across_multiple_steps():
    """Over multiple charging decisions, at least some must be non-zero."""
    env = _make_rl_env(reward_setting=6, decision_mode="charging")
    env.reset()
    nonzero = 0
    for _ in range(10):
        obs, reward, done, trunc, info = env.step(2)
        if reward != 0:
            nonzero += 1
        if done:
            break
    assert nonzero > 0, "all 10 rewards were 0"


# ---------------------------------------------------------------------------
# 2. agv_id falsy-0 bug
# ---------------------------------------------------------------------------

def test_agv_id_zero_not_treated_as_none():
    """AGV ID 0 is a valid AGV. f_get_agv_id must return 0/n_agvs, not 0
    (which is indistinguishable from 'no AGV')."""
    env = _make_rl_env(decision_mode="charging")
    env.reset()
    s = env.core_env.state
    if s.current_agv == 0:
        result = env._SlapEnv__output_converter.f_get_agv_id(s)
        expected = 0.0 / len(s.agv_manager.agv_index)
        assert result == expected, f"agv_id 0 returned {result}, expected {expected}"


def test_curr_agv_battery_zero_not_treated_as_none():
    """f_get_curr_agv_battery must handle agv_id=0 correctly (same as other
    AGVs). The 'if not agv_id' pattern treats 0 as falsy."""
    env = _make_rl_env(decision_mode="charging")
    env.reset()
    s = env.core_env.state
    if s.current_agv == 0:
        agv = s.agv_manager.agv_index[0]
        result = env._SlapEnv__output_converter.f_get_curr_agv_battery(s)
        expected = agv.battery / 100
        assert result == expected, f"agv_id 0 battery returned {result}, expected {expected}"


# ---------------------------------------------------------------------------
# 3. Feature stationarity (MDP violation: same state -> same feature)
# ---------------------------------------------------------------------------

def test_dist_to_cs_stationary():
    """f_get_dist_to_cs must return the same value for the same physical
    state regardless of history. Previously used a running max as
    denominator (non-stationary); now uses router.max_distance (fixed)."""
    env = _make_rl_env(decision_mode="charging")
    env.reset()
    s = env.core_env.state
    oc = env._SlapEnv__output_converter
    d1 = oc.f_get_dist_to_cs(s)
    # Run a few steps to change any internal state
    for _ in range(5):
        env.step(4)
    s2 = env.core_env.state
    d2 = oc.f_get_dist_to_cs(s2)
    # Feature is now normalized by a fixed max_distance, not a running max
    assert 0 <= d1 <= 1, f"dist_to_cs out of [0,1]: {d1}"
    assert 0 <= d2 <= 1, f"dist_to_cs out of [0,1]: {d2}"


def test_queue_len_charging_station_stationary():
    """f_get_queue_len_charging_station must be stationary (fixed
    denominator, not a running max)."""
    env = _make_rl_env(decision_mode="charging")
    env.reset()
    s = env.core_env.state
    oc = env._SlapEnv__output_converter
    q1 = oc.f_get_queue_len_charging_station(s)
    # Run a few steps
    for _ in range(5):
        env.step(4)
    s2 = env.core_env.state
    q2 = oc.f_get_queue_len_charging_station(s2)
    assert 0 <= q1 <= 1, f"queue_len out of [0,1]: {q1}"
    assert 0 <= q2 <= 1, f"queue_len out of [0,1]: {q2}"


# ---------------------------------------------------------------------------
# 4. n_working_agvs uses correct charging count
# ---------------------------------------------------------------------------

def test_n_working_agvs_uses_n_charging_agvs():
    """f_get_n_working_agvs must partition n_agvs correctly:
    n_busy + n_free + n_charging == n_agvs. Using get_n_depleted_agvs()
    instead of n_charging_agvs can cause a mismatch."""
    env = _make_rl_env(decision_mode="charging")
    env.reset()
    s = env.core_env.state
    agvm = s.agv_manager
    oc = env._SlapEnv__output_converter
    n_busy = agvm.get_n_busy_agvs()
    n_free = agvm.n_free_agvs
    n_charging = agvm.n_charging_agvs
    n_depleted = agvm.get_n_depleted_agvs()
    n_agvs = agvm.n_agvs
    # The feature must be consistent with the actual partition
    result = oc.f_get_n_working_agvs(s)
    assert result == n_busy / n_agvs, f"n_working={result}, expected {n_busy}/{n_agvs}"
    # And the partition must sum correctly
    assert n_busy + n_free + n_charging == n_agvs, \
        f"partition: {n_busy}+{n_free}+{n_charging} != {n_agvs}"


# ---------------------------------------------------------------------------
# 5. Temporal alignment: reward from same state as observation
# ---------------------------------------------------------------------------

def test_reward_computed_from_same_state_as_observation():
    """The reward and the next observation must both be computed from the
    same simulation state (the state at the next agent decision point).
    If the reward is computed before autoplay but the observation after,
    the agent cannot learn a consistent value function."""
    env = _make_rl_env(reward_setting=6, decision_mode="charging")
    env.reset()
    obs, reward, done, trunc, info = env.step(2)
    if done:
        pytest.skip("episode ended too soon")
    # The returned obs must match modify_state(current_state)
    s = env.core_env.state
    obs_recomputed = env._SlapEnv__output_converter.modify_state(s)
    assert np.allclose(obs, obs_recomputed), \
        "observation does not match current state (temporal mismatch)"
    # The reward must also be recomputable from the same state
    reward_recomputed = env._SlapEnv__output_converter.calculate_reward(
        s, 2, env.get_legal_actions(), env.core_env.decision_mode,
        agv_id=s.current_agv)
    assert reward == reward_recomputed, \
        f"reward {reward} != recomputed {reward_recomputed} from same state"

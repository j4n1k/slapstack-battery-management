"""Stage 4: Characterization tests for the battery-management simulation.

Focused tests (not extending the large ``tests/test_bm.py``) covering the
observed decision flow and invariants. Grounded in the observed behavior
documented in ``docs/simulation-flow.md``.

Sections:
  A. reset / first decision / return conventions
  B. each decision mode (delivery, retrieval, charging_check, charging)
  C. charging flow (travel to CS, queue, completion, AGV release)
  D. terminal state & determinism
  E. action conversion for every decision mode
  F. invariants over a full episode
  G. known-defect regression tests (xfail -> Stage 5 fixes flip them)

The smallest meaningful use case (``minislap``) is used so tests stay fast.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from slapstack_controls.storage_policies import BatchFIFO, ClosestOpenLocation
from slapstack_controls.charging_policies import FixedChargePolicy
from tests._sim_helpers import (
    EventTrace, config4_converters, drive_config4, make_minislap_env,
)


# ---------------------------------------------------------------------------
# A. reset / first decision / return conventions
# ---------------------------------------------------------------------------

def test_reset_returns_obs_info_tuple_with_converter():
    env = make_minislap_env(config4_converters(), with_converter=True)
    result = env.reset()
    assert isinstance(result, tuple) and len(result) == 2
    obs, info = result
    assert isinstance(obs, np.ndarray)
    assert isinstance(info, dict)


def test_reset_returns_state_without_converter():
    """Without an output_converter, reset returns (state, {}) — the state
    itself is the observation (C1 fix)."""
    from slapstack.core_state import State
    env = make_minislap_env(config4_converters(), with_converter=False)
    result = env.reset()
    assert isinstance(result, tuple) and len(result) == 2
    obs, info = result
    assert isinstance(obs, State)
    assert info == {}


def test_first_decision_mode_config4_is_charging():
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    # Config 4 autoplays delivery/retrieval/charging_check; the first decision
    # surfaced to the agent is the charging-duration decision.
    assert env.core_env.decision_mode == "charging"
    assert env.strategy_configuration == 4


def test_step_returns_gymnasium_5tuple():
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    a = 4  # threshold index -> charging_thresholds[4] == 80
    result = env.step(a)
    assert isinstance(result, tuple) and len(result) == 5
    obs, reward, terminated, truncated, info = result
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    # Observed: truncated is always False (documented defect C12).
    assert truncated is False


# ---------------------------------------------------------------------------
# B. each decision mode
# ---------------------------------------------------------------------------

def test_delivery_decision_surfaces_in_config0():
    """Config 0 (no converters) surfaces delivery as a direct location int."""
    env = make_minislap_env([], with_converter=False)
    env.reset()
    assert env.strategy_configuration == 0
    assert env.core_env.decision_mode == "delivery"
    la = env.core_env.legal_actions
    assert isinstance(la, list) and len(la) > 0
    assert all(isinstance(x, (int, np.integer)) for x in la)


def test_retrieval_decision_surfaces_in_config0():
    """Driving config 0 long enough surfaces a retrieval decision."""
    env = make_minislap_env([], with_converter=False)
    env.reset()
    seen_retrieval = False
    for _ in range(200):
        mode = env.core_env.decision_mode
        if mode == "retrieval":
            la = env.core_env.legal_actions
            assert isinstance(la, list) and len(la) > 0
            assert all(isinstance(x, (int, np.integer)) for x in la)
            seen_retrieval = True
            break
        if mode == "delivery":
            a = env.core_env.legal_actions[0]
        elif mode == "charging_check":
            a = 0  # don't charge
        elif mode == "charging":
            a = FixedChargePolicy(100).get_action(
                env.core_env.state,
                agv_id=env.core_env.previous_event.agv_id)
        else:
            break
        _, _, done, _, _ = env.step(a)
        if done:
            break
    assert seen_retrieval, "retrieval decision never surfaced in config 0"


def test_charging_check_decision_surfaces_in_config9():
    """Config 9 (1 sto + 1 ret + 1 charge, 0 go_charging) surfaces
    charging_check to the agent."""
    env = make_minislap_env(
        [BatchFIFO(), ClosestOpenLocation(very_greedy=False),
         FixedChargePolicy(100)],
        with_converter=False)
    env.reset()
    assert env.strategy_configuration == 9
    assert env.core_env.decision_mode == "charging_check"


def test_charging_duration_decision_in_config4():
    """Config 4 surfaces the charging-duration decision (the trainer's mode)."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    assert env.core_env.decision_mode == "charging"
    # The action is a charging duration (float seconds) in the no-converter path.
    a = FixedChargePolicy(100).get_action(
        env.core_env.state, agv_id=env.core_env.previous_event.agv_id)
    assert isinstance(a, float) and a > 0


# ---------------------------------------------------------------------------
# C. charging flow
# ---------------------------------------------------------------------------

def test_travel_to_charging_station_creates_charging_first_leg():
    """Reaching a 'charging' decision proves a ChargingFirstLeg was created
    and completed (config 4 autoplays the charging_check -> ChargingFirstLeg
    -> charging chain). At a charging decision, the previous event is a
    ChargingFirstLeg and the AGV sits on a charging-station tile."""
    from slapstack.core_events import ChargingFirstLeg
    from slapstack.helpers import StorageKeys
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    assert env.core_env.decision_mode == "charging"
    prev = env.core_env.previous_event
    assert isinstance(prev, ChargingFirstLeg)
    # The AGV must have arrived at a charging-station tile.
    s = env.core_env.state
    assert prev.last_node in np.argwhere(
        s.agv_manager.router.s[:, :, 0] == StorageKeys.CHARGING_STATION)


def test_occupied_cs_queue_handling():
    """When multiple AGVs target the same CS, only the head-of-queue Charging
    event lives in the heap; the rest wait in queued_charging_events."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    n, done = drive_config4(env, max_decisions=30)
    am = env.core_env.state.agv_manager
    for cs, q in am.queued_charging_events.items():
        if len(q) > 1:
            # The second-in-queue must NOT be in the running heap.
            second = q[1]
            assert not any(e is second for e in env.core_env.events.running)
    assert done or n > 0


def test_charging_completion_releases_agv():
    """After a full charging episode, the AGV is released: charging_needed
    cleared, n_charging_stops incremented."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    n, done = drive_config4(env, max_decisions=30)
    am = env.core_env.state.agv_manager
    stops = [a.n_charging_stops for a in am.agv_index.values()]
    assert any(s > 0 for s in stops), f"no charging stops recorded: {stops}"


def test_agv_release_after_charging_is_free():
    """An AGV that finished charging is no longer marked charging_needed."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    n, done = drive_config4(env, max_decisions=30)
    am = env.core_env.state.agv_manager
    for agv in am.agv_index.values():
        if agv.n_charging_stops > 0 and agv.free:
            assert not agv.charging_needed


# ---------------------------------------------------------------------------
# D. terminal state & determinism
# ---------------------------------------------------------------------------

def test_terminal_state_config4_completes():
    """Config 4 on minislap completes all orders (observed: 30 decisions)."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    n, done = drive_config4(env, max_decisions=500)
    assert done
    assert env.core_env.events.all_orders_complete()
    assert env.core_env.state.done is True
    assert len(env.core_env.state.trackers.finished_orders) > 0


def test_completed_run_not_reported_as_failure():
    """A completed run must not be classified as a premature-termination
    failure (Stage 5 candidate S5). Verify via the run_simulation summary."""
    from experiments.run_simulation import run_simulation, _parse_args
    args = _parse_args(["--use-case", "minislap", "--seed", "56513"])
    summary = run_simulation(args)
    assert summary.status == "completed"
    assert summary.failure_reason is None


def test_fixed_seed_determinism_full_episode():
    """Two full episodes with the same seed produce identical KPIs."""
    summaries = []
    for _ in range(2):
        env = make_minislap_env(config4_converters(), with_converter=False)
        env.reset()
        drive_config4(env, max_decisions=500)
        s = env.core_env.state
        summaries.append({
            "time": s.time,
            "finished": len(s.trackers.finished_orders),
            "avg_st": round(s.trackers.average_service_time, 6),
            "n_steps": s.n_steps,
        })
    assert summaries[0] == summaries[1]


# ---------------------------------------------------------------------------
# E. action conversion for every decision mode
# ---------------------------------------------------------------------------

def test_action_conversion_delivery_config0():
    """Config 0 delivery: action is a location int, passed through unchanged."""
    env = make_minislap_env([], with_converter=False)
    env.reset()
    assert env.core_env.decision_mode == "delivery"
    loc = env.core_env.legal_actions[0]
    out = env._SlapEnv__transform_action(loc)
    assert out == loc


def test_action_conversion_retrieval_config0():
    """Config 0 retrieval: action is a location int, passed through."""
    env = make_minislap_env([], with_converter=False)
    env.reset()
    reached = False
    for _ in range(200):
        mode = env.core_env.decision_mode
        if mode == "retrieval":
            loc = env.core_env.legal_actions[0]
            out = env._SlapEnv__transform_action(loc)
            assert out == loc
            reached = True
            break
        if mode == "delivery":
            a = env.core_env.legal_actions[0]
        elif mode == "charging_check":
            a = 0
        elif mode == "charging":
            a = FixedChargePolicy(100).get_action(
                env.core_env.state,
                agv_id=env.core_env.previous_event.agv_id)
        else:
            break
        _, _, done, _, _ = env.step(a)
        if done:
            break
    assert reached


def test_action_conversion_charging_config4_returns_duration():
    """Config 4 (with converter, RL path): a threshold index is converted to a
    charging-duration float (seconds)."""
    env = make_minislap_env(
        config4_converters(), thresholds=[40, 50, 60, 70, 80],
        with_converter=True)
    env.reset()
    assert env.core_env.decision_mode == "charging"
    # action index 4 -> threshold 80 -> duration = (80 - battery)/rate > 0
    dur = env._SlapEnv__transform_action(4)
    assert isinstance(dur, float) and dur > 0


def test_action_conversion_charging_check_config4():
    """Config 4 charging_check: with >2 thresholds, an action index is
    converted to a charging-duration; with 2 thresholds, passed through."""
    env = make_minislap_env(
        config4_converters(), thresholds=[40, 50, 60, 70, 80],
        with_converter=True)
    env.reset()
    # The first surfaced decision is charging (config 4 autoplays
    # charging_check); exercise the transform in charging_check mode directly.
    env.core_env.decision_mode = "charging_check"
    out = env._SlapEnv__transform_action(2)  # threshold 60
    assert isinstance(out, float)


# ---------------------------------------------------------------------------
# F. invariants over a full episode
# ---------------------------------------------------------------------------

def _run_full_episode_check_invariants():
    """Run config 4 to completion and collect invariant violations."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    viol = {
        "battery_lo": 0, "battery_hi": 0, "neg_dur": 0, "counts": 0,
        "multi_queue": 0, "cs_mismatch": 0, "time_back": 0,
    }
    min_b, max_b = None, None
    n, done = 0, False
    while not done and n < 500:
        s = env.core_env.state
        am = s.agv_manager
        for agv in am.agv_index.values():
            b = float(agv.battery)
            min_b = b if min_b is None or b < min_b else min_b
            max_b = b if max_b is None or b > max_b else max_b
            if b < -1e-6:
                viol["battery_lo"] += 1
            if b > 100 + 1e-6:
                viol["battery_hi"] += 1
        if (am.get_n_busy_agvs() + am.get_n_free_agvs()
                + am.get_n_depleted_agvs() != am.n_agvs):
            viol["counts"] += 1
        seen = {}
        for cs, q in am.queued_charging_events.items():
            for ce in q:
                if ce.agv_id in seen:
                    viol["multi_queue"] += 1
                seen[ce.agv_id] = cs
        for cs, agvs in am.booked_charging_stations.items():
            q = am.queued_charging_events.get(cs, [])
            if agvs and q and agvs[0].id != q[0].agv_id:
                viol["cs_mismatch"] += 1
        t0 = s.time
        a = FixedChargePolicy(100).get_action(
            s, agv_id=env.core_env.previous_event.agv_id)
        if isinstance(a, (int, float)) and a < -1e-9:
            viol["neg_dur"] += 1
        _, _, done, _, _ = env.step(a)
        if s.time < t0 - 1e-9:
            viol["time_back"] += 1
        n += 1
    return done, n, min_b, max_b, viol


def test_invariant_battery_bounds():
    _, _, min_b, max_b, _ = _run_full_episode_check_invariants()
    assert min_b is not None
    assert min_b >= -1e-6, f"battery below 0: {min_b}"
    assert max_b <= 100 + 1e-6, f"battery above 100: {max_b}"


def test_invariant_charging_duration_nonnegative():
    _, _, _, _, viol = _run_full_episode_check_invariants()
    assert viol["neg_dur"] == 0, f"negative charging durations: {viol['neg_dur']}"


def test_invariant_agv_counts_partition():
    _, _, _, _, viol = _run_full_episode_check_invariants()
    assert viol["counts"] == 0, (
        f"n_busy + n_free + n_depleted != n_agvs: {viol['counts']}")


def test_invariant_agv_single_charging_queue():
    _, _, _, _, viol = _run_full_episode_check_invariants()
    assert viol["multi_queue"] == 0, (
        f"AGV in multiple charging queues: {viol['multi_queue']}")


def test_invariant_cs_occupancy_consistent():
    _, _, _, _, viol = _run_full_episode_check_invariants()
    assert viol["cs_mismatch"] == 0, (
        f"CS booked/queued head mismatch: {viol['cs_mismatch']}")


def test_invariant_event_times_monotonic():
    _, _, _, _, viol = _run_full_episode_check_invariants()
    assert viol["time_back"] == 0, (
        f"event time moved backward: {viol['time_back']}")


# ---------------------------------------------------------------------------
# G. defect regression tests (fixed in Stage 5)
# ---------------------------------------------------------------------------

def test_regression_charging_duration_nonnegative_after_c9_fix():
    """After the C9 fix, choosing a threshold below the current battery
    (action 0, threshold 0) yields a non-negative charging duration."""
    env = make_minislap_env(
        config4_converters(), thresholds=[0, 100], with_converter=True)
    env.reset()
    assert env.core_env.decision_mode == "charging"
    s = env.core_env.state
    agv = s.agv_manager.agv_index[s.current_agv]
    assert float(agv.battery) > 0
    dur = env._SlapEnv__transform_action(0)
    # Must hold once C9 is fixed; currently returns a negative value.
    assert dur >= 0, f"negative charging duration: {dur}"


def test_regression_reset_without_converter_returns_tuple():
    """After the C1 fix, reset() always returns (obs, info) even without
    an output_converter."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    result = env.reset()
    # Gymnasium requires (obs, info); observed: bare State.
    assert isinstance(result, tuple) and len(result) == 2


def test_regression_multidiscrete_mask_uses_bool_not_bool8():
    """C8: np.bool8 was removed in numpy 2.x. The MultiDiscrete branch of
    valid_action_mask must use dtype=bool so it doesn't crash."""
    import gymnasium as gym
    import numpy as np
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    n_thresholds = len(env.core_env.state.params.charging_thresholds)
    n_cs = env.core_env.state.agv_manager.n_charging_stations
    original = env.action_space
    try:
        env.action_space = gym.spaces.MultiDiscrete([n_thresholds, n_cs + 1])
        mask = env.valid_action_mask()
        assert mask.dtype == bool
        assert mask.shape == (n_thresholds + n_cs + 1,)
    finally:
        env.action_space = original


def test_regression_f_get_t_next_order_returns_delta_not_zero():
    """C5: f_get_t_next_order computed state.next_e.time - state.next_e.time
    (same operand twice), always returning 0. Should return the time delta
    from state.time to state.next_e.time."""
    from slapstack_controls.output_converters import FeatureConverterCharging
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    state = env.core_env.state
    assert state.next_e is not None, "test requires a pending next event"
    result = FeatureConverterCharging.f_get_t_next_order(state)
    expected = state.next_e.time - state.time
    assert result == expected, f"expected {expected}, got {result}"


def test_regression_feature_converter_modify_state_preserves_cache():
    """C7: FeatureConverter.modify_state called self.__init__ on every
    invocation, resetting all caches (flattened_entropies, fill_level_per_lane,
    etc.) to None. After the fix, caches persist across calls."""
    from slapstack_controls.output_converters import FeatureConverter
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    state = env.core_env.state
    fc = FeatureConverter(['lanewise_entropy_avg'])
    fc.modify_state(state)
    assert fc.flattened_entropies is not None
    # Plant a sentinel; if __init__ runs, it resets to None and the feature
    # re-computes from state (losing the sentinel).
    sentinel = np.array([999.0])
    fc.flattened_entropies = sentinel
    fc.modify_state(state)
    assert fc.flattened_entropies is sentinel, \
        "cache was reset (re-initialized) on second modify_state call"


# ---------------------------------------------------------------------------
# H. battery clamp invariant tests (S2 upper, S3 lower)
# ---------------------------------------------------------------------------

def test_regression_charge_battery_clamps_to_100():
    """S2: charge_battery had only an assert (that prints on failure) with no
    clamp. A large charging_time could push battery above 100."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    agvm = env.core_env.state.agv_manager
    agv_id = list(agvm.agv_index.keys())[0]
    agv = agvm.agv_index[agv_id]
    agv.battery = 90.0
    # charge enough to exceed 100
    big_time = (20.0 / agvm.charging_rate) + 1
    agvm.charge_battery(big_time, agv_id)
    assert agv.battery <= 100.0, f"battery exceeded 100: {agv.battery}"


def test_regression_deplete_battery_clamps_to_0():
    """S3: deplete_battery had no floor; a long route could push battery
    below 0."""
    env = make_minislap_env(config4_converters(), with_converter=False)
    env.reset()
    agvm = env.core_env.state.agv_manager
    agv_id = list(agvm.agv_index.keys())[0]
    agv = agvm.agv_index[agv_id]
    agv.battery = 5.0
    # deplete more than available
    big_t = (10.0 / agvm.consumption_rate_unloaded) + 1
    agvm.deplete_battery(big_t, loaded=False, agv_id=agv_id)
    assert agv.battery >= 0.0, f"battery went below 0: {agv.battery}"


# ---------------------------------------------------------------------------
# I. action validation test (S7)
# ---------------------------------------------------------------------------

def test_regression_out_of_range_action_raises_valueerror_not_indexerror():
    """S7: __transform_action indexes charging_thresholds[agent_action] before
    the core sees it (RL path with output_converter). An out-of-range action
    raised IndexError (a raw Python error) instead of a clean ValueError."""
    env = make_minislap_env(
        config4_converters(), thresholds=[40, 50, 60, 70, 80],
        with_converter=True)
    env.reset()
    assert env.core_env.decision_mode == "charging"
    bad_action = 999  # well outside Discrete(5)
    try:
        env.step(bad_action)
    except ValueError:
        pass  # expected after fix
    except IndexError:
        pytest.fail("IndexError instead of ValueError for out-of-range action")
    except Exception as e:
        pytest.fail(f"unexpected exception type {type(e).__name__}: {e}")

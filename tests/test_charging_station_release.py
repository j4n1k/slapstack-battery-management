"""Regression tests for charging-station booking release (known-issues C13).

`release_charging_station` / `release_travel_to_cs` pop an AGV from the
booked/travel list by index, but if the AGV is absent the bare ``except``
left ``idx`` unbound and ``pop(idx)`` raised ``UnboundLocalError``. This
crashed a 2M-step RL training run at 96% (2026-08-06). The author's intent
("no cs booked" print) was to skip the pop when the AGV has no booking.

Second, `Charging.handle` had no processed-guard: the codebase marks events
as handled (`Order._handled`, `Charging.intercepted`) precisely so a heap pop
does not re-process them, but a completed Charging event was left unguarded.
A duplicate heap pop re-ran `forced_handle`, releasing an already-released
booking and advancing the queue twice. `Charging.completed` now guards it.
"""
import os
import sys

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests._sim_helpers import config4_converters, make_minislap_env
from slapstack.core_events import Charging
from slapstack_controls.charging_policies import (
    FixedChargePolicy, LowTHChargePolicy,
)


@pytest.fixture
def agv_manager():
    env = make_minislap_env(converters=config4_converters())
    env.reset()
    yield env.core_env.state.agv_manager
    env.close()


def test_release_charging_station_absent_agv_does_not_crash(agv_manager):
    am = agv_manager
    agv = am.agv_index[0]
    cs = am.charging_stations[0]
    am.booked_charging_stations[cs] = [am.agv_index[1]]

    am.release_charging_station(cs, agv)

    assert agv not in am.booked_charging_stations[cs]
    assert am.agv_index[1] in am.booked_charging_stations[cs]


def test_release_travel_to_cs_absent_agv_does_not_crash(agv_manager):
    am = agv_manager
    agv = am.agv_index[0]
    cs = am.charging_stations[0]

    am.log_travel_to_cs(cs, agv)
    am.release_travel_to_cs(cs, agv)
    am.release_travel_to_cs(cs, agv)

    assert agv not in am.travel_to_charging_stations[cs]


def _find_pending_charging_event(env, max_decisions=300):
    """Drive the env until a not-yet-handled Charging event sits in the event
    heap, and return (event, core)."""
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
            raise AssertionError(f"unexpected decision mode {mode}")
        _, _, done, _, _ = env.step(a)
        n += 1
        core = env.core_env
        for e in core.events.running:
            if isinstance(e, Charging):
                return e, core
    raise AssertionError("no pending Charging event observed")


def test_charging_event_handled_twice_does_not_double_release():
    env = make_minislap_env(converters=config4_converters())
    try:
        event, core = _find_pending_charging_event(env)
        state = core.state
        am = state.agv_manager
        cs = event.cs_pos
        agv_id = event.agv_id
        assert agv_id in [a.id for a in am.booked_charging_stations[cs]]
        q_len = len(am.queued_charging_events[cs])

        event.handle(state)
        assert agv_id not in [a.id for a in am.booked_charging_stations[cs]]
        assert len(am.queued_charging_events[cs]) == q_len - 1

        # Duplicate heap pop (the C13 defect): must be a no-op, not a second
        # release and not a second queue advance.
        event.handle(state)
        assert len(am.queued_charging_events[cs]) == q_len - 1
        assert agv_id not in [a.id for a in am.booked_charging_stations[cs]]
    finally:
        env.close()

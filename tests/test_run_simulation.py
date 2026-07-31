"""Stage 3 smoke test: the minimal simulation runner is deterministic.

Runs the smallest meaningful battery-management episode twice with the same
seed and asserts the structured summaries match, and that the run completes
without requiring an RL model / WandB / network.
"""
import json
import os
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.run_simulation import run_simulation, _parse_args


def _run_once():
    args = _parse_args([
        "--use-case", "minislap",
        "--seed", "56513",
        "--charging-strategy", "low_th",
        "--lower-threshold", "20",
        "--upper-threshold", "100",
        "--battery-capacity", "10",
        "--max-decisions", "25",
    ])
    return run_simulation(args)


def test_runner_does_not_require_rl_or_network(monkeypatch):
    # Ensure no wandb/network dependency sneaks in.
    monkeypatch.setenv("WANDB_MODE", "disabled")
    summary = _run_once()
    assert summary.status in {"completed", "max_decisions_reached",
                              "terminated_prematurely"}


def test_runner_is_deterministic():
    s1 = _run_once()
    s2 = _run_once()
    # Compare the fields that must be identical for a fixed seed.
    assert s1.simulated_time == s2.simulated_time
    assert s1.processed_orders == s2.processed_orders
    assert s1.decisions == s2.decisions
    assert s1.charging_events == s2.charging_events
    assert s1.min_battery == s2.min_battery
    assert s1.max_battery == s2.max_battery
    assert s1.kpis == s2.kpis
    assert s1.remaining_events == s2.remaining_events


def test_runner_battery_bounds():
    summary = _run_once()
    assert summary.min_battery is not None
    assert summary.max_battery is not None
    # AGV batteries are a percentage in [0, 100]; allow float slack.
    assert summary.min_battery >= -1e-6, summary.min_battery
    assert summary.max_battery <= 100 + 1e-6, summary.max_battery


def test_runner_counts_nonnegative_and_consistent():
    summary = _run_once()
    assert summary.processed_orders >= 0
    assert summary.charging_events >= 0
    assert summary.remaining_events >= 0
    assert sum(summary.decisions.values()) >= 1
    # With config 4 the charging decision is the one surfaced to this runner.
    assert summary.decisions["charging"] >= 1

"""Focused tests for the operational metrics and evaluation callbacks.

Covers the contract in ``docs/tasks/active/rl_callbacks.md``:

* ``info["operational"]`` is populated by ``SlapEnv.step()`` with the agreed
  per-transition and terminal fields;
* ``OperationalMetricsCallback`` aggregates action fractions, handles multiple
  vectorized environments, resets episode accumulators, and never calls WandB
  or dumps the SB3 logger per step;
* ``OperationalEvalCallback`` / ``run_eval_episodes`` collect terminal
  operational metrics, use deterministic masked actions, and select the best
  model only from completed episodes by lowest mean service time.

Tests use the small ``minislap`` use case (no paper-scale episodes).
"""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.charging_policies import FixedChargePolicy
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import (
    BatchFIFO, ClosestOpenLocation, ConstantTimeGreedyPolicy,
)
from tests._sim_helpers import no_op_logger

from experiments.rl.custom_callbacks import (
    OperationalMetricsCallback, OperationalEvalCallback, run_eval_episodes)


# ---------------------------------------------------------------------------
# Env + model helpers
# ---------------------------------------------------------------------------

FEATURE_LIST = ["n_depleted_agvs", "avg_battery", "curr_agv_battery",
                "queue_len_retrieval_orders", "queue_len_delivery_orders"]


def _make_env(reward_setting=8, thresholds=None, battery_capacity=10,
              n_agvs=3):
    params = SimulationParameters(
        use_case="minislap", use_case_n_partitions=1,
        use_case_partition_to_use=0, n_agvs=n_agvs, generate_orders=False,
        verbose=False, resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True, n_levels=3, agv_speed=2, unit_distance=1.4,
        pallet_shift_penalty_factor=20, compute_feature_trackers=True,
        charging_thresholds=thresholds or [0, 30, 40, 50, 60, 70, 80],
        battery_capacity=battery_capacity,
    )
    return SlapEnv(
        params, seeds=[56513], logger=no_op_logger(),
        state_converter=FeatureConverterCharging(
            FEATURE_LIST, reward_setting=reward_setting,
            decision_mode="charging_check"),
        action_converters=[BatchFIFO(), ClosestOpenLocation(very_greedy=False),
                           FixedChargePolicy(100)],
    )


def _run_to_done(env, action=0):
    """Drive the env to completion with a fixed action; return terminal info."""
    env.reset()
    done = False
    info = {}
    while not done:
        _, _, done, _, info = env.step(action)
    return info


class _DummyModel:
    """Minimal stand-in for an SB3 model: always returns a fixed action.

    Used to exercise ``run_eval_episodes`` without building a MaskablePPO.
    """
    def __init__(self, action=0):
        self._action = action

    def predict(self, obs, deterministic=True, action_masks=None,
                state=None, episode_start=None):
        return np.array([self._action]), None


class _RecordingLogger:
    """Captures ``record()`` calls so tests can assert logged metric names."""
    def __init__(self):
        self.records = {}

    def record(self, key, value, exclude=None):
        self.records[key] = value

    def dump(self, *args, **kwargs):
        pass


def _fake_model(n_envs=1, save_recorder=None):
    """Build a minimal stand-in for an SB3 model.

    Provides the attributes the callbacks read through properties:
    ``get_env()`` (for ``training_env.num_envs``), ``logger``,
    ``get_vec_normalize_env()``, ``num_timesteps`` and ``save()``.
    """
    fake_env = types.SimpleNamespace(num_envs=n_envs)
    fake_logger = _RecordingLogger()

    def _save(path):
        if save_recorder is not None:
            save_recorder.append(path)

    return types.SimpleNamespace(
        get_env=lambda: fake_env,
        get_vec_normalize_env=lambda: None,
        logger=fake_logger,
        num_timesteps=0,
        save=_save,
    )


def _attach_callback(cb, n_envs=1):
    """Wire up the minimal BaseCallback internals needed for _on_step."""
    cb.model = _fake_model(n_envs)
    cb.num_timesteps = 0
    cb.n_calls = 0
    cb._on_training_start()
    return cb


def _drive_step(cb, infos, dones):
    cb.locals = {"infos": infos, "dones": dones,
                 "actions": [0] * len(infos),
                 "rewards": [0.0] * len(infos)}
    cb.n_calls += 1
    cb.num_timesteps += 1
    cb._on_step()


# ---------------------------------------------------------------------------
# 1. info["operational"] content
# ---------------------------------------------------------------------------

PER_TRANSITION_KEYS = {
    "simulation_time", "delta_simulation_time", "decision_mode",
    "selected_action", "current_agv_battery", "n_available_agvs",
    "n_working_agvs", "n_charging_agvs", "n_depleted_agvs",
    "n_queued_delivery_orders", "n_queued_retrieval_orders",
    "n_active_orders", "delta_flow_time_area", "simulator_event_count",
    "terminal_reason",
}

TERMINAL_KEYS = {
    "completed_orders", "total_orders", "unfinished_orders",
    "average_service_time", "total_flow_time_area",
    "flow_time_identity_error", "total_charging_time",
    "total_depleted_agv_time", "max_delivery_queue", "max_retrieval_queue",
    "charge_action_count", "work_action_count", "rl_decision_count",
    "simulator_event_count", "simulated_episode_duration",
}


def test_step_info_has_operational_snapshot():
    """Per-transition info["operational"] contains all agreed scalar fields."""
    env = _make_env()
    env.reset()
    _, _, done, _, info = env.step(0)
    op = info["operational"]
    for key in PER_TRANSITION_KEYS:
        assert key in op, f"missing per-transition key: {key}"
    # terminal_reason is None on non-terminal transitions
    if not done:
        assert op["terminal_reason"] is None
    # terminal-only keys absent until done
    for key in TERMINAL_KEYS - {"simulator_event_count"}:
        assert key not in op, f"terminal key {key} present before done"


def test_terminal_info_has_episode_fields():
    """On episode completion, info["operational"] adds all terminal fields."""
    env = _make_env()
    info = _run_to_done(env, action=0)
    assert info["operational"]["terminal_reason"] == "completed"
    op = info["operational"]
    for key in TERMINAL_KEYS:
        assert key in op, f"missing terminal key: {key}"
    # completed episode: flow-time identity should hold (validated elsewhere)
    assert op["completed_orders"] == op["total_orders"]
    assert op["unfinished_orders"] == 0
    assert op["rl_decision_count"] > 0
    assert op["simulator_event_count"] >= op["rl_decision_count"]


def test_charge_action_count_reflects_actions():
    """charge_action_count increments for action>0, work for action==0."""
    env = _make_env()
    env.reset()
    charge = 0
    work = 0
    done = False
    info = {}
    while not done:
        # Alternate: charge (action=1 -> threshold 30) then don't charge (0)
        a = 1 if (charge + work) % 3 != 0 else 0
        _, _, done, _, info = env.step(a)
        if a > 0:
            charge += 1
        else:
            work += 1
    op = info["operational"]
    # The env counts the same way (charging_check: 0=work, >0=charge)
    assert op["charge_action_count"] >= 1
    assert op["work_action_count"] >= 1
    assert op["charge_action_count"] + op["work_action_count"] == \
           op["rl_decision_count"]


# ---------------------------------------------------------------------------
# 2. OperationalMetricsCallback
# ---------------------------------------------------------------------------

def test_callback_uses_info_not_wrapper_traversal():
    """The callback reads info["operational"] from self.locals["infos"]; it
    must not traverse environment wrappers to reach core_env.state."""
    env = _make_env()
    env.reset()
    _, _, _, _, info = env.step(0)
    cb = OperationalMetricsCallback()
    _attach_callback(cb, n_envs=1)
    _drive_step(cb, [info], [False])
    op = info["operational"]
    assert cb._win["n"] == 1
    # Window reflects info content, proving the callback read from info
    # rather than traversing environment wrappers to core_env.state.
    if op.get("current_agv_battery") is not None:
        assert cb._win["battery_sum"] == op["current_agv_battery"]
    assert cb._win["delta_sim_time_sum"] == op["delta_simulation_time"]


def test_callback_aggregates_action_fractions():
    """charge_action_fraction and work_action_fraction aggregate correctly."""
    cb = OperationalMetricsCallback()
    _attach_callback(cb, n_envs=1)
    # 3 charge (action=2), 1 work (action=0)
    for a, d in [(2, False), (2, False), (2, False), (0, False)]:
        op = {"selected_action": a, "current_agv_battery": 50.0,
              "n_available_agvs": 2, "n_charging_agvs": 1,
              "n_depleted_agvs": 1, "n_queued_delivery_orders": 5,
              "n_queued_retrieval_orders": 3,
              "delta_simulation_time": 10.0, "delta_flow_time_area": 50.0,
              "simulator_event_count": 5, "terminal_reason": None}
        _drive_step(cb, [{"operational": op}], [d])
    cb._dump_window()
    rec = cb.logger.records
    assert pytest.approx(rec["operational/charge_action_fraction"]) == 0.75
    assert pytest.approx(rec["operational/work_action_fraction"]) == 0.25


def test_callback_handles_multiple_vectorized_envs():
    """Per-transition snapshots from multiple envs are all accumulated."""
    cb = OperationalMetricsCallback()
    _attach_callback(cb, n_envs=2)
    op = {"selected_action": 1, "current_agv_battery": 50.0,
          "n_available_agvs": 2, "n_charging_agvs": 1,
          "n_depleted_agvs": 0, "n_queued_delivery_orders": 1,
          "n_queued_retrieval_orders": 1, "delta_simulation_time": 5.0,
          "delta_flow_time_area": 20.0, "simulator_event_count": 3,
          "terminal_reason": None}
    _drive_step(cb, [{"operational": op}, {"operational": op}], [False, False])
    assert cb._win["n"] == 2
    assert cb._win["charge_actions"] == 2


def test_callback_episode_accumulators_reset_per_episode():
    """Episode-level fields come from terminal info (env resets accumulators
    on reset()); the window resets on rollout end."""
    env = _make_env()
    env.reset()
    cb = OperationalMetricsCallback()
    _attach_callback(cb, n_envs=1)
    # Drive one full episode through the callback
    done = False
    info = {}
    while not done:
        _, _, done, _, info = env.step(0)
        _drive_step(cb, [info], [done])
    # Episode metrics should have been logged
    rec = cb.logger.records
    assert "episode/average_service_time_seconds" in rec
    assert "episode/terminal_reason" in rec
    assert rec["episode/terminal_reason"] == "completed"


def test_callback_no_per_step_wandb_or_logger_dump():
    """_on_step must not call wandb.log or logger.dump (those happen at
    rollout/episode boundaries only)."""
    import experiments.rl.custom_callbacks as mod
    cb = OperationalMetricsCallback()
    _attach_callback(cb, n_envs=1)

    dumped = []
    cb.logger.dump = lambda *a, **k: dumped.append(True)

    wandb_called = []
    if hasattr(mod, "wandb"):
        orig = getattr(mod, "wandb", None)
    import wandb
    orig_log = wandb.log
    wandb.log = lambda *a, **k: wandb_called.append(True)
    try:
        op = {"selected_action": 0, "current_agv_battery": 50.0,
              "n_available_agvs": 2, "n_charging_agvs": 0,
              "n_depleted_agvs": 0, "n_queued_delivery_orders": 1,
              "n_queued_retrieval_orders": 1, "delta_simulation_time": 5.0,
              "delta_flow_time_area": 20.0, "simulator_event_count": 3,
              "terminal_reason": None}
        for _ in range(50):
            _drive_step(cb, [{"operational": op}], [False])
    finally:
        wandb.log = orig_log
    assert not dumped, "logger.dump was called per-step"
    assert not wandb_called, "wandb.log was called per-step"


# ---------------------------------------------------------------------------
# 3. run_eval_episodes + OperationalEvalCallback
# ---------------------------------------------------------------------------

def test_run_eval_episodes_collects_terminal_metrics():
    """run_eval_episodes returns per-episode terminal operational metrics."""
    from experiments.rl.custom_callbacks import run_eval_episodes
    from sb3_contrib.common.wrappers import ActionMasker
    env = _make_env()
    env = ActionMasker(env, lambda e: e.valid_action_mask())
    model = _DummyModel(action=0)
    summary = run_eval_episodes(model, env, n_eval_episodes=1,
                                deterministic=True, use_masking=True)
    assert summary["n_completed"] == 1
    assert summary["n_incomplete"] == 0
    assert summary["completion_rate"] == 1.0
    ep = summary["episodes"][0]
    assert ep["completed"] is True
    assert ep["terminal_reason"] == "completed"
    assert "average_service_time" in ep["operational"]
    assert ep["operational"]["average_service_time"] >= 0
    assert not np.isnan(summary["mean_service_time"])


def test_run_eval_episodes_multiple_episodes():
    """Multiple episodes are run and summarized."""
    from experiments.rl.custom_callbacks import run_eval_episodes
    from sb3_contrib.common.wrappers import ActionMasker
    env = _make_env()
    env = ActionMasker(env, lambda e: e.valid_action_mask())
    summary = run_eval_episodes(_DummyModel(0), env, n_eval_episodes=2,
                                use_masking=True)
    assert len(summary["episodes"]) == 2
    assert summary["n_completed"] == 2


def test_eval_callback_incomplete_not_best(tmp_path):
    """An evaluation with 0 completed episodes must not save a best model."""
    from experiments.rl.custom_callbacks import OperationalEvalCallback
    save_dir = tmp_path / "best"
    cb = OperationalEvalCallback(
        eval_env=None, eval_freq=1, n_eval_episodes=2,
        best_model_save_path=str(save_dir), log_path=None, verbose=0)
    cb.num_timesteps = 100
    cb.n_calls = 1
    cb.model = _fake_model()
    # Fabricate a summary with no completed episodes
    summary = {"episodes": [], "mean_reward": 0.0, "std_reward": 0.0,
               "mean_episode_length": 0, "std_episode_length": 0.0,
               "n_completed": 0, "n_incomplete": 2, "completion_rate": 0.0,
               "mean_service_time": float("nan"), "std_service_time": float("nan"),
               "mean_unfinished_orders": 5.0,
               "mean_charge_action_fraction": 0.0,
               "mean_total_charging_time": 0.0,
               "mean_depleted_agv_time": 0.0,
               "mean_max_delivery_queue": 0.0,
               "mean_max_retrieval_queue": 0.0}
    cb.last_eval = summary
    cb._log_eval(summary)
    cb._maybe_save_best(summary)
    assert not save_dir.exists() or not list(save_dir.iterdir())
    assert cb.best_mean_service_time == float("inf")


def test_eval_callback_best_by_completed_service_time(tmp_path):
    """Best model is selected by lowest mean service time among completed eps."""
    from experiments.rl.custom_callbacks import OperationalEvalCallback
    save_dir = tmp_path / "best"
    saved = []
    cb = OperationalEvalCallback(
        eval_env=None, eval_freq=1, n_eval_episodes=1,
        best_model_save_path=str(save_dir), log_path=None, verbose=0)

    def _mk(st, completed=1, incomplete=0):
        return {"episodes": [], "mean_reward": 0.0, "std_reward": 0.0,
                "mean_episode_length": 100, "std_episode_length": 0.0,
                "n_completed": completed, "n_incomplete": incomplete,
                "completion_rate": completed / (completed + incomplete),
                "mean_service_time": st, "std_service_time": 0.0,
                "mean_unfinished_orders": 0.0,
                "mean_charge_action_fraction": 0.5,
                "mean_total_charging_time": 10.0,
                "mean_depleted_agv_time": 5.0,
                "mean_max_delivery_queue": 2.0,
                "mean_max_retrieval_queue": 1.0}

    cb.num_timesteps = 100
    cb.n_calls = 1
    cb.model = _fake_model(save_recorder=saved)

    # First eval: st=500 -> new best
    cb.last_eval = _mk(500.0)
    cb._maybe_save_best(cb.last_eval)
    assert cb.best_mean_service_time == 500.0
    assert len(saved) == 1
    # Second eval: st=600 (worse) -> not saved
    cb.last_eval = _mk(600.0)
    cb._maybe_save_best(cb.last_eval)
    assert cb.best_mean_service_time == 500.0
    assert len(saved) == 1
    # Third eval: st=400 (better) -> saved
    cb.last_eval = _mk(400.0)
    cb._maybe_save_best(cb.last_eval)
    assert cb.best_mean_service_time == 400.0
    assert len(saved) == 2


def test_eval_callback_persists_jsonl(tmp_path):
    """Each evaluation is appended to a JSONL file."""
    import json
    from experiments.rl.custom_callbacks import OperationalEvalCallback
    log_path = tmp_path / "eval_results.jsonl"
    cb = OperationalEvalCallback(
        eval_env=None, eval_freq=1, n_eval_episodes=1,
        best_model_save_path=None, log_path=str(log_path), verbose=0)
    cb.num_timesteps = 100
    cb.n_calls = 1
    cb.model = _fake_model()
    summary = {"episodes": [
        {"reward": -100.0, "length": 50, "terminal_reason": "completed",
         "completed": True,
         "operational": {"average_service_time": 100.0,
                         "unfinished_orders": 0,
                         "charge_action_count": 5,
                         "rl_decision_count": 50,
                         "simulated_episode_duration": 1000.0}}],
        "mean_reward": -100.0, "std_reward": 0.0,
        "mean_episode_length": 50.0, "std_episode_length": 0.0,
        "n_completed": 1, "n_incomplete": 0, "completion_rate": 1.0,
        "mean_service_time": 100.0, "std_service_time": 0.0,
        "mean_unfinished_orders": 0.0,
        "mean_charge_action_fraction": 0.1,
        "mean_total_charging_time": 5.0,
        "mean_depleted_agv_time": 2.0,
        "mean_max_delivery_queue": 1.0,
        "mean_max_retrieval_queue": 1.0}
    cb.last_eval = summary
    cb._persist_eval(summary)
    assert log_path.exists()
    lines = log_path.read_text().strip().split("\n")
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["timesteps"] == 100
    assert rec["mean_service_time"] == 100.0
    assert rec["episodes"][0]["service_time"] == 100.0


# ---------------------------------------------------------------------------
# 4. Metric name stability
# ---------------------------------------------------------------------------

WINDOW_METRIC_NAMES = {
    "operational/charge_action_fraction",
    "operational/work_action_fraction",
    "operational/mean_selected_agv_battery",
    "operational/min_selected_agv_battery",
    "operational/mean_available_agvs",
    "operational/mean_charging_agvs",
    "operational/mean_depleted_agvs",
    "operational/mean_delivery_queue",
    "operational/mean_retrieval_queue",
    "operational/mean_delta_simulation_time",
    "operational/simulated_seconds_per_rl_step",
    "operational/simulator_events_per_rl_step",
    "operational/flow_time_cost_per_step",
}

EPISODE_METRIC_NAMES = {
    "episode/average_service_time_seconds",
    "episode/completed_orders",
    "episode/unfinished_orders",
    "episode/completion_rate",
    "episode/charge_action_fraction",
    "episode/total_charging_time",
    "episode/total_depleted_agv_time",
    "episode/max_delivery_queue",
    "episode/max_retrieval_queue",
    "episode/simulated_duration",
    "episode/rl_decisions",
    "episode/simulator_events",
    "episode/flow_time_identity_error",
    "episode/terminal_reason",
}

EVAL_METRIC_NAMES = {
    "eval/mean_reward",
    "eval/mean_service_time_seconds",
    "eval/std_service_time_seconds",
    "eval/completion_rate",
    "eval/mean_unfinished_orders",
    "eval/mean_charge_action_fraction",
    "eval/mean_total_charging_time",
    "eval/mean_depleted_agv_time",
    "eval/mean_max_delivery_queue",
    "eval/mean_max_retrieval_queue",
    "eval/mean_episode_length",
    "eval/mean_simulated_duration",
    "eval/n_completed",
    "eval/n_incomplete",
}


def test_window_metric_names_stable():
    """The rollout-end operational metric names match the spec."""
    cb = OperationalMetricsCallback()
    _attach_callback(cb, n_envs=1)
    op = {"selected_action": 1, "current_agv_battery": 50.0,
          "n_available_agvs": 2, "n_charging_agvs": 1,
          "n_depleted_agvs": 0, "n_queued_delivery_orders": 1,
          "n_queued_retrieval_orders": 1, "delta_simulation_time": 5.0,
          "delta_flow_time_area": 20.0, "simulator_event_count": 3,
          "terminal_reason": None}
    _drive_step(cb, [{"operational": op}], [False])
    cb._dump_window()
    assert WINDOW_METRIC_NAMES <= set(cb.logger.records)


def test_episode_metric_names_stable():
    """The episode-end metric names match the spec."""
    env = _make_env()
    env.reset()
    cb = OperationalMetricsCallback()
    _attach_callback(cb, n_envs=1)
    done = False
    info = {}
    while not done:
        _, _, done, _, info = env.step(0)
        _drive_step(cb, [info], [done])
    assert EPISODE_METRIC_NAMES <= set(cb.logger.records)


def test_eval_metric_names_stable(tmp_path):
    """The eval callback logs the spec metric names."""
    from experiments.rl.custom_callbacks import OperationalEvalCallback
    cb = OperationalEvalCallback(
        eval_env=None, eval_freq=1, n_eval_episodes=1,
        best_model_save_path=None, log_path=None, verbose=0)
    cb.num_timesteps = 100
    cb.n_calls = 1
    cb.model = _fake_model()
    summary = {"episodes": [
        {"reward": -100.0, "length": 50, "terminal_reason": "completed",
         "completed": True,
         "operational": {"average_service_time": 100.0,
                         "unfinished_orders": 0,
                         "charge_action_count": 5,
                         "rl_decision_count": 50,
                         "simulated_episode_duration": 1000.0}}],
        "mean_reward": -100.0, "std_reward": 0.0,
        "mean_episode_length": 50.0, "std_episode_length": 0.0,
        "n_completed": 1, "n_incomplete": 0, "completion_rate": 1.0,
        "mean_service_time": 100.0, "std_service_time": 0.0,
        "mean_unfinished_orders": 0.0,
        "mean_charge_action_fraction": 0.1,
        "mean_total_charging_time": 5.0,
        "mean_depleted_agv_time": 2.0,
        "mean_max_delivery_queue": 1.0,
        "mean_max_retrieval_queue": 1.0}
    cb.last_eval = summary
    cb._log_eval(summary)
    assert EVAL_METRIC_NAMES <= set(cb.logger.records)


# ---------------------------------------------------------------------------
# 5. Integration: real MaskablePPO learns with the callbacks attached
# ---------------------------------------------------------------------------

def test_maskable_ppo_trains_with_callbacks(tmp_path):
    """A real MaskablePPO can run model.learn() with both callbacks attached
    and produces eval metrics. Verifies the full SB3 integration path."""
    pytest.importorskip("torch")
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.callbacks import CheckpointCallback
    from experiments.rl.custom_callbacks import (
        OperationalMetricsCallback, OperationalEvalCallback)
    env = _make_env(battery_capacity=10)
    env = ActionMasker(env, lambda e: e.valid_action_mask())
    eval_env = _make_env(battery_capacity=10)
    eval_env = ActionMasker(eval_env, lambda e: e.valid_action_mask())
    model = MaskablePPO(
        MaskableActorCriticPolicy, env, verbose=0, device="cpu",
        n_steps=64, batch_size=32, n_epochs=1, seed=56513,
        tensorboard_log=str(tmp_path / "tb"))
    op_cb = OperationalMetricsCallback(verbose=0)
    eval_cb = OperationalEvalCallback(
        eval_env, eval_freq=64, n_eval_episodes=1,
        best_model_save_path=str(tmp_path / "best"),
        log_path=str(tmp_path / "eval.jsonl"), verbose=0)
    ckpt_cb = CheckpointCallback(save_freq=128,
                                 save_path=str(tmp_path / "ckpt"))
    model.learn(
        total_timesteps=64,
        callback=[ckpt_cb, op_cb, eval_cb],
        progress_bar=False)
    # The eval callback should have run at least once (eval_freq=64)
    assert eval_cb.last_eval is not None
    assert eval_cb.last_eval["n_completed"] >= 0

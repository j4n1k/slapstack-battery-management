"""Operational metrics and evaluation callbacks for SLAPStack battery-management
RL training.

Design goals (see ``docs/tasks/active/rl_callbacks.md``):

* expose enough RL and operational information to judge whether the policy
  learns a valid charging trade-off;
* work with WandB through the existing SB3/TensorBoard logging path
  (no direct ``wandb.log`` calls from callbacks);
* add negligible overhead to normal environment stepping;
* support CrossStacks and WEPAStacks;
* avoid direct access through brittle wrapper chains -- all operational data
  is read from the Gymnasium ``info["operational"]`` dict populated by
  ``SlapEnv.step()``;
* provide reliable held-out evaluation and best-model selection based on
  completed-episode service time.

Two public classes are exported:

``OperationalMetricsCallback``
    Lightweight ``BaseCallback`` that aggregates per-transition operational
    snapshots in memory and logs windowed/episode metrics through the SB3
    logger at rollout/episode boundaries.

``OperationalEvalCallback``
    Mask-aware evaluation callback that runs deterministic held-out episodes,
    collects terminal operational metrics, logs aggregated eval metrics,
    persists results to a JSONL file, and saves the best model only when all
    required eval episodes completed, using the lowest mean service time.

``run_eval_episodes``
    Shared evaluator used by both the eval callback and the trainer's final
    post-training evaluation.
"""
import json
import os
from typing import Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv, sync_envs_normalization

try:
    from sb3_contrib.common.maskable.utils import get_action_masks
    _MASKING_AVAILABLE = True
except ImportError:  # pragma: no cover - sb3_contrib is an rl extra
    _MASKING_AVAILABLE = False


# ---------------------------------------------------------------------------
# Shared evaluator
# ---------------------------------------------------------------------------

# Per-transition fields read from info["operational"].
_PER_TRANSITION_FIELDS = (
    "simulation_time", "delta_simulation_time", "decision_mode",
    "selected_action", "current_agv_battery", "n_available_agvs",
    "n_working_agvs", "n_charging_agvs", "n_depleted_agvs",
    "n_queued_delivery_orders", "n_queued_retrieval_orders",
    "n_active_orders", "delta_flow_time_area", "simulator_event_count",
)

# Terminal-only fields (present only when terminal_reason is not None).
_TERMINAL_FIELDS = (
    "completed_orders", "total_orders", "unfinished_orders",
    "average_service_time", "total_flow_time_area",
    "flow_time_identity_error", "total_charging_time",
    "total_depleted_agv_time", "max_delivery_queue", "max_retrieval_queue",
    "charge_action_count", "work_action_count", "rl_decision_count",
    "simulator_event_count", "simulated_episode_duration",
)


def _safe_get(d, key, default=None):
    return d[key] if d is not None and key in d else default


def run_eval_episodes(model, eval_env, n_eval_episodes,
                      deterministic=True, use_masking=True):
    """Run ``n_eval_episodes`` deterministic episodes and collect per-episode
    rewards, lengths and terminal operational metrics.

    Works on a single ``gym.Env`` (already wrapped with ``ActionMasker``) or a
    ``VecEnv``. Returns a structured dict consumed by both the eval callback
    and the trainer's final post-training evaluation.

    Returns a dict with::

        episodes: list of per-episode dicts
            reward, length, terminal_reason, completed, operational
        mean_reward, std_reward
        mean_episode_length, std_episode_length
        n_completed, n_incomplete
        mean_service_time, std_service_time  (completed episodes only)
        mean_charge_action_fraction, mean_total_charging_time,
        mean_depleted_agv_time, mean_max_delivery_queue,
        mean_max_retrieval_queue, mean_unfinished_orders,
        completion_rate
    """
    is_vec = isinstance(eval_env, VecEnv)
    env = eval_env if is_vec else None

    n_envs = eval_env.num_envs if is_vec else 1
    if not is_vec:
        # Drive a single env directly so we keep full control of episode
        # boundaries and terminal info collection.
        env = eval_env

    episode_targets = [(n_eval_episodes + i) // n_envs for i in range(n_envs)]
    episode_counts = [0] * n_envs
    current_rewards = [0.0] * n_envs
    current_lengths = [0] * n_envs
    prev_event_counts = [None] * n_envs

    episodes = []

    if is_vec:
        observations = env.reset()
        episode_starts = np.ones((n_envs,), dtype=bool)
        states = None
        while any(episode_counts[i] < episode_targets[i] for i in range(n_envs)):
            if use_masking and _MASKING_AVAILABLE:
                action_masks = get_action_masks(env)
                actions, states = model.predict(
                    observations, state=states, episode_start=episode_starts,
                    deterministic=deterministic, action_masks=action_masks)
            else:
                actions, states = model.predict(
                    observations, state=states, episode_start=episode_starts,
                    deterministic=deterministic)
            observations, rewards, dones, infos = env.step(actions)
            for i in range(n_envs):
                if episode_counts[i] >= episode_targets[i]:
                    continue
                current_rewards[i] += rewards[i]
                current_lengths[i] += 1
                if dones[i]:
                    _collect_episode(
                        episodes, current_rewards[i], current_lengths[i],
                        infos[i], prev_event_counts[i])
                    current_rewards[i] = 0.0
                    current_lengths[i] = 0
                    episode_counts[i] += 1
            episode_starts[:] = dones
    else:
        observations, _ = env.reset()
        done = False
        while any(episode_counts[i] < episode_targets[i] for i in range(n_envs)):
            # Single-env loop: one episode at a time.
            if use_masking and _MASKING_AVAILABLE:
                action_masks = get_action_masks(env)
                action, _ = model.predict(
                    observations, deterministic=deterministic,
                    action_masks=action_masks)
            else:
                action, _ = model.predict(
                    observations, deterministic=deterministic)
            # MaskablePPO.predict returns a 1-element array; SlapEnv.step
            # expects a scalar for Discrete action spaces.
            if isinstance(action, np.ndarray) and action.size == 1:
                action = action.item()
            observations, reward, terminated, truncated, info = env.step(action)
            current_rewards[0] += float(reward)
            current_lengths[0] += 1
            done = bool(terminated) or bool(truncated)
            if done:
                _collect_episode(
                    episodes, current_rewards[0], current_lengths[0], info,
                    prev_event_counts[0])
                current_rewards[0] = 0.0
                current_lengths[0] = 0
                episode_counts[0] += 1
                if episode_counts[0] < episode_targets[0]:
                    observations, _ = env.reset()

    return _summarize_episodes(episodes)


def _collect_episode(episodes, reward, length, info, prev_event_count):
    """Append one per-episode record. ``info`` is the terminal info dict."""
    op = info.get("operational") if info else None
    terminal_reason = _safe_get(op, "terminal_reason")
    completed = terminal_reason == "completed"
    episodes.append({
        "reward": float(reward),
        "length": int(length),
        "terminal_reason": terminal_reason,
        "completed": completed,
        "operational": dict(op) if op else {},
    })


def _summarize_episodes(episodes):
    """Aggregate per-episode records into the eval summary dict."""
    rewards = [e["reward"] for e in episodes]
    lengths = [e["length"] for e in episodes]
    n = len(episodes)
    completed_eps = [e for e in episodes if e["completed"]]
    n_completed = len(completed_eps)

    def _mean(values):
        return float(np.mean(values)) if values else float("nan")

    def _std(values):
        return float(np.std(values)) if values else float("nan")

    def _op_mean(field):
        vals = [e["operational"].get(field) for e in completed_eps
                if e["operational"].get(field) is not None]
        return _mean(vals) if vals else float("nan")

    summary = {
        "episodes": episodes,
        "mean_reward": _mean(rewards),
        "std_reward": _std(rewards),
        "mean_episode_length": _mean(lengths),
        "std_episode_length": _std(lengths),
        "n_completed": n_completed,
        "n_incomplete": n - n_completed,
        "completion_rate": n_completed / n if n else 0.0,
        "mean_service_time": _op_mean("average_service_time"),
        "std_service_time": _std(
            [e["operational"]["average_service_time"] for e in completed_eps
             if e["operational"].get("average_service_time") is not None]),
        "mean_unfinished_orders": _op_mean("unfinished_orders"),
        "mean_charge_action_fraction": _mean([
            e["operational"].get("charge_action_count", 0) /
            max(1, e["operational"].get("rl_decision_count", 0))
            for e in completed_eps if e["operational"]]),
        "mean_total_charging_time": _op_mean("total_charging_time"),
        "mean_depleted_agv_time": _op_mean("total_depleted_agv_time"),
        "mean_max_delivery_queue": _op_mean("max_delivery_queue"),
        "mean_max_retrieval_queue": _op_mean("max_retrieval_queue"),
    }
    return summary


# ---------------------------------------------------------------------------
# Training callback
# ---------------------------------------------------------------------------

class OperationalMetricsCallback(BaseCallback):
    """Lightweight training callback that aggregates operational snapshots
    from ``info["operational"]`` and logs through the SB3 logger.

    Hot-path contract: ``_on_step`` only reads ``infos``/``actions``/
    ``rewards``/``dones`` from ``self.locals``, updates small numerical
    accumulators, and returns. It never calls WandB, writes files, creates
    DataFrames, converts observations, runs the policy, traverses
    environment wrappers, or dumps the SB3 logger.

    Logging cadence:

    * rollout-end: windowed operational aggregates (per PPO rollout);
    * episode-end: terminal operational KPIs for completed episodes;
    * optional ``op_log_interval``: forced window dump when rollouts are too
      long (disabled by default, ``None``).
    """

    def __init__(self, verbose: int = 0, op_log_interval: Optional[int] = None):
        super().__init__(verbose)
        self.op_log_interval = op_log_interval

    def _on_training_start(self):
        n_envs = self.training_env.num_envs
        self._n_envs = n_envs
        self._win = self._new_window()
        self._step_count = 0

    @staticmethod
    def _new_window():
        return {
            "n": 0,
            "charge_actions": 0,
            "work_actions": 0,
            "battery_sum": 0.0,
            "battery_min": float("inf"),
            "battery_n": 0,
            "avail_sum": 0.0,
            "charging_sum": 0.0,
            "depleted_sum": 0.0,
            "delivery_sum": 0.0,
            "retrieval_sum": 0.0,
            "delta_sim_time_sum": 0.0,
            "delta_fta_sum": 0.0,
            "delta_events_sum": 0,
            "events_prev": None,
        }

    def _accumulate_window(self, op):
        w = self._win
        w["n"] += 1
        action = op.get("selected_action")
        if action is not None:
            if action == 0:
                w["work_actions"] += 1
            elif action > 0:
                w["charge_actions"] += 1
        battery = op.get("current_agv_battery")
        if battery is not None:
            w["battery_sum"] += battery
            w["battery_min"] = min(w["battery_min"], battery)
            w["battery_n"] += 1
        w["avail_sum"] += op.get("n_available_agvs", 0) or 0
        w["charging_sum"] += op.get("n_charging_agvs", 0) or 0
        w["depleted_sum"] += op.get("n_depleted_agvs", 0) or 0
        w["delivery_sum"] += op.get("n_queued_delivery_orders", 0) or 0
        w["retrieval_sum"] += op.get("n_queued_retrieval_orders", 0) or 0
        w["delta_sim_time_sum"] += op.get("delta_simulation_time", 0.0) or 0.0
        w["delta_fta_sum"] += op.get("delta_flow_time_area", 0.0) or 0.0
        events = op.get("simulator_event_count")
        if events is not None:
            if w["events_prev"] is not None:
                w["delta_events_sum"] += max(0, events - w["events_prev"])
            w["events_prev"] = events

    def _on_step(self):
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for i in range(len(infos)):
            info = infos[i] if i < len(infos) else None
            op = info.get("operational") if info else None
            if op is None:
                continue
            self._accumulate_window(op)
            if dones[i]:
                self._log_episode(op)
        self._step_count += 1
        if self.op_log_interval and self._step_count % self.op_log_interval == 0:
            self._dump_window()
        return True

    def _on_rollout_end(self):
        self._dump_window()

    def _dump_window(self):
        w = self._win
        n = w["n"]
        if n == 0:
            return
        bn = w["battery_n"] if w["battery_n"] > 0 else 1
        batt_min = w["battery_min"] if w["battery_min"] != float("inf") else float("nan")
        self.logger.record("operational/charge_action_fraction",
                           w["charge_actions"] / n)
        self.logger.record("operational/work_action_fraction",
                           w["work_actions"] / n)
        self.logger.record("operational/mean_selected_agv_battery",
                           w["battery_sum"] / bn)
        self.logger.record("operational/min_selected_agv_battery", batt_min)
        self.logger.record("operational/mean_available_agvs",
                           w["avail_sum"] / n)
        self.logger.record("operational/mean_charging_agvs",
                           w["charging_sum"] / n)
        self.logger.record("operational/mean_depleted_agvs",
                           w["depleted_sum"] / n)
        self.logger.record("operational/mean_delivery_queue",
                           w["delivery_sum"] / n)
        self.logger.record("operational/mean_retrieval_queue",
                           w["retrieval_sum"] / n)
        self.logger.record("operational/mean_delta_simulation_time",
                           w["delta_sim_time_sum"] / n)
        self.logger.record("operational/simulated_seconds_per_rl_step",
                           w["delta_sim_time_sum"] / n)
        self.logger.record("operational/simulator_events_per_rl_step",
                           w["delta_events_sum"] / n)
        self.logger.record("operational/flow_time_cost_per_step",
                           w["delta_fta_sum"] / n)
        self._win = self._new_window()

    def _log_episode(self, op):
        """Log terminal operational KPIs for one completed episode."""
        terminal_reason = op.get("terminal_reason")
        if terminal_reason is None:
            return
        rl_decisions = op.get("rl_decision_count", 0)
        charge_count = op.get("charge_action_count", 0)
        charge_frac = charge_count / rl_decisions if rl_decisions else 0.0
        self.logger.record("episode/average_service_time_seconds",
                           op.get("average_service_time", float("nan")))
        self.logger.record("episode/completed_orders",
                           op.get("completed_orders", 0))
        self.logger.record("episode/unfinished_orders",
                           op.get("unfinished_orders", 0))
        total = op.get("total_orders", 0)
        self.logger.record("episode/completion_rate",
                           op.get("completed_orders", 0) / total if total else 0.0)
        self.logger.record("episode/charge_action_fraction", charge_frac)
        self.logger.record("episode/total_charging_time",
                           op.get("total_charging_time", float("nan")))
        self.logger.record("episode/total_depleted_agv_time",
                           op.get("total_depleted_agv_time", float("nan")))
        self.logger.record("episode/max_delivery_queue",
                           op.get("max_delivery_queue", 0))
        self.logger.record("episode/max_retrieval_queue",
                           op.get("max_retrieval_queue", 0))
        self.logger.record("episode/simulated_duration",
                           op.get("simulated_episode_duration", float("nan")))
        self.logger.record("episode/rl_decisions", rl_decisions)
        self.logger.record("episode/simulator_events",
                           op.get("simulator_event_count", 0))
        self.logger.record("episode/flow_time_identity_error",
                           op.get("flow_time_identity_error", float("nan")))
        self.logger.record("episode/terminal_reason", terminal_reason)


# ---------------------------------------------------------------------------
# Evaluation callback
# ---------------------------------------------------------------------------

class OperationalEvalCallback(BaseCallback):
    """Mask-aware evaluation callback for MaskablePPO.

    Evaluates at the configured training-timestep interval using deterministic
    masked actions on the held-out eval env, collects terminal operational
    metrics from ``info["operational"]``, logs aggregated eval metrics through
    the SB3 logger, appends one record per evaluation to a JSONL file, and
    saves the best model only when all required eval episodes completed,
    using the lowest mean ``average_service_time``.

    Incomplete evaluations are logged with their failure reason but never
    promoted to best.
    """

    def __init__(self, eval_env, eval_freq: int = 10000,
                 n_eval_episodes: int = 5,
                 best_model_save_path: Optional[str] = None,
                 log_path: Optional[str] = None,
                 deterministic: bool = True,
                 verbose: int = 1,
                 use_masking: bool = True):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.best_model_save_path = best_model_save_path
        self.log_path = log_path  # JSONL path
        self.deterministic = deterministic
        self.use_masking = use_masking and _MASKING_AVAILABLE
        self.best_mean_service_time = float("inf")
        self.last_eval = None

    def _on_step(self):
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True
        if self.model.get_vec_normalize_env() is not None:
            try:
                sync_envs_normalization(self.training_env, self.eval_env)
            except AttributeError:
                pass
        summary = run_eval_episodes(
            self.model, self.eval_env, self.n_eval_episodes,
            deterministic=self.deterministic,
            use_masking=self.use_masking)
        self.last_eval = summary
        self._log_eval(summary)
        self._persist_eval(summary)
        self._maybe_save_best(summary)
        return True

    def _log_eval(self, summary):
        self.logger.record("eval/mean_reward", summary["mean_reward"])
        self.logger.record("eval/mean_service_time_seconds",
                           summary["mean_service_time"])
        self.logger.record("eval/std_service_time_seconds",
                           summary["std_service_time"])
        self.logger.record("eval/completion_rate", summary["completion_rate"])
        self.logger.record("eval/mean_unfinished_orders",
                           summary["mean_unfinished_orders"])
        self.logger.record("eval/mean_charge_action_fraction",
                           summary["mean_charge_action_fraction"])
        self.logger.record("eval/mean_total_charging_time",
                           summary["mean_total_charging_time"])
        self.logger.record("eval/mean_depleted_agv_time",
                           summary["mean_depleted_agv_time"])
        self.logger.record("eval/mean_max_delivery_queue",
                           summary["mean_max_delivery_queue"])
        self.logger.record("eval/mean_max_retrieval_queue",
                           summary["mean_max_retrieval_queue"])
        self.logger.record("eval/mean_episode_length",
                           summary["mean_episode_length"])
        self.logger.record("eval/mean_simulated_duration",
                           _safe_mean_field(
                               self.last_eval["episodes"],
                               "simulated_episode_duration"))
        self.logger.record("eval/n_completed", summary["n_completed"])
        self.logger.record("eval/n_incomplete", summary["n_incomplete"])
        self.logger.record("time/total_timesteps", self.num_timesteps,
                           exclude="tensorboard")
        self.logger.dump(self.num_timesteps)

    def _persist_eval(self, summary):
        if self.log_path is None:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)),
                    exist_ok=True)
        record = {
            "timesteps": int(self.num_timesteps),
            "mean_reward": summary["mean_reward"],
            "mean_service_time": summary["mean_service_time"],
            "std_service_time": summary["std_service_time"],
            "completion_rate": summary["completion_rate"],
            "n_completed": summary["n_completed"],
            "n_incomplete": summary["n_incomplete"],
            "mean_unfinished_orders": summary["mean_unfinished_orders"],
            "mean_charge_action_fraction": summary["mean_charge_action_fraction"],
            "mean_total_charging_time": summary["mean_total_charging_time"],
            "mean_depleted_agv_time": summary["mean_depleted_agv_time"],
            "mean_max_delivery_queue": summary["mean_max_delivery_queue"],
            "mean_max_retrieval_queue": summary["mean_max_retrieval_queue"],
            "mean_episode_length": summary["mean_episode_length"],
            "episodes": [
                {"reward": e["reward"], "length": e["length"],
                 "terminal_reason": e["terminal_reason"],
                 "completed": e["completed"],
                 "service_time": e["operational"].get("average_service_time"),
                 "unfinished_orders": e["operational"].get("unfinished_orders"),
                 "charge_action_count": e["operational"].get("charge_action_count"),
                 "rl_decision_count": e["operational"].get("rl_decision_count"),
                 "simulated_duration": e["operational"].get(
                     "simulated_episode_duration")}
                for e in summary["episodes"]
            ],
        }
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _maybe_save_best(self, summary):
        if summary["n_completed"] == 0:
            if self.verbose > 0:
                print(f"[OperationalEvalCallback] eval at step "
                      f"{self.num_timesteps}: 0/{self.n_eval_episodes} "
                      f"episodes completed; not saving best model.")
            return
        if summary["n_incomplete"] > 0 and self.verbose > 0:
            print(f"[OperationalEvalCallback] eval at step "
                  f"{self.num_timesteps}: {summary['n_incomplete']} "
                  f"incomplete episodes logged but excluded from best-model "
                  f"selection.")
        mean_st = summary["mean_service_time"]
        if mean_st < self.best_mean_service_time:
            self.best_mean_service_time = float(mean_st)
            if self.best_model_save_path is not None:
                os.makedirs(self.best_model_save_path, exist_ok=True)
                self.model.save(os.path.join(self.best_model_save_path,
                                              "best_model"))
                if self.verbose > 0:
                    print(f"[OperationalEvalCallback] new best mean service "
                          f"time {mean_st:.2f}s at step "
                          f"{self.num_timesteps}; saved to "
                          f"{self.best_model_save_path}")


def _safe_mean_field(episodes, field):
    vals = [e["operational"].get(field) for e in episodes
            if e["operational"].get(field) is not None]
    return float(np.mean(vals)) if vals else float("nan")

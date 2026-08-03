# Task: Rewrite RL callbacks for long-running battery-management training

## Goal

Replace the current `experiments/rl/custom_callbacks.py` with one lightweight
training callback (`OperationalMetricsCallback`) and one mask-aware evaluation
callback (`OperationalEvalCallback`) that expose enough RL and operational
information to judge whether the policy learns a valid charging trade-off,
without adding meaningful overhead to long PPO training runs.

## Scope

In scope:

- `experiments/rl/custom_callbacks.py` (full rewrite)
- `experiments/rl/trainer.py` (simplify `run_episode`/`run_evaluation`,
  integrate callbacks into `model.learn`, `wandb.finish` in `finally`)
- `1_environment/slapstack/slapstack/interface.py` (add `info["operational"]`
  to `step()`/`reset()` return values; possibly one small helper)
- minimal additions to `core_state.py` / `core_state_agv_manager.py` only if a
  required metric is not already tracked
- `tests/test_custom_callbacks.py` (new focused tests)
- `experiments/rl/README.md` (callback usage, cadence, metrics, overhead)
- brief note in `docs/rl/` if a durable modeling decision is added

Out of scope:

- replacing MaskablePPO, the action mask, the flow-time reward, Hydra config,
  or `wandb.init`
- changing actions, battery values, reward calculation or masking
- new logging frameworks, plugin systems, or registries
- refactoring model construction in `trainer.py`
- paper-scale evaluations inside unit tests

## Non-goals

- Do not log every transition, observation feature, action, or per-AMR series.
- Do not call `wandb.log` from any callback.
- Do not traverse environment wrappers to reach `core_env.state` from a
  callback.
- Do not select best models from incomplete evaluations.

## Accepted behavior changes

1. `info["operational"]` is populated on every `SlapEnv.step()` and on the
   final transition of an episode with terminal fields.
2. `OperationalMetricsCallback` reads `self.locals["infos"]` (and
   `actions`, `rewards`, `dones`) only; aggregates in memory; logs through
   `self.logger.record()` at rollout/episode boundaries.
3. `OperationalEvalCallback` runs deterministic masked evaluations on held-out
   partitions, collects terminal `info["operational"]` per episode, logs
   aggregate eval metrics, persists results to one JSONL/CSV file, saves the
   best model only when all required eval episodes completed, using lowest
   mean `average_service_time`.
4. `trainer.py` `run_evaluation` reuses the same evaluator logic; per-step
   pandas/`SummaryWriter` action logging is removed; the constant-zero return
   is replaced with a structured dict.
5. `wandb.finish` is called in a `finally` block.
6. Training works identically with `experiment.use_wandb=false`.

## Metrics interface

Per-transition snapshot in `info["operational"]` (cheap scalars already
available during stepping):

    simulation_time
    delta_simulation_time
    decision_mode
    selected_action
    current_agv_battery
    n_available_agvs
    n_working_agvs
    n_charging_agvs
    n_depleted_agvs
    n_queued_delivery_orders
    n_queued_retrieval_orders
    n_active_orders
    delta_flow_time_area
    terminal_reason

Terminal-only fields (added on the final transition of an episode):

    completed_orders
    total_orders
    unfinished_orders
    average_service_time
    total_flow_time_area
    flow_time_identity_error
    total_charging_time
    total_depleted_agv_time
    max_delivery_queue
    max_retrieval_queue
    charge_action_count
    work_action_count
    rl_decision_count
    simulator_event_count
    simulated_episode_duration

Aggregation policy: cheap in-callback aggregation from per-transition
snapshots; only add a new tracker when a metric is not already maintained and
cannot be aggregated cheaply.

## Logging cadence

- Per rollout (PPO `n_steps`): windowed operational aggregates via
  `self.logger.record()`.
- Per completed episode: terminal operational KPIs.
- Optional configurable interval (`cfg.experiment.op_log_interval`) used only
  when rollouts are too long.
- No per-transition `wandb.log` calls. No per-transition `logger.dump`.

## Best-model criterion

1. all required evaluation episodes for the current evaluation round must
   report a non-`None` `terminal_reason` indicating completion;
2. among completed rounds, the model with the lowest mean
   `average_service_time` is saved as best.

Incomplete evaluations are logged with their failure reason but never promoted
to best.

## Overhead target

Default operational callback: <= ~5% wall-clock overhead relative to the same
run with no custom callback, measured on one CrossStacks and one WEPAStacks
configuration.

Eval cost is reported separately; `eval_freq` and `n_eval_episodes` chosen so
evaluation does not dominate training.

## Required evidence

- `uv run pytest tests/test_custom_callbacks.py -v` passes.
- `uv run pytest tests/test_rl_chain.py tests/test_reward_shaping.py
  tests/test_flow_time_reward.py -v` still passes.
- `uv run pytest tests/test_smoke.py -v` still passes.
- Smoke run: `uv run python experiments/rl/trainer.py model=ppo_cross
  sim_params=4cs-7agv-2pt-cross task=go_charging
  experiment.total_timesteps=16384 experiment.use_wandb=false` completes and
  produces eval metrics.
- Overhead benchmark numbers reported for CrossStacks and WEPAStacks segments
  (no-cb / op-cb local / op-cb wandb-offline).

## Execution budget

Single session. Implement, test, smoke run, benchmark, document.

## Completion criteria

1. old callback classes removed;
2. one training callback + one eval callback remain;
3. training callback passed to `model.learn`;
4. no per-step WandB calls;
5. operational metrics reach TensorBoard and WandB via SB3 logger;
6. standard PPO metrics remain available;
7. best-model selection requires completed episodes and minimizes service
   time;
8. final evaluation uses the same metric path;
9. overhead measured and within ~5%;
10. CrossStacks and WEPAStacks long runs usable without excessive metric
    volume or duplicated logging.

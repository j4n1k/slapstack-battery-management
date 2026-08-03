# RL Experiments

## Quick Start

### CrossStacks BM (default config)

```bash
uv run python experiments/rl/trainer.py \
  model=ppo_cross \
  sim_params=4cs-7agv-2pt-cross \
  task=go_charging \
  experiment.t_pt=[0,1] \
  experiment.e_pt=[0,1] \
  experiment.total_timesteps=200000 \
  experiment.use_wandb=false
```

### WePaStacks BM

```bash
uv run python experiments/rl/trainer.py \
  model=ppo_wepa \
  sim_params=3cs-40agv-14pt-wepa \
  task=go_charging \
  experiment.t_pt=[0,1,2,3,4,5,6,7,8,9] \
  experiment.e_pt=[10,11,12,13] \
  experiment.total_timesteps=4000000 \
  experiment.use_wandb=false
```

## WandB Integration

Set `experiment.use_wandb=true` to enable WandB logging. WandB syncs
TensorBoard logs automatically (`sync_tensorboard=True`); no callback calls
`wandb.log` directly. Training works identically with WandB disabled.

```bash
uv run python experiments/rl/trainer.py \
  model=ppo_cross \
  sim_params=4cs-7agv-2pt-cross \
  task=go_charging \
  experiment.use_wandb=true
```

## Callbacks and Logging

Two callbacks are attached to `model.learn()`:

**`OperationalMetricsCallback`** — lightweight training callback that
aggregates operational snapshots from `info["operational"]` (populated by
`SlapEnv.step()`) and logs through the SB3 logger:

- **Rollout-end** (per PPO `n_steps`): windowed operational aggregates under
  `operational/` (charge/work action fractions, mean battery, fleet counts,
  queue lengths, flow-time cost per step).
- **Episode-end**: terminal operational KPIs under `episode/` (service time,
  completion rate, charge fraction, charging time, queue maxima).
- No per-step logging. No WandB calls. No wrapper traversal.

**`OperationalEvalCallback`** — mask-aware evaluation callback:

- Evaluates at `experiment.eval_freq` training timesteps using deterministic
  masked actions on held-out partitions.
- Collects terminal operational metrics per eval episode.
- Logs aggregated eval metrics under `eval/` (mean reward, mean service time,
  completion rate, charge fraction, queue maxima, episode length).
- Persists results to `experiments/rl/logs/<run>/eval/eval_results.jsonl`.
- **Best-model criterion**: all required eval episodes must complete
  (`terminal_reason == "completed"`); among completed rounds, the model with
  the lowest mean `average_service_time` is saved as `best_model.zip`.
  Incomplete evaluations are logged but never promoted to best.

### Metric Namespaces

| Namespace | Cadence | Content |
|-----------|---------|---------|
| `train/`, `rollout/` | per rollout | standard SB3 PPO metrics (entropy, KL, loss, etc.) |
| `operational/` | per rollout | windowed operational aggregates |
| `episode/` | per completed episode | terminal operational KPIs |
| `eval/` | per evaluation round | held-out eval metrics |
| `time/` | per evaluation | total timesteps |

### Logging Overhead

The operational callback adds negligible overhead (< ~5%) to env stepping.
All metrics flow through the SB3 logger → TensorBoard → WandB (when enabled).

### Interpreting the Metrics

The metrics are grouped by what question they answer. Read them together
rather than in isolation; most operational metrics only make sense alongside
the service-time outcome.

#### Primary outcome (the objective)

- **`eval/mean_service_time_seconds`** — mean `average_service_time` over
  completed held-out eval episodes, **in seconds**. This is the operational
  objective and the best-model selection criterion. Lower is better. Compare
  against fixed-policy baselines (`Emergency-only`, `HighLow`) reported in
  `docs/rl/<use_case>_battery_management.md`. The reward
  (setting=8) is the incremental flow-time area normalized by `n_orders`, so
  `sum(rewards) == -average_service_time` for a completed episode
  (`tests/test_flow_time_reward.py`); nevertheless the eval criterion is the
  service time, not the reward.
- **`eval/mean_reward`** — mean undiscounted return per eval episode. With
  reward setting 8 it should track `-mean_service_time_seconds / n_orders`
  for the eval partitions. Useful as a sanity check that reward and the
  operational KPI agree; not the selection criterion.
- **`eval/completion_rate`**, **`eval/n_completed`**, **`eval/n_incomplete`** —
  an incomplete episode (`terminal_reason != "completed"`) means the
  simulator ended prematurely (e.g. stuck fleet / overfull warehouse). A model
  that drops the completion rate below 1.0 is broken even if its reward looks
  favourable; the eval callback refuses to promote incomplete rounds to best.
  `eval/mean_unfinished_orders` quantifies how many orders were left behind.

#### Did the policy actually learn to charge proactively?

- **`operational/charge_action_fraction`** (per rollout) and
  **`episode/charge_action_fraction`** (per episode) — share of `charging_check`
  decisions where the policy chose to charge (action > 0) rather than work
  (action == 0). **Emergency-only** baseline sits near 0% proactive charging
  (only the simulator-forced `battery < 20` events go to charging); a useful
  PPO policy typically lands somewhere between the emergency-only and
  HighLow baselines. A policy that never charges (`charge_action_fraction` → 0)
  is degenerating toward emergency-only; one that charges constantly is
  likely wasting fleet capacity.
- **`operational/mean_selected_agv_battery`** / **`min_selected_agv_battery`** —
  battery of the AGV the policy was asked about, averaged over the rollout.
  Low values mean the policy is being asked about nearly-depleted AGVs (late
  charging); high values mean it is being asked about healthy AGVs (early /
  proactive charging). The `min` is the most sensitive indicator of
  last-moment behaviour.
- **`operational/mean_charging_agvs`** / **`mean_depleted_agvs`** — fleet
  currently charging vs. fleet currently flagged as depleted. If
  `mean_depleted_agvs` stays high while `mean_charging_agvs` is low, charging
  capacity is being wasted and service time will suffer.

#### Why is the service time what it is?

- **`operational/flow_time_cost_per_step`** — mean `delta_flow_time_area`
  per RL step. This is the per-step contribution to the flow-time area; the
  sum over an episode equals `total_flow_time_area` (and, for completed
  episodes, `total_service_time`). Sudden spikes indicate steps where many
  orders were simultaneously in flight (queue building up).
- **`operational/mean_delivery_queue`**, **`mean_retrieval_queue`** (per
  rollout) and **`episode/max_delivery_queue`**, **`max_retrieval_queue`**
  (per episode) — outstanding order backlog. Persistent high queues with
  free AGVs available point at charging pulling capacity away from order
  service; high queues with no free AGVs point at fleet exhaustion.
- **`operational/mean_available_agvs`** — `n_free + n_busy` (excluding
  charging AGVs). Drops when many AGVs are sent to charge simultaneously;
  should not collapse to 0 on a healthy policy.
- **`episode/total_charging_time`** — sum of AGV `charging_utilization` over
  the episode, in seconds. High values indicate the policy is sending AGVs
  to charge for long durations (e.g. always charging to 100); compare with
  the HighLow baseline to see whether the policy is more or less aggressive.
- **`episode/total_depleted_agv_time`** — right-endpoint Riemann sum of
  `n_depleted_agvs` over simulated time, in AGV-seconds. High values mean
  many AGVs sat depleted for long stretches — the symptom of late / reactive
  charging.

#### Training health (debug)

- **`episode/flow_time_identity_error`** — `total_flow_time_area -
  total_service_time` at episode end. For a correctly functioning simulator
  this is ~0 (validated in `tests/test_flow_time_reward.py`); a non-zero
  value indicates a tracker bug, not a policy problem.
- **`episode/rl_decisions`** vs. **`episode/simulator_events`** — how many
  decisions the policy made vs. how many silent simulator events autoplayed in
  between. A `rl_decisions / simulator_events` ratio that drifts over training
  would indicate the policy is changing the structure of the decision stream,
  not just the per-decision action.
- **`episode/simulated_duration`** — simulated seconds spanned by the episode
  (makespan). Useful to spot premature termination: a completed
  `crossstacks_bm` partition covers a known week, so the duration should be
  near the expected partition length; a much shorter duration with
  `terminal_reason == "premature"` is a stuck simulation.
- **`episode/terminal_reason`** — `completed` or `premature`. Always pair
  service-time comparisons with this: a "better" service time on a
  `premature` episode is not comparable to a `completed` one.

#### Common mis-readings

- Comparing `eval/mean_service_time_seconds` across runs with different
  `n_eval_episodes`, different `e_pt` partitions, or different
  `battery_capacity` is not meaningful. Hold those fixed.
- A falling `operational/charge_action_fraction` over training does not by
  itself mean the policy is improving; pair it with the service-time trend.
- A model selected as "best" by the callback is only best among *completed*
  eval rounds seen so far. Re-load `best_model.zip` and re-evaluate on the
  full eval partition set if you need an absolute comparison.

## Valid CrossStacks Configuration

- **Use case**: `crossstacks_bm`
- **Layout**: (90, 62) with 4 charging stations
- **AGVs**: 7
- **Battery capacity**: configurable (default 100)
- **Partitions**: by-week (partition 0 = week 1, partition 1 = week 2)
- **Reward setting**: 8 (incremental flow-time / service-time area)
- **Baseline service time**: ~2 137 s (heuristic charging)

## Key Files

| File | Purpose |
|------|---------|
| `config/config.yaml` | Main experiment config (t_pt, e_pt, timesteps) |
| `config/sim_params/4cs-7agv-2pt-cross.yaml` | CrossStacks sim params |
| `config/sim_params/3cs-40agv-14pt-wepa.yaml` | WePaStacks sim params |
| `config/model/ppo_cross.yaml` | PPO config for CrossStacks |
| `config/task/go_charging.yaml` | Reward setting and charging thresholds |
| `custom_callbacks.py` | `OperationalMetricsCallback` + `OperationalEvalCallback` |

## Layout Regeneration

If layout or CS count changes, regenerate via:

```bash
uv run python experiments/regenerate_layouts.py
```

## Validation

```bash
# Callback tests
uv run pytest tests/test_custom_callbacks.py -v

# Layout regression tests
uv run pytest tests/test_layout_regression.py -v

# Reference service-time cases
uv run python experiments/reference_cases.py

# Reward shaping tests
uv run pytest tests/test_reward_shaping.py -v
```

## Monitoring

TensorBoard logs: `experiments/rl/logs/`

```bash
tensorboard --logdir experiments/rl/logs
```

## Documentation

- [CrossStacks Battery Management](../../docs/rl/crossstacks_battery_management.md) — layout/BOM root cause, benchmark values, reward question
- [WEPAStacks Battery Management](../../docs/rl/wepastacks_battery_management.md) — PPO training, behavior analysis, baselines

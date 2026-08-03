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

## Valid CrossStacks Configuration

- **Use case**: `crossstacks_bm`
- **Layout**: (90, 62) with 4 charging stations
- **AGVs**: 7
- **Battery capacity**: 100
- **Partitions**: by-week (partition 0 = week 1, partition 1 = week 2)
- **Reward setting**: 7 (potential-based shaping)
- **Baseline service time**: ~2 137 s (heuristic charging)

## Key Files

| File | Purpose |
|------|---------|
| `config/config.yaml` | Main experiment config (t_pt, e_pt, timesteps) |
| `config/sim_params/4cs-7agv-2pt-cross.yaml` | CrossStacks sim params |
| `config/sim_params/3cs-40agv-14pt-wepa.yaml` | WePaStacks sim params |
| `config/model/ppo_cross.yaml` | PPO config for CrossStacks |
| `config/task/go_charging.yaml` | Reward setting and charging thresholds |

## Layout Regeneration

If layout or CS count changes, regenerate via:

```bash
uv run python experiments/regenerate_layouts.py
```

## Validation

```bash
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

# Architecture

How the SLAPStack battery-management codebase is wired: package structure,
entry points, Hydra configuration, simulator lifecycle, performance, and
known limitations.  This is the reference for agents and developers who
need to understand the internals beyond the README.

For the event/decision state machine, see `docs/simulation-flow.md`.
For RL modeling decisions, see `docs/rl/`.

---

## 1. Package structure

Three local Python packages plus an experiments tree:

| Path on disk | Import name | Role |
|---|---|---|
| `1_environment/slapstack/slapstack/` | `slapstack` | The simulator (SlapEnv, SlapCore, State, events). |
| `2_control/slapstack-controls/slapstack_controls/` | `slapstack_controls` | Heuristics (storage, retrieval, charging, output converters). Depends on `slapstack`. |
| `experiments/` | `experiments`, `experiments.rl`, `experiments.slap_comparison` | Hydra trainer + comparison scripts. Not a pip package; imported via repo root on `PYTHONPATH`. |

The repo-root `pyproject.toml` is the canonical install manifest. It uses
`[tool.setuptools.packages.find]` to discover both `slapstack` and
`slapstack_controls` under `1_environment/` and `2_control/`. Install with:

```
uv pip install -e ".[rl,dev]"   # add ,viz for plots
```

The nested `setup.py` files (`1_environment/slapstack/setup.py`,
`2_control/slapstack-controls/setup.py`) are legacy and not the canonical
install path. They list `gym` (unused — the code imports `gymnasium`
aliased as `gym`).

### Import direction

```
experiments.rl.trainer
  └─ experiments.slap_comparison.experiment_commons
  └─ slapstack.SlapEnv
  └─ slapstack.interface_templates.SimulationParameters
  └─ slapstack_controls.output_converters.FeatureConverterCharging
  └─ slapstack_controls.storage_policies (ClosestOpenLocation, BatchFIFO, ...)
  └─ slapstack_controls.charging_policies (FixedChargePolicy, ...)

slapstack_controls.*  └─ slapstack.*
```

---

## 2. Entry points

| Entry point | How to run | Status |
|---|---|---|
| `experiments/rl/trainer.py` | `uv run python experiments/rl/trainer.py [hydra overrides]` | Runs training + eval. WandB opt-in (`experiment.use_wandb=false` default). |
| `experiments/run_crossstacks_diag.py` | `uv run python experiments/run_crossstacks_diag.py` | Fixed-policy diagnostic (5 policies, all CrossStacks partitions). |
| `experiments/run_wepastacks_diag.py` | `uv run python experiments/run_wepastacks_diag.py` | Fixed-policy diagnostic (5 policies, selected WEPAStacks partitions). |
| `experiments/rl/analyze_model_behavior.py` | `uv run python experiments/rl/analyze_model_behavior.py --model-path ... --partitions 3 6 12` | Per-decision telemetry for a trained PPO model. |
| `experiments/regenerate_layouts.py` | `uv run python experiments/regenerate_layouts.py` | Overwrites `*_bm` layout CSVs, deletes route caches. **State-changing.** |
| `experiments/reference_cases.py` | `uv run python experiments/reference_cases.py` | Reference-case validation (5 cases). |
| `experiments/slap_comparison/slap_strategy_cmp_crossstacks.py` | `uv run python experiments/slap_comparison/slap_strategy_cmp_crossstacks.py` | Full CrossStacks strategy comparison. **Expensive.** |
| `experiments/charging_comparison/charging_threshold_cmp_wepastacks_bm.py` | — | **Broken** (flat imports — see `docs/known-issues.md` C4). |

---

## 3. Hydra configuration

Trainer entry: `experiments/rl/trainer.py` uses
`@hydra.main(config_path="./config", config_name="config")`.

`experiments/rl/config/config.yaml` composes from three groups:

```yaml
defaults:
  - model: ppo_cross      # or ppo_wepa, base_ppo
  - task: go_charging      # reward_setting + charging_thresholds
  - sim_params: 4cs-7agv-2pt-cross  # or 3cs-40agv-14pt-wepa
  - _self_
```

- `config/model/*.yaml` → `model.agent.name` (`PPO`, `BasePPO`, `DQN`, `SAC`,
  `RecurrentPPO`) + hyperparameters (n_steps, gamma, batch_size, etc.).
- `config/task/*.yaml` → `task.reward_setting` and `task.charging_thresholds`.
- `config/sim_params/*.yaml` → use case, n_agvs, n_cs, partition counts,
  battery_capacity, door_to_door, material_handling_time.

Top-level `experiment.*` holds run controls: `setting` (`train`/`eval`),
`total_timesteps`, `eval_freq`, `n_eval_episodes`, `t_pt` (training
partitions), `e_pt` (eval partitions), `feature_list`, and `id`.

**Partition selection**: `experiment.t_pt` sets training partitions;
`experiment.e_pt` sets eval partitions for the EvalCallback;
`evaluation.eval_partitions` is used by `run_evaluation` (the post-training
eval loop).  These must match the use case's partition count.

**Charging thresholds**: passed via `task.task.charging_thresholds`.  The
0 prefix is required for RL (action 0 = "don't charge" universally — see
`docs/rl/battery_model.md`).  Override on the command line:
`task.task.charging_thresholds=[0,40,50,60,70,80]`.

---

## 4. Simulator lifecycle

### Construction and reset

`SlapEnv.__init__` creates a `SlapCore` which creates `State` (layout,
RouteManager, AgvManager, LocationManager, SlapOrders).  `SlapCore.reset()`
reinitializes mutable state via `_reinit_state()` (preserves the
RouteManager cache) rather than calling `self.__init__()` again.

`SlapEnv.reset()` reuses the existing `SlapCore` (not creating a new one)
and calls `core.reset()` + `__skip_fixed_decisions()` (autoplay through
delivery/retrieval events until the first charging decision).

### Key optimization: RouteManager reuse

The `RouteManager` either computes Floyd-Warshall on the layout (first run,
~185 ms for crossstacks_bm) or loads `.npy` cache files (subsequent runs).
`_reinit_state()` preserves the RouteManager across resets, reducing reset
time from ~606 ms to ~90 ms for crossstacks_bm.

Route caches are saved as `distance_matrix_{use_case}.npy` and
`predecessors_{use_case}.npy` in the working directory.  When the layout
changes, these caches must be invalidated (`delete_prec_dima()` searches
the repo recursively).  The trainer does this automatically when the CS
count doesn't match.

### Partition caching

`select_partition` caches layout/orders/SKUs by partition index in
`SimulationParameters._partition_cache`.  Returns `.copy()` to prevent
mutation by `SlapCore.SKU_counts` during simulation.

### Configurable initial batteries

```python
env.reset(options={'initial_batteries': 20})        # all AGVs at 20%
env.reset(options={'initial_batteries': [10, 50, 90]})  # per-AGV
```

---

## 5. Known limitations

- **Multi-partition layout bug**: `SlapCore.reset()` creates `State` with
  the current `params.layout`, then `select_partition()` may change it.
  The `State.S` matrix is already built with the old layout.  Only affects
  multi-layout use cases (not current single-layout RL training).

- **`__skip_fixed_decisions` replay bottleneck**: For config 9 (3 fixed
  converters), the agent only sees `charging_check` decisions.  All
  delivery/retrieval decisions are autoplayed, accounting for ~67% of
  reset time.  No way to skip this replay without simulator changes.

- **Event-state interdependencies**: Events hold references to `State`,
  `Order`, `Route`, `AgvManager` objects.  These become stale after
  restoring matrices/AGV states, preventing snapshot/restore for
  simulation search (MCTS, lookaheads).  Would require events to be
  serializable to/from pure data.

- **RNG coupling**: `SlapCore.rng` is shared across order generation,
  pallet placement, and AGV position randomization.  Changing one aspect
  affects downstream RNG draws, making controlled experiments with varying
  initial conditions non-reproducible.  Fix: separate RNG streams.

- **No truncation signal**: `SlapEnv.step` always returns
  `truncated=False`; `max_episode_steps` is stored but unused.  See
  `docs/known-issues.md` C12.

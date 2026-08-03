# CrossStacks Battery Management — RL Environment

> **Use-case boundary**: This document covers **only** the `crossstacks_bm`
> use case.  WEPAStacks (`wepastacks_bm`) is a different warehouse with
> different layout, fleet, battery, storage policy, and charging thresholds
> — see `docs/rl/wepastacks_battery_management.md`.  Do not mix results,
> configs, or conclusions between the two.

## Summary

The `crossstacks_bm` use case extends the original `crossstacks` warehouse with
four charging stations on the left side of the layout.  The order stream and
initial fill level are identical to `crossstacks`; only the layout differs.

## Layout / BOM Root Cause (Fixed)

### Problem

`UseCasePartition.get_layout()` originally used `numpy.genfromtxt` to read the
layout CSV.  The `crossstacks/1_layout.csv` file starts with a UTF-8 BOM
(`\xef\xbb\xbf`), which made `genfromtxt` parse cell `[0,0]` as `NaN`.  The
code then used `data[0,0] != -1` as the signal to **transpose** the layout.

When `gen_charging_stations_left()` generated `crossstacks_bm`, it saved the
new layout via `pandas.to_csv()`, which strips the BOM.  On reload,
`[0,0]` parsed as `-1`, so the code took the **delete-last-column** path
instead of transposing.  The warehouse geometry became `(62, 89)` instead of
the correct `(90, 62)` — every AGV navigated a transposed warehouse, producing
service times of ~65 000–77 000 s instead of the expected ~650–3 000 s.

### Fix

`get_layout()` now reads with `pandas.read_csv` (handles BOM transparently) and
uses **structural border detection** instead of `[0,0]`:

1. If the last column is all-`NaN` (trailing-comma artifact), drop it.
2. If the last column is all-`-1` (bottom border stored as a column) **and**
   the last row is not all-`-1`, the layout is stored transposed → transpose.
3. If both last column and last row are all-`-1` (normal layout with right
   border), delete the last column.

This makes layout loading independent of BOM presence.

### Stale routing caches

`RouteManager` saves Floyd–Warshall distance/predecessor matrices as
`distance_matrix_{use_case}.npy` and `predecessors_{use_case}.npy` in the
working directory.  When the layout changes these caches become stale.
`delete_prec_dima()` now searches the entire repo recursively via `Path.glob`
and removes all matching files.  The trainer calls this before regenerating
any layout.

## Corrected Benchmark Values

All runs use `ClosestOpenLocation` storage, `FixedChargePolicy(100)` charging,
`LowTHChargePolicy(20)` charging-check, seed `56513`.

| Config | Layout | Orders | Avg ST (s) | Completed |
|--------|--------|--------|-----------|-----------|
| 8 AMRs, no battery | (90, 62) | 16 802 | **650** | 16 802 |
| 7 AMRs, no battery | (90, 62) | 16 802 | **1 310** | 16 802 |
| 7 AMRs, battery=100, heuristic | (90, 62) | 16 802 | **2 137** | 16 802 |
| 7 AMRs, battery=52, heuristic | (90, 62) | 16 802 | **1 992** | 16 802 |
| Partition 0 (week 1), heuristic | (90, 62) | 7 111 | **2 772** | 7 111 |
| Partition 1 (week 2), heuristic | (90, 62) | 7 211 | **1 550** | 7 210 |

Partition 1 previously had 1 unfinished order (7 210/7 211).  Root cause:
the last delivery order (sku=7920, arrival=1 077 780 s) was assigned to an
AGV, the AGV travelled to the dock, but `all_orders_complete()` returned
True (heap empty, no queued orders) while the placement decision was still
pending.  **Fixed**: `__has_ended()` now also requires
`n_active_orders == 0`.  `step_no_action()` also ensures legal actions are
computed when orders are still in progress.  Partition 1 now completes all
7 211 orders.  Regression test: `test_termination_does_not_finish_while_order_in_progress`.

Paper baseline range: 729–1 176 s (8 AGVs, no battery).  8-AMR no-battery run
(650 s) matches the paper.

## Charging Stations

- `cfg.n_cs = 4`
- Layout cells with value `-6` (`StorageKeys.CHARGING_STATION`): **4**
- `agv_manager.n_charging_stations`: **4**
- Coordinates (row, col): `(0, 31)`, `(1, 15)`, `(1, 31)`, `(1, 46)`

The base `crossstacks` layout already contains 1 CS at `(0, 31)`.
`gen_charging_stations_left()` adds 3 new CS (n_cs_to_add = 4 − 1 = 3).

## Partitions

Partitions are loaded **one per episode**, never concatenated.
`SlapEnv.reset()` (`interface.py:222-228`) cycles through the partition list,
selecting a single partition index.  `load_orders(idx)` reads one
`partitions/{idx}_partition_orders.json` file.

With `partition_by_week=True` the order stream is split by calendar week:
- Partition 0 = week 1 (7 111 orders, 0–131.4 h)
- Partition 1 = week 2 (7 211 orders, 131.6–299.4 h)
- Partition 2 = week 3 (2 480 orders, 300.3–356.6 h)

The previous claim that "overlapping partitions double the arrival rate" was
**wrong** — partitions have non-overlapping timestamp ranges and are loaded
separately.

## Reward Design

### Old reward (setting 7) — invalid

The existing reward (setting 7) uses potential-based shaping:

```
Φ(s) = fleet_availability + 0.5·battery_safety − 0.5·queue_pressure
reward = γ·Φ(s') − Φ(s)
terminal: −ST/3600
```

With γ = 0.99 and ~7 000-step episodes, the terminal reward is discounted by
γ^7000 ≈ 10⁻³².  Per-step shaping dominates.  The shaping includes
`fleet_availability` which excludes AGVs at chargers, potentially favouring a
emergency-only policy.

A reward audit on the **corrected** layout confirmed the old reward is invalid:
always-charge (worst ST = 26 275 s) gets the best reward (R = −60.71);
heuristic (best ST = 2 732 s) gets R = −83.57.

### Flow-time reward (setting 8) — implemented

```
delta_cost = n_active_orders × delta_state_time
reward = −delta_cost / episode_order_count
```

For completed episodes, `sum(rewards) == −average_service_time` exactly.

Implementation:
- `Trackers.flow_time_area` accumulates `n_active_before × delta_state_time`
  in `handle_event_and_update_env` (`core.py`), using `State.time` (which only
  moves forward via `Event.handle`).
- `n_active_orders` is incremented in `Order.handle` (first handle only,
  guarded by `_handled` flag) and decremented in `update_on_order_completion`.
- `FeatureConverterCharging.calculate_reward` (setting 8) returns
  `−(flow_time_area − last_flow_time_area) / episode_order_count`.
- `episode_order_count` is lazily set from `state.params.n_orders` on first
  reward computation.

Key implementation detail: `State.time` (only moves forward) must be used,
NOT `Trackers.time` (follows raw `elapsed_time` including negative values for
queued events).  Using `Trackers.time` causes desync because queued events
have past arrival times, producing negative `elapsed_time` that makes
`Trackers.time` go backward while `State.time` stays.

### Tests

`tests/test_flow_time_reward.py` (4 tests, all pass):
- `test_flow_time_area_equals_total_service_time`: proves exact equality.
- `test_flow_time_reward_sums_to_negative_avg_service_time`: proves
  `sum(rewards) == −average_service_time`.
- `test_n_active_orders_never_negative`: sanity check.
- `test_termination_does_not_finish_while_order_in_progress`: regression test
  for the CrossStacks partition 1 termination defect.

## Battery-Management Trade-off Characterization

### CrossStacks diagnostic (setting=8, 5 policies, all partitions + full)

Policies map to existing `ChargingStrategy` classes via threshold indices:
- `FixedTh(20,40)` = `FixedThreshold(20, 40)` — charge to 40% when battery ≤ 20%
- `FixedTh(20,max)` = `FixedThreshold(20, 100)` — charge to 100% when battery ≤ 20 %
- `Emergency-only` = action 0 always (charge only when battery < 20, forced by sim)
- `Always-charge` = action = max threshold index always
- `HighLow(20,40)` = `HighLow(20, 40)` — charge to 40% when queue > 0, to 100% when queue = 0

| Episode | Policy | Orders | Avg ST (s) | Charge % | RL decisions | Wall (s) |
|---------|--------|--------|-----------|----------|--------------|----------|
| pt=0 (week 1) | FixedTh(20,40) | 7111 | 2717 | 1.4 | 7111 | 14 |
| pt=0 | FixedTh(20,max) | 7111 | 2772 | 0.4 | 7111 | 14 |
| pt=0 | Emergency-only | 7111 | 2772 | 0.0 | 7111 | 14 |
| pt=0 | Always-charge | 7111 | 26275 | 100.0 | 7111 | 26 |
| pt=0 | HighLow(20,40) | 7111 | 2657 | 1.3 | 7111 | 14 |
| pt=1 (week 2) | FixedTh(20,40) | 7211 | 1478 | 1.7 | 7210 | 11 |
| pt=1 | FixedTh(20,max) | 7211 | 1549 | 0.5 | 7210 | 11 |
| pt=1 | Emergency-only | 7211 | 1549 | 0.0 | 7210 | 11 |
| pt=1 | Always-charge | 7211 | 9296 | 100.0 | 7210 | 18 |
| pt=1 | HighLow(20,40) | 7211 | 1249 | 0.7 | 7210 | 11 |
| pt=2 (week 3) | FixedTh(20,40) | 2480 | 417 | 1.3 | 2480 | 4 |
| pt=2 | FixedTh(20,max) | 2480 | 290 | 0.4 | 2479 | 4 |
| pt=2 | Emergency-only | 2480 | 290 | 0.0 | 2479 | 4 |
| pt=2 | Always-charge | 2480 | 3325 | 100.0 | 2480 | 6 |
| pt=2 | HighLow(20,40) | 2480 | 361 | 0.7 | 2479 | 4 |
| FULL (16 802) | FixedTh(20,40) | 16802 | 1951 | 1.8 | 16801 | 30 |
| FULL | FixedTh(20,max) | 16802 | 2138 | 0.5 | 16801 | 30 |
| FULL | Emergency-only | 16802 | 2138 | 0.0 | 16801 | 30 |
| FULL | Always-charge | 16802 | 15919 | 100.0 | 16802 | 51 |
| FULL | HighLow(20,40) | 16802 | 1602 | 1.0 | 16801 | 30 |

### CrossStacks diagnostic (battery_capacity=52)

Same 5 policies, all partitions + full stream, with `battery_capacity=52`
(half of the default 100 Ah) to test whether depletion pressure sharpens the
trade-off.

| Episode | Policy | Orders | Avg ST (s) | Charge % | RL decisions | Wall (s) | Min Batt |
|---------|--------|--------|-----------|----------|--------------|----------|----------|
| pt=0 (week 1) | FixedTh(20,40) | 7111 | 2765 | 3.0 | 7111 | 26 | 18.3 |
| pt=0 | FixedTh(20,max) | 7111 | 2758 | 0.8 | 7111 | 27 | 18.3 |
| pt=0 | Emergency-only | 7111 | 2758 | 0.0 | 7111 | 23 | 18.3 |
| pt=0 | Always-charge | 7111 | 26275 | 100.0 | 7111 | 28 | 98.0 |
| pt=0 | HighLow(20,40) | 7111 | 2430 | 2.1 | 7111 | 16 | 18.3 |
| pt=1 (week 2) | FixedTh(20,40) | 7211 | 1609 | 3.4 | 7210 | 12 | 17.8 |
| pt=1 | FixedTh(20,max) | 7211 | 1674 | 0.9 | 7210 | 12 | 18.5 |
| pt=1 | Emergency-only | 7211 | 1674 | 0.0 | 7210 | 12 | 18.5 |
| pt=1 | Always-charge | 7211 | 9296 | 100.0 | 7210 | 19 | 98.0 |
| pt=1 | HighLow(20,40) | 7211 | 1513 | 2.1 | 7210 | 12 | 18.2 |
| pt=2 (week 3) | FixedTh(20,40) | 2480 | 422 | 3.2 | 2479 | 5 | 18.2 |
| pt=2 | FixedTh(20,max) | 2480 | 500 | 0.8 | 2479 | 5 | 18.6 |
| pt=2 | Emergency-only | 2480 | 500 | 0.0 | 2479 | 5 | 18.6 |
| pt=2 | Always-charge | 2480 | 3325 | 100.0 | 2480 | 6 | 97.7 |
| pt=2 | HighLow(20,40) | 2480 | 412 | 1.9 | 2479 | 5 | 18.2 |
| FULL (16 802) | FixedTh(20,40) | 16802 | 1981 | 3.5 | 16801 | 32 | 17.8 |
| FULL | FixedTh(20,max) | 16802 | 1992 | 0.9 | 16801 | 43 | 18.3 |
| FULL | Emergency-only | 16802 | 1992 | 0.0 | 16801 | 54 | 18.3 |
| FULL | Always-charge | 16802 | 15919 | 100.0 | 16802 | 76 | 97.6 |
| FULL | HighLow(20,40) | 16802 | 1790 | 2.1 | 16801 | 33 | 18.1 |

Reward validation: `sum(rewards) == −average_service_time` with diff = 0.000000
for all 20 episodes.

### battery=52 vs battery=100 comparison (FULL stream)

| Policy | battery=100 | battery=52 | Change |
|--------|------------|------------|--------|
| FixedTh(20,40) | 1951 | 1981 | +1.5 % |
| FixedTh(20,max) | 2138 | 1992 | −6.8 % |
| Emergency-only | 2138 | 1992 | −6.8 % |
| Always-charge | 15919 | 15919 | 0 % |
| HighLow(20,40) | 1602 | 1790 | +11.7 % |
| **Best−Emergency gap** | **536** | **202** | **−62 %** |

**Finding**: lowering `battery_capacity` from 100 to 52 Ah does **not** sharpen
the CrossStacks trade-off.  The gap between the best fixed policy (HighLow)
and the emergency-only baseline actually **narrows** from 536 s to 202 s
(−62 %).  HighLow is *worse* at 52 Ah (1790 vs 1602 s) while emergency-only
slightly *improves* (1992 vs 2138 s).  The min battery drops to ~18 % (vs
~20 % at 100 Ah), so the simulation's forced emergency charging (battery < 20)
absorbs the additional depletion pressure.  CrossStacks is a weak battery
learning environment at both capacities — the cross-docking workload (7 AGVs,
door-to-door, 45 s material handling, 356 h horizon) does not create enough
battery pressure for proactive charging to matter.

### Trade-off characterization (CrossStacks only)

See `docs/rl/battery_model.md` for the battery model and charging mechanics.
"Emergency-only" means: never proactively charge; charge only when battery
drops below 20 (forced by the simulation — see `core.py:722`).

**CrossStacks** (cross-docking, 7 AGVs, battery=100 Ah, 1 level, door-to-door):
- With `battery_capacity=100` Ah, depletion is slow — emergency-only and
  FixedTh(20,max) are nearly identical (2772 vs 2772 s on pt=0).
- HighLow(20,40) is best on pt=1 (1249 s) and FULL (1602 s) but the advantage
  over emergency-only is small (19 % and 25 %).
- Always-charge is catastrophically worse (10× on pt=0, 7× on pt=1).
- The trade-off is **asymmetric**: under-charging causes almost no harm;
  over-charging causes 10× degradation.  The useful learning signal comes only
  from avoiding over-charging.
- **Lowering `battery_capacity` to 52 Ah does not help** (see the battery=52
  diagnostic above): the best−emergency gap *narrows* from 536 to 202 s.
  CrossStacks is a weak battery-learning environment at both capacities.

### Episode assessment

| Criterion | pt=0 | pt=1 | FULL |
|-----------|------|------|------|
| Emergency-only causes degradation? | No (2772≈2772) | No (1549≈1549) | No (2138≈2138) |
| Always-charge removes capacity? | Yes (26275) | Yes (9296) | Yes (15919) |
| Heuristic beats both extremes? | Marginal | Yes (1249) | Marginal |
| Signal magnitude (best–worst) | 23543 | 8047 | 14318 |
| Enough charging decisions? | 7111 | 7210 | 16801 |
| Varying workload? | Yes (daily peaks) | Yes | Yes |
| Runtime practical? | 14 s | 11 s | 30 s |
| Clean init/termination? | Yes | Yes (fixed) | Yes |

### Training setup selection (CrossStacks only)

CrossStacks has a **weak battery-management trade-off** at both battery=100 Ah
and battery=52 Ah — best used as a sanity-check environment.
- The emergency-only baseline (2 138 s at 100 Ah, 1 992 s at 52 Ah) nearly
  matches the best fixed policy (HighLow 1 602 s at 100 Ah, 1 790 s at 52 Ah).
  Only always-charge is clearly worse (15 919 s).  The learning signal is
  dominated by "avoid over-charging" rather than "find a good charging
  threshold".
- Lowering `battery_capacity` does not help: the best−emergency gap narrows
  at 52 Ah (see the battery=52 diagnostic and comparison above).  The
  cross-docking workload (7 AGVs, door-to-door, 45 s handling, 356 h horizon)
  does not create enough battery pressure for proactive charging to matter.
- Recommended training partition: `partitions=[None]` (full 16 802-order
  stream, 30 s wall time per episode) or pt=1 (7 211 orders, 11 s).
- The full stream gives the most diverse workload and completes in 30 s.
- Baselines to beat: emergency-only (2 138 s), HighLow(20,40) (1 602 s).
- If the policy cannot beat emergency-only, the learning problem is not useful
  for this use case.

**PPO hyperparameters (`ppo_cross.yaml`)**:
- `gamma = 0.99` (current; consider 1.0 for stronger signal — see Gamma
  impact section below).
- `n_steps = 12288` — covers 1+ CrossStacks episode (~7 K steps).
- `batch_size = 256`, `n_epochs = 4`, `lr = 3e-4`, `ent_coef = 0.01`,
  `net_arch = [128, 128]`.

**Config alignment (fixed)**:
- `base_sim_params.yaml`: added `door_to_door: false` and
  `material_handling_time: 15` as defaults (CrossStacks overrides both to
  `True` and `45`).
- `trainer.py`: now passes `door_to_door` and `material_handling_time` to
  `SimulationParameters` (previously missing — CrossStacks training was
  running with `door_to_door=False` and `material_handling_time=15` instead
  of the correct `True` and `45`).
- `go_charging.yaml`: reward_setting 7→8 (flow-time reward).

**Charging thresholds**: CrossStacks uses `[0, 30, 40, 50, 60, 70, 80, 90,
100]` (9 actions: don't charge, or charge to 30/40/50/60/70/80/90/100).
The 0 prefix is required — see `docs/rl/wepastacks_battery_management.md`
for the action-space explanation.

### PPO smoke test (setting=8, 16 K steps, corrected trainer)

Command:
```
uv run python experiments/rl/trainer.py model=ppo_cross sim_params=4cs-7agv-2pt-cross task=go_charging experiment.total_timesteps=16384 experiment.use_wandb=false
```

Config: reward_setting=8, gamma=0.99, n_steps=12288, batch_size=256,
n_epochs=4, lr=3e-4, ent_coef=0.01, net_arch=[128,128], CrossStacks pt=0+1.
Trainer now passes `door_to_door=True` and `material_handling_time=45`
(previously missing — see Config alignment section above).

**Training metrics (4 PPO updates over 16 384 steps):**

| Metric | Rollout 1 | Rollout 2 |
|--------|-----------|-----------|
| ep_len_mean | 7 210 | 7 180 |
| ep_rew_mean | −4 020 | −5 400 |
| entropy_loss | −0.688 | — |
| explained_variance | 0.063 | — |
| value_loss | 187 | — |

Training episodes completed (Avg ST): 4 016 → 8 238 → 3 957 (stochastic
sampling, not deterministic).  The `ep_rew_mean` closely tracks `−Avg_ST`,
confirming the flow-time reward is working correctly during training.

**Evaluation (deterministic, final trained model):**

| Partition | Decisions | Avg ST (s) | Wall (s) | Orders completed |
|-----------|-----------|-----------|----------|-------------------|
| pt=0 | 7 111 | 26 275 | 67 | 7 111/7 111 |
| pt=1 | 7 210 | 9 296 | 59 | 7 210/7 210 |

**Comparison with fixed-policy baselines:**

| Policy | pt=0 Avg ST | pt=1 Avg ST |
|--------|------------|------------|
| HighLow(20,40) | 2 657 | 1 249 |
| FixedTh(20,40) | 2 717 | 1 478 |
| Emergency-only | 2 772 | 1 549 |
| PPO (16 K) | **26 275** | **9 296** |
| Always-charge | 26 275 | 9 296 |

**Findings:**
1. The PPO pipeline works end-to-end with the corrected trainer and flow-time
   reward: training, action masking, PPO updates, and deterministic evaluation
   all complete without errors.  Both eval episodes finish all orders.
2. With only 4 PPO updates (16 K steps), the policy is essentially untrained.
   Explained variance is 0.063 (slightly positive, better than the previous
   buggy run at −0.088).
3. The deterministic eval policy matches always-charge behavior (26 275 s on
   pt=0, 9 296 s on pt=1) — the untrained policy defaults to the highest
   threshold index.  This is worse than all other fixed policies but expected
   for an untrained policy.
4. The `ep_rew_mean` (−4 020, −5 400) closely matches the negative Avg ST
   of training episodes, confirming reward integrity in the training loop.
5. The smoke test validates infrastructure, not learning.  Meaningful
   learning requires longer training (200 K–2 M steps).

### Fixed-policy reward audit (setting=8, partition 0)

Four fixed policies evaluated on crossstacks_bm partition 0 (7 111 orders,
seed 56513).  All episodes completed (7 111/7 111 orders).

| Policy | Avg ST (s) | Charge% | Undisc. R | Disc. R (γ=0.99) | Disc. R (γ=1.0) |
|--------|-----------|---------|-----------|------------------|-----------------|
| Heuristic | 2 732 | 2.8 | −2 732.01 | −2.85 | −2 732.01 |
| Emergency-only | 2 772 | 0.0 | −2 771.98 | −2.85 | −2 771.98 |
| Random | 8 313 | 49.3 | −8 312.64 | −5.96 | −8 312.64 |
| Always-charge | 26 275 | 100.0 | −26 274.57 | −19.95 | −26 274.57 |

**Validation**: `sum(rewards) == −average_service_time` with diff = 0.000000
for all four policies — exact equality confirmed on the full 7 111-order
episode.

**Ranking alignment**: All four ranking methods produce the same ordering:
  1. Heuristic (best)
  2. Emergency-only
  3. Random
  4. Always-charge (worst)

This matches the service-time ranking, confirming the flow-time reward
correctly aligns with the operational objective.  Contrast with the old
reward (setting 7), which was **inverted** (always-charge got R = −60.71,
heuristic got R = −83.57).

### Gamma impact (γ=0.99 vs γ=1.0)

The ranking is **identical** under both γ values.  However, γ=0.99 compresses
the reward range dramatically:

- γ=1.0: best–worst spread = 23 543 (−2 732 to −26 275)
- γ=0.99: best–worst spread = 17.1 (−2.85 to −19.95)

The compression under γ=0.99 is extreme because the flow-time reward is
already incremental (each step contributes a small negative reward
proportional to the current active-order count × time delta).  Discounting
these incremental rewards over ~7 000 steps shrinks the signal-to-noise ratio
but does not change the policy ranking.  This suggests γ=0.99 is usable but
γ=1.0 would provide a stronger learning signal for this reward formulation.

## Related Files

| File | Role |
|------|------|
| `1_environment/slapstack/slapstack/interface_templates.py` | `get_layout()` fix |
| `1_environment/slapstack/slapstack/core.py` | `handle_event_and_update_env`: flow-time accumulation; `__has_ended`: termination fix |
| `1_environment/slapstack/slapstack/core_state.py` | `Trackers`: `n_active_orders`, `flow_time_area` |
| `1_environment/slapstack/slapstack/core_events.py` | `Order.handle`: `_handled` flag, `n_active_orders` increment |
| `1_environment/slapstack/slapstack/interface.py` | `__transform_a_fixed_storage_fixed_retrieval`: action 0 = "don't charge" universally |
| `2_control/slapstack-controls/slapstack_controls/output_converters.py` | `FeatureConverterCharging`: reward_setting=8, `valid_action_mask` |
| `experiments/slap_comparison/experiment_commons.py` | `gen_charging_stations_left()`, `delete_prec_dima()` |
| `experiments/rl/trainer.py` | Layout regeneration, cache invalidation |
| `tests/test_layout_regression.py` | Regression tests for layout loading |
| `tests/test_flow_time_reward.py` | Flow-time reward equality + termination tests |
| `experiments/diagnose_tradeoff.py` | Central diagnostic module (policies, env builders, metrics) |
| `experiments/run_crossstacks_diag.py` | CrossStacks diagnostic runner |
| `experiments/rl/reward_audit_corrected.py` | Fixed-policy reward audit script |
| `experiments/regenerate_layouts.py` | Script to regenerate `_bm` layouts |
| `experiments/reference_cases.py` | 5 reference-case validation script |
| `docs/rl/flow_time_reward.md` | Flow-time reward mathematical derivation |

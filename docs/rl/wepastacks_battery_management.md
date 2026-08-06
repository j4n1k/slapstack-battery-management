# WEPAStacks Battery Management — RL Environment

> **Use-case boundary**: This document covers **only** the `wepastacks_bm`
> use case.  CrossStacks (`crossstacks_bm`) is a different warehouse with
> different layout, fleet, battery, storage policy, and charging thresholds
> — see `docs/rl/crossstacks_battery_management.md`.  Do not mix results,
> configs, or conclusions between the two.

## Summary

The `wepastacks_bm` use case extends the original `wepastacks` finished-goods
warehouse with three charging stations.  It models a block-stacking warehouse
with 40 AMRs, 3 levels, pure lanes, and `ConstantTimeGreedyPolicy` storage.

## Correct Parameters

| Parameter | Value | Note |
|-----------|-------|------|
| `use_case` | `wepastacks_bm` | |
| `n_agvs` | 40 | |
| `n_cs` | 3 | |
| `n_levels` | 3 | block stacking |
| `pure_lanes` | `True` | one SKU per lane |
| `agv_speed` | 2 | |
| `unit_distance` | 1.4 | |
| `pallet_shift_penalty_factor` | 20 | seconds |
| `material_handling_time` | 15 | default (not overridden) |
| `door_to_door` | `False` | NOT cross-docking |
| `battery_capacity` | 52 | |
| `initial_pallets_storage_strategy` | `ConstantTimeGreedyPolicy` | |
| `resetting` | `False` | |
| `interrupt_charging_mode` | `False` | |
| `generate_orders` | `False` | use partition order data from disk |
| `charging_thresholds` | `[0, 40, 50, 60, 70, 80]` | RL-aligned, 0-prefixed |

Reference: `experiments/charging_comparison/charging_threshold_cmp_wepastacks_bm.py`
and `experiments/rl/config/sim_params/3cs-40agv-14pt-wepa.yaml`.

## Partitions

The use case is a continuous order stream of **411 830 orders over ~88.6 days**
(`use_cases/wepastacks_bm/2_orders.json`, calendar weeks 1–14), split into 14
non-overlapping weekly partitions (`partition_by_week=True`).  One partition
is loaded per RL episode; `SlapEnv.reset()` cycles the partition list.

| Partition | Week | Orders | Time span | Note |
|-----------|------|--------|-----------|------|
| pt=0  | 1  | 596   | 4.9 h  | partial week — too short for battery depletion |
| pt=1  | 2  | 31 691 | ~164 h | full week |
| pt=2  | 3  | 34 610 | ~165 h | full week |
| pt=3  | 4  | 37 134 | ~165 h | full week (largest) |
| pt=4  | 5  | 36 978 | ~164 h | full week |
| pt=5  | 6  | 36 668 | ~167 h | full week |
| pt=6  | 7  | 33 250 | ~168 h | full week |
| pt=7  | 8  | 32 453 | ~161 h | full week |
| pt=8  | 9  | 28 102 | ~157 h | full week (smallest full week) |
| pt=9  | 10 | 30 229 | ~155 h | full week |
| pt=10 | 11 | 31 837 | ~158 h | full week |
| pt=11 | 12 | 30 341 | ~159 h | full week |
| pt=12 | 13 | 29 108 | ~159 h | full week |
| pt=13 | 14 | 18 833 | 63 h   | partial week (stream end) |

RL decisions ≈ order count per episode, so full weeks are ~28–37 K-step
episodes.  **Every episode cold-starts**: all 40 AGVs reset to battery 100
(`core_state_agv_manager.py:38`) and the warehouse to that week's initial
fill level.

### Training/eval partition design (default in `3cs-40agv-14pt-wepa.yaml`)

Current default: `t_pt=[1,3,5,7,9,11]`, `e_pt=[2,4,6,8,10,12]` (interleaved
temporal split over the 12 usable weeks).  Rationale:

* **Balanced workloads.**  The order-stream characterization shows that the
  *workload level* of a week (28.1–37.1 K orders) — not its calendar position
  — drives the correct charge share (low charging is right on light weeks,
  risky on heavy weeks).  The previous chronological split trained only on
  heavy weeks (`t_pt=[1..6]`, 32.5–37.1 K) and evaluated only on lighter
  weeks (`e_pt=[9,10,11]`, 30.2–31.8 K), so training never saw the light-workload
  regime.  The interleaved split puts a mix of heavy and light weeks in both
  sets: train mean 33.1 K (range 30.2–37.1 K), eval mean 32.3 K (range
  28.1–37.0 K), so the policy can learn workload-conditional charging and is
  evaluated across the same range it trained on.
* **Exclude partial weeks.**  pt=0 (596 orders) and pt=13 (18 833 orders) are
  excluded from both train and eval.  pt=0's episode return (~65 s) is wildly
  off-scale versus full weeks (~500–1500 s) and polluted the value function.
* **Per-week reporting.**  Week-to-week service time varies by ~2.7× for the
  same policy, so eval must report per-week results on several held-out
  weeks, model vs the same fixed baselines on identical seeds.  Six eval
  weeks give more robust means than the previous three.
* **Trade-off vs. a chronological split.**  Interleaving abandons the
  "evaluate on strictly future weeks" deployment-realism property.  That is
  deliberate: the frontier analysis identified workload level, not time, as
  the driver of the correct charging policy.  A temporal-gap design would be
  preferable if the objective were forecasting an unseen future workload
  regime; here it would only guarantee that eval always sees lighter weeks
  than training.

**Validity caveat — cold start.**  Weekly episodes isolate battery behavior
from the stream: the fleet always enters an episode fully charged, so the
policy never sees battery carryover from the previous week.  Baselines face
the same cold start (the model-vs-baseline comparison is fair), but the
per-week conclusions may not transfer to continuous deployment.

**Continuous-stream check (removed).**  The check ran consecutive eval weeks
(9→10→11, seed 56513) twice per policy — a *chain* that injected the battery
levels left at the end of each week into the next week's reset and an
*independent* run where each week cold-starts at battery 100.

> **INVALIDATED (2026-08-05).**  The chain/indep numbers below were produced by
> the removed `experiments/rl/continuous_stream_battery_carryover.py`, which
> used `compare_model_vs_baselines.run_episode`.  That harness's telemetry
> called `AgvManager.get_charging_station`, which **removes** the selected
> station from `free_charging_stations` without restoring it, corrupting
> charging-station assignment for the rest of every episode.  All RL-mode
> numbers from that harness — including the tables in this section and in
> "Model vs fixed-policy baselines" below — are **invalid**.  The cold-start
> caveat itself is independent of those numbers and stands; the magnitude of
> the chain-vs-independent effect must be re-established with the canonical
> heuristic runner (`experiments/rl/charging_strategy_compare.py`) and the
> trainer's own eval before any conclusion is retained.

| week | model chain | model indep | fixed_th_20_40 chain | fixed_th_20_40 indep |
| ---- | ----------: | ----------: | -------------------: | -------------------: |
| 9    | 1238.9 s    | 1238.9 s    | 1233.6 s             | 1233.6 s             |
| 10   | 1198.5 s    | 1005.6 s    | 1166.9 s             | 1073.2 s             |
| 11   | 749.5 s     | 688.0 s     | 894.0 s              | 823.2 s              |

> Numbers above are INVALID (see note).  Week 9 equality was a sanity check
> (carryover only starts at week 10); the claimed ~9 % chain-vs-independent
> penalty and the conclusion that per-week reset is *mildly optimistic* rest
> on the invalid numbers and must be re-verified.  The "Inventory is already
> ground truth" and "n_steps sizing" notes below are unaffected.

**Inventory is already ground truth.**  The partitions' `partitions/{k}_partition_fill_lvl.json`
are per-SKU pallet-count snapshots at the end of week k, produced by replaying
the real order stream (delivery +1 / retrieval −1), not by simulation
(`interface_templates.py:431-450`).  Weekly episodes therefore start from the
authentic end-of-week inventory; carrying over the simulation's own
(approximate) inventory would propagate sim error.  Only *storage placement*
(which pallet at which location) is regenerated by the storage strategy at
each reset, and there is no data snapshot for it — preserving it would require
running the simulation continuously, which is what the chain mode approximates
for battery while keeping ground-truth inventory.

**`n_steps` sizing.**  `n_steps` (default 131072 in `ppo_wepa.yaml`) should be
a small multiple of the largest full week so each rollout contains several
complete episodes.  Episode length ≈ order count, so the rule is:
`n_steps ≈ 3–4 × max(len(partitions/{pt}_partition_orders.json) for pt in t_pt)`,
computable directly from the training partitions.  For `t_pt=[1,3,5,7,9,11]`
the largest week is pt=3 (37 134 orders) ⇒ 3–4× ≈ 111–149 K, hence 131072
(~3.5 complete episodes).  49152 would yield ~1.3–1.7 episodes per rollout and
leave one episode truncated at the buffer boundary (GAE-bootstrapped at
γ=1.0 over a ~30 K-step tail).  See `model/ppo_wepa.yaml`
(`model.agent.model_params.n_steps`), read by `trainer.py:357`.

## Order-stream characterization

Deterministic, read-only statistics over the real order data behind the
partitions, computed by
`experiments/characterize_order_stream.py` (standalone — not a test, not part
of the RL suite).  Regenerate and extend with::

    uv run python experiments/characterize_order_stream.py --use-case wepastacks_bm

The JSON summary is written to
`experiments/outputs/order_stream_stats/wepastacks_bm.json` (gitignored,
regenerable).  These statistics exist to inform data-generation and
train/validation design — see the "Training and validation approach" notes
below.  Findings (seed-free, deterministic):

**Volume and balance.**  411,830 orders over 87.6 days.  Deliveries and
retrievals are balanced (49.8 % / 50.2 %).  ~12 usable weeks spanning 28.1 K
(period 9) to 37.1 K (period 4) orders.  The old chronological split trained
on systematically heavier weeks (periods 2-7, 32.5-37.1 K) than it evaluated
on (periods 10-12, 30.2-31.8 K, ~12 % lighter) — the workload shift behind
the model's eval charging share; the default split is now interleaved so both
sets span the full range.

**Arrival process is bursty, not Poisson.**  50.2 % of inter-arrival gaps are
zero (same-timestamp order batches); non-zero gaps have mean 37 s and CV ≈ 12;
hourly count dispersion var/mean ≈ 1370 (Poisson would be ≈ 1).  Orders
arrive in dense, batched bursts rather than as a steady stream.

**Weekly structure.**  5-day operation: days 0-4 carry 60-66 K orders each,
days 5-6 only 20-22 K (3.2x weekday/weekend ratio).  Days are front-loaded:
hours 0-15 (period-relative) hold most orders, hours 16-23 taper to ~0.

**SKU structure.**  122 SKUs (ids 2-136); top-10 share 37 %; rank-frequency
follows a rough Zipf power law (slope ≈ −1.8, R² ≈ 0.61).  Almost every SKU
is both delivered and retrieved (115 of 122).

**Locations.**  4 sources with one dominant source (93 % of deliveries);
10 sinks, spread (top sink 10 %).

**Batch ids.**  7,496 distinct batch ids, median 33 orders per batch (up to
1,019).  The `batch` field is a batch *identifier*, not a quantity: the
simulation moves one pallet per order (`core.py create_orders_from_list`,
`core_events.py`), so the fill-level replay of delivery +1 / retrieval −1 is
consistent with simulation semantics.

**Inventory consistency (validated).**  For every partition boundary,
`fill{k+1}[sku] == fill{k}[sku] + deliveries(sku) − retrievals(sku)` holds
exactly (0 mismatches).  This confirms the ground-truth fill snapshots are
consistent with the order stream and with the `{period} = partition {period-1}`
mapping used throughout.

**Implications for synthetic data generation.**  Any credible generator must
reproduce batched (zero-gap) arrivals, front-loaded 5-day weeks, a Zipf-ish
SKU mix, and the dominant-source structure.  The existing minislap generator
(`use_cases/minislap/gen_orders.py`: Normal inter-arrivals, uniform
SKU/location, mean-reverting type balance) matches none of these and is not
suitable as-is for WEPA-scale data.  Resampling or time-warping the real
stream preserves this structure and is therefore the preferred cheap route to
broader training coverage; full synthesis is only defensible after
calibrating to these statistics.

CrossStacks is structurally different (15 days, 3 partitions, ~unique SKUs,
spread sources/sinks) and must not share generator or evaluation conclusions
with WEPAStacks.

## Action Space and Charging Thresholds

**The 0 prefix is required for RL training.**  RL action 0 universally means
"don't charge" (`interface.py:544` treats `agent_action == 0` as "don't
charge" regardless of `thresholds[0]`).  The action mask
(`output_converters.py:1080`, `mask = (thresholds == 0) | (thresholds >
battery)`) only makes action 0 always valid when `thresholds[0] == 0`.
Without the 0 prefix, the agent is **forced to charge** whenever battery ≥
`thresholds[0]` (no "don't charge" option).

WEPAStacks RL training thresholds: `[0, 40, 50, 60, 70, 80]` (6 actions:
don't charge, or charge to 40/50/60/70/80).

**Note on diagnostic thresholds**: the non-RL comparison script
`charging_threshold_cmp_wepastacks_bm.py` uses `[40, 50, 60, 70, 80]` (no 0
prefix).  In that non-RL context the threshold list is not used for action
indexing (the `ChargingStrategy.get_action()` returns a duration directly).
For RL training, the 0-prefixed list must be used.

## Battery-Management Trade-off Diagnostic

### Fixed-policy diagnostic (setting=8, 5 policies)

Policies:
- `FixedTh(20,40)` = `FixedThreshold(20, 40)` — charge to 40 when battery ≤ 20
- `FixedTh(20,max)` = `FixedThreshold(20, 100)` — charge to max when battery ≤ 20
- `Emergency-only` = action 0 always (charge only when battery < 20, forced by sim)
- `Always-charge` = action = max threshold index always
- `HighLow(20,40)` = `HighLow(20, 40)` — charge to 40 when queue > 0, to max when queue = 0

**pt=3 results (re-run with RL-aligned thresholds `[0,40,50,60,70,80]`):**

| Policy | Orders | Avg ST (s) | Charge % | RL decisions | Wall (s) |
|--------|--------|-----------|----------|--------------|----------|
| HighLow(20,40) | 37 134 | 570 | 2.7 | 37 134 | 82 |
| FixedTh(20,40) | 37 134 | 698 | 4.3 | 37 134 | 143 |
| FixedTh(20,max) | 37 134 | 764 | 1.5 | 37 134 | 136 |
| Emergency-only | 37 134 | 864 | 0.0 | 37 134 | 158 |
| Always-charge | 37 134 | 23 900 | 100.0 | 37 134 | 147 |

Reward validation: `sum(rewards) == −average_service_time` with diff = 0.000000
for all policies.

**pt=0 results** (596 orders, too short for battery depletion):

| Policy | Orders | Avg ST (s) | Charge % | RL decisions | Wall (s) |
|--------|--------|-----------|----------|--------------|----------|
| FixedTh(20,40) | 596 | 62 | 0.0 | 595 | 1 |
| FixedTh(20,max) | 596 | 62 | 0.0 | 595 | 1 |
| Emergency-only | 596 | 62 | 0.0 | 595 | 1 |
| Always-charge | 596 | 64 | 100.0 | 595 | 1 |

**pt=6 and pt=12 results (RL-aligned thresholds `[0,40,50,60,70,80]`):**

| Episode | Policy | Orders | Avg ST (s) | Charge % | RL decisions | Wall (s) | Min Batt |
|---------|--------|--------|-----------|----------|--------------|----------|----------|
| pt=6 (33 250) | Emergency-only | 33 250 | 561 | 0.0 | 33 249 | 73 | 17.1 |
| pt=6 | HighLow(20,40) | 33 250 | 565 | 2.5 | 33 249 | 83 | 16.8 |
| pt=6 | FixedTh(20,max) | 33 250 | 655 | 1.5 | 33 249 | 72 | 16.8 |
| pt=6 | FixedTh(20,40) | 33 250 | 681 | 4.3 | 33 250 | 78 | 16.9 |
| pt=6 | Always-charge | 33 250 | 12 593 | 100.0 | 33 250 | 122 | 76.1 |
| pt=12 (29 108) | HighLow(20,40) | 29 108 | 732 | 2.7 | 29 108 | 68 | 16.2 |
| pt=12 | FixedTh(20,max) | 29 108 | 718 | 1.5 | 29 107 | 66 | 16.5 |
| pt=12 | FixedTh(20,40) | 29 108 | 747 | 4.4 | 29 108 | 66 | 16.5 |
| pt=12 | Emergency-only | 29 108 | 841 | 0.0 | 29 107 | 67 | 16.7 |
| pt=12 | Always-charge | 29 108 | 11 961 | 100.0 | 29 108 | 113 | 75.5 |

Reward validation: `sum(rewards) == −average_service_time` with diff = 0.000000
for all 10 episodes.

### Trade-off characterization

See `docs/rl/battery_model.md` for the battery model and charging mechanics.
"Emergency-only" means: never proactively charge; charge only when battery
drops below 20 (forced by the simulation — see `core.py:722`).

The trade-off is **asymmetric**, not U-shaped.  It varies by partition:

| Policy | pt=3 Avg ST | pt=6 Avg ST | pt=12 Avg ST |
|--------|------------|------------|-------------|
| HighLow(20,40) | 570 (best) | 565 | 732 (best) |
| FixedTh(20,40) | 698 | 681 | 747 |
| FixedTh(20,max) | 764 | 655 | 718 |
| Emergency-only | 864 | 561 (best) | 841 |
| Always-charge | 23 900 | 12 593 | 11 961 |

- **pt=3 and pt=12**: clear benefit of proactive charging.  HighLow beats
  emergency-only by 34 % (pt=3) and 13 % (pt=12).
- **pt=6**: no benefit — emergency-only is best (561 s), HighLow is
  statistically tied (565 s).  This partition's workload does not create
  enough depletion pressure for proactive charging to help.
- **Over-charging** (always-charge) is catastrophic in all partitions
  (22×–42× worse than best).
- **Under-charging** (emergency-only) is moderate in pt=3/pt=12 (1.5×/1.1×)
  but harmless in pt=6.
- Battery (52 Ah) depletes within ~3000 steps (from 99 to 17 %).
- The primary learning signal is **avoid over-charging** (don't send AGVs to
  chargers too often).  The secondary signal is **find a good proactive
  threshold** — present on pt=3 and pt=12, absent on pt=6.

### Episode assessment

| Criterion | pt=3 | pt=6 | pt=12 |
|-----------|------|------|-------|
| Emergency-only causes degradation? | Yes (864 > 570) | No (561 is best) | Yes (841 > 732) |
| Always-charge removes capacity? | Yes (23 900) | Yes (12 593) | Yes (11 961) |
| Heuristic beats both extremes? | Yes (570 < 864) | No (565 ≈ 561) | Yes (732 < 841) |
| Signal magnitude (best−worst) | 23 330 | 12 032 | 11 229 |
| Enough charging decisions? | 37 134 | 33 250 | 29 108 |
| Varying workload? | Yes (weekly) | Yes | Yes |
| Runtime practical? | 82–158 s | 72–122 s | 66–113 s |
| Clean init/termination? | Yes | Yes | Yes |

## Training Setup

**Recommended training/eval partitions** (default in
`3cs-40agv-14pt-wepa.yaml`): interleaved split `t_pt=[1,3,5,7,9,11]`,
`e_pt=[2,4,6,8,10,12]` — see "Training/eval partition design" above.  The
older chronological split (`t_pt=[1..6]`, `e_pt=[9,10,11]`) and the earlier
recommendation of training on pt=3/pt=12 and evaluating on pt=6 are
superseded for the reasons given there (workload-imbalanced train/eval and
interleaved partial weeks respectively).

**Baselines to beat**:
- pt=3: emergency-only (864 s), `HighLow(20,40)` (570 s).
- pt=6: emergency-only (561 s) — the target; HighLow (565 s) is statistically
  tied.
- pt=12: emergency-only (841 s), `HighLow(20,40)` (732 s).

**Multi-partition training** (pt=3,6,12) is feasible — episodes are 66–158 s.
Mixing pt=6 (where proactive charging doesn't help) with pt=3 and pt=12
(where it does) gives the policy a more robust learning signal.

### PPO hyperparameters (`ppo_wepa.yaml`)

- `gamma = 1.0` (not 0.99) — the flow-time reward is incremental and γ=0.99
  compresses the signal to near-zero over 37 K steps (spread 23 036 → 0.0067).
- `n_steps = 49 152` — covers 1+ full pt=3 episode (37 K steps) so each
  rollout captures at least one terminal state.
- `batch_size = 512`, `n_epochs = 4`, `lr = 3e-4`, `ent_coef = 0.01`,
  `net_arch = [128, 128]`.

### Config alignment (fixed)

- `ppo_wepa.yaml`: n_steps 16384→49152, gamma 0.99→1.0.
- `3cs-40agv-14pt-wepa.yaml`: battery_capacity 100→52,
  interrupt_charging_mode true→false, generate_orders true→false,
  resetting true→false.
- `base_sim_params.yaml`: added `door_to_door: false` and
  `material_handling_time: 15` as defaults (WEPAStacks uses both defaults).
- `trainer.py`: now passes `door_to_door` and `material_handling_time` to
  `SimulationParameters` (previously missing).
- `go_charging.yaml`: reward_setting 7→8 (flow-time reward).

### Training command

```
uv run python experiments/rl/trainer.py \
  model=ppo_wepa \
  sim_params=3cs-40agv-14pt-wepa \
  task=go_charging \
  task.task.charging_thresholds=[0,40,50,60,70,80] \
  experiment.t_pt=[3] \
  experiment.e_pt=[3] \
  experiment.total_timesteps=200000 \
  experiment.eval_freq=100000 \
  experiment.n_eval_episodes=2 \
  experiment.use_wandb=false
```

## PPO Training Results (200K steps, pt=3)

### Training progression

4 PPO rollouts/updates over 200K steps, ~24 min wall time.  Trained on pt=3
only (37 134 orders, 37 K steps/episode).

| Rollout | Steps | ep_rew_mean (train) | Explained Var | Value Loss | Entropy Loss |
|---------|-------|---------------------|---------------|------------|--------------|
| 1 | 49 K | −7 243 | — | — | — |
| 2 | 98 K | −6 830 | −0.04 | 17.8 | −0.664 |
| Eval 1 | 100 K | — | 0.434 | 4.98 | −0.65 |
| 3 | 147 K | −6 420 | — | — | — |
| 4 | 196 K | −5 620 | 0.823 | 2.02 | −0.633 |
| Eval 2 | 200 K | — | 0.89 | 2.44 | −0.598 |
| 5 (partial) | 200 K | −5 350 | — | — | — |

**Training metrics** (deterministic eval, 2 episodes, 0 std):
- Eval 1 (100 K): mean_reward = −841, ep_len = 37 134
- Eval 2 (200 K): mean_reward = −663, ep_len = 37 134

Key observations:
- Explained variance improved from −0.04 to 0.89 — the value function
  accurately predicts returns.
- Training ep_rew_mean improved from −7 243 to −5 350 (26 % improvement).
- Eval reward improved from −841 to −663 (21 % improvement in 100 K steps).
- Reward validation: `sum(rewards) == −Avg_ST` confirmed (diff = 0.000000).

### Evaluation on held-out partitions (deterministic, best model)

The trained model was evaluated on pt=3 (training partition), pt=6, and pt=12
(held-out) using the same env setup as the fixed-policy diagnostics
(`diagnose_tradeoff.py`).  All episodes completed all orders.

| Partition | Policy | Avg ST (s) | Charge % | Min Batt | Orders | Wall (s) |
|-----------|--------|-----------|----------|----------|--------|----------|
| pt=3 | PPO(200K) | 663 | 2.9 | 16.6 | 37134/37134 | 109 |
| pt=6 | PPO(200K) | 577 | 3.0 | 16.6 | 33250/33250 | 94 |
| pt=12 | PPO(200K) | 645 | 2.9 | 16.1 | 29108/29108 | 105 |

### Comparison with fixed-policy baselines

| Partition | Policy | Avg ST (s) | Relative to best | Charge % |
|-----------|--------|-----------|------------------|----------|
| pt=3 | **HighLow(20,40)** | **570** | **1.0× (best)** | 2.7 |
| pt=3 | PPO(200K) | 663 | 1.16× | 2.9 |
| pt=3 | FixedTh(20,40) | 698 | 1.22× | 4.3 |
| pt=3 | FixedTh(20,max) | 764 | 1.34× | 1.5 |
| pt=3 | Emergency-only | 864 | 1.51× | 0.0 |
| pt=3 | Always-charge | 23900 | 41.9× | 100.0 |
| pt=6 | **Emergency-only** | **561** | **1.0× (best)** | 0.0 |
| pt=6 | HighLow(20,40) | 565 | 1.01× | 2.5 |
| pt=6 | PPO(200K) | 577 | 1.03× | 3.0 |
| pt=6 | FixedTh(20,max) | 655 | 1.17× | 1.5 |
| pt=6 | FixedTh(20,40) | 681 | 1.21× | 4.3 |
| pt=6 | Always-charge | 12593 | 22.4× | 100.0 |
| pt=12 | **PPO(200K)** | **645** | **1.0× (best)** | 2.9 |
| pt=12 | HighLow(20,40) | 732 | 1.13× | 2.7 |
| pt=12 | FixedTh(20,max) | 718 | 1.11× | 1.5 |
| pt=12 | FixedTh(20,40) | 747 | 1.16× | 4.4 |
| pt=12 | Emergency-only | 841 | 1.30× | 0.0 |
| pt=12 | Always-charge | 11961 | 18.5× | 100.0 |

### Findings

1. **PPO beats ALL fixed policies on pt=12** — the held-out partition where
   the policy was never trained.  PPO achieves 645 s vs HighLow 732 s
   (12 % improvement).  This suggests the policy learned a generalizable
   charging strategy, not a pt=3-specific one.
2. **PPO beats emergency-only and FixedTh on pt=3** (663 vs 864 and 698 s)
   but does not beat HighLow (570 s).  The gap to HighLow is 16 %.
3. **PPO is slightly worse than emergency-only on pt=6** (577 vs 561 s, 3 %
   worse).  This is expected — pt=6 has no proactive-charging benefit
   (emergency-only is best).  PPO's 3.0 % charge share adds a small overhead.
4. **Charge share is consistent ~2.9–3.0 %** across all partitions, similar
   to HighLow (2.5–2.7 %).  The policy learned a conservative proactive
   charging strategy.
5. **The policy generalizes from pt=3 to pt=6 and pt=12** (held-out
   partitions).  No catastrophic failure on unseen workload patterns.
6. **Explained variance of 0.89** indicates strong value function learning.
   The policy has potential for further improvement with longer training.
7. All eval episodes completed all orders (no unfinished orders when evaluated
   with the diagnostic env setup).

### Next steps

- Train longer (500K–2M steps) to close the gap to HighLow on pt=3 and
  further improve pt=12 performance.
- Train on multiple partitions (pt=3, pt=12) to improve generalization.
- Investigate the trainer's `run_evaluation` function: the final eval during
  training reported 150 pending orders, but the diagnostic eval (same model,
  same partition) completed all orders.  This discrepancy suggests a
  difference in env setup between the trainer and the diagnostic module.

## PPO Training Results (2M steps, 4 training partitions, 2026-08-04)

Follow-up training on `t_pt=[0,3,6,12]` with the 9-threshold action space
`[0,30,40,50,60,70,80,90,100]` (reward setting 8, MaskablePPO, γ=1.0).
Held-out eval partitions `e_pt=[1,2,5]` (verified in
`outputs/2026-08-04/15-21-34/logs/eval/eval_results.jsonl`; all 4 eval
episodes completed with 0 unfinished orders).  Best model:
`experiments/rl/logs/20260804_152134_3cs-40agv-14-wepastacks_bm/PPO/best_model.zip`.

Training trajectory (TensorBoard): `operational/charge_action_fraction`
decayed from ~0.50 to ~0.07; `min_selected_agv_battery` ended at 18.2.
Eval mean service time at 524K/1048K/1573K steps: 1119 s / 808 s / 736 s.

### Model vs fixed-policy baselines on held-out partitions

> **INVALIDATED (2026-08-05).**  This comparison was produced by the removed
> `experiments/rl/compare_model_vs_baselines.py`, whose `run_episode`
> telemetry called `AgvManager.get_charging_station` — a **consuming** call
> that removes the selected station from `free_charging_stations` and only
> re-adds it on release.  Using it for per-decision diagnostics drained the
> free-CS set and changed the charging-station assignment for the rest of each
> episode.  Every RL-mode number from that harness (the tables below, the
> charging-behavior analysis, and the findings) is **invalid**.
>
> The canonical heuristic runner is `experiments/rl/charging_strategy_compare.py`
> (actual `ChargingStrategy` classes, non-RL mode); the model is evaluated by
> the trainer's own eval (`eval_results.jsonl`).  The comparison has been
> **regenerated** with those on the actual eval weeks 9-11 — see the
> "Canonical frontier" subsection below.  The old tables are retained as
> provenance only.

Table retained for provenance only — numbers INVALID:

| Partition | Model (2M) | Emergency-only | FixedTh(20,40) | HighLow(20,40) | Always-charge |
|-----------|------------|----------------|----------------|----------------|---------------|
| pt=1 | **471.5** | 971.8 | 474.7 | 519.7 | 16199.3 |
| pt=2 | 774.5 | **539.9** | 750.2 | 585.2 | — |
| pt=5 | 1283.3 | 1325.5 | 1459.5 | **1114.5** | — |

> The interpretation paragraph and the two subsections below ("Charging
> behavior" and "Findings") are all derived from the INVALID table above and
> are therefore INVALID too.  They are retained only as provenance of what was
> once claimed; do not reuse their conclusions.

### Canonical frontier, previous split (regenerated 2026-08-05)

> Computed on the **previous chronological split** (eval weeks pt=9,10,11 =
> periods 10-12, all lighter than training).  Retained as the result for that
> configuration; the default split is now interleaved — see "Canonical
> frontier, interleaved split (2026-08-06)" below.

Heuristics run through `experiments/rl/charging_strategy_compare.py` (real
`ChargingStrategy` classes, non-RL mode, deterministic, seed 56513, full
episodes, all orders completed).  Model = trainer's own eval of the best
checkpoint (step 524288, `best_model.zip`) on the same partitions.  Values
are avg service time in seconds (charge share in % of RL decisions).  The
model's eval episodes map to partitions by length: pt9=30229, pt10=31837,
pt11=30341 orders.

| Week | Model (524K) | FT(20,60) | HighLow(20,40) | FT(20,80) | FT(20,40) | FT(20,100) | Opportunistic | FCC(100) |
|------|--------------|-----------|----------------|-----------|-----------|------------|---------------|----------|
| pt=9 | 1199.0 (2.9%) | 1033.5 (2.2%) | 1329.9 (2.7%) | 1105.9 (1.5%) | 1403.6 (4.4%) | **890.3** (1.2%) | 1444.9 (14.3%) | 14432.5 (100%) |
| pt=10 | **1102.0** (2.9%) | 1140.8 (2.3%) | 1154.6 (2.7%) | 1323.2 (1.5%) | 1119.4 (4.4%) | 1598.8 (1.2%) | 1207.9 (17.6%) | 14578.2 (100%) |
| pt=11 | 728.1 (2.9%) | 799.0 (2.3%) | **703.5** (2.4%) | 779.2 (1.6%) | 820.3 (4.4%) | 870.7 (1.2%) | 955.4 (19.6%) | 11534.2 (100%) |
| mean | 1009.7 (2.9%) | **991.1** (2.3%) | 1062.7 (2.6%) | 1069.5 (1.5%) | 1114.4 (4.4%) | 1120.0 (1.2%) | 1202.7 (17.2%) | 13515.0 (100%) |

Best per row in bold.  Opportunistic depleted one AGV on pt=10 and pt=11;
FT(20,60) depleted one AGV on pt=11 (emergency charging) while still
completing all orders.

**Interpretation.**  The model's 2-3 % eval charge share is **not a
degenerate never-charge failure** and is not a generalization failure: it
sits inside the efficient band of the frontier (1.2-4.4 %) and the model is
2nd-best of all policies on average service time (1009.7 s), beaten only by
`FixedThreshold(20,60)` (991.1 s, +1.9 %).  It beats the training-era
heuristic `FixedThreshold(20,40)` on every week (mean 1114.4 s, i.e. ~9.4 %
better) — consistent with the model having generalized away from the
low-battery regime it saw in training towards the lighter eval workload.  The
model's edge is charging **timing**, not share: `HighLow(20,40)` at nearly
the same charge share (2.6 %) is ~5.2 % worse on average (1062.7 s), and on
pt=9 the model (2.9 %) beats HighLow (2.7 %) by 131 s.

The residual gap is real but small and week-specific: `FT(20,60)` is much
better on the heavy week pt=9 (1033.5 vs 1199.0, -166 s) where the model
over-charges relative to the optimum, while the model wins pt=10
(1102.0 vs 1140.8) and pt=11 (728.1 vs 799.0).  Low charge share is
*risky on heavy weeks*: `FT(20,100)` is best on pt=9 (890.3 s @ 1.2 %) but
worst of all non-FCC policies on pt=10 (1598.8 s).  The final checkpoint
(2097152) is worse than 524288 (1104.9 s @ 4.4 %) and matches
`FixedThreshold(20,40)`'s service time exactly on pt=9, evidence of
late-training drift rather than a better strategy.

Caveats: single seed (56513), single temporal split (train [1..6],
eval [9..11]) under the old chronological design; the frontier is noisy at
the week level (esp. pt=9), so the 1.9 % `FT(20,60)` edge and the per-week
ordering are not established at any significance level.

### Canonical frontier, interleaved split (2026-08-06)

Default split is now `t_pt=[1,3,5,7,9,11]`, `e_pt=[2,4,6,8,10,12]` (see
"Training/eval partition design" above).  The table below is the zero-shot
evaluation of the **existing** best checkpoint (step 524288, trained on the
old heavy-only split) on the six interleaved eval weeks, against the
canonical heuristic frontier regenerated on the same weeks (seed 56513, all
orders completed).  Model numbers from the trainer's own eval; heuristic
numbers from `experiments/rl/charging_strategy_compare.py`.  Values are avg
service time in seconds (charge share in % of RL decisions).

| Week | Orders | Model (524K) | FT(20,60) | FT(20,40) | FT(20,80) | FT(20,100) | HighLow | Opportunistic | FCC(100) |
|------|-------:|--------------|-----------|-----------|-----------|------------|---------|---------------|----------|
| pt=2 | 34610 | 739.7 (2.6%) | 600.0 (2.2%) | 661.1 (4.3%) | 568.8 (1.5%) | **539.9** (1.1%) | 610.3 (2.3%) | 1034.4 (17.9%) | 15111.2 (100%) |
| pt=4 | 36978 | **561.0** (2.6%) | 579.5 (2.3%) | 559.1 (4.4%) | 709.9 (1.5%) | 818.1 (1.2%) | 683.0 (2.2%) | 868.1 (17.7%) | 20531.9 (100%) |
| pt=6 | 33250 | 618.4 (2.7%) | 586.7 (2.2%) | 680.6 (4.3%) | 654.6 (1.5%) | **560.8** (1.2%) | 735.7 (2.1%) | 658.2 (16.3%) | 11855.6 (100%) |
| pt=8 | 28102 | 773.9 (2.7%) | 835.5 (2.3%) | 967.3 (4.6%) | 819.7 (1.6%) | **731.1** (1.2%) | 864.0 (2.1%) | 987.8 (13.9%) | 8540.2 (100%) |
| pt=10 | 31837 | **1102.0** (2.9%) | 1140.8 (2.3%) | 1119.4 (4.4%) | 1323.2 (1.5%) | 1598.8 (1.2%) | 1154.6 (2.7%) | 1207.9 (17.6%) | 14578.2 (100%) |
| pt=12 | 29108 | 667.9 (2.9%) | 674.8 (2.2%) | 746.6 (4.4%) | 717.5 (1.5%) | 840.9 (1.2%) | **640.2** (2.3%) | 799.0 (15.0%) | 11903.0 (100%) |
| mean | — | 743.8 (2.7%) | **736.2** (2.2%) | 789.0 (4.4%) | 799.0 (1.5%) | 848.3 (1.2%) | 781.3 (2.3%) | 925.9 (16.4%) | 13753.4 (100%) |

Best per row in bold.  All policies completed all orders; FCC(100) depleted
one AGV on pt=2/pt=6/pt=12 (emergency charging) while completing.

**Interpretation.**  The heavy-trained 524K model transfers well to the full
workload range: 2nd-best overall (743.8 s), 1.0 % behind `FT(20,60)`
(736.2 s), ahead of every other heuristic.  It wins the hardest week pt=10
(1102.0 vs FT(20,60) 1140.8) and is within 0.3 % of the best on the heaviest
week pt=4 (561.0 vs FT(20,40) 559.1).  This strengthens the earlier
conclusion that the 2-3 % charging is **workload adaptation, not a
generalization failure**, now over six weeks spanning 28.1-37.0 K orders.

The model's charge share is essentially **constant** across weeks (2.55-2.87 %)
even though the observation space carries workload features
(`queue_len_delivery/retrieval_orders`, `utilization`, `n_working_agvs`,
`day_of_week`).  Trained only on heavy weeks (all similar load), it had no
workload variation to condition on; it found one near-optimal policy for the
range it saw and it happens to sit inside the efficient band everywhere.
`FT(20,100)` shows what true workload conditioning could gain on light weeks
(1.2 % charge) but is catastrophic on the heavy pt=10 (1598.8 s); the
constant low-charge policy avoids that tail risk at a ~1 % mean cost.

Caveats: single seed (56513); zero-shot numbers are the old checkpoint, not a
model trained on the interleaved split — the open question is whether a
retrained model learns *workload-conditional* charging and reduces the ~1 %
gap to `FT(20,60)`.

### Rollout-length evidence: n_steps=131072 is not required (2026-08-06)

To decide whether the large `n_steps=131072` is required (it is ~3.5x the
largest training week and was picked so each rollout spans several complete
episodes), the planned 9-run n_steps × seed ablation was **not launched**.
Instead a minimum viable experiment reused the existing 2M-step runs: each
run's `best_model.zip` was re-evaluated zero-shot on the canonical six
interleaved eval weeks (`e_pt=[2,4,6,8,10,12]`, 6 episodes, seed 56513, all
orders completed) with the trainer's own evaluator.  All runs share reward
setting 8, the observation space, and the corrected LR schedule (only the
08-04 run below predates the inverted-schedule fix, see "Learning-behavior
analysis").

| n_steps | train split | run id | mean held-out ST | charge share | completed |
|---------|-------------|--------|------------------|--------------|-----------|
| **49152** | [0,3,6,12] | 20260805_105540 | **680.4 s** | 6.2 % | 6/6 |
| 131072 | [1,2,3,4] | 20260805_140623 | 743.8 s | 2.7 % | 6/6 |
| 49152 | [0,1] | 20260804_152134 | 757.7 s | 7.5 % | 6/6 |

Per-week service times for the `n_steps=49152` [0,3,6,12] model: pt=2 726.9,
pt=4 499.8, pt=6 515.7, pt=8 769.1, pt=10 966.2, pt=12 604.9.  It beats the
`n_steps=131072` [1,2,3,4] model by 8.5 % on the same held-out weeks even
though it trained on a smaller split (three full weeks plus the 596-order
partial week vs four full weeks).  The 08-04 [0,1] run is listed only for
completeness (inverted LR schedule + two-partition training set).

A full-scale `n_steps=2048` run (`rl_ns2048_2m`, interleaved train split
[1,3,5,7,9,11], cosine LR, seed 0, 2M budget) was launched to resolve the
2048-vs-49152 question.  It never converged: in-training evals oscillate
745.9 → 721.7 → 1413.5 → 945.6 → 1955.5 → 1013.5 → 1014.7 s (charge share
drifting 1.8 → 8.2 %), explained variance swings between ~0 and ~0.99
through 1.05M steps, and value loss spikes 0.3–17 — in contrast to the
monotone EV climb of the 49152/131072 runs.  At 2048 steps a rollout is
~1/16 of an episode, so the γ=1 return targets depend on where the 2048-step
window lands in the episode (non-stationary) and the critic repeatedly loses
its fit while KL stays ~0 (the policy barely moves).  The run crashed at
step 1,923,072 (96 %) due to simulator defect C13 (`release_charging_station`
`UnboundLocalError`, since fixed) and the partial result was accepted: the
missing last 4 % cannot overturn the instability pattern.  Caveats: one
seed, cosine LR (not the short ablation's constant LR), and an incomplete
2M budget.  Verdict: small rollouts are not the answer either — the retrain
on the interleaved split uses `n_steps=49152`, which reached a stable high
EV by ~295K and holds 680.4 s held-out.

### Charging behavior (does the 2M model degenerate to never-charge?) [INVALID — see above]

No.  The model charges 6–10 % of decisions (pt=1: 9.6 %, pt=2: 7.7 %,
pt=5: 6.3 %) — *more* than the 200K model's ~3 %.  The dominant voluntary
charge is a proactive top-up to 60 % when battery reaches ~57–58 %
(pt=1: 2001 charges to target 60, mean battery 57.3 %; mode target 60 across
all partitions).  The remaining charges happen below 20 % battery (mask-forced
or emergency).  Median per-decision charge duration on pt=1 is 35 s — mostly
short top-ups — while FixedTh(20,40) performs fewer, longer charges (median
493 s).  The model also spends more total charging time than the fixed
baselines on every partition (pt=1: 1.48M s vs 1.25M s for FixedTh(20,40)).

### Findings [INVALID — derived from the invalid tables above]

1. The 2M model learned a **more aggressive proactive strategy** than the
   200K model (top-up to 60 % vs charge at ~20 %), and it is not
   degenerate to never-charging.
2. The extra charging **does not pay off on most held-out partitions**:
   the model beats simple baselines only on pt=1 and only marginally, and is
   worst-of-all on pt=2.  Unlike HighLow(20,40), the model does not reduce
   charging when the workload is light, which is exactly where the overhead
   shows up (pt=2).
3. All episodes (model and baselines) completed all orders; service-time
   differences are real operational differences, not completion artifacts.

### Learning-behavior analysis (2M run, training logs)

Analysis of the full TensorBoard trajectory of the 2026-08-04 2M run
(`experiments/rl/logs/agv_charging_rl_PPO_20260804_152134_3cs-40agv-14-wepastacks_bm_1/`).
This section is about *how* the policy learned, not operational performance.

**Confirmed bug — inverted learning-rate schedule.**  `trainer.py:228`
(`_lr_schedule`) treats the SB3 argument as *progress* (0 → 1), but
MaskablePPO passes *progress_remaining* (1 → 0).  The observed
`train/learning_rate` matches the inverted curve exactly: it rises from
4.65e-07 at the first update (step 98304) to 2.996e-04 at step 1966080, then
drops to 2.54e-04 at the final update (step 2015232, the "warmup" branch at
progress_remaining = 0.01696).  The intended warmup-then-cosine-anneal runs
backwards.  Consequences:

* The effective LR is below 1e-5 for the first ~450 K steps and below 1e-4
  until ~1 M steps — the first ~40 % of training is effectively a no-op.
  `train/approx_kl` reflects this: ~1e-6 to 1e-4 until step ~300 K, only
  reaching ~0.01 around step 442 K when the LR finally grows.
* The "annealing" phase is the end of training, where the schedule instead
  runs its linear warmup, so the final steps use the *highest* LR of the run.
  This is the opposite of stable convergence.
* The policy improvements that do occur (eval 1119 → 808 → 736 s) all
  happened while LR was low-to-moderate; the fix is to consume
  `progress_remaining` (`progress = 1 - progress_remaining`) and re-run.

**Convergence.**  `train/explained_variance` rises 0.03 → 0.98 and
`train/value_loss` falls 22.3 → ~0.7–1.8, so the critic fits the
return structure well.  The value loss is still declining slowly at 2 M
steps (final 0.68), so training is close to but not fully converged.
`train/clip_fraction` stays 0.01–0.026 (one 0.1 spike at ~1.72 M) and
`approx_kl` ~0.001–0.004 — healthy update sizes once the LR is active.
`rollout/ep_rew_mean` (−7326 → −1415) is a *trailing* average: with ~80
episodes over 2 M steps (episode ≈ partition length, mean 25 K) the SB3
100-episode buffer holds essentially the whole run, so it mixes early and
late episodes and is a poor convergence signal.  The clean signals are
`eval/mean_service_time` and the per-episode `episode/average_service_time`.

**Exploration and determinism.**  Initial `train/entropy_loss` is −0.694 ≈
−ln(2): at full battery the mask leaves exactly two valid actions
({don't-charge, charge-to-100}), so the policy starts uniform.  Entropy
decays to ~−0.25…−0.35 over training while `operational/charge_action_fraction`
collapses 0.50 → 0.07–0.09 and `operational/mean_selected_agv_battery` falls
98 → 65 (min reaches ~18, right at the mask-forced-charge boundary).  The
policy becomes near-deterministic "don't charge"; with a binary dominant
choice, the `ent_coef=0.01` bonus keeps only residual entropy.  The
charge-fraction collapse is the main driver of reward improvement (less
idle-charging overhead), which is why eval service time improves even while
entropy falls.

**Partition duty cycle.**  Training cycles `t_pt=[0,3,6,12]` (partition
sizes 596 / 37134 / 33250 / 29108 decisions).  Each 49152-step rollout fits
~1.5–2 episodes, so the environment resets roughly 40 times per 2 M steps.
The training-time distribution over partitions is uniform in *episodes* but
skewed in *steps* toward the large partitions (pt=3/6/12 dominate, pt=0
contributes only ~0.6 % of steps).  Because SB3's `episode/*` TensorBoard
logging overwrites the dict per rollout, only the *last completed episode in
each window* is recorded — pt=12 (29108) never completes as the last episode
of a window, so it appears in **no** `episode/*` series.  Its learning signal
still enters GAE/training, but its per-episode metrics are invisible in TB.
The recorded `episode/*` series is dominated by pt=3/pt=6 with occasional
pt=0 (596-order) episodes; per-episode service time for pt=3 improves
7327 → 632 s and for pt=6 4086 → 557 s across training.

**Reward alignment.**  `episode/flow_time_identity_error` ≈ 0 (≤ 1e-5) and
`eval/mean_reward == eval/mean_service_time_seconds` at all three eval
checkpoints, so the incremental flow-time reward integrates to −avg service
time as designed (`docs/rl/flow_time_reward.md`).  The reward is normalized
per episode by that episode's order count (`output_converters.py:1063-1069`,
reset at `interface.py:364-365`), keeping per-step reward scale comparable
across partitions of very different size.

**Interpretation and recommendations.**

* The inverted LR schedule is the strongest candidate for why the model did
  not reach better performance: it wasted the first ~40 % of the run at LR ≈ 0
  and then trained at its highest LR at the very end instead of converging
  slowly.  Fixing the schedule and re-running is a higher-value step than
  more hyperparameter tuning.
* Value loss still declining and eval improving monotonically at 2 M steps
  argue that more training (after the LR fix) should continue to help.
* The near-deterministic late-charging policy is a plausible local optimum of
  the flow-time reward on the *training* partitions; the operational finding
  that it loses to HighLow(20,40) on pt=5 (see above) is consistent with the
  policy trading idle-charging overhead against depletion risk without a
  workload-adaptive trigger.  This is a reward/objective question, not an
  optimizer bug.

## PPO Model Behavior Analysis (200K model, pt=3/6/12)

Detailed analysis using `experiments/rl/analyze_model_behavior.py`.  The
script runs full episodes with the trained model, collecting per-decision
telemetry: action, battery, fleet stats, queues, and sim time.

### When and how often the model charges

The PPO policy is **remarkably consistent across partitions** — it applies
the same charging strategy regardless of workload intensity.

**Action distribution** (thresholds = `[0, 40, 50, 60, 70, 80]`):

| Partition | act=0 (don't) | act=1 (→40) | act=2 (→50) | act=3 (→60) | act=4 (→70) | act=5 (→80) |
|-----------|---------------|-------------|-------------|-------------|-------------|-------------|
| pt=3 | 97.1 % | 0.6 % | 2.0 % | 0.0 % | 0.4 % | 0.0 % |
| pt=6 | 97.0 % | 0.8 % | 1.8 % | 0.0 % | 0.4 % | 0.0 % |
| pt=12 | 97.1 % | 0.6 % | 2.0 % | 0.0 % | 0.3 % | 0.0 % |

Key observations:
- **Charges ~3 % of decisions** (about 1 in 33).  Never uses actions 3
  (→60) or 5 (→80).  Dominant charge action is 2 (→50), accounting for
  ~2/3 of charge decisions.
- **Charges almost exclusively at battery < 20 %** (98.6–99.6 % of charge
  decisions).  Mean battery at charge decision: 19.4–19.6 %.
- **Never triggers emergency charging** (action=0 with battery < 20) — the
  policy always proactively charges just before the forced threshold.
  This is a smart "last-moment" strategy: minimize charging overhead while
  avoiding forced emergency charging.
- All charging happens in the decision period (last ~30 % of sim time).
  The initial fill phase (first ~70 % of sim time) involves no charging
  decisions.

### Battery at charge decisions

| Partition | n_charge | Mean batt | Median batt | Min batt | Max batt |
|-----------|----------|-----------|-------------|----------|----------|
| pt=3 | 1 084 | 19.6 % | 19.5 % | 17.2 % | 43.7 % |
| pt=6 | 984 | 19.4 % | 19.5 % | 17.3 % | 27.7 % |
| pt=12 | 853 | 19.4 % | 19.5 % | 16.9 % | 39.5 % |

The policy charges at the same battery level (~19.5 %) across all
partitions.  The few outliers at higher battery (e.g. 43.7 % on pt=3) are
rare early-charge decisions.

### Workload context at charge vs don't-charge decisions

| Partition | Decision | Mean ret Q | Mean del Q | Mean free | Mean depl | Mean charg |
|-----------|----------|-----------|-----------|-----------|-----------|------------|
| pt=3 | Charge | 22.3 | 2.6 | 9.7 | 5.5 | 5.5 |
| pt=3 | Don't | 25.6 | 2.6 | 10.5 | 4.9 | 4.9 |
| pt=6 | Charge | 25.7 | 1.7 | 10.6 | 3.8 | 3.8 |
| pt=6 | Don't | 21.9 | 1.6 | 12.9 | 3.3 | 3.3 |
| pt=12 | Charge | 23.0 | 2.2 | 10.6 | 3.6 | 3.6 |
| pt=12 | Don't | 22.6 | 2.2 | 10.2 | 3.2 | 3.2 |

The policy does not strongly condition on queue length or fleet availability
when deciding to charge — the context at charge vs don't-charge decisions
is similar.  This suggests the policy learned a primarily battery-driven
strategy (charge when battery ≈ 20 %) rather than a workload-adaptive one.

### Why no benefit on pt=6

**Workload intensity across partitions:**

| Partition | Orders | Sim time (h) | Orders/h | Max ret Q | Max below 20 |
|-----------|--------|-------------|----------|-----------|--------------|
| pt=3 | 37 134 | 549 | 67.7 | 148 | 18 |
| pt=6 | 33 250 | 1 056 | 31.5 | 202 | 13 |
| pt=12 | 29 108 | 2 055 | 14.2 | 264 | 10 |

**Depletion pressure:**

| Partition | Batt mean | Batt min | Max below 20 | Max depleted | Max charging |
|-----------|-----------|----------|--------------|-------------|--------------|
| pt=3 | 37.4 % | 16.6 % | 18 | 18 | 18 |
| pt=6 | 38.5 % | 16.9 % | 13 | 13 | 13 |
| pt=12 | 38.7 % | 16.7 % | 10 | 10 | 10 |

**Explanation:**

The PPO policy applies the same "charge at ~20 %" strategy across all
partitions.  The benefit of this strategy depends on whether emergency-only
causes simultaneous unavailability spikes:

1. **pt=3 (high intensity, 67.7 orders/h)**: With 40 AGVs and high order
   density, emergency-only causes up to 18 AGVs (45 % of fleet) to be
   below 20 % simultaneously.  This creates unavailability spikes that
   build up the retrieval queue (max 148).  PPO's proactive charging at
   ~20 % spreads out the charging, reducing the spikes and improving ST
   by 23 % over emergency-only (663 vs 864 s).

2. **pt=6 (moderate intensity, 31.5 orders/h)**: Lower order density means
   AGVs deplete more slowly, and fewer AGVs are below 20 % at once (max 13,
   32 % of fleet).  There is enough idle capacity to absorb emergency
   charging without queue buildup.  PPO's 3 % charge rate adds a 3 %
   overhead (577 vs 561 s) — the cost of sending AGVs to chargers when
   emergency-only would have been sufficient.

3. **pt=12 (low intensity, 14.2 orders/h)**: The lowest order density but
   the longest sim time (2 055 h).  Despite low depletion pressure (max 10
   below 20), the max retrieval queue is highest (264), suggesting bursty
   order arrivals.  When bursts arrive, emergency-only AGVs may be
   unavailable.  PPO's proactive charging during quieter periods prevents
   these spikes, improving ST by 23 % (645 vs 841 s).

**The PPO policy does not adapt to pt=6's lower intensity** — it applies
the same 3 % charge rate at the same battery levels.  A truly optimal policy
would reduce or eliminate proactive charging on pt=6 (matching emergency-only).
This explains the 3 % gap.  A workload-adaptive policy (like HighLow, which
charges to 80 only when queue = 0) might close this gap, but PPO's current
policy is purely battery-driven.

### Fleet battery evolution

The fleet battery oscillates between ~30–45 % mean with periodic dips to
~17 % minimum, driven by the charge-deplete cycle.  On all partitions,
multiple AGVs are below 30 % for most of the decision period (20–28 AGVs
below 30 % at any given sample).  This reflects the 52 Ah battery capacity
under continuous operation — the fleet operates in a low-battery regime
where proactive charging matters.

## Related Files

| File | Role |
|------|------|
| `experiments/rl/config/sim_params/3cs-40agv-14pt-wepa.yaml` | WEPAStacks sim params |
| `experiments/rl/config/model/ppo_wepa.yaml` | WEPAStacks PPO hyperparams |
| `experiments/charging_comparison/charging_threshold_cmp_wepastacks_bm.py` | Non-RL comparison script (correct params reference) |
| `experiments/diagnose_tradeoff.py` | Diagnostic module (`make_wepastacks_params`, `WEPA_THRESHOLDS`, `run_episode_with_strategy`) |
| `experiments/run_wepastacks_diag.py` | WEPAStacks diagnostic runner |
| `experiments/rl/logs/20260803_114033_3cs-40agv-14-wepastacks_bm/PPO/best_model.zip` | Trained PPO model (200K steps, pt=3) |
| `experiments/rl/analyze_model_behavior.py` | General model behavior analysis script |
| `experiments/rl/charging_strategy_compare.py` | Canonical heuristic runner (real `ChargingStrategy` classes, non-RL mode) |
| `1_environment/slapstack/slapstack/use_cases/wepastacks_bm/` | Layout and partition data |
| `docs/research/_lion__wepa_bm_2025_camready.md` | WEPAStacks battery management paper |

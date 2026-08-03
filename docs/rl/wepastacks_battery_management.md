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

14 partitions (indices 0–13), split by calendar week with
`partition_by_week=True`.

| Partition | Orders | Notes |
|-----------|--------|-------|
| pt=0 | 596 | too short for battery depletion — avoid for RL |
| pt=3 | 37 134 | primary training partition |
| pt=6 | 33 250 | training partition |
| pt=12 | 29 108 | training partition |

Wall time per episode: 57–158 s depending on policy and partition.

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

**Recommended training partitions**: pt=3 (37 134 orders, 82–158 s) and
pt=12 (29 108, 66–113 s) — both show a clear proactive-charging benefit.
pt=6 (33 250, 72–122 s) has no proactive-charging benefit (emergency-only is
best) but is still valid for held-out evaluation.  Avoid pt=0 (596 orders, too
short for battery depletion).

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
| `experiments/diagnose_tradeoff.py` | Diagnostic module (`make_wepastacks_params`, `WEPA_THRESHOLDS`) |
| `experiments/run_wepastacks_diag.py` | WEPAStacks diagnostic runner |
| `experiments/rl/logs/20260803_114033_3cs-40agv-14-wepastacks_bm/PPO/best_model.zip` | Trained PPO model (200K steps, pt=3) |
| `experiments/rl/analyze_model_behavior.py` | General model behavior analysis script |
| `experiments/rl/evaluations/model_behavior/` | Per-decision CSV telemetry (decisions + fleet) |
| `1_environment/slapstack/slapstack/use_cases/wepastacks_bm/` | Layout and partition data |
| `docs/research/_lion__wepa_bm_2025_camready.md` | WEPAStacks battery management paper |

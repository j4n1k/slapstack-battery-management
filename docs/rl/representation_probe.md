# Supervised representation probe (WEPAStacks)

Status: **complete. Local-downtime target under the interrupt-charging regime is
strongly predictable; handcrafted features carry the signal; entity/Deep Sets
add nothing.** Task spec: `docs/tasks/active/rl_supervised_probe.md`. Data:
`experiments/outputs/representation_probe/` (gitignored).

## Question

For WEPAStacks battery-management charging decisions, do entity-structured
AMR/charging-station features add predictive information beyond the 16
handcrafted RL features, and does a permutation-invariant Deep Sets encoding
beat a fixed-order flattened encoding of those entity features?

Scope: **WEPAStacks only**, partition pt=3 (week 4, 37,134 orders), seed 56513.
No PPO, no RL observation/action/reward changes, no simulator changes. This is
a supervised probe on a per-decision outcome label, **not** a
policy-improvement experiment.

## Label generator (what is being predicted)

Labels are the focal AMR's **local downtime** after the injected action, under
the **interrupt-charging regime**:

    down_time(i, a) = sim-time the focal AMR is out of service after
    taking action a at decision i; 0 for the work action (the AMR never
    leaves service); for a charge, until the AMR is back in service
    (interrupted back to work, or a charge completed to target — no
    censoring).

Measured at decision boundaries, not event granularity. Computed by
**from-scratch replay with action injection**: a fresh deterministic episode
runs the fixed continuation policy `fixed_threshold_20_to_max`
(`diagnose_tradeoff.py`) up to decision `i`, takes the injected action, then
stops when the focal AMR is back in service (free or working).

**Regime (accepted variant, stated in code and docs):** replays run with
`interrupt_charging_mode=True` — a charging AGV is sent back to work once
queued orders are waiting and its battery reached the interrupt threshold
(>= 50). This matches the "time until the AMR was interrupted" intuition for
charging AGVs and is **not** the canonical RL config
(`interrupt_charging_mode=False` per `docs/rl/wepastacks_battery_management.md`
and `experiments/diagnose_tradeoff.py`). Labels are this regime's downtime; the
report must not be read as canonical-configuration behavior. The probe's Phase A
nominal episode in this regime has flow 22,201,285.8 and avg service time
597.9 s (vs 28.4 M / 763.6 s canonical).

Two hard caveats, enforced in code and docs:

1. **The labels are NOT optimal Q-values** and not costs under any good
   policy; they are the fixed policy's out-of-service time in the interrupt
   regime. They are the right regression target for the representation
   question (does entity-structured information predict the focal AMR's
   charging downtime), but must never be read as best-action costs.
2. **Simulator snapshots are not faithful**: `deepcopy` of the WEPA env does
   not preserve the ordering of equal-priority heap/set structures, so a
   copied env diverges at later decisions. Branching is therefore done by
   from-scratch replay, which is bit-identical: the nominal-action branch's
   flow at its stop decision equals the recorded nominal `flow_trajectory` at
   the same index for **every** sampled decision (`max_replay_deviation = 0.0`
   in the dataset).

### Why the target changed (history)

The pilot label was the fleet-aggregated FixedTh(20,max) discounted
continuation cost (Setting-8 flow-time reward summed over all 40 AGVs). It was
noise-dominated: the ~100-decision label window spans ~1600 sim-seconds shared
across 39 non-focal AGVs, so the decision's own consequence is a tiny fraction
of the label's variance. The attribution diagnostics (k-NN oracle R^2 -0.93,
flat learning curve, synthetic sanity pass) showed the pilot null was
label-limited, not data-limited. The target was changed to the focal-AMR local
downtime above. The pilot's null and its attribution are preserved in git
history (`b34cb19`, `6ebef3e`).

## Dataset

- Phase A: one nominal episode (interrupt mode on) records all 37,134
  `charging_check` decisions: 16-feature context, entity tensors, action mask,
  actual action, and a per-decision `flow_trajectory` for branch validation.
- Phase B: 200 decisions **stratified-sampled** by legal-action count
  (`lc1: 10, lc23: 50, lc45: 80, lc6: 60`) to balance the battery-low charging
  regime against the common battery-high regime; one branch per legal action →
  **869 labeled actions**. Legal counts: {1: 10, 2: 24, 3: 26, 4: 27, 5: 53,
  6: 60}; battery range 19.9–99.6%.
- Sampled steps span 42–36971 (early, mid, and late episode).
- Charge-action downtime: min 47 s, median 1000 s, mean 1174 s, p90 2496 s,
  max 5675 s. The work action's downtime is 0 where legal; where work is
  illegal (depleted AMR, battery below ~20) the mask leaves it NaN.
- Down-time is **monotone non-decreasing in charge target** on all 60
  decisions where every charge target is legal (median spread 1354 s) —
  the label carries the expected charge-amount signal.
- Output `wepa_pt3_labeled.npz`: `contexts (200,16)`, `agv_feats (200,40,9)`,
  `cs_feats (200,3,5)`, `masks (200,6)`, `down_times (200,6)` (NaN at illegal
  actions), `branch_flows`, `branch_n_steps` (-1 at illegal actions), `times`,
  `focal_ids`, `actual_actions`, `batteries`, `nominal_flow_time_area`,
  `nominal_avg_st`, `n_orders`, `thresholds`, `partition`, `seed`,
  `max_replay_deviation`.

## Features

- **Context C**: the verbatim 16-feature RL list from
  `experiments/rl/config/config.yaml`, read via
  `FeatureConverterCharging.modify_state` (reused, not re-implemented).
- **Entity block** (`entity_features.py`): per-AGV (40 x 9) — battery,
  free/busy/charging/depleted one-hot, dist to nearest CS (mirrors
  `f_get_dist_to_cs`), utilization and orders since last charge (fleet-max
  normalized), `is_focal` flag; per-CS (3 x 5) — position, queue length
  (mirrors `f_get_queue_len_cs*`, normalized by `n_agvs/2`), occupied flag,
  occupant battery (mirrors `f_get_battery_cs*`). New features are a
  deliberate representation extension; the overlapping sub-features mirror
  the existing converter definitions for consistency.

## Models and training protocol

Three encoders share one MLP head (128-wide, identical structure):

| Model | Input |
|-------|-------|
| handcrafted | C only |
| flattened-entities | C + AGV/CS features flattened in fixed id order (375 dims) |
| deepsets-entities | C + per-AGV and per-CS shared-MLP sum-pooled blocks |

- Targets: per-decision min-max normalized down-times -> [0, 1]; loss = masked
  MSE over legal actions. Metrics: masked MSE/RMSE/R^2 and predicted-vs-actual
  Pearson correlation over all legal actions and over legal charge actions
  only (actions 1-5; the charge-only subset isolates the informative
  prediction, since among charge targets downtime is monotone in amount).
  Optimal-action accuracy is deliberately not reported: for downtime the
  argmin is always the work action, making it degenerate.
- Chronological split by decision index 70/15/15 (train/val/test; 30 test
  decisions), identical split/batch order for all models and seeds (fixed
  generator), Adam lr 1e-3, early stopping on val MSE (patience 20),
  seeds {0, 1, 2}.

## Results (test set, 30 decisions, 869 labeled actions)

Mean across the 3 seeds (seed ranges in parentheses):

| model | all MSE | all R^2 | all corr | charge MSE | charge R^2 | charge corr |
|-------|---------|---------|----------|------------|------------|-------------|
| handcrafted | 0.018 (0.016-0.020) | 0.879 (0.865-0.894) | 0.946 | 0.024 (0.021-0.027) | 0.649 (0.61-0.69) | 0.838 |
| flattened | 0.025 (0.021-0.028) | 0.835 (0.811-0.861) | 0.928 | 0.033 (0.028-0.038) | 0.522 (0.45-0.60) | 0.777 |
| deepsets | 0.032 (0.028-0.035) | 0.788 (0.767-0.814) | 0.910 | 0.043 (0.037-0.047) | 0.386 (0.32-0.47) | 0.712 |

Reference: constant-mean baseline test MSE 0.171 (R^2 0).

**Reading:** local downtime is strongly predictable from the decision features
— all models reach all-actions R^2 0.77-0.89 and charge-only R^2 0.32-0.69,
far above the pilot's continuation-cost label (R^2 ~0.16-0.18). The order is
**handcrafted >= flattened > deepsets** on every metric: the fixed handcrafted
feature set already carries most of the predictive signal, and the learned
permutation-invariant entity encoding does not add to it (it slightly hurts,
most on charge-only prediction). The probe's architectural question — does
Deep Sets beat flattened — is answered **no** at this scale.

## Attribution diagnostics (why the signal is not an artifact)

Three training-side checks on the 200-decision labels (diagnostic script was
transient, not committed):

1. **k-NN oracle** — for each test decision, the nearest same-mask training
   decision in z-scored 16-feature context space predicts its normalized
   down-time vector: masked R^2 0.723 over all legal actions (charge-only
   0.192), covering all 30 test decisions. A nonparametric oracle extracts the
   same signal, so the result does not depend on model capacity or
   representation choice.
2. **Learning curve** — Deep Sets and flattened retrained on 30/50/70/100
   train decisions (same val/test). Deep Sets all-actions R^2 stays flat at
   0.79-0.85 with train MSE ~0.003 from 30 train decisions onward. The signal
   saturates early; the result is not an underpowered-dataset artifact.
3. **Synthetic sanity** — the same pipeline trained on a known monotone
   feature->cost function (cost = |focal battery - charge target|): Deep Sets
   test R^2 0.93/0.92 (all/charge), handcrafted 0.89/0.92. Capacity and
   training are adequate.

The pilot's diagnostics are inverted on the new label: k-NN R^2 -0.93 →
+0.72, flat learning curve at R^2 ~0 → flat at R^2 ~0.8, synthetic sanity
unchanged. This pins the pilot null on the label, not the pipeline.

## Interpretation and limitations

- **Positive result, representation ordering.** The handcrafted 16-feature
  context predicts focal-AMR charging downtime well (all R^2 0.88, charge
  0.65); entity-structured features and Deep Sets do not improve on it. The
  practical answer to the probe's question is: **keep the handcrafted
  features; the entity/Deep Sets extension is not warranted for this label.**
- **Regime caveat.** All labels are under `interrupt_charging_mode=True`,
  which is not the canonical WEPA RL configuration. The conclusion transfers
  to canonical-configuration downtime only to the extent the two regimes'
  downtime distributions agree; that was not tested.
- **Target semantics.** Down-time is measured at decision boundaries and stops
  at the focal AMR's return to service. It excludes fleet-level effects by
  construction; monotonicity in charge target (60/60 fully-legal decisions)
  confirms it reflects the decision's own consequence.
- Conclusions are scoped to WEPAStacks pt=3, seed 56513, the
  `fixed_threshold_20_to_max` continuation policy, and the interrupt regime.
  They do not transfer to CrossStacks, other partitions, other policies, or RL
  performance.

## Policy diagnostic: the immediate cost of FixedTh(20,max) charging choices

`experiments/rl/representation_probe/diagnose_policy.py` trains the handcrafted
predictor (seed 0) on the 200 labels and predicts normalized downtime for all
37,134 recorded decisions. The fixed policy charges **823 times, always to the
top WEPA target 80%**, at battery 17.4-20.0; work is illegal at every one of
these decisions (the AMR must charge), so the comparison is the chosen target
vs the cheaper legal charge targets (40/50/60/70).

On those 823 decisions, the normalized gap is **1.0 by construction**: the
labels are min-max normalized over the *legal* actions only
(`normalize_costs`, `train_probe.py:59`); at a must-charge decision the legal
set is exactly the charge targets 40-80 (work is illegal at battery <= 20,
`interface.py:743`), and downtime is monotone non-decreasing in charge target
(verified on the labels), so charge-to-40 is always the best legal action
(normalized 0) and charge-to-80 always the worst (normalized 1). Hence:

- **"Charge-to-40 is the predicted best" (0% agreement) is trivially true and
  not a learned insight** — a shorter charge is always a shorter immediate
  downtime, so any monotone model ranks charge-to-40 first. The diagnostic's
  number (model prefers 40 in 815/823) is consistent with the labels but adds
  no information.
- **The reported gap (mean 0.37, median 0.40, p90 0.58) and the regime
  gradient (CS queue 0.505 -> 0.195; free-CS 0.214 -> 0.486) are the model's
  extrapolations, not measured costs.** The predictor has exactly **1 training
  label at battery <= 20** (the must-charge regime), so its charge-shape there
  is extrapolated from higher-battery decisions where work (downtime 0) was the
  legal minimum — and at that one overlap decision it predicts ~0.47 against a
  true normalized gap of 1.0 (MAE 0.533). The 0.37-0.40 numbers are therefore
  a biased-low extrapolation and must not be read as "the policy pays ~40% of
  the option spread". Likewise the regime buckets are in-sample model behavior,
  not a separately validated effect.

What **is** label-verified, on the 61 labeled decisions with all charge targets
legal (battery 19.9-99.6, same interrupt regime):

- The 80-vs-40 penalty in **absolute seconds** is **median 908 s** when the
  charge completes and **median 234 s** when it is interrupted. The 234-s
  figure is the charge time for the ~10 battery units between 40 and the
  interrupt threshold; the 908-s figure is the charge time for the full
  40 units between 40 and 80.
- The interrupt truncation is real: in 36/61 of those decisions, targets
  50/60/70/80 all produce **identical** downtime, because with
  `interrupt_charging_mode=True` a charging AMR whose battery reached 50 is
  released back to work (`core.py:423`); the released AMR's battery is mapped
  to its actual charging start time (`check_battery_charge`,
  `core_events.py:1028`), which is what makes the four branches coincide.
  Charge-to-40 (target < 50) is never interrupted and always completes.
- Travel and queue wait are identical across the charge-target branches of a
  decision (same AMR, station, queue position), so they cancel in the
  80-vs-40 difference; only pure charging time differs.

Caveats that remain:

- **Immediate-downtime only (upper bound, not a verdict).** The label counts
  the focal AMR's immediate out-of-service time; a charge to 40 leaves ~20
  percentage-points of headroom instead of 60, so the AMR recharges several
  times sooner, incurring that downtime again. The absolute-second penalties
  above therefore do not say that charging to 80 is wrong — only what a single
  charge costs immediately versus a shorter one.
- **Truncation is fleet-dependent and unquantified at the 823 must-charge
  decisions.** Whether the focal AMR is the one released at battery >= 50
  depends on the whole fleet's charging state, and the must-charge regime has
  no label coverage to measure the 908-s vs 234-s split there. Extrapolating
  the label-verified split to the 823 decisions is a hypothesis, not evidence.

## Files

- `experiments/rl/representation_probe/entity_features.py` — entity extractor
- `experiments/rl/representation_probe/record_decisions.py` — Phase A recorder
  (`interrupt_charging_mode=True`, `flow_trajectory` per decision)
- `experiments/rl/representation_probe/label_branches.py` — Phase B labels
  (truncated downtime branches, per-nominal-branch trajectory validation)
- `experiments/rl/representation_probe/models.py` — three encoders + shared head
- `experiments/rl/representation_probe/train_probe.py` — training/eval/CLI
- `experiments/rl/representation_probe/diagnose_policy.py` — policy downtime
  diagnostic (`experiments/outputs/representation_probe/
  policy_downtime_diagnostic.json`)
- `tests/test_representation_probe.py` — focused tests (8 pass)
- `experiments/outputs/representation_probe/{wepa_pt3_decisions.npz,
  wepa_pt3_labeled.npz}` — gitignored data

Reproduction:

    uv run pytest tests/test_representation_probe.py -v
    uv run python experiments/rl/representation_probe/record_decisions.py --partition 3 --out-dir experiments/outputs/representation_probe
    uv run python experiments/rl/representation_probe/label_branches.py --partition 3 --n-decisions 200 --workers 8
    uv run python experiments/rl/representation_probe/train_probe.py --labeled experiments/outputs/representation_probe/wepa_pt3_labeled.npz --out-dir experiments/outputs/representation_probe
    uv run python experiments/rl/representation_probe/diagnose_policy.py

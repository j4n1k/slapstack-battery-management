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

On those 823 decisions (normalized units = fraction of the decision's
legal-action spread):

- **Agreement with the model's predicted-best action: 0%** — the model ranks
  charge-to-40 as best in 815/823 and charge-to-50 in 8/823; it never prefers
  charge-to-80. Immediate-downtime gap of the chosen 80 vs the cheapest legal
  charge: **mean 0.37, median 0.40, p90 0.58**.
- **The gap is concentrated where charging capacity is ample.** By CS queue
  length: low 0.505 / mid 0.410 / high 0.195. By free-CS availability: low
  0.214 / mid 0.408 / high 0.486. (Utilization and n-working-AGV buckets show
  no monotone pattern.)
- **Mechanism (corrected): the queue wait is common to both choices and
  cancels; the load dependence comes from the interrupt threshold, plus the
  normalization.** Travel and queue wait are identical for every charge target
  from the same decision (same AMR, same station, same queue position), so they
  cancel in the 80-vs-40 difference. What differs is pure charging time, and
  the interrupt regime truncates it: with `interrupt_charging_mode=True`, a
  charging AMR is sent back to work as soon as orders are queued and its
  battery reached 50 (`core.py:423`). Charge-to-40 (battery 20→40) is below
  that threshold and always completes; charge-to-80 completes only when the
  system stays idle, and is cut short at 50 when it is busy. Measured in
  absolute seconds on the 61 labeled fully-legal decisions: the 80-vs-40
  penalty is **median 908 s** when the charge completes and **median 234 s**
  when it is interrupted — and in the 36 interrupted decisions, targets 50/60/
  70/80 are all indistinguishable (identical downtime), confirming the
  truncation. So "busy" does not make charge-to-80 cheap via the wait; it
  makes it *effectively charge-to-50* (10 battery-units more than 40, ~235 s).
  The normalized gap additionally shrinks with load because it divides by the
  total downtime including the wait. Practical consequence: the busy-time
  choice is really 40 vs 50 (80 is capped at 50 anyway); the idle-time choice
  of 80 vs 40 is ~908 s of extra charging for +40 battery units.
- **Caveat: the gap is an upper bound, not a verdict.** The downtime label
  counts only the focal AMR's IMMEDIATE out-of-service time; a charge to 40
  leaves ~20 percentage-points of battery headroom instead of 60, so the AMR
  recharges several times sooner, incurring that downtime again. The regime
  pattern is nevertheless a concrete mechanism for target-choice costs, and it
  suggests charging high when capacity is scarce (the extra energy is almost
  free there) and low when capacity is ample — the opposite of a naive
  "always top up".
- **Validation caveat:** the stratified sample contains only 1 must-charge
  decision, so direct labeled-overlap validation of the gap is underpowered.
  The gap relies on the model's charge-shape prediction (held-out charge-only
  R^2 0.69); the regime dependence comes from the same model, so it is an
  in-sample mechanism, not a separately validated effect.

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

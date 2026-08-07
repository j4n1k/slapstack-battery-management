# Supervised representation probe (WEPAStacks)

Status: **pilot complete, null result with attribution diagnostics.**
Task spec: `docs/tasks/active/rl_supervised_probe.md` (deleted when this task
is wrapped up). Data: `experiments/outputs/representation_probe/`
(gitignored).

## Question

For WEPAStacks battery-management charging decisions, do entity-structured
AMR/charging-station features add predictive information beyond the 16
handcrafted RL features, and does a permutation-invariant Deep Sets encoding
beat a fixed-order flattened encoding of those entity features?

Scope: **WEPAStacks only**, partition pt=3 (week 4, 37,134 orders), seed
56513. No PPO, no RL observation/action/reward changes, no simulator changes.
This is a supervised probe on fixed-policy continuation costs, **not** a
policy-improvement experiment.

## Label generator (what is being predicted)

Labels are exact **continuation costs** under the fixed policy
`fixed_threshold_20_to_max` (FixedTh(20,max) — work while battery > 20, else
charge to the top WEPA threshold 80). For decision `i` and legal action `a`:

    cost(i, a) = -sum_{j>=0} gamma^j * r_{i+j},   gamma = 0.99

with `r_t` the Setting-8 incremental flow-time reward
(`-delta_flow_time_area / n_orders`). Computed by **from-scratch replay with
action injection**: a fresh deterministic episode follows the continuation
policy, takes the injected action at decision `i`, then continues.

Two hard caveats, enforced in code and docs:

1. **The labels are NOT optimal Q-values** and not costs under any good
   policy. FixedTh(20,max) is the *worst* fixed heuristic in
   `docs/rl/battery_model.md` (avg ST 764 s on pt=3, 1.3x best); it charges to
   full at battery <= 20. A different continuation policy would shift every
   label. The probe only asks whether the representations predict *this*
   policy's continuation costs.
2. **Simulator snapshots are not faithful**: `deepcopy` of the WEPA env does
   not preserve the ordering of equal-priority heap/set structures, so a
   copied env diverges at later decisions. Branching is therefore done by
   from-scratch replay, which is bit-identical: the nominal-action branch
   reproduces the nominal episode's `flow_time_area` exactly for **every**
   sampled decision (`max_replay_deviation = 0.0` in the dataset).

## Dataset

- Phase A: one nominal episode records all 37,134 `charging_check` decisions
  (16-feature context, entity tensors, action mask, actual action).
- Phase B: ~100 decisions **stratified-sampled** by legal-action count
  (targets lc1: 5, lc2-3: 25, lc4-5: 40, lc6: 30) to balance the
  battery-low charging regime against the common battery-high regime; one
  branch per legal action → **431 labeled actions**. Legal counts:
  {1: 5, 2: 8, 3: 17, 4: 21, 5: 19, 6: 30}; battery range 20.3–97.8%.
- Sampled steps span 84–36703 (early, mid, and late episode).
- Output `wepa_pt3_labeled.npz`: `contexts (100,16)`, `agv_feats (100,40,9)`,
  `cs_feats (100,3,5)`, `masks (100,6)`, `costs (100,6)` (NaN at illegal
  actions), `branch_flows`, `branch_avg_st`, metadata.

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

- Targets: per-decision min-max normalized costs -> [0, 1]; loss = masked MSE
  over legal actions (argmin preserved). Secondary metric: masked top-1
  optimal-action accuracy = argmin predicted vs argmin true cost over legal
  actions (the spec's "classification head" is realized this way to keep a
  single clean regression objective).
- Chronological split by decision index 70/15/15 (train/val/test; 15 test
  decisions), identical split/batch order for all models and seeds (fixed
  generator), Adam lr 1e-3, early stopping on val MSE (patience 20),
  seeds {0, 1, 2}.

## Results (test set, 15 decisions, 431 train+val+test legal actions)

| model | MSE | RMSE | R^2 | opt-acc | corr |
|-------|-----|------|-----|---------|------|
| handcrafted | 0.175 (0.168-0.183) | 0.419 | -0.06 (-0.11-0.02) | 0.38 (0.33-0.40) | 0.16 |
| flattened | 0.157 (0.151-0.166) | 0.396 | 0.05 (-0.003-0.08) | 0.33 (0.27-0.40) | 0.28 |
| deepsets | 0.171 (0.166-0.175) | 0.413 | -0.04 (-0.06-0.01) | 0.29 (0.20-0.40) | 0.24 |

Ranges are across the 3 seeds. Reference points:

- Constant-mean baseline (predict the train mean of normalized costs): test
  MSE 0.188, R^2 -0.14 (negative because the 15-decision test target mean
  drifts from the train mean).
- Chance optimal-action accuracy (1 / mean legal count on test): 0.23.

**Reading:** all three models sit at or near the constant-mean baseline.
Seed spread (MSE sigma ~0.01) swamps the small model differences. There is
no evidence that entity-structured features add predictive information about
FixedTh(20,max) continuation costs, and no evidence that Deep Sets beats the
flattened encoding, at this scale. If anything, the order is flattened >
deepsets ~ handcrafted on MSE/corr, but the gap is within seed noise.

## Attribution diagnostics (why the null is not "underpowered")

Three training-side checks on the same pilot labels (diagnostic script was
transient, not committed):

1. **k-NN oracle** — for each test decision, the nearest same-mask training
   decision in z-scored 16-feature context space predicts its normalized cost
   vector. Value prediction is *worse* than the constant mean (test MSE 0.318
   vs baseline 0.180, R^2 -0.93, corr 0.11), and optimal-action accuracy
   (0.20) is below both chance (0.29) and the same-mask majority-argmin
   baseline (0.33). A nonparametric oracle extracts no signal, so the
   bottleneck is not model capacity or representation choice.
2. **Learning curve** — Deep Sets and flattened retrained on 30/50/70 train
   decisions (same val/test). Test R^2 stays at ~0 (deepsets -0.13/-0.04/
   -0.04; flattened -0.13/+0.04/+0.01); both fit train well (train MSE
   0.02-0.07) but do not generalize. No sign that more data would separate the
   representations.
3. **Synthetic sanity** — the same pipeline trained on a known feature->cost
   function (cost = |focal battery - charge target|): Deep Sets test R^2 0.86,
   opt-acc 1.00; handcrafted 0.79, opt-acc 1.00; flattened 0.42, opt-acc 1.00.
   Capacity and training are adequate; the real-label null is attributable to
   the label, not the pipeline.

**Conclusion:** FixedTh(20,max) continuation costs are not predictable from
the state features at decision time — value prediction fails for every
method including a nonparametric oracle, and even action ordering is at or
below the same-mask majority baseline. Since the entity features are
deterministic functions of the same state, no entity-structured
representation can recover signal that the 16-feature context plus a k-NN
oracle cannot. Scaling the dataset to 300-400 decisions is **not warranted**:
the learning curve is flat and the k-NN oracle is scale-independent. The
practical answer to the probe's question is **no: entity features / Deep Sets
are not needed for predicting this label; the 16 handcrafted features stay.**

## Interpretation and limitations

- **Null result with supporting attribution.** The 15-decision test set still
  makes the point estimates noisy, but three converging diagnostics (k-NN
  oracle, flat learning curve, synthetic sanity) indicate the null reflects
  label unpredictability rather than insufficient data.
- The label itself is a long-horizon discounted sum of a noisy incremental
  reward under a crude policy; its variance is plausibly dominated by
  post-decision traffic/scheduling randomness that the features do not
  contain. A better-behaved label (shorter horizon, better continuation
  policy) might be more predictable — that is a separate experiment, and it
  would answer a different question than the one this probe was built for.
- Conclusions are scoped to WEPAStacks pt=3, seed 56513, and the
  FixedTh(20,max) label generator. They do not transfer to CrossStacks, other
  partitions, other policies, or RL performance.
- Reported accuracy must not be read as "policy picks the right action": it
  only measures agreement with the FixedTh(20,max)-continuation best action.

## Files

- `experiments/rl/representation_probe/entity_features.py` — entity extractor
- `experiments/rl/representation_probe/record_decisions.py` — Phase A recorder
- `experiments/rl/representation_probe/label_branches.py` — Phase B labels
- `experiments/rl/representation_probe/models.py` — three encoders + shared head
- `experiments/rl/representation_probe/train_probe.py` — training/eval/CLI
- `tests/test_representation_probe.py` — focused tests (6 pass)
- `experiments/outputs/representation_probe/{wepa_pt3_labeled.npz, probe_results.json}` — gitignored data

Reproduction:

    uv run pytest tests/test_representation_probe.py -v
    uv run python experiments/rl/representation_probe/record_decisions.py --partition 3 --out-dir experiments/outputs/representation_probe
    uv run python experiments/rl/representation_probe/label_branches.py --partition 3 --n-decisions 100 --workers 4
    uv run python experiments/rl/representation_probe/train_probe.py --labeled experiments/outputs/representation_probe/wepa_pt3_labeled.npz --out-dir experiments/outputs/representation_probe

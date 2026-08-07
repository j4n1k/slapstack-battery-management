# Task: Supervised representation probe for charging decisions

## Goal

Build and run a supervised-learning probe that answers two questions for the
WEPAStacks battery-management use case, without running PPO and without
changing the production RL pipeline:

1. **Information content**: do entity-structured AMR/charging-station
   features (per-AGV battery, occupancy, position, workload; per-CS queue and
   occupancy) add predictive information about charging-decision outcomes
   beyond the handcrafted aggregate features already used in RL training
   (`experiments/rl/config/config.yaml` `experiment.feature_list`)?
2. **Architecture**: for the same information, does a permutation-invariant
   Deep Sets encoding of the AMR/CS sets outperform a fixed-order flattened
   encoding of the same entity features?

Scope: **WEPAStacks only** (`wepastacks_bm`), representative partition
`pt=3` (week 4, the largest full week, 37,134 orders) — the canonical heavy
week used throughout `docs/rl/battery_model.md`.  Other warehouses and
partitions are future work and must stay separate.

## Non-goals

- No PPO training, no MaskablePPO, no modification of `trainer.py`, the RL
  observation space, the action space, or the flow-time reward
  (`docs/rl/flow_time_reward.md` Setting 8).
- No attention, transformer, graph-network, or recurrent encoders.
- No change to `FeatureConverterCharging`, the charging policies, or any
  production simulator/control code.
- No claim that the predicted action costs are optimal Q-values.  They are
  **continuation costs under a fixed continuation policy** and must always be
  described that way.
- No dict observations / env observation changes.  The entity features are
  extracted out-of-band for supervised training only.

## Continuation policy and label semantics

Labels are exact continuation costs under the fixed policy
`fixed_threshold_20_to_max` (work when battery > 20, otherwise charge to the
highest threshold) — the "FixedTh(20,max)" policy from
`docs/rl/battery_model.md` (avg ST 764 s on pt=3, 1.3× best).  This policy
and partition define the label generator; the probe only predicts.

**Note on label quality (accepted limitation):** FixedTh(20,max) is a crude
heuristic — it charges the focal AGV to *full* (80%, the top WEPA threshold)
whenever battery drops to 20%, and is the **worst** of the fixed policies in
`docs/rl/battery_model.md`.  The labels are therefore exact continuation
costs under this specific, suboptimal policy — NOT optimal Q-values and not
costs under any better policy.  A different continuation policy would shift
every label.  They remain the right regression target for the representation
question asked here (does entity-structured information predict the fixed
policy's continuation costs), but they must never be interpreted as
"best-action costs".  This is stated in `label_branches.py` and will be
repeated in `docs/rl/representation_probe.md`.

For a `charging_check` decision `i` and a legal action `a`, the label is

    cost(i, a) = -sum_{k>=0} gamma^k * r_{t_{i+a k}}

where `r_t = -delta_flow_time_area_t / n_orders_episode` (the Setting 8
incremental reward) accumulated along the trajectory that starts by taking
`a` at decision `i` and then follows the continuation policy.  `gamma = 0.99`.
Labels are exact: they are measured by replaying the simulator from reset
with the action injected at decision `i`, not estimated by bootstrapping.

Legal actions are those for which the action mask is valid at the decision
(`(thresholds == 0) | (thresholds > battery)` per `output_converters.py`;
action 0 "work" is always legal, a charge target is legal iff it exceeds the
current battery).  WEPA thresholds are `[0, 40, 50, 60, 70, 80]`; observed
legal-action counts on pt=3 range 1–6.  Models receive the mask and predict
one cost per action index.

## Design review (already performed, summarized here)

Empirical grounding on wepastacks_bm pt=3 (seed 56513, `FixedTh(20,max)`):

- 37,134 `charging_check` decisions per episode; 560 charge actions taken;
  legal-action-count distribution {1: 840, 2: 5966, 3: 6099, 4: 6050,
  5: 6444, 6: 11735}.  Decisions are far from binary — up to 6 counterfactual
  costs per decision.
- Full-episode wall time ~68 s (more under load).  Labels are computed by
  **from-scratch replay with action injection**: a fresh deterministic episode
  follows `FixedTh(20,max)` up to the sampled decision, takes the injected
  action, then continues under the policy.  The nominal-action branch is
  bit-identical to the nominal episode (`flow_time_area` reproduced exactly at
  every sampled decision; asserted per decision).  Deep-copying the env at the
  decision point was tried and abandoned: `deepcopy` does not preserve the
  ordering of equal-priority heap/set structures the event-driven simulator
  processes, so a copied WEPA env diverges from the original at later
  decisions even for a single copy.
- The handcrafted feature list used in RL training (`config.yaml`) contains
  only global aggregates (avg/std fleet battery, counts) plus one current-AGV
  feature and one mean-CS-queue feature.  Per-AGV battery distribution,
  per-AGV positions/occupancy, and per-CS queue/occupancy are **not** present.
- The entity-structured representation is therefore a genuine information
  extension, and Deep Sets is permutation-invariant by construction (a
  requirement here because AGV/CS identity should not matter for the
  decision, and because WEPA fleet size 40 > crossstacks 7).

## Representations compared

All models share a common **context block** C = the 16-feature RL list from
`config.yaml` (kept verbatim), so differences are attributable to the entity
block only.  Three ablations:

| Model | Input |
|-------|-------|
| handcrafted | context block C only, MLP head |
| flattened-entities | C + per-AGV (40 x D_agv) and per-CS (3 x D_cs) features in fixed AGV/CS order, flattened, MLP head |
| deepsets-entities | C + per-AGV and per-CS features through a shared MLP, sum-pooled over each set, MLP head |

Entity feature definitions (documented in the design review) cover battery,
workload status, distance to nearest CS, orders/utilization since last
charge, CS queue length, CS occupancy, and CS occupant battery, plus an
`is_focal` flag on the AGV the decision concerns.  All features are computed
deterministically from the simulator state at the decision point; no RL
observation is modified.  Deep Sets is permutation-invariant by construction;
AGV/CS identity should not matter for the decision, and WEPA fleet size 40
exceeds the CrossStacks 7, so a fixed-order encoding is a real candidate but
must generalize to fleet-size changes while Deep Sets does not need rework.

## Dataset

- One nominal episode on wepastacks_bm pt=3 (seed 56513) records every
  `charging_check` decision: handcrafted vector, entity feature tensors,
  action mask, actual action.
- Decisions are **stratified-sampled** (~100) to balance battery-low
  (legal-count 6, charging-relevant) and battery-high (legal-count 2–3)
  decisions, so the probe sees both regimes.  Charging is rare in the
  nominal trace (1.5%), so oversampling the low-battery regime is required.
- For each sampled decision, one branch run per legal action computes the
  exact continuation cost.  ~420 branches x ~70 s of CPU time; the parallel
  run uses a small worker pool (4 workers at `nice -n 10` while other long
  runs hold the machine, ~2.5 h wall clock).
- Output: one NPZ of per-decision features + per-action costs + mask, stored
  under `experiments/outputs/` (gitignored).

## Train/eval protocol

- Split by decision index (chronological, since decisions are i.i.d.-ish
  samples of the same policy; ~70/15/15 train/val/test).
- Regression head: MSE on normalized costs (normalized per-decision or
  per-action-cost distribution — see design review).  Classification head:
  masked softmax top-1 optimal-action accuracy (reported, secondary).
- All three models share the same MLP head capacity and training protocol
  (Adam, fixed LR, early stopping on val MSE); only the input encoder
  differs.  Same seeds, same split, identical batch order.  Three seeds.
- Report: test MSE / RMSE, R^2, top-1 optimal-action accuracy, and the
  predicted-vs-actual cost correlation; compare handcrafted vs entity models
  and deepsets vs flattened on identical data.

## Deliverables

1. `docs/tasks/active/rl_supervised_probe.md` (this task spec).
2. Design review with the entity-feature definitions, the handcrafted-vs-entity
   information gap, and the label mechanism — appended to this document or a
   sibling `docs/rl/representation_probe.md`.
3. `experiments/rl/representation_probe/` package: environment factory,
   entity feature extractor, decision recorder, parallel label generator,
   models, training/eval script, CLI entry point.
4. Focused tests under `tests/test_representation_probe.py`:
   - replay determinism (two runs of the same branch produce identical flow);
   - from-scratch injection branch reproduces nominal flow exactly;
   - Deep Sets / flattened encoders are permutation-invariant / sensitive
     respectively;
   - action-mask semantics at decision time.
5. Pilot dataset + training/eval results, documented in
   `docs/rl/representation_probe.md`.

## Validation and evidence

- `uv run pytest tests/test_representation_probe.py -v` passes.
- A 2-3-decision slice of label generation runs single-process and is checked
  for exact nominal-flow reproduction and determinism before the parallel run.
- Pilot dataset generation completes on wepastacks_bm pt=3.
- Three models trained on the identical split; results reported per model with
  train/val/test metrics and uncertainty (3 seeds).

## Execution budget

Single session for design + implementation + slice validation + pilot dataset
generation + pilot training/report.  Full parallel label generation runs
under multiprocessing within this session.

## Completion criteria

1. No production simulator/RL/control code modified.
2. Continuation-cost semantics documented and enforced (never called optimal).
3. Slice-validated, deterministic, exact branch labels.
4. Pilot dataset on wepastacks_bm pt=3 with documented size and cost.
5. Pilot dataset on wepastacks_bm pt=3 with documented size and cost.
6. Findings reported in `docs/rl/representation_probe.md` with the
   handcrafted-vs-entity and deepsets-vs-flattened conclusions clearly stated
   and scoped to WEPAStacks.

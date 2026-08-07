# Task: Supervised representation probe for charging decisions

Status: **complete** (200-decision local-downtime dataset labeled; findings
documented in `docs/rl/representation_probe.md`).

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
- No claim that the predicted down-times are optimal Q-values or best-action
  costs.  They are the fixed policy's focal-AMR out-of-service time in the
  interrupt-charging regime and must always be described that way.
- No dict observations / env observation changes.  The entity features are
  extracted out-of-band for supervised training only.

## Label semantics (local downtime, interrupt-charging regime)

The label is the focal AMR's **local downtime** under the
**interrupt-charging regime** (`interrupt_charging_mode=True`: a charging AGV
is sent back to work once queued orders are waiting and its battery reached
the interrupt threshold >= 50). This is **not** the canonical RL config
(`interrupt_charging_mode=False`); the variant is accepted for this probe and
stated in `label_branches.py` and `docs/rl/representation_probe.md`. The
regime was changed because the pilot's fleet-aggregated FixedTh(20,max)
continuation cost was noise-dominated (attribution: k-NN oracle R^2 -0.93, flat
learning curve, synthetic sanity pass); the null was label-limited, not
data-limited.

For a `charging_check` decision `i` and a legal action `a`:

    down_time(i, a) = sim-time the focal AMR is out of service after
    taking action a at decision i; 0 for the work action (never leaves
    service); for a charge, until the AMR is back in service (interrupted
    back to work, or a charge completed to target — no censoring).

Measured at decision boundaries, not event granularity. Labels are exact: they
are measured by replaying the simulator from reset with the action injected at
decision `i` under the fixed continuation policy
`fixed_threshold_20_to_max` (`diagnose_tradeoff.py`), stopping when the focal
AMR is back in service. Exactness is enforced per nominal-action branch: the
branch's flow at its stop decision must equal the recorded nominal
`flow_trajectory` at that index (`max_replay_deviation == 0` in the dataset).

Legal actions are those for which the action mask is valid at the decision
(`(thresholds == 0) | (thresholds > battery)` per `output_converters.py`;
action 0 "work" is always legal except for a depleted AMR, a charge target is
legal iff it exceeds the current battery). WEPA thresholds are
`[0, 40, 50, 60, 70, 80]`; observed legal-action counts on pt=3 range 1-6.
Models receive the mask and predict one downtime per action index.

## Design review (already performed, summarized here)

Empirical grounding on wepastacks_bm pt=3 (seed 56513, interrupt mode on,
`FixedTh(20,max)` continuation):

- 37,134 `charging_check` decisions per episode; 823 charge actions taken
  (2.2%); legal-action-count distribution {1: 840, 2: 2752, 3: 3249, 4: 3708,
  5: 9279, 6: 17306}.  Decisions are far from binary — up to 6 counterfactual
  down-times per decision.  Nominal episode in the interrupt regime: flow
  22,201,285.8, avg service time 597.9 s (canonical config: 28.4 M / 763.6 s).
- Full-episode wall time ~67 s (more under load).  Labels are computed by
  **from-scratch replay with action injection**: a fresh deterministic episode
  follows `FixedTh(20,max)` up to the sampled decision, takes the injected
  action, then stops when the focal AMR is back in service.  The nominal-action
  branch's flow at its stop decision is bit-identical to the recorded nominal
  `flow_trajectory` at that index (asserted per decision;
  `max_replay_deviation == 0`).  Deep-copying the env at the decision point was
  tried and abandoned: `deepcopy` does not preserve the ordering of
  equal-priority heap/set structures the event-driven simulator processes, so a
  copied WEPA env diverges from the original at later decisions even for a
  single copy.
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

- One nominal episode on wepastacks_bm pt=3 (seed 56513, interrupt mode on)
  records every `charging_check` decision: handcrafted vector, entity feature
  tensors, action mask, actual action, and a per-decision `flow_trajectory`
  used to validate every nominal-action branch.
- Decisions are **stratified-sampled** (200) to balance battery-low
  (legal-count 6, charging-relevant) and battery-high (legal-count 2–3)
  decisions, so the probe sees both regimes.  Charging is rare in the
  nominal trace (1.5%), so oversampling the low-battery regime is required.
- For each sampled decision, one branch run per legal action computes the
  exact downtime.  200 decisions → 869 branches; the parallel run used 8
  workers at `nice -n 10` (~2.2 h wall clock while other runs held the
  machine).
- Output: one NPZ of per-decision features + per-action down-times + mask,
  stored under `experiments/outputs/` (gitignored).

## Train/eval protocol

- Split by decision index (chronological, since decisions are i.i.d.-ish
  samples of the same policy; ~70/15/15 train/val/test).
- Regression head: masked MSE on normalized down-times (per-decision min-max
  to [0, 1]).  Reported metrics: masked MSE/RMSE/R^2 and predicted-vs-actual
  correlation over all legal actions and over legal charge actions only
  (actions 1–5).  Optimal-action accuracy is deliberately not reported: for
  downtime the argmin is always the work action, making it degenerate.
- All three models share the same MLP head capacity and training protocol
  (Adam, fixed LR, early stopping on val MSE); only the input encoder
  differs.  Same seeds, same split, identical batch order.  Three seeds.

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
5. 200-decision local-downtime dataset + training/eval results, documented in
   `docs/rl/representation_probe.md`.

## Validation and evidence

- `uv run pytest tests/test_representation_probe.py -v` passes (8 tests).
- A truncated-branch slice of label generation runs single-process and is
  checked for exact nominal-flow reproduction and determinism before the
  parallel run.
- 200-decision dataset generation completes on wepastacks_bm pt=3 with
  `max_replay_deviation == 0`.
- Three models trained on the identical split; results reported per model with
  train/val/test metrics and uncertainty (3 seeds) in
  `docs/rl/representation_probe.md`.

## Execution budget

Design + implementation + slice validation + dataset generation (200 decisions,
~2.2 h, 8 workers at `nice -n 10`) + training/report.  Parallel label
generation runs under multiprocessing within this session.

## Completion criteria

1. No production simulator/RL/control code modified.
2. Local-downtime semantics and the interrupt-charging regime caveat documented
   and enforced (never called optimal or canonical-configuration behavior).
3. Slice-validated, deterministic, exact branch labels.
4. 200-decision dataset on wepastacks_bm pt=3 with documented size and cost.
5. Findings reported in `docs/rl/representation_probe.md` with the
   handcrafted-vs-entity and deepsets-vs-flattened conclusions clearly stated
   and scoped to WEPAStacks.
6. Attribution diagnostics (k-NN oracle, learning curve, synthetic sanity)
   recorded, showing the positive result is not an underpowered-data or
   capacity artifact.

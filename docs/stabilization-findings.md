# Stabilization Findings — `slapstack-battery-management`

Audit of commit `c2c4d7e` plus the large set of **uncommitted staged changes**
present in the working tree (`git status` shows modified simulator core files,
reorganized `experiments/` tree, added `pyproject.toml`, deleted/added configs,
deleted `experiments/best_model/*.zip`). Categories:

- **C** = Confirmed defect (verified by running or by direct code proof).
- **S** = Suspected defect (plausible from code; needs a test to confirm).
- **X** = Configuration inconsistency.
- **M** = Maintainability problem.

Each entry: file/function · evidence · consequence · smallest fix · test needed
before the fix.

---

## Commands attempted and their errors (audit)

Environment: existing uv venv (Python 3.13.11), `PYTHONPATH` set to
`1_environment/slapstack;2_control/slapstack-controls;.`.

| # | Command | Result |
|---|---|---|
| 1 | `python -c "from slapstack import SlapEnv"` | OK |
| 2 | `python -c "from slapstack_controls.charging_policies import FixedChargePolicy"` | OK |
| 3 | `python experiments/rl/trainer.py experiment.setting=train experiment.total_timesteps=1000` | Trains, **WandB connects to network**, then `FileNotFoundError: ...\logs\<id>\BasePPO\..\best_model.zip` at `trainer.py:497` (best model never saved because `eval_freq=200000 > total_timesteps`). |
| 4 | `... experiment.setting=eval experiment.model_path=./best_model/best_model_R1.zip` | `TypeError: MaskableActorCriticPolicy.__init__() got an unexpected keyword argument 'use_sde'` at `trainer.py:501` (sb3-contrib 2.8 incompat); path also points at a missing/deleted model. |
| 5 | `PYTHONPATH=experiments/charging_comparison python -c "import experiment_commons"` | `ModuleNotFoundError: experiment_commons` (module lives in `slap_comparison/`). |
| 6 | Pure `SlapEnv` run on `minislap` (config 4, no RL) | Runs; `strategy_configuration=4`, `action_space=Discrete(5)`; 25 charging decisions; batteries within ~[18.5, 100.0]. |

So the **simulator runs**, but **no documented single command** runs a
deterministic simulation without RL/WandB, and the **trainer cannot complete a
short run nor evaluate** with the installed library versions.

---

## Confirmed defects (C)

### C1 — `SlapEnv.reset()` return convention is inconsistent
- **File/function**: `interface.py:220` `SlapEnv.reset`.
- **Evidence**: With `output_converter` returns `(modify_state(...), {})`
  (gymnasium `(obs, info)`). Without it returns `self.__core.state` (a bare
  `State`, not a tuple). gymnasium `Env.reset` must return `(obs, info)`.
- **Consequence**: Any caller using the no-converter path (e.g. comparison
  scripts, future non-RL runner) gets a `State` instead of `(obs, info)`; breaks
  gymnasium wrappers / vectorized envs.
- **Smallest fix**: Always return `(obs, info)`; when no converter, return
  `(self.__core.state, {})` (or a lightweight obs). Keep both call sites.
- **Test before fix**: Characterization test: `env.reset()` returns a 2-tuple in
  both converter and no-converter modes; `env.step` returns a 5-tuple.

### C2 — Trainer unconditionally loads a best model that may not exist
- **File/function**: `experiments/rl/trainer.py:497`
  (`best_model = model.load(os.path.join(best_model_path, "../best_model"))`).
- **Evidence**: `eval_freq=200000` (config.yaml) but a short run uses
  `total_timesteps=1000`; `MaskableEvalCallback` never saves `best_model.zip`,
  so the load raises `FileNotFoundError`.
- **Consequence**: Any short training run crashes after `model.learn`; "Definition
  of done" item 6 (save/load/evaluate) cannot be demonstrated.
- **Smallest fix**: Only load the best model if it exists; otherwise fall back to
  the just-trained `model` (or skip evaluation with a clear message). Do not
  change eval/paper semantics.
- **Test before fix**: Smoke test: run `trainer` for a tiny number of steps with
  `eval_freq` > steps and assert it exits 0 without network.

### C3 — Evaluation path is broken with sb3-contrib 2.8
- **File/function**: `experiments/rl/trainer.py:501` (`best_model = model.load(model_path)`).
- **Evidence**: `MaskableActorCriticPolicy.__init__()` rejects `use_sde` in
  sb3-contrib 2.8.0. Also `model_path` default points at a deleted
  `best_model_R1.zip` (`experiments/best_model/*` are staged deletions; the
  surviving models are under `experiments/rl/best_model/`).
- **Consequence**: `setting=eval` cannot load and evaluate a model.
- **Smallest fix**: Load via the correct class for the saved algorithm (the
  model was saved as `MaskablePPO`); pin or accommodate sb3-contrib API. Resolve
  `model_path` relative to `BASE_DIR` and point at an existing model. (Needs a
  decision on which saved model is the paper artifact.)
- **Test before fix**: Eval smoke test: load a known model, run 1 eval episode,
  return metrics.

### C4 — Charging comparison scripts cannot import `experiment_commons`
- **File/function**: `experiments/charging_comparison/charging_threshold_cmp_wepastacks_bm.py:12`
  (`from experiment_commons import ...`); same for the two siblings.
- **Evidence**: `experiment_commons.py` was moved to
  `experiments/slap_comparison/`; `import experiment_commons` from
  `charging_comparison/` raises `ModuleNotFoundError` (verified).
- **Consequence**: All three charging comparison scripts (the paper benchmark
  entry points) do not run.
- **Smallest fix**: Change the flat imports to
  `from experiments.slap_comparison.experiment_commons import ...` (matching the
  crossstacks cmp script) and ensure repo root is on the path; do not delete the
  scripts.
- **Test before fix**: Import + 1-step smoke test per script (or a shared
  import test).

### C5 — `f_get_t_next_order` always returns 0
- **File/function**: `slapstack_controls/output_converters.py:754`
  (`FeatureConverterCharging.f_get_t_next_order`).
- **Evidence**: `return state.next_e.time - state.next_e.time` (both operands
  identical) → always 0.
- **Consequence**: If this feature is in `feature_list`, the agent observes a
  constant 0 instead of time-to-next-order. Currently **not** in the active
  `config.yaml` feature_list, so no current run is affected, but it is a latent
  bug for any profile that enables it.
- **Smallest fix**: `return (state.next_e.time - state.time)` (intended delta),
  gated by `state.next_e is not None`.
- **Test before fix**: Unit test asserting the feature returns a non-negative
  delta when `next_e` exists and 0 otherwise.

### C6 — `f_get_next_order_possible` and `f_get_orders_not_served` return `None`
- **File/function**: `output_converters.py:868` (`f_get_next_order_possible`:
  body is just `next_e = state.next_e`, no return → returns `None`);
  `output_converters.py:834` (`f_get_orders_not_served`: `pass` → `None`).
- **Evidence**: If listed in `feature_list`, `np.array([... None ...])` produces
  an `object` array and breaks `observation_space` shape/inference.
- **Consequence**: Any profile enabling these features crashes the env.
  Not in active feature_list → latent.
- **Smallest fix**: Implement to return a number (or remove if unused). Confirm
  intended semantics before implementing — **uncertain what these should be**.
- **Test before fix**: Grep/compile test: every `f_get_*` in any feature_list
  returns a finite float.

### C7 — `FeatureConverter.modify_state` re-initializes the converter every call
- **File/function**: `slapstack_controls/output_converters.py:290` (`FeatureConverter.modify_state`).
- **Evidence**: First line is `self.__init__(self.feature_list)`, which resets
  `fill_level_per_lane`, `sku_counts`, etc. on every state read.
- **Consequence**: Every feature re-computes from scratch (slow) and any
  incremental cache is destroyed. (`FeatureConverterCharging.modify_state` does
  **not** do this, so the trainer path is unaffected, but `FeatureConverter` is
  the documented base RL state converter.)
- **Smallest fix**: Remove the `self.__init__(...)` line; lazy-init caches as
  already designed.
- **Test before fix**: Unit test: two consecutive `modify_state` calls return
  equal arrays and caches persist.

### C8 — `valid_action_mask` uses removed `np.bool8` (numpy 2.x)
- **File/function**: `interface.py:649` (`valid_action_mask`, MultiDiscrete branch).
- **Evidence**: `np.bool8` was removed in numpy 2.0; live venv has numpy 2.4.5.
- **Consequence**: Any `MultiDiscrete` action space (the commented config-9
  combined option) raises `AttributeError`. Latent because the active configs
  use `Discrete`, but it is a live landmine for the combined profile.
- **Smallest fix**: `dtype=bool` (or `np.bool_`).
- **Test before fix**: Unit test: `valid_action_mask()` returns a bool array for
  `Discrete` and (once enabled) `MultiDiscrete`.

### C9 — Charging duration can be negative (threshold below current battery)
- **File/function**: `interface.py:524` (`__transform_a_fixed_storage_fixed_retrieval`,
  `charging` branch) and `interface.py:662` (2-action mask branch).
- **Evidence**: For `charging` mode, `charging_duration =
  (threshold - agv.battery)/charging_rate`. If `threshold <= battery` this is
  ≤ 0. The general Discrete mask (`interface.py:668`) masks `thresholds > battery`,
  but the 2-action branch (`action_space.n == 2 and thresholds[1]==100`,
  `interface.py:662`) sets `mask=[True,True]` and only clears index 0 when
  `battery < 20`. So with `charging_thresholds=[0,100]` (the `combined` task) and
  `battery>20`, action 0 → `threshold=0` → negative duration.
- **Consequence**: A `Charging` event with negative duration; `Charging.__init__`
  sets `end_time = time + charging_duration < time`, violating monotonic event
  time (see candidate S1) and corrupting the heap.
- **Smallest fix**: Clamp `charging_duration = max(0.0, (threshold - battery)/rate)`
  in the transform, and make the 2-action mask mask out thresholds ≤ battery
  (mirror the general branch).
- **Test before fix**: Characterization test: with `thresholds=[0,100]` and a
  high battery, every masked action yields a non-negative duration; event times
  never decrease.

### C10 — `tests/test_bm.py` references undefined `OpportunityChargePolicy`
- **File/function**: `tests/test_bm.py:327,391,392,484,525,558` (uses
  `OpportunityChargePolicy()`); `charging_policies.py` defines `Opportunistic`
  and `CombinedChargingPolicy`, **not** `OpportunityChargePolicy`.
- **Evidence**: `import` test would raise `NameError` at runtime for
  `test_cs_required`, `test_amr_required`, `test_cs_amr_required`,
  `test_opportunity_charging`, etc.
- **Consequence**: Those tests cannot run.
- **Smallest fix**: Rename usages to `Opportunistic(lower, upper)` (the likely
  intended class, which has the queue-aware opportunistic logic) — **but confirm
  intended thresholds first**; do not silently pick values.
- **Test before fix**: Import/collection test: `pytest --collect-only` on
  `test_bm.py` resolves all names.

### C11 — `experiment_commons.py` imports `stable_baselines3` at module top level
- **File/function**: `experiments/slap_comparison/experiment_commons.py:10`
  (`from stable_baselines3 import DQN, TD3, PPO, SAC`), used only by
  `create_output_str`.
- **Evidence**: Importing `ExperimentLogger`/`LoopControl`/`run_episode` pulls
  SB3 + torch even for a pure simulation run.
- **Consequence**: Simulation cannot be run without SB3 installed; contradicts
  the "keep simulation independent of SB3/WandB" goal and bloats the minimal
  runner.
- **Smallest fix**: Move the SB3 import inside `create_output_str` (or make it
  optional); `run_episode` and the loggers have no SB3 dependency.
- **Test before fix**: Import test: `import experiments.slap_comparison.experiment_commons`
  succeeds with SB3 uninstalled (or guarded).

### C12 — `SlapEnv.step` never signals `truncated`
- **File/function**: `interface.py:162` (returns `..., False, {}` as
  `truncated`); `max_episode_steps` is stored (`interface.py:43`) but unused.
- **Evidence**: gymnasium requires `terminated` vs `truncated` distinction; this
  env always returns `truncated=False` and never enforces `max_episode_steps`.
- **Consequence`: Time-limit handling is wrong for SB3 (no bootstrap at
  truncation); episodes only end on `done`.
- **Smallest fix`: Add a step counter and return `truncated=True` when
  `max_episode_steps` is reached (leave `terminated` for true completion). Keep
  existing behavior as default to avoid changing paper semantics until
  characterized.
- **Test before fix`: Characterization test: step count and termination flags.

---

## Suspected defects (S) — need a test to confirm

### S1 — Event times can move backward via negative charging duration
- **File/function**: `core_events.py:1009` (`Charging.__init__`:
  `end_time = time + charging_duration`).
- **Evidence`: If `charging_duration < 0` (C9), `end_time < time`; the heap
  ordering by `time` is then violated, and `handle_event_and_update_env`'s
  `elapsed_time = next_event.time - state.time` can be negative.
- **Consequence`: Non-monotonic simulation time; downstream trackers divide by
  elapsed time.
- **Smallest fix`: Clamp duration ≥ 0 (pairs with C9).
- **Test before fix`: Invariant test: `state.time` never decreases across steps.

### S2 — Battery can exceed 100 (no upper clamp)
- **File/function**: `core_events.py:1041` (`forced_handle`: `agv.battery = target_battery`),
  and `core_state_agv_manager.py:490` (`charge_battery`: `agv.battery += ...` with
  only an `assert <= 100` that prints on failure).
- **Evidence`: `target_battery = charging_duration*rate + agv.battery`. The
  `to_add` correction in `__create_event_on_charging_check` can over-correct for
  travel depletion; float rounding can also push target slightly above the
  threshold. No clamp exists. The minislap run reached exactly 100.0 but never
  above with the current policy; needs a targeted test.
- **Consequence`: `battery > 100` breaks the `valid_action_mask` invariant
  (`battery_level >= 0` asserted only) and reward features that assume [0,100].
- **Smallest fix`: `agv.battery = min(100.0, target_battery)` on charge
  completion (and clamp lower bound at 0 on depletion).
- **Test before fix`: Invariant test: `0 <= agv.battery <= 100` for all AGVs at
  every step.

### S3 — Battery can deplete below 0 (no lower clamp)
- **File/function**: `core_state_agv_manager.py:498` (`deplete_battery`:
  `agv.battery -= consumption`, no floor).
- **Evidence`: If an AGV travels a long route, `deplete_battery` can go
  negative; the `ChargingFirstLeg.__init__` assert `battery > 10`
  (`core_events.py:979`) would then fire. Not observed in minislap (batteries
  stayed ≥ 18.5) but plausible under tighter configs.
- **Consequence`: Negative battery; mask assertion `battery_level >= 0` fails.
- **Smallest fix`: Clamp `agv.battery = max(0.0, agv.battery - consumption)`.
- **Test before fix`: Invariant test (same as S2).

### S4 — AGV "available and booked simultaneously" / multiple-queue membership
- **File/function**: `core_state_agv_manager.py` `book_agv`/`release_agv`/
  `book_charging_station`/`release_charging_station`.
- **Evidence`: Counters `n_busy_agvs`/`n_free_agvs`/`n_charging_agvs` are
  updated in multiple places with branches that can desync (e.g.
  `FeatureConverterCharging.f_get_n_working_agvs` already has a try/except
  printing a "Mismatch" when `busy+free+charging != n_agvs`).
- **Consequence`: KPIs and masks use these counters; a desync yields wrong
  features/masks.
- **Smallest fix`: Centralize counter updates in book/release; add invariant
  assertions.
- **Test before fix`: Invariant test:
  `n_busy + n_free + n_charging == n_agvs` at every step; no AGV in >1 charging
  queue; `booked_charging_stations` ↔ `queued_charging_events` consistency.

### S5 — "Successful completion classified as failure"
- **File/function**: `experiments/slap_comparison/experiment_commons.py:374`
  (`run_episode` sets `parametrization_failure = True` whenever
  `stop_condition` triggers `stop_prematurely`); `LoopControl.stop_prematurely`
  (`:295`) triggers on queue thresholds, but a normally-completed run sets
  `done` via the env, not via `stop_prematurely`, so it is *not* flagged.
- **Evidence`: In `run_episode`, `parametrization_failure` is set only inside the
  `stop_condition` branch. The `test_cs_required` family relies on
  `run_episode(... testing=False, stop_condition=True)` returning `True` to mean
  "constraints breached". The semantics are inverted/fragile: a run that ends
  because queues grew (not because orders finished) is a "failure", but the
  boolean is also `False` for a clean finish. Needs a test to confirm whether a
  clean finish is ever misreported.
- **Consequence`: Ambiguous success/failure signal for the cs/amr-required
  sweeps.
- **Smallest fix`: Distinguish "ended-normally" from "ended-by-stop-condition"
  explicitly (return a small result struct or two flags). Do not change the
  threshold values.
- **Test before fix`: Test: a run that completes all orders returns
  `parametrization_failure == False`; a run stopped by queue thresholds returns
  `True`.

### S6 — `FeatureConverterCharging.modify_state` builds a stack it discards
- **File/function**: `output_converters.py:944` (`modify_state`).
- **Evidence`: It appends to `feature_stack`, computes `stacked_features`,
  pads, then `return np.array(features)` (the un-stacked array); the stacking
  is dead code. The commented `return stacked_features` shows intent.
- **Consequence`: Misleading; memory churn; intended frame-stacking not active.
- **Smallest fix`: Either remove the dead stacking code or wire it behind a flag
  (do not change default observation shape used by paper models).
- **Test before fix`: Observation-shape test: `modify_state` shape matches
  `observation_space`.

### S7 — `__transform_action` runs before the decision-mode branch in `step`
- **File/function**: `interface.py:115` (`step` calls `__transform_action` which
  may itself call `agv.battery`/strategies) before `core.step`.
- **Evidence`: `__transform_a_fixed_storage_fixed_retrieval` reads
  `agv.battery` and `charging_thresholds[agent_action]` to compute duration. If
  `agent_action` is out of range it raises `IndexError` before the core sees it.
  Maskable PPO prevents this, but unmasked callers can crash. Candidate from the
  brief; needs a test to confirm whether any path passes an out-of-range action.
- **Smallest fix`: Validate `agent_action` against the action space before
  indexing.
- **Test before fix`: Test: out-of-range action raises a clean `ValueError`,
  not `IndexError`.

### S8 — Mutable default arguments
- **File/function**: `interface.py:20` (`partitions=[None]`) and several
  experiment helpers (`partitions=None` then `partitions = [None]` is fine, but
  `SlapEnv.__init__(partitions=[None])` is a mutable default).
- **Evidence`: `def __init__(..., partitions=[None], ...)`. Mutable default list
  shared across calls.
- **Consequence`: Stale partition list across instances if mutated; not currently
  mutated, but fragile.
- **Smallest fix`: `partitions=None` then `partitions = [None] if partitions is
  None else partitions`.
- **Test before fix`: Construct two envs with default partitions; assert
  independence.

---

## Configuration inconsistencies (X)

### X1 — `gym` vs `gymnasium`
- `requirements.txt` pins `gym==0.26.2` and `gymnasium==0.26.3`; `setup.py`
  lists `gym`; code uses only `gymnasium` (aliased `as gym`); live venv has no
  `gym`. **Resolution**: drop `gym` everywhere; standardize on `gymnasium`.
  Document the version actually used.

### X2 — Three competing install manifests
- `1_environment/slapstack/setup.py`, `2_control/slapstack-controls/setup.py`,
  root `pyproject.toml`, and `requirements.txt` all define (different) deps and
  (for the nested ones) colliding project names. **Resolution**: pick one
  canonical install path (likely root `pyproject.toml` with extras for RL), keep
  nested setups as thin shims or remove, update README.

### X3 — `e_pt` vs `eval_partitions`
- `config.yaml` defines both `experiment.e_pt: [1]` and
  `evaluation.eval_partitions: [0..13]`. `run_evaluation` iterates
  `cfg.evaluation.eval_partitions` (`trainer.py:186`); `e_pt` is passed to the
  training env only. **Resolution**: document that `eval_partitions` is the
  source of truth for evaluation; `e_pt` is the eval env partition for the
  EvalCallback. Do not silently merge.

### X4 — Partition-count mismatch with active use case
- Default `sim_params=4cs-7agv-1pt-cross` declares `crossstacks_bm` with
  `use_case_n_partitions=2`, but `evaluation.eval_partitions=[0..13]` (14
  entries). **Resolution**: the eval list must match the use case's partition
  count, or be filtered. Intended source of truth unclear — **report, do not
  guess**.

### X5 — Model config files staged add/delete
- `git status` shows `experiments/config/model/{dqn,sac,ppo,recppo}.yaml`
  deleted and `base_ppo.yaml`, `mbrl.yaml` added; `sim_params` files likewise
  added/deleted. The active `config.yaml` defaults reference `base_ppo` and
  `4cs-7agv-1pt-cross` (both present). **Resolution**: confirm which model
  configs are required for paper reproduction and keep them; document.

### X6 — `charging_thresholds` shape drives multiple, incompatible action spaces
- A `list` → `Discrete(len)`, a `tuple` → `Box`. Tasks define both
  `charging_continous` (tuple) and `charging_discrete` (list). The mask and
  transform branches diverge per shape (C8/C9). **Resolution**: document which
  task↔threshold-shape combinations are supported; add a config-validation step.

---

## Maintainability problems (M)

### M1 — Inconsistent import style after folder reorg
- `slap_strategy_cmp_wepastacks.py` uses `from experiment_commons import ...`
  (flat); `slap_strategy_cmp_crossstacks.py` uses
  `from experiments.slap_comparison.experiment_commons import ...` (package);
  `charging_comparison/*.py` use flat imports to a module no longer present (C4).
  **Fix**: standardize on package imports from repo root.

### M2 — Machine-specific shell scripts with `sudo`
- `experiments/rl/run_trainer.sh`, `tests/run_trainer.sh`: hardcoded
  `/home/janikbischoff/...`, `sudo`, bash. **Fix**: replace with a documented
  `python experiments/rl/trainer.py ...` command; keep old scripts as legacy.

### M3 — WandB is mandatory in the trainer
- `trainer.py:277` `wandb.init(...)` always runs (no `mode`/env guard); the
  `CustomWandbCallback` also logs. **Fix**: make WandB opt-in
  (`WANDB_MODE=disabled` works, but should be default-off or config-driven);
  local training smoke test must run without network.

### M4 — Hardcoded TensorBoard path
- `trainer.py:393,408,435,443` `tensorboard_log="./dqn_charging_tensorboard/"`.
  **Fix**: derive from `experiment.log_dir`.

### M5 — Filename parsing as configuration source
- `trainer.py:502` `cfg.task.task.reward_setting = cfg.experiment.model_path.split("_")[3].split(".")[0]`
  parses the reward setting out of the model filename. **Fix**: load reward
  setting from config/model metadata.

### M6 — Large commented-out blocks / dead code
- `trainer.py` has many commented wrapper/VecNormalize blocks; `core.py` and
  `core_events.py` have large commented event-handling blocks; `charging_policies.py`
  has a whole commented `CombinedChargingPolicy` duplicate. **Fix**: remove
  dead blocks in Stage 6 cleanup.

### M7 — Duplicate `experiment_commons.py` in `tests/`
- `tests/experiment_commons.py` duplicates `experiments/slap_comparison/experiment_commons.py`
  (slightly different — no `enable` param, no `CompositeLogger`). **Fix**:
  unify or have tests import the canonical one.

### M8 — Unconditional `print` debugging in the simulator
- `core.py:559` `print(f"Avg ST: ...")`, `core.py:562` `print("WARNING: ...")`,
  `core.py:866` progress prints, `core_events.py` many `print` on assert-fail.
  **Fix**: gate behind `verbose`/a logger (Stage 4 structured trace).

### M9 — `SL_CHARGING_ANALYSIS.md` references a nonexistent event class
- `RL_CHARGING_ANALYSIS.md` repeatedly names `ChargingSecondLeg`; the class is
  `Charging` (`core_events.py:1004`). **Fix**: correct the doc in Stage 6.

### M10 — Uncommitted staged changes blur "production code"
- The simulator core has staged modifications (`core.py`, `interface.py`,
  `core_events.py`, `core_state*.py`, `helpers.py`, `output_converters.py`,
  `storage_policies.py`). The audit must treat these as the current source of
  truth but they are not committed. **Fix**: Stage 2 should establish a clean
  baseline (commit or stash decision) before editing.

---

## Proposed first implementation patch (Stage 2 bootstrap)

The audit shows the simulator is functional but **not installable/runnable by a
documented command**. The smallest first patch that unblocks Stages 2–3 without
touching simulation behavior:

1. **Dependency hygiene (no behavior change)**
   - Add a canonical install path via the existing root `pyproject.toml`
     (already staged): declare `gymnasium` (not `gym`), keep `torch`/`sb3`/
     `wandb`/`hydra`/`tensorboard` as **optional extras** (e.g.
     `[project.optional-dependencies] rl = [...]`), and mark the simulator-only
     core deps as the base. Drop `gym` from `requirements.txt` (unused, C/X1).
   - Do **not** delete the nested `setup.py` files yet (legacy); leave them but
     point README at the root install.

2. **Make SB3/WandB imports optional (C11, M3)**
   - In `experiments/slap_comparison/experiment_commons.py`, move
     `from stable_baselines3 import ...` inside `create_output_str` so
     `run_episode`/loggers import without SB3.
   - In `trainer.py`, gate `wandb.init` on a config flag / `WANDB_DISABLED`;
     default-off for the local smoke test. (Full Stage 6 WandB cleanup later.)

3. **Add a smoke import/config test**
   - `tests/test_smoke.py`: with no network and (ideally) no SB3, import
     `slapstack.SlapEnv`, `slapstack_controls.*`, build a `SimulationParameters`
     for `minislap`, construct `SlapEnv` with a no-op logger, call `reset()`
     and one `step()`, assert shapes. This pins the bootstrap (Stage 2
     acceptance).

4. **Do not change** reward definitions, charging policies, seeds, partitions,
   thresholds, or paper configs. Do not fix C1–C10 simulation defects here —
   those wait for Stage 5 with failing tests first.

Evidence supporting this as the right first patch:
- The simulator already imports and runs (audit commands 1, 6) once `PYTHONPATH`
  and a logger are supplied; the blockers are install/dependency hygiene and the
  SB3/WandB hard dependencies (C11, M3), not the simulation logic.
- `gym` is provably unused (grep), so removing it is risk-free.
- `experiment_commons.py`'s SB3 import is the single line preventing
  SB3-independent simulation (C11); moving it is local and behavior-preserving.
- The smoke test reproduces the exact audit command 6 that already works, locking
  it in before any refactor.

This patch is intentionally narrow: it makes the project **installable and
runnable by one command** (Stage 2) and sets up the **characterization tests**
(Stage 4) without altering any simulation semantics.

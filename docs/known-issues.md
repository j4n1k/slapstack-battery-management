# Known Issues

Unfixed defects and limitations.  Each entry has an ID, status, file
reference, and the smallest fix.  When an issue is fixed, remove it from
this file (git history preserves the audit trail).

Categories: **C** = confirmed defect, **S** = suspected (needs test to
confirm), **X** = configuration inconsistency, **M** = maintainability.

---

## Confirmed defects (C)

### C4 — Charging comparison scripts cannot import `experiment_commons`

- **File**: `experiments/charging_comparison/charging_threshold_cmp_*.py`
- **Evidence**: `from experiment_commons import ...` (flat import), but
  `experiment_commons.py` lives in `experiments/slap_comparison/`. Raises
  `ModuleNotFoundError`.
- **Fix**: Change to
  `from experiments.slap_comparison.experiment_commons import ...`.
- **Note**: `charging_threshold_cmp_wepastacks_bm.py` is the established
  WEPAStacks comparison script with correct params reference.

### C6 — `f_get_next_order_possible` and `f_get_orders_not_served` return `None`

- **File**: `output_converters.py:863` (`f_get_next_order_possible`:
  body is `next_e = state.next_e`, no return);
  `output_converters.py:830` (`f_get_orders_not_served`: `pass`).
- **Evidence**: If listed in `feature_list`, `np.array([... None ...])`
  produces an `object` array and breaks `observation_space`.
- **Status**: Latent — neither is in the active `config.yaml` feature_list.
- **Fix**: Implement to return a number, or remove if unused. Confirm
  intended semantics before implementing.

### C11 — `experiment_commons.py` imports `stable_baselines3` at module top level

- **File**: `experiments/slap_comparison/experiment_commons.py:10`
  (`from stable_baselines3 import DQN, TD3, PPO, SAC`), used only by
  `create_output_str`.
- **Evidence**: Importing `ExperimentLogger`/`LoopControl`/`run_episode`
  pulls SB3 + torch even for a pure simulation run.
- **Fix**: Move the SB3 import inside `create_output_str` (or make it
  optional).

### C13 — `release_charging_station` / `release_travel_to_cs` crash when the AGV has no booking

- **File**: `core_state_agv_manager.py:530` (`release_charging_station`),
  `core_state_agv_manager.py:517` (`release_travel_to_cs`).
- **Evidence**: When the AGV is not in the booked/travel list,
  `.index(agv)` raises, the bare `except` prints "no cs booked" but leaves
  `idx` unbound, then `pop(idx)` raises `UnboundLocalError`. Crashed the
  WEPA `rl_ns2048_2m` RL training at step 1,923,072 / 2M on 2026-08-06
  (path: `core.step_no_action` -> `core_events.Charging.handle` ->
  `forced_handle` -> `release_charging_station`). The print shows the
  author already anticipated the absent-booking case and intended to skip
  the pop.
- **Fix**: `return` after the `except` in both functions (no-op when the
  AGV has no booking).
- **Status**: Fixed; regression tests `tests/test_charging_station_release.py`.
- **Mechanism analysis (2026-08-06)**: The sim core files were last
  changed 2026-08-03 (`4995cbd`, `c0e5aeb`); the charging machinery and the
  "no cs booked" pattern date to the original charging commits
  (`3958768`/`431da37`/`64d8174`) — this is a **latent** defect, not
  introduced by the recent experiment/RL commits. Both interrupt paths are
  inactive in the crash run (`interrupt_charging_mode: false`; break
  charging commented out at `core.py:336`). A `Charging` event fired
  normally from the heap (not intercepted) whose AGV's booking was already
  consumed. `Charging.handle` (`core_events.py:1087`) does **not** mark the
  event as processed on normal completion, and `push_charging_event`/
  `add_future_event` are dedup-free `heappush` — so a duplicate heap pop
  re-runs `forced_handle` and crashes at `release_charging_station` before
  the `queued_charging_events` popleft assert. The invariant
  `booked[i].id == queued[i].agv_id` is only partially asserted
  (`core_events.py:1002`, `1072`) and never enforced; a release popping a
  non-front AGV (`idx > 0`) corrupts the list without crashing.
- **Root cause confirmed (2026-08-06)**: The double-fire mechanism is now
  reproduced deterministically. `test_charging_event_handled_twice_does_not_
  double_release` drives a real env, takes a pending `Charging` event from
  the heap, and calls `handle` twice. Without the guard the second call
  re-runs `forced_handle`, releases the already-released booking, and
  advances the queue a second time (the exact `[DESYNC] ... for agv=0`
  signature from the crashed run); the test fails. The defect follows the
  same pattern the codebase already uses elsewhere (`Order._handled`,
  `Charging.intercepted`): a completed event must not be re-processed by a
  later heap pop.
- **Fix**: `Charging` now sets `completed = True` after `forced_handle` and
  `handle` returns a no-op (with a loud `[DESYNC] ... fired twice` print)
  when the event has already completed, so a duplicate heap pop cannot
  re-release a booking or re-advance the queue. This is the same
  processed-guard convention as `Order._handled`.
- **Residual uncertainty**: The specific push path that caused the original
  duplicate heap membership is still unidentified (it fired once in ~1.9M
  events). The `completed` guard makes any recurrence harmless and visible
  (`[DESYNC] ... fired twice`), and `_dump_booking_desync` captures the
  full charging-state context on both the absent-AGV path and the `idx > 0`
  path for any other desync shape. See S4 for the related AGV
  counter/position desync.


### C12 — `SlapEnv.step` never signals `truncated`

- **File**: `interface.py:162` (returns `..., False, {}` as `truncated`);
  `max_episode_steps` is stored (`interface.py:45`) but unused.
- **Evidence**: gymnasium requires `terminated` vs `truncated` distinction;
  this env always returns `truncated=False` and never enforces
  `max_episode_steps`.
- **Fix**: Add a step counter and return `truncated=True` when
  `max_episode_steps` is reached. Keep existing behavior as default to
  avoid changing paper semantics until characterized.

## Suspected defects (S) — need a test to confirm

### S4 — AGV counter desync

- **File**: `core_state_agv_manager.py` `book_agv`/`release_agv`/
  `book_charging_station`/`release_charging_station`.
- **Evidence**: Counters `n_busy_agvs`/`n_free_agvs`/`n_charging_agvs`
  updated in multiple places; `FeatureConverterCharging.f_get_n_working_agvs`
  has a try/except printing "Mismatch" when `busy+free+charging != n_agvs`.
  C13's analysis shows the charging booking/queue invariant can break
  without crashing; `release_agv` can add an AGV to two different
  `free_agv_positions` entries if a stale release fires for a non-front
  AGV.
- **Fix**: Centralize counter updates; add invariant assertions.
- **Test**: `n_busy + n_free + n_charging == n_agvs` at every step.

### S5 — Success/failure classification in `run_episode`

- **File**: `experiments/slap_comparison/experiment_commons.py:374`.
- **Evidence**: `parametrization_failure` is set inside the `stop_condition`
  branch; a clean finish sets `done` via the env, not via `stop_prematurely`.
  Semantics may be inverted for the cs/amr-required sweeps.
- **Fix**: Distinguish "ended-normally" from "ended-by-stop-condition"
  explicitly (two flags or a result struct).

### S6 — `FeatureConverterCharging.modify_state` builds a stack it discards

- **File**: `output_converters.py:944`.
- **Evidence**: Appends to `feature_stack`, computes `stacked_features`,
  pads, then returns `np.array(features)` (un-stacked).  The stacking is
  dead code.
- **Fix**: Remove the dead stacking code or wire it behind a flag.

### S7 — `__transform_action` indexes before validation

- **File**: `interface.py:115` (`step` calls `__transform_action` which
  reads `charging_thresholds[agent_action]` before the core sees it).
- **Evidence**: Out-of-range action raises `IndexError` before the core.
  Maskable PPO prevents this, but unmasked callers can crash.
- **Fix**: Validate `agent_action` against the action space before indexing.

---

## Configuration inconsistencies (X)

### X3 — `e_pt` vs `eval_partitions`

- `config.yaml` defines both `experiment.e_pt` and
  `evaluation.eval_partitions`.  `run_evaluation` iterates
  `cfg.evaluation.eval_partitions`; `e_pt` is used by the EvalCallback.
- **Resolution**: Document that `eval_partitions` is the source of truth
  for post-training evaluation; `e_pt` is the eval env partition for the
  callback.

### X6 — `charging_thresholds` shape drives incompatible action spaces

- A `list` → `Discrete(len)`, a `tuple` → `Box`.  Tasks define both
  continuous (tuple) and discrete (list) variants.  The mask and transform
  branches diverge per shape.
- **Resolution**: Document which task-threshold-shape combinations are
  supported; add a config-validation step.

---

## Maintainability problems (M)

### M1 — Inconsistent import style after folder reorg

- `slap_strategy_cmp_wepastacks.py` uses flat imports; `slap_strategy_cmp_crossstacks.py`
  uses package imports; `charging_comparison/*.py` use flat imports to a
  module no longer present (C4).
- **Fix**: Standardize on package imports from repo root.

### M2 — Machine-specific shell scripts

- `experiments/rl/run_trainer.sh`, `tests/run_trainer.sh`: hardcoded
  `/home/janikbischoff/...` paths, `sudo`, bash.
- **Fix**: Replace with documented `uv run python ...` commands.

### M4 — Hardcoded TensorBoard path

- `trainer.py` `tensorboard_log` may still point at `./dqn_charging_tensorboard/`
  in some branches.
- **Fix**: Derive from `experiment.log_dir`.

### M6 — Large commented-out blocks / dead code

- `trainer.py`, `core.py`, `core_events.py`, `charging_policies.py` have
  large commented-out blocks.
- **Fix**: Remove dead blocks.

### M7 — Duplicate `experiment_commons.py` in `tests/`

- `tests/experiment_commons.py` duplicates
  `experiments/slap_comparison/experiment_commons.py` (slightly different).
- **Fix**: Unify or have tests import the canonical one.

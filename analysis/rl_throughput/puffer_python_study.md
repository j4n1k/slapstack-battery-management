# PufferLib Study: Python-Level Design Principles Applicable to the SLAPStack Battery-Management Runtime

Date: 2026-08-06
Status: Complete. Stage 1 (PufferLib review + repository audit) and Stages 2-4 executed; results and
classifications in `analysis/rl_throughput/puffer_python_results.json`. Outcome: **E3 retained** —
removing the dead per-event `modify_state`/`calculate_reward` calls from `__skip_fixed_decisions`
gives a measured median **+10.4 %** on CrossStacks and +1.3 % on WePaStacks with identical
per-step fingerprints; the change is applied to `1_environment/slapstack/slapstack/interface.py` and
the focused simulation test suite passes. E4/E5/E6 measured not justified; E1/E2 skipped or
not evaluated with documented rationale (Section 9).
Scope: Determine which PufferLib-inspired design principles can yield meaningful
single-environment speedups in the **Python** SLAPStack simulator, without C/Cython/Rust/Numba
extensions, without PufferLib, and without multiprocessing.

## 1. Sources and exact revisions

| Source | Revision / reference |
| --- | --- |
| PufferLib repository (clone used for this study) | `C:/Users/zm0714/AppData/Local/Temp/opencode/pufferlib-src`, HEAD `c5d3c637446047a6efbcaa74c039c5295d201ab0` (4.0 branch, merge of PR #624 nethack; parent commits `4405b25d` head gating, `ecbf8ba5` merge #623) |
| PufferLib classic Python design | `origin/3.0` = `3b5c6046bb8b46685d62d151720025507e3418c2` (`pufferlib/emulation.py`, `pufferlib/vector.py`) |
| Official docs / site | https://puffer.ai (accessed 2026-08-06); PufferLib 2.0 paper, Suarez, *Reinforcement Learning Journal* vol 6, pp. 1378-1388 (2025) |
| SLAPStack worktree under study | branch `analysis/puffer-python-runtime`, HEAD `c0e5aeb` (clean) |

The 4.0 `pyproject.toml` pins requires-python >=3.10 and deps setuptools/numpy/torch>=2.9/rich/
rich_argparse/gpytorch/scikit-learn/wandb/pybind11; console script `puffer = pufferlib.pufferl:main`.
There is **no setup.py and no setuptools `Extension`** in pyproject.toml; `_C` is built directly by
`build.sh`.

## 2. PufferLib architecture: what actually provides the speed

### 2.1 Classic 3.0 (Python-only design)

- `pufferlib/emulation.py`:
  - `make_buffer(arr_dtype, struct_dtype, struct, n=None)`: returns `struct.view(arr_dtype)`
    (raveled for single-agent or reshaped `(n, -1)` for vectorized), i.e. a **flat contiguous
    NumPy buffer over a structured dtype**. The env writes observations and reads actions through
    the struct view; no per-step allocation.
  - `emulate(struct, sample)`: writes nested dict/tuple samples into the struct; `nativize(arr,
    space, struct_dtype)` reads them back out.
  - A commented-out note shows `emulate`/`nativize` were optionally Cythonized
    (`from pufferlib.extensions import emulate, nativize`), i.e. even in 3.0 the buffer *protocol*
    was Python but the per-step copy was pushed toward Cython.
- `pufferlib/vector.py`: `Serial` vecenv drives a flag state machine
  (`RESET = 0`, `SEND = 2`, `RECV = 3`, `CLOSE = 4`, `MAIN = 5`, `INFO = 6`) with
  `recv_precheck`/`send_precheck` guards; `step = send(actions) -> recv()` returns preallocated
  batched arrays. The design goal is that vectorization amortizes Python overhead across many envs;
  buffers are allocated once per vecenv.

**Takeaway for SLAPStack:** the transferable 3.0 lessons are (a) allocate observation/action/mask
buffers once and write into them, and (b) keep per-step Python work minimal; batching is how
PufferLib amortizes Python, which is **not** available to a single-env Python simulator.

### 2.2 4.0 (native design)

- `_C` is a pybind11 module: `pufferl.py:24` and `torch_pufferl.py:20` do `from pufferlib import _C`;
  the trainer creates vectorized envs via `_C.create_vec(args, _C.gpu)` (`torch_pufferl.py:418`).
- `src/vecenv.h` ("Static env binding: types + implementation") defines the env-facing ABI:
  a `Dict` of keys -> `double`/`void*` items (`DictItem`), `dict_get`/`dict_set` helpers, and an
  `Env` struct; each `ocean/<env>` implements `my_init`/`my_log` (e.g. `ocean/cartpole/binding.c`:
  `#define Env Cartpole`, `#include "vecenv.h"`, `my_init` reads kwargs from the Dict, and `my_log`
  writes log fields back out). `cartpole/binding.c` allocates constant-sized obs/act buffers at
  bind time (`OBS_SIZE 4`, `NUM_ATNS 1`).
- Compute kernels/allocators/tensors: `src/pufferlib.cu`, `kernels.cu`, `models.cu`, `muon.cu`,
  `nethack.cu`, `ocean.cu`, `cudnn_conv2d.cu`; headers `puffernet.h`, `tensor.h`, `vecenv.h`.
  `torch_pufferl.py:437` fuses GAE into native code (`puff_advantage`/`puff_advantage_cpu`);
  `torch_pufferl.py:21` checks `_C.precision_bytes` (bf16 default vs fp32 with `--float`).
- Environments, buffers, vectorization, advantage computation, and much of the model stack are
  **native**. The Python layer is orchestration.

### 2.3 Build / precision / optimization paths (evidence for "primarily native-specific")

`build.sh` compiles `pufferlib/_C${EXT_SUFFIX}`:
- default: GPU path `src/bindings.cu` (+ `src/*.cu` kernels), statically linking the chosen env's C
  sources; `--cpu`: `src/bindings_cpu.cpp`; `--float`: `-DPRECISION_FLOAT` (fp32); `--debug`:
  debug build; standalone modes `--local` (debug, sanitizers), `--fast` (optimized), `--web`
  (Emscripten), `--profile` (kernel profiling binary); `./build.sh all` loops `ocean/*/`.
- The env registry is per-build: only the statically-linked env is available in a given `_C`.

Conclusion: in 4.0 essentially all runtime performance comes from native code (C envs, contiguous
buffers, CUDA kernels, fused advantage). There is no meaningful Python-level "fast path" left to
borrow; the Python-level lessons come from classic 3.0 and from the *design intentions* (allocate
once, avoid per-step allocation, avoid repeated work, keep hot loops flat).

## 3. Principle classification (summary)

Ten principles. Seven were enumerated at task definition; P8-P10 follow directly from the PufferLib
design intentions (allocate once, avoid repeated work) and from the SLAPStack audit.

Legend: **A** = directly applicable to Python SLAPStack; **M** = applicable with modification;
**N** = primarily native-code-specific; **I** = irrelevant for this study.

| # | Principle | Class | Stage |
| --- | --- | --- | --- |
| P1 | Shared immutable per-episode templates | M | 7/8 |
| P2 | Integer location IDs (replace tuple/cell-keyed dicts) | A | 3/7 |
| P3 | Integer-indexed state (flat arrays instead of nested dicts) | M | 3/7 |
| P4 | Reusable buffers (allocate-once obs/mask/action arrays) | A | 3 |
| P5 | Slotted lightweight objects (`__slots__`) | M | 3/6 |
| P6 | State-restoration reset (restore snapshot, do not rebuild) | M | 8 |
| P7 | Conditional event flattening (specialized handlers, minimal isinstance dispatch) | M | 9/10 |
| P8 | Event-object reuse (per-type pooled objects, field mutation) | M | 6/10 |
| P9 | Eliminate repeated work (per-event cache invalidation, redundant queue checks) | A | 3 |
| P10 | Centralize obs/mask/reward computation per agent decision (not per internal event) | A | 3 |

Native-only patterns that are **N** (do not translate to pure Python single-env): contiguous C
buffer ABI and static env binding (`vecenv.h`), CUDA kernels and fused advantage, multi-env
vectorization amortization (`torch_pufferl` / classic `Serial`), bf16/fp32 tensor pipelines,
Cythonized emulate/nativize.

## 4. Principle-by-principle detail

### P1 — Shared immutable per-episode templates (M)

PufferLib evidence: 4.0 envs own constant-size buffers for their whole lifetime (allocate once in
`my_init`); classic 3.0 `make_buffer` reuses one struct buffer across steps and resets.
SLAPStack audit: `SlapEnv.reset` (`interface.py:313`) rebuilds the whole stack: new `Input`,
`set_partition`, `SlapCore.reset` -> `_reinit_state` (`core.py:130`), `_add_initial_pallets`
(`core.py:857`), and a full `step_no_action()` until the first action. The per-episode cost is
amortized over the episode, so this is secondary (Stage 7/8), but a snapshot-restore design (P6)
depends on having an immutable per-(seed, partition) template captured once.

### P2 — Integer location IDs (A)

SLAPStack already uses ints in many hot spots (`ravel2`/`unravel2`, `helpers.py`; `S` storage matrix
is int-indexed; RouteManager node IDs are ints with `distance_matrix_*.npy`).
Remaining tuple-keyed dicts:
- `agv_manager.queued_charging_events` keyed by charging-station coordinate tuple
  (`core_state_agv_manager.py`, consumed in `interface.py:752`, `output_converters.py:543-545`).
- `lane_index` keyed by `(aisle, dir)` (`core_state_lane_manager.py`; used in `test_sameSKU` and
  entropy computation).
- `queued_retrieval_orders` / `queued_delivery_orders` keyed by SKU int (fine, already int).
This is a contained, measurable candidate (Stage 3/7): replace CS tuple keys with CS integer ids.

### P3 — Integer-indexed state (M)

Partially present: `S`, `storage` matrices are numpy; `agv_index` is `int -> AGV`; trackers are
scalar fields. Remaining nested-dict structures (`lane_wise_entropies`, `sku_counts`,
`n_open_locations_per_lane`, `queued_*`) are read per event in some places
(`f_get_avg_entropy`, `output_converters.py:528-533`) — converting to flat numpy arrays would help
those features. Marked M because the hot scalar loop does not depend on them heavily yet.

### P4 — Reusable buffers (A)

PufferLib evidence: `make_buffer` (flat struct view reused across steps), classic `Serial` vecenv
preallocated arrays.
SLAPStack audit: `FeatureConverterCharging.modify_state` (`output_converters.py:939-947`) builds a
fresh Python list and `np.array(features)` on every call. In the RL path it is called at least once
per `env.step` (`interface.py:246`) and additionally **once per autoplayed fixed event**
(`interface.py:378-423`). The `np.array` + feature-list allocation per call is dead work (see P10).
Candidate: preallocate an obs array and a mask array; fill in place.

### P5 — Slotted objects (M)

PufferLib classic used struct-like state (dtype structs / dataclasses) — effectively slots.
SLAPStack audit: `LocationTrackers` already uses `__slots__` (`core_state_location_manager.py`);
`AGV` (`core_state_agv_manager.py`) and the `Event`/`Order`/`Delivery`/`Retrieval`/`Travel` classes
(`core_events.py`) do not. Caveat: `faster_deepcopy` (`helpers.py`, marshal-based) must keep
working with `__slots__` (needs `__getstate__`/`__setstate__` or `__reduce_ex__` support) — hence M.
Measurable, low risk (Stage 3/6).

### P6 — State-restoration reset (M)

PufferLib evidence: buffers/struct state are reused across resets rather than re-created.
SLAPStack audit: reset is a full rebuild (see P1). A snapshot of the post-`_add_initial_pallets`,
pre-event state (per seed/partition) restored in place would remove `_reinit_state`,
`create_orders_from_list`, `_add_initial_pallets` per episode. Secondary because it only matters at
episode boundaries (Stage 8), but it interacts with RL `n_episodes` throughput.

### P7 — Conditional event flattening (M)

PufferLib evidence: native envs dispatch via a single `step`/`reset` function-pointer ABI; no
isinstance chains.
SLAPStack audit: the hot loop dispatches through `next_event.handle(self.state, core)` /
`next_event.handle(self.state)` (`core.py:500-506`) which is already polymorphic, but
`update_prev_event_and_curr_order` (`core.py:760-819`) runs several `isinstance` checks on every
event, `make_deterministic`/`get_legal_actions`/`step` also use `isinstance`, and the interface
checks `state.current_order == "delivery"/"retrieval"/...` strings. Candidate: integer event/order
type ids and a per-type handler table (Stage 9/10). Gated (Stage 10) on measured construction/
dispatch cost.

### P8 — Event-object reuse (M)

PufferLib evidence: allocate-once buffers (obs/act) reused across steps.
SLAPStack audit: `handle_event_and_update_env` pops one `Event`, calls `handle`, and
`events.add_current_events` pushes the *same* event back or new ones. Event classes are
constructed per event (`DeliveryFirstLeg`, `RetrievalFirstLeg`, `Charging`, ...) — construction
cost is real but must be measured before acting (Stage 6). Marked M because events carry per-event
state (unique `id`, heap `__lt__` by `(time, id)`), so pooling requires field reset semantics.

### P9 — Eliminate repeated work (A)

Confirmed in the audit:
- `step_no_action` (`core.py:311-395`) calls `sc.invalidate_sku_location_cache()` once per event
  (`core.py:384`) even when nothing structural changed, and recomputes `available_retrieval(s)` /
  `available_delivery(s)` once per event (`core.py:330-331, 385-386`).
- `handle_event_and_update_env` calls `self.logger.log_state()` and `self.print(...)` per event;
  both are cheap in the RL config (`ExperimentLogger.enabled=False` returns immediately,
  `experiment_commons.py:41-43`; `core.print` is verbose-gated, `core.py:1056-1062`).
- EventManager already maintains incremental `n_queued_*` counters with property setters
  (`core_events.py`, EventManager) — this is the good pattern to extend.
Each of these is measurable in isolation (Stage 3).

### P10 — Centralize obs/mask/reward computation per agent decision (A)

Confirmed dead work in the RL path (config 9, reward_setting 8):
- `interface.step` (`interface.py:207-255`) after `__skip_fixed_decisions` recomputes
  `state_repr = modify_state(...)` (`:246`) and `reward = calculate_reward(...)` (`:248`).
- Inside `__skip_fixed_decisions` (`interface.py:371-429`) every autoplayed fixed event calls
  `modify_state` + `calculate_reward`. `calculate_reward` returns 0 immediately for
  `decision_mode` in {delivery, retrieval, charging} because the converter's
  `decision_mode == "charging_check"` guard fails (`output_converters.py:974, 1071-1072`) and no
  reward_setting-8 side effects run there. `modify_state` results are discarded; none of the 16
  configured features (`config.yaml` feature_list) mutate converter state (all are read-only
  `@staticmethod`s or instance methods without self-mutation; the only `modify_state` mutation is
  `self.time_last_step` consumed solely by `f_get_dist_to_order`, which is not in feature_list).
  Therefore obs/reward returned by `env.step` are identical with or without those calls.
- Each such `modify_state` builds a 16-feature list + `np.array` per fixed event. Fixed events
  outnumber agent decisions by a large factor (each charging_check step is preceded by many
  delivery/retrieval/charging decisions in `__skip_fixed_decisions`). Removing this work is the
  highest-confidence Stage-3 experiment; equivalence is fingerprint-verifiable.

## 5. Repository audit — hot-path inventory (line-anchored)

RL decision loop (the measured path):
- `SlapEnv.__init__` (`interface.py:19`): `Input` -> `SlapCore(deepcopy(env_input), logger)`;
  `max_episode_steps = len(params.order_list)`; strategy config 9
  (`BatchFIFO` retrieval, `ClosestOpenLocation(very_greedy=False)` delivery,
  `FixedChargePolicy(100)` charging -> `n_ss=n_rs=n_cs=1, n_gc=0`, `interface.py:469-470`).
- `autoplay()` (`interface.py:431-443`): config 9 autoplays delivery/retrieval/charging; the agent
  is asked only at `charging_check`.
- `step` (`interface.py:207`): transform action -> `core.step` -> `__skip_fixed_decisions` ->
  `modify_state` + `get_legal_actions` + `calculate_reward` -> info["operational"].
- `core.step` (`core.py:531`): `unravel`, `__create_event_on_charging_check` (`core.py:718`,
  action 0 -> release + `Relocation`; action>0 -> `ChargingFirstLeg` with computed duration),
  `step_no_action` -> `__has_ended`.
- `step_no_action` (`core.py:311`): loops events until an action is needed: pops queued order if an
  AGV is free, else pops `running` heap; `handle_event_and_update_env` per event.
- `handle_event_and_update_env` (`core.py:461`): removes travel event, updates trackers/flow time,
  `process_travel_events(elapsed_time)` (`core.py:821`; no-op unless `update_partial_paths`),
  `next_event.handle(...)`, `events.add_current_events`, `update_prev_event_and_curr_order`,
  `n_silent_steps += 1`.
- Charging event creation (`core.py:688-716`): `queued_charging_events[cs_tuple].append(...)`.

Order workloads (verified counts):
- CrossStacks `crossstacks_bm` partition 0: 7111 orders (4163 delivery, 2948 retrieval), sim time
  0..473160, 7 AGVs, 4 CS, battery 100 (config `4cs-7agv-2pt-cross.yaml`).
- WePaStacks `wepastacks_bm` partition 1: 31691 orders (16862 delivery, 14829 retrieval), sim time
  172800..763015, 40 AGVs, 3 CS, battery 52 (config `3cs-40agv-14pt-wepa.yaml`).
- WePaStacks partition 0 is unusable as a workload (596 orders, all delivery) — confirms partition 1.

RL configuration used by `trainer.py`:
- 16-feature observation, reward_setting 8 (incremental flow-time: `-delta_area/n_orders`,
  `output_converters.py:1063-1069`), thresholds `[0,30,40,50,60,70,80,90,100]` (9 actions;
  action 0 = keep working, actions 1-8 = charge to threshold).
- `ExperimentLogger` with `enabled=False` in the RL path (no per-event disk/row work).

## 6. Candidate experiments (ranked by confidence * benefit / risk)

1. **E3: Remove dead `modify_state`/`calculate_reward` calls from `__skip_fixed_decisions`**
   (P10). Highest confidence: provably no obs/reward change in the RL path; removes one 16-feature
   build per autoplayed fixed event. Validate by fingerprint.
2. **E4: Preallocate obs/mask buffers in `FeatureConverterCharging`** (P4/P10). Reuse one
   `np.ndarray`; fill features in place. Small, contained.
3. **E5: Reduce per-event `step_no_action` overhead** (P9): avoid unconditional
   `invalidate_sku_location_cache` per event; short-circuit queue availability checks. Measure each
   in isolation first.
4. **E2: Integer CS ids for `queued_charging_events`** (P2). Contained; helps `f_get_dist_to_cs`,
   `f_get_free_cs_available`, mask building, and charging-event queueing.
5. **E6: `__slots__` on `AGV`, `Event`/`Order`/`Travel`, `Trackers`** (P5). Verify
   `faster_deepcopy` compatibility first.
6. **E1: Event-object reuse / pooled construction** (P8) — gated on measured construction cost.
7. **E7: State-restoration reset** (P6) — episode-boundary only; measure first.
8. **E8: Event-dispatch flattening** (P7) — gated (Stage 10).

## 7. Risks and open questions

- The `modify_state` calls in `__skip_fixed_decisions` are dead only for the **RL path (config 9 /
  reward_setting 8 / current feature_list)**. Other configs/use cases (e.g. config 4, other reward
  settings, `state_converter=False` fixed-policy path) are out of scope for retention; changes must
  not alter them.
- `faster_deepcopy` and `__slots__` interaction must be tested before P5.
- Reward_setting 8's incremental area is measured between **agent decisions**; this is the current
  documented semantics (`docs/rl/flow_time_reward.md`) and is out of scope for this study.
- Event counts per episode (events vs agent decisions) are not yet measured empirically; the harness
  must record them (calibration step in Stage 2).

## 8. Decisions for the experiment plan (Stage 2-4)

- Workloads: CrossStacks partition 0 (seed 56513 base) and WePaStacks partition 1 (seed 56513
  base), built exactly as `trainer.get_env` builds them (config 9, FeatureConverterCharging with the
  16-feature list, reward_setting 8, thresholds list).
- Measured unit: `env.step` (charging_check agent decisions). CrossStacks: 1000 warm-up + 5000
  measured decisions (multi-episode with seed rotation, partition fixed); WePaStacks: complete
  episodes when practical, else a >=5000-decision window. Deterministic valid action rule for the
  agent: keep working unless the current AGV battery is below 20 (mask forces charging), then charge
  to threshold 100 (action 8). Paired baseline->candidate->baseline blocks, >=10 paired blocks per
  workload, threads pinned to 1, fresh processes.
- Fingerprint: per-step (action, obs, mask, reward, term/trunc, sim time, event count, queue
  lengths, active/finished orders, battery aggregates, route checksum). Zero mismatches required.

## 9. Experiment outcomes

All experiments were measured with the Stage 2-4 harness (config 9, reward_setting 8, 16-feature
list, paired baseline->candidate->baseline blocks, fresh processes, threads pinned to 1).
Fingerprint equivalence (zero mismatches) was required on both workloads before timing.

1. **E3: Remove dead converter calls from `__skip_fixed_decisions`** — **retained**.
   CrossStacks median speedup **1.104** (10 blocks, 9 won); WePaStacks median **1.013**
   (10 blocks, 8 won, worst block 0.990). Fingerprints identical (40/40 CS, 20/20 WEPA).
   Applied to `interface.py`; focused simulation tests: 58 passed, 1 skipped.
   The per-event `modify_state`/`calculate_reward` calls were dead in the RL path: `step()`
   recomputes obs and reward after the autoplay loop, `calculate_reward` returns 0 for
   non-`charging_check` decision modes, and no configured feature reads converter state
   (`time_last_step` feeds only `f_get_dist_to_order`, which is not in the feature list).
   Non-RL path return contract (the final `State` object) is preserved.
2. **E4: Preallocated obs/mask buffers** — **not justified**. CrossStacks median 0.990
   (10 blocks, 4 won); allocation removal is a tiny fraction of per-decision cost and the
   change adds an obs-aliasing contract. WePaStacks benchmark skipped because the CrossStacks
   signal is below the bar.
3. **E5: `step_no_action` cache/availability overhead** — **not justified**.
   `occupied_locations_cache` is write-only (reads commented out at
   `core_state_location_manager.py:728-734`), so `invalidate_sku_location_cache` is dead work;
   removing it measured median 0.997 (4 blocks), within noise. `available_retrieval`/
   `available_delivery` already short-circuit via `__state_changed_*` flags.
4. **E2: Integer CS ids** — **not evaluated**. Dict lookups and O(#CS) loops are ns-level;
   CS-iteration in `valid_action_mask` only runs on the MultiDiscrete path (not config 9).
5. **E6: `__slots__` on the Event family** — **not justified** (implemented, measured, rejected).
   Added `__slots__` to `Event`, `Order`, `Delivery`, `Retrieval`, `Travel` and all travel
   subclasses, `Charging`, and `GoChargingCheck`, and made `faster_deepcopy` slots-aware
   (`helpers.py`, iterates MRO slots + `__dict__`). Fingerprints identical (40/40 CS, 20/20 WEPA)
   and focused tests pass, but timing shows no benefit: CrossStacks paired median **0.926**
   (10 blocks, 2 won; baseline runs swung 339-558 dps on a noisy box) and an isolated microbenchmark
   of event construction/attribute access/deepcopy is at parity with the E3-only source
   (ratios 0.95-1.04). The event objects are small and already dict-fast in CPython; the PufferLib
   slots win targets many-attribute objects in tight loops, which this family is not. Slots also
   adds a maintenance hazard (dynamic attribute assignment raises `AttributeError`; conditional
   attributes like `delivery_action`/`retrieval_actions` rely on `hasattr` semantics). The source
   change was reverted; the driver `run_paired_slots.py` and microbenchmark `micro_slots.py` are
   kept as reproducible methodology.
6. **E7: State-restoration reset** — **skipped**. Episode-boundary only; the CrossStacks
   measured window stays within one ~50k-decision episode, so reset cost is not on the measured
   path.
7. **E8: Event-dispatch flattening** — **skipped**. Stage 10 gate not triggered: no evidence
   that event dispatch is a dominant measured cost, and a flattening prototype would require
   substantial effort.
8. **E1: Event-object reuse** — **not evaluated**. Gated on measured event-construction cost
   (never established); event handlers are dominated by real state work and pooled objects
   carry state-leak risk.

The retention criterion (>=5 % median speedup on one workload with no material regression on the
other) is met by E3 alone; the remaining experiments do not justify further source changes.

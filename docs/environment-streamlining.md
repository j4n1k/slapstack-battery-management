# Environment Streamlining: Insights & Technical Debt

## Overview

This document captures findings from the environment streamlining effort (Aug 2026).
It covers lifecycle analysis, performance bottlenecks, defect fixes, and technical
limitations that affect RL training and future simulation search.

---

## 1. Lifecycle Analysis

### Construction Flow (`SlapEnv.__init__`)

```
SlapEnv.__init__
  ├─ Input(params, seed, partition)           # lightweight wrapper
  ├─ SlapCore(deepcopy(Input), logger)        # constructor run #1
  │    ├─ State(params, events, rng)
  │    │    ├─ __init_storage_matrix (from layout)
  │    │    ├─ LaneManager(S, params)
  │    │    ├─ RouteManager(...)              # Floyd-Warshall OR np.load cache
  │    │    ├─ AgvManager(params, S, rng, routing)
  │    │    └─ LocationManager(S, T, B, ...)
  │    └─ SlapOrders(params, n_storage_locations)
  ├─ core.reset(None)                         # calls self.__init__() → constructor run #2!
  │    ├─ self.__init__(self.inpt, logger)    # REBUILDS State/RouteManager/AgvManager
  │    ├─ select_partition(partition)         # loads layout/orders/SKUs from disk
  │    ├─ SlapOrders(params, n_storage)       # created AGAIN (overwrites #1)
  │    ├─ create_orders_from_list/distribution()
  │    ├─ _add_initial_pallets()              # per-pallet loop
  │    └─ step_no_action()                    # runs sim until first action
  └─ __skip_fixed_decisions (if autoplay)     # replays delivery/retrieval events
```

### Reset Flow (`SlapEnv.reset`)

```
SlapEnv.reset
  ├─ Input(params, seed, pt)                  # new Input wrapper
  ├─ SlapCore(input, logger)                  # constructor run #1 (NEW core)
  │    └─ (same as above: State/RouteManager/AgvManager/SlapOrders)
  ├─ core.reset(None)                         # calls self.__init__() → constructor run #2!
  │    └─ (same as above: re-init + select_partition + SlapOrders + pallets + step)
  └─ __skip_fixed_decisions (if autoplay)
```

### Key Finding: Triple Construction

Every reset involves **three** constructor runs:
1. `SlapCore.__init__` (new core)
2. `SlapCore.reset` → `self.__init__()` (rebuilds everything)
3. `__skip_fixed_decisions` (replays events)

---

## 2. Performance Bottlenecks

### Measured Costs (crossstacks_bm, the RL trainer use case)

| Component | Time | % of Reset |
|-----------|------|-----------|
| `SlapCore.__init__` (RouteManager + State) | 226 ms | 37% |
| `__skip_fixed_decisions` (autoplay) | 102 ms | 67% |
| `_add_initial_pallets` | 5 ms | 1% |
| `select_partition` (disk I/O) | 12 ms | 2% |
| `step_no_action` | <1 ms | <1% |
| **Total** | **~606 ms** | |

### RouteManager is the Dominant Construction Cost

The `RouteManager` constructor either:
1. Computes Floyd-Warshall on the warehouse layout (first run)
2. Loads `.npy` cache files from disk (subsequent runs)

For crossstacks_bm, the distance matrix is large (~185 ms load time).
This is rebuilt on every reset because `SlapCore.reset()` calls `self.__init__()`.

### `__skip_fixed_decisions` is the Dominant Reset Cost

For config 9 (3 converters: BatchFIFO + ClosestOpenLocation + FixedChargePolicy):
- The agent only sees `charging_check` decisions
- All delivery/retrieval decisions are autoplaid
- `__skip_fixed_decisions` replays through all delivery/retrieval events
- This accounts for **67%** of reset time

This is the fundamental bottleneck: the simulation must replay through
hundreds of events to reach the first charging decision point.

---

## 3. Defects Found & Fixed

### C12: `create_retrieval_order` List Mutation During Iteration

**Location**: `core.py:271-274`, `gen_orders.py:147-149`

**Bug**: Mutating a list while iterating over it skips elements:
```python
possible_skus = [sku for sku in range(1, self.orders.n_SKUs + 1)]
for j in possible_skus:          # iterating
    if sku_counts[j] == 0:
        possible_skus.remove(j)  # mutating → skips elements
```

**Impact**: Wrong SKU selection, potential `KeyError` on empty list.

**Fix**: Use list comprehension filter:
```python
possible_skus = [sku for sku in range(1, self.orders.n_SKUs + 1)
                 if sku_counts[sku] > 0]
```

### S9: Unguarded Print Statements

**Locations**: `core_state_agv_manager.py:130`, `core.py:865`

**Bug**: `print(self.n_charging_stations)` and pallet placement progress
prints run unconditionally, spamming stdout during RL training.

**Fix**: Guard with `if self.verbose:` or `if getattr(p, 'verbose', False):`

---

## 4. Optimizations Applied

### RouteManager Reuse (6.7× speedup)

**Problem**: `SlapCore.reset()` called `self.__init__()`, rebuilding the
RouteManager (Floyd-Warshall / .npy load) on every reset.

**Solution**:
1. Added `route_manager` parameter to `State.__init__` — if provided, reuse it
2. Added `SlapCore._reinit_state()` — resets mutable state, preserves RouteManager
3. Changed `SlapCore.reset()` to call `_reinit_state()` instead of `self.__init__()`
4. Changed `SlapEnv.reset()` to reuse existing `SlapCore` instead of creating new one

**Result**: `SlapEnv.reset()` 606 ms → 90 ms (crossstacks_bm)

### Partition Caching

**Problem**: `select_partition` reloaded layout/orders/SKUs from disk every reset.

**Solution**: Added `_partition_cache` dict on `SimulationParameters` keyed by
partition index. `select_partition` checks cache first.

**Result**: Eliminated ~12 ms disk I/O per reset.

**Caveat**: `initial_pallets_sku_counts` is mutated by `SlapCore.SKU_counts` during
simulation. Cache returns a `.copy()` to prevent corruption.

### Configurable Initial Batteries

**Usage**:
```python
env.reset(options={'initial_batteries': 20})  # all AGVs at 20%
env.reset(options={'initial_batteries': [10, 50, 90]})  # per-AGV
```

Applied after reset completes, directly modifies AGV battery values.

---

## 5. Technical Limitations

### Multi-Partition Layout Bug (Pre-existing)

**Problem**: `SlapCore.reset()` creates `State` with the current `params.layout`,
then calls `select_partition()` which may change `params.layout`. The `State.S`
matrix is already built with the old layout.

**Impact**: Multi-partition use cases with different layouts would have stale
storage matrices. Single-partition use cases (our RL training) are unaffected.

**Status**: Not fixed — out of scope, not demonstrated in our use case.

### `UseCasePartition.layout` is a Class Attribute

**Problem**: `UseCasePartition.layout` is a class-level attribute, shared across
all instances. If multiple use cases are loaded, the last-loaded layout overwrites
previous ones.

**Impact**: Only affects multi-use-case scenarios. Single-use-case RL training is fine.

**Status**: Pre-existing, not fixed.

### Event-State Interdependencies (Blocks Snapshot/Restore)

**Problem**: Events (`Charging`, `DeliverySecondLeg`, etc.) hold references to:
- `State` objects (for route lookup, matrix updates)
- `Order` objects (for SKU, batch info)
- `Route` objects (for path indices)
- `AgvManager` objects (for charging station booking)

These references become stale after restoring matrices/AGV states, causing
assertion failures and incorrect behavior.

**Attempted Solutions**:
1. Deep copy events → stale state references still break
2. Regenerate events from order list → works but requires full `step_no_action` replay
3. Partial restore (matrices + AGVs only) → diverges from original trajectory

**Status**: Snapshot/restore removed. Not feasible without major simulator refactoring.

**Future Path**: To enable snapshot/restore for simulation search:
1. Events must be serializable to/from pure data (no state references)
2. Event handlers must accept external state (not `self.state`)
3. `State` must be reconstructible from a snapshot dict
4. All inter-object references must be rebuildable

This is a significant architectural change that would require:
- Separating event data from event behavior
- Making `State` a pure data container
- Injecting state into event handlers at dispatch time

### `__skip_fixed_decisions` Replay Bottleneck

**Problem**: The autoplay through delivery/retrieval events is necessary because
the agent only sees charging decisions. There's no way to skip this replay.

**Impact**: 67% of reset time is spent replaying events the agent doesn't control.

**Potential Solutions**:
1. **Pre-compute autoplay trajectory**: Save the sequence of delivery/retrieval
   decisions and replay them without full event handling. Requires deterministic
   autoplay (no RNG in storage/retrieval policies).
2. **Separate charging simulation**: Run a simplified simulation that only handles
   charging decisions, skipping delivery/retrieval event processing.
3. **Event batching**: Process multiple events in bulk, only materializing state
   at charging decision points.

**Status**: Not implemented. Would require significant changes to the event loop.

### RNG Coupling

**Problem**: `SlapCore.rng` is used for:
1. Order generation (if `generate_orders=True`)
2. Initial pallet placement
3. AGV position randomization
4. Various simulation decisions

Changing one aspect (e.g., pallet placement strategy) affects downstream RNG draws.

**Impact**: Non-reproducible experiments when varying initial conditions.

**Potential Fix**: Separate RNG streams for pallet placement, order generation,
and simulation decisions.

**Status**: Not implemented. Low priority for current use case.

---

## 6. Current Reset Performance

| Use Case | Before | After | Speedup |
|----------|--------|-------|---------|
| minislap (config 4) | 130 ms | 110 ms | 1.2× |
| crossstacks_bm (config 9) | 606 ms | 90 ms | 6.7× |

The speedup is larger for crossstacks_bm because the RouteManager cache load
(185 ms) is a larger fraction of the total reset time.

### RL Training Impact

For 50K training steps (~300 episodes for crossstacks_bm):
- **Before**: 300 × 606 ms = 3 minutes of reset time
- **After**: 300 × 90 ms = 27 seconds of reset time
- **Saved**: ~2.5 minutes per training run

---

## 7. Recommendations for Future Work

### High Priority

1. **Pre-compute autoplay trajectory**: Save the sequence of delivery/retrieval
   decisions during the first reset, then replay them without full event handling
   on subsequent resets. This could eliminate the 67% `__skip_fixed_decisions` cost.

2. **Separate RNG streams**: Enable reproducible experiments when varying initial
   conditions (batteries, storage layout, etc.).

### Medium Priority

3. **Event serialization**: Make events serializable to/from pure data. This would
   enable snapshot/restore for simulation search (lookaheads, MCTS, etc.).

4. **Multi-partition layout fix**: Ensure `State.S` is rebuilt after `select_partition`
   changes the layout.

### Low Priority

5. **`UseCasePartition.layout` instance attribute**: Move from class attribute to
   instance attribute to support multi-use-case scenarios.

6. **Initial storage matrix option**: Allow specifying a pre-filled storage matrix
   to skip `_add_initial_pallets` entirely.

---

## 8. Files Modified

| File | Changes |
|------|---------|
| `core.py` | `_reinit_state()`, `reset()` uses it, `_add_initial_pallets` verbose guard |
| `core_state.py` | `State.__init__` accepts optional `route_manager` |
| `interface.py` | `reset()` reuses `SlapCore`, `initial_batteries` option |
| `interface_templates.py` | `_partition_cache`, `_load_partition_data()`, `select_partition` uses cache |
| `core_state_agv_manager.py` | `print(n_charging_stations)` verbose guard |
| `gen_orders.py` | Fixed list mutation bug |
| `tests/test_smoke.py` | Tests for RouteManager reuse, partition cache, initial batteries |

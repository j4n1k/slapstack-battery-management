# Simulation Flow — `slapstack-battery-management`

This documents the **observed** event/decision state machine of the simulator,
with concrete class/function references. "Observed" = verified by reading code
and running `minislap`; "intended" = stated in README/`RL_CHARGING_ANALYSIS.md`
but not verified here.

Source files (all under `1_environment/slapstack/slapstack/`):
`interface.py` (`SlapEnv`), `core.py` (`SlapCore`, `SlapOrders`),
`core_events.py` (events, `EventManager`), `core_state_agv_manager.py`
(`AGV`, `AgvManager`).

---

## 1. Event progression inside `SlapCore`

`SlapCore` holds a time-sorted heap `events.running` (`EventManager`,
`core_events.py:1147`) of `Event` objects. Two entry points mutate state:

- `SlapCore.step(raw_action)` (`core.py:495`) — called when an external decision
  is required. It `unravel`s the action, builds the appropriate event from the
  current `decision_mode`, adds it, logs, then calls `step_no_action()`.
- `SlapCore.step_no_action()` (`core.py:281`) — the engine. It pops events from
  the heap (or from queued delivery/retrieval orders when an AGV is free) and
  calls `handle_event_and_update_env(next_event)` (`core.py:431`) until either
  an action is needed (`action_needed=True`) or the simulation has ended.

`handle_event_and_update_env` (`core.py:431`):
1. If the event is a current travel event, remove it from `current_travel`.
2. `elapsed_time = next_event.time - state.time`; `trackers.update_time`.
3. `process_travel_events(elapsed_time)` (`core.py:789`) — only does partial-path
   updates if `params.update_partial_paths` (default off).
4. Dispatch `next_event.handle(state[, core])` → returns `EventHandleInfo`
   (action_needed, event_to_add, travel_event_to_add, queued_*_order_to_add,
   queued_charging_event_to_add).
5. `events.add_current_events(...)` integrates the returned events.
6. `update_prev_event_and_curr_order(next_event, ...)` (`core.py:728`) sets
   `decision_mode` and `previous_event` based on the event type.
7. `n_silent_steps += 1`; `logger.log_state()`.

Termination: `SlapCore.__has_ended` (`core.py:551`) returns `(state, True)` if
`events.all_orders_complete()` (prints `Avg ST: ...`) or if `step_no_action()`
returned `True` (overfull/unservicable → prints a WARNING). Otherwise
`(state, False)`.

Order types: `Delivery`, `Retrieval` (orders, in heap). Travel types:
`DeliveryFirstLeg`, `DeliverySecondLeg`, `RetrievalFirstLeg`,
`RetrievalSecondLeg`, `Relocation`, `ChargingFirstLeg`, `Charging` (event, not
travel), `GoChargingCheck` (event).

---

## 2. Where `SlapEnv` performs autoplay

`SlapEnv.__skip_fixed_decisions(done)` (`interface.py:255`) loops while
`autoplay()` and not done, dispatching each fixed decision to the first
matching strategy:

- `current_order == "delivery"` → `storage_strategies[0].get_action`
- `current_order == "retrieval"` → `retrieval_strategies[0].get_action`
- `current_order == "charging_check"` → `go_charging_strategies[0].get_action`
  (or `agv_manager.charge_needed(...)` if none)
- `current_order == "charging"` → `charging_strategies[0].get_action`

It is called:
- at the end of `SlapEnv.__init__` (if `autoplay()`) — to advance past fixed
  init decisions;
- at the end of `SlapEnv.reset` (if `autoplay()`);
- inside `SlapEnv.step` (`interface.py:124` no-output-converter path, and
  `interface.py:141` output-converter path) after each agent decision.

`autoplay()` (`interface.py:315`) returns True for:
- delivery + config ∈ {3,4,5,9};
- retrieval + config ∈ {1,4,7,9};
- charging_check + config 4;
- charging + config 9.

For the trainer's config 4 with an `output_converter`, **delivery, retrieval,
and charging_check are all autoplayed**; only `charging` is surfaced to the
agent (verified on minislap: every observed decision was `charging`).

---

## 3. Every possible `decision_mode`

Set in `update_prev_event_and_curr_order` (`core.py:728-784`) and
`SlapCore.step` (`core.py:507-521`):

| `decision_mode` | Set by | Meaning |
|---|---|---|
| `"delivery"` | `Delivery`/`DeliveryFirstLeg`/`DeliverySecondLeg` handled | Choose a storage location for the pallet being delivered. |
| `"retrieval"` | `Retrieval`/`RetrievalFirstLeg`/`RetrievalSecondLeg` handled | Choose which pallet/SKU to retrieve. |
| `"charging_check"` | `GoChargingCheck` handled | Decide whether the just-released AGV should go charge (and, in combined config, for how long). |
| `"charging"` | `ChargingFirstLeg` handled | Decide the charging duration / target threshold for an AGV that just arrived at a charging station. |

Default at construction: `decision_mode = "delivery"` (`core.py:113`).
Note `state.decision_mode` is also set to `"charging"` on `ChargingFirstLeg`
(`core.py:772`) but not for the other modes (asymmetric).

---

## 4. Expected action type and shape for each decision mode

`SlapEnv.step(action)` (`interface.py:109`) stores `last_action_taken`, then
calls `__transform_action(action)` (`interface.py:450`) which branches on
`decision_mode` and `strategy_configuration`. The transformed action is passed
to `SlapCore.step(direct_action)`, which `unravel`s it into a 3D tuple via
`unravel(raw_action, params.shape)` (`core.py:503`) **except** for charging
modes which use the raw value.

| decision_mode | strategy config | agent action | `__transform_*` returns | consumed as |
|---|---|---|---|---|
| delivery | 4 (fixed storage) | int (index into `Discrete`) | `storage_strategies[0].get_action(state)` → 3D tuple | `unravel`ed location |
| retrieval | 4 (fixed retrieval) | int | `retrieval_strategies[0].get_action(state)` → tuple | location |
| charging_check | 4 (RL go_charging) | int (0..len(thresholds)-1) | `__transform_a_fixed_storage_fixed_retrieval` (`interface.py:540`): if `len(thresholds)>2` returns a charging_duration (float); if `len==2` returns the raw int | `__create_event_on_charging_check` (`core.py:686`) treats `!=0` (or battery<20) as "go charge"; `action>1` sets `fixed_charging_duration = action + to_add` |
| charging | 4 (RL duration) | int (index into thresholds) | `__transform_a_fixed_storage_fixed_retrieval` (`interface.py:524`): `threshold = charging_thresholds[agent_action]`; `charging_duration = (threshold - agv.battery)/charging_rate` | `__create_event_on_cs_arrival` (`core.py:656`) builds a `Charging` event with that duration (overridden by `prev_e.fixed_charging_duration` if set) |

Without an `output_converter`, charging/charging_check instead route through
`__transform_a_charging_duration` (`interface.py:588`) which returns the raw
action unchanged.

Caveat: for `charging` mode, `threshold = charging_thresholds[agent_action]`
can be **less than or equal to** the current battery, yielding a **negative
`charging_duration`**. The mask (`interface.py:668`) prevents this only on the
general Discrete branch, not on the 2-action branch (`interface.py:662`).
See findings.

---

## 5. Transition from charging check to charging

1. A `RetrievalSecondLeg` or `DeliverySecondLeg` completes and releases the AGV.
   Instead of immediately creating a `Relocation`, it creates a
   `GoChargingCheck(self.time, state, self.last_node, self.agv_id, core)`
   (`core_events.py:689` and `core_events.py:860`).
2. `GoChargingCheck.__init__` (`core_events.py:1120`) books the AGV
   (`book_agv(... "charging_check", ...)`), asserts it is not free.
3. `GoChargingCheck.handle` (`core_events.py:1141`) returns
   `EventHandleInfo(True, ...)` → `action_needed=True` → `step_no_action` stops
   and control returns to the agent with `decision_mode="charging_check"`
   (`update_prev_event_and_curr_order`, `core.py:774`).
4. Agent action → `SlapCore.step` → `__create_event_on_charging_check(action)`
   (`core.py:686`):
   - if `action != 0 or agv.battery < 20`: mark `agv.charging_needed=True`,
     `n_charging_agvs += 1`, pick a CS via `get_charging_station`, compute travel
     time and a `to_add` depletion correction, and create a `ChargingFirstLeg`
     (with `fixed_charging_duration` if `action>1`).
   - if `action == 0` (and battery ≥ 20): `release_agv` + create a `Relocation`.
5. `ChargingFirstLeg` is a `Travel`; when it is later handled it books the CS
   and returns `action_needed=True` → `update_prev_event_and_curr_order` sets
   `decision_mode="charging"` and `previous_event = ChargingFirstLeg`
   (`core.py:769`). Now the agent is asked for the charging duration.

So the chain is:
`Retrieval/DeliverySecondLeg → GoChargingCheck (charging_check) → ChargingFirstLeg
(travel to CS) → (charging decision) → Charging → Relocation`.

---

## 6. Travel to a charging station

`ChargingFirstLeg` (`core_events.py:947`) subclasses `Travel`. On construction
it `book_agv(... charging_booking=True)` (`core_events.py:971`) and
`log_travel_to_cs` (`core_events.py:978`); it asserts `agv.battery > 10` and
that the AGV is not free. While travelling, `Travel.handle` depletes the
battery (`deplete_battery` unloaded, `core_events.py:353`). On arrival,
`ChargingFirstLeg.handle` (`core_events.py:983`):
- `release_travel_to_cs` (removes from `travel_to_charging_stations`);
- `update_v_matrix`, `remove_route`;
- asserts `last_node` is a `CHARGING_STATION` tile;
- `book_charging_station(last_node, agv)` (adds to `booked_charging_stations`);
- returns `EventHandleInfo(True, ...)` → triggers the `charging` decision.

The CS is chosen by `AgvManager.get_charging_station`
(`core_state_agv_manager.py:506`): a free CS (`free_charging_stations`) closest
to the AGV, else the least-queued CS (`queued_charging_events`).

---

## 7. Charging queue handling

`SlapCore.__create_event_on_cs_arrival(action)` (`core.py:656`):
- if `prev_e.fixed_charging_duration` is set, use it as the duration;
- build a `Charging(possible_start, ...)` event; `possible_start = state.time`
  unless the CS queue already has events, in which case
  `possible_start = queue[-1].time`;
- append the `Charging` event to `queued_charging_events[prev_e.last_node]`;
- if `booked_charging_stations[cs]` has more than one AGV (queue length > 1),
  return `None` (i.e. **do not push to the heap yet** — the event waits in the
  queue); else return the `Charging` event to be added to the heap.

So only the head-of-queue charging event lives in the heap; queued ones are
admitted when the current one finishes (see `forced_handle`, `core_events.py:1030`).

---

## 8. Charging completion and AGV release

`Charging.handle` (`core_events.py:1083`) (when not intercepted):
- computes `target_battery = charging_duration*charging_rate + agv.battery`;
- calls `forced_handle(state, target_battery)` (`core_events.py:1030`):
  - `agv.n_charging_stops += 1`; `release_agv(cs_pos, state.time, agv_id)`;
  - `agv.battery = target_battery`; `agv.charging_needed = False`;
  - `n_charging_agvs -= 1`; `release_charging_station(cs_pos, agv)`;
  - `popleft()` the current event from `queued_charging_events[cs_pos]`;
  - if the queue still has events, take its head as `next_charging_event`,
    resetting its `start_time`/`time` to `state.time` if it was in the future;
  - `update_trackers_on_charging_end()`; return `(Relocation, next_charging_event)`.
- returns `EventHandleInfo(False, travel=Relocation, travel_event=Relocation,
  queued_charging_event=next_charging_event)`.

`interrupt_charging` / `interrupt_charging_test` (`core.py:367,381`) can
preempt a charging AGV whose projected target ≥ 50 when
`params.interrupt_charging_mode` is set (used to free AGVs when no free AGVs and
queued orders exist).

Release invariants (observed, see findings for failures):
- `release_agv` (`core_state_agv_manager.py:426`) updates `free_agv_positions`,
  `n_busy_agvs`/`n_free_agvs`, resets `available_forks`.
- `release_charging_station` (`core_state_agv_manager.py:533`) pops from
  `booked_charging_stations` and re-adds to `free_charging_stations` when empty.
- `AGV.log_release` (`core_state_agv_manager.py:56`) sets `free=True` and, if
  `charging_needed` was true, clears `charging`, increments `n_charging_stops`,
  resets `util_since_last_charge`/`orders_since_last_charge`.

---

## 9. Simulation termination

- Normal end: `events.all_orders_complete()` → `state.done=True`, prints
  `Avg ST: ...`, returns `(state, True)` (`core.py:557`).
- Premature end: `step_no_action()` returns True when the heap is empty and no
  queued orders are serviceable (`core.py:344`), or `LoopControl.stop_prematurely`
  (`experiment_commons.py:295`) triggers when `n_queued_delivery_orders>240` or
  `n_queued_retrieval_orders>330`.
- `SlapEnv.step` returns `(obs, reward, done=False_terminated, truncated=False,
  info={})` (5-tuple). Note: it always puts `done` into the `terminated`
  position and `False` into `truncated`; there is no time-limit truncation
  despite `max_episode_steps` being stored (`interface.py:43`). See findings.

---

## 10. Observed vs intended

Observed (verified):
- Config 4 with `output_converter` exposes only `charging` decisions to the
  agent; delivery/retrieval/charging_check are autoplayed. (Run on minislap.)
- `GoChargingCheck` is created at the end of every `Retrieval/DeliverySecondLeg`
  that releases the AGV (`core_events.py:689,860`).
- Battery depletes below the 20% trigger during travel to the CS (minislap run
  showed AGVs arriving at ~18.5–19.x).
- Charging target is computed at decision time from the battery then; the
  `to_add` correction in `__create_event_on_charging_check` accounts for travel
  depletion only when `action>1`.

Intended (per README / `RL_CHARGING_ANALYSIS.md`, not all verified):
- `charging_check` triggered "after delivery/retrieval completes, battery<20
  forces charge" — verified the trigger; the "battery<20 forces" is enforced in
  `__create_event_on_charging_check` (`action != 0 or agv.battery < 20`),
  not in the GoChargingCheck creation (which is unconditional).
- `RL_CHARGING_ANALYSIS.md` references event names like "ChargingSecondLeg" —
  **no such class exists**; the charging completion event is named `Charging`
  (`core_events.py:1004`). See findings (docs refer to nonexistent event class).
- The analysis doc lists 10 strategy configurations (0..9) but
  `__setup_strategy_config` defines 0..9 (10 values) — consistent — though the
  doc's prose sometimes says "11 integer values".

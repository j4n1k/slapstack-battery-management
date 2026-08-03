# Battery Model and Charging Mechanics

> **Shared document**: This describes the simulation's battery model, which
> applies to both `crossstacks_bm` and `wepastacks_bm`.  Use-case-specific
> parameters and diagnostics are in `docs/rl/crossstacks_battery_management.md`
> and `docs/rl/wepastacks_battery_management.md`.

## Battery capacity and units

`battery_capacity` is a simulation parameter in **ampere-hours (Ah)**.
Default is 80 Ah.  CrossStacks uses 100 Ah, WEPAStacks uses 52 Ah.

`agv.battery` is stored as a **0–100 percentage** of the configured capacity
(initialised to 100 at reset, capped at 100 when charging, floored at 0 when
depleting).  So `agv.battery = 50` means "50 % of the configured Ah capacity
remaining."

The consumption and charging rates are scaled by capacity
(`interface_templates.py:124-129`):

```
consumption_rate_unloaded = (battery_consumption_h / 3600 / battery_capacity) * 100
consumption_rate_loaded   = (battery_consumption_loaded_h / 3600 / battery_capacity) * 100
charging_rate             = (battery_charging_h / 3600 / battery_capacity) * 100
```

All rates are in **percentage-points per second**.  Defaults:
- `battery_consumption_h = 10` Ah/h (unloaded travel)
- `battery_consumption_loaded_h = 20` Ah/h (loaded travel)
- `battery_charging_h = 80` Ah/h

| Capacity | Unloaded rate | Loaded rate | Charging rate |
|----------|---------------|-------------|----------------|
| 100 Ah | 0.00278 %/s | 0.00556 %/s | 0.0222 %/s |
| 52 Ah | 0.00534 %/s | 0.01068 %/s | 0.0427 %/s |

Higher capacity → slower depletion → less frequent charging needed.
**Capacity is a configurable parameter**, not a fixed property of a use case.
CrossStacks with 100 Ah depletes ~2× slower than WEPAStacks with 52 Ah, but
CrossStacks could be configured with 52 Ah to create stronger depletion
pressure.

## Decision timing

A `charging_check` decision is triggered after **every order completion**
(delivery or retrieval).  At this point the RL agent chooses an action
(`core_events.py:693`, `core_events.py:864` → `GoChargingCheck` event).

## Action semantics

The action space is a discrete index into `charging_thresholds`:

| Action | Meaning |
|--------|---------|
| 0 | Don't charge — AGV returns to work |
| i > 0 | Travel to a charging station and charge until `agv.battery` reaches `charging_thresholds[i]` |

With CrossStacks thresholds `[0, 30, 40, 50, 60, 70, 80, 90, 100]`:
- Action 0 = don't charge
- Action 1 = charge to 30
- Action 8 = charge to 100

With WEPAStacks thresholds `[0, 40, 50, 60, 70, 80]`:
- Action 0 = don't charge
- Action 1 = charge to 40
- Action 5 = charge to 80

The 0 prefix in `charging_thresholds` is required so that the action mask
(`(thresholds == 0) | (thresholds > battery)`) always makes action 0 valid
when battery > 20.

## Emergency charging (battery ≤ 20)

There are two safety mechanisms that force charging when battery is low:

1. **Action mask** (`interface.py:628-631`): when `battery_level <= 20`,
   `mask[0] = False` — action 0 is masked out.  The RL agent **must** choose
   a charging threshold.  This applies during training (MaskablePPO uses
   `env.valid_action_mask()`).

2. **Simulation override** (`core.py:722`): `if action != 0 or
   prev_e.agv.battery < 20:` — even if action 0 is returned (e.g., by a
   diagnostic script that bypasses the mask), the simulation forces the AGV
   to travel to a charging station when `battery < 20`.

**"Never-charge" in the diagnostics is a misnomer.**  The diagnostic policy
`lambda obs, env: 0` (always action 0) does NOT mean the AGV never charges.
It means: "don't proactively charge; only charge when battery drops below 20
(emergency level)."  The correct name is **emergency-only charging**.

## Charging station capacity

Charging stations have a queue.  If all stations are occupied, the AGV waits
at the closest station.  Multiple AGVs can queue at the same station.

## What "always-charge" means

The "always-charge" diagnostic policy returns the maximum threshold index on
every decision.  This means: after **every** order completion, the AGV travels
to a charging station and charges to the maximum threshold.  This removes the
AGV from the fleet after every order, causing catastrophic throughput loss
(23 900 s vs 864 s emergency-only on WEPAStacks pt=3 — a 28× degradation).

## Trade-off shape: asymmetric, not U-shaped

The diagnostic results show a **highly asymmetric** trade-off, not a
symmetric U-shape:

| Policy | WEPAStacks pt=3 Avg ST | Relative to best |
|--------|------------------------|------------------|
| HighLow(20,40) | 570 s | 1.0× (best) |
| FixedTh(20,40) | 698 s | 1.2× |
| FixedTh(20,max) | 764 s | 1.3× |
| Emergency-only | 864 s | 1.5× |
| Always-charge | 23 900 s | 42× |

- **Under-charging** (emergency-only vs. best): 1.5× degradation — moderate.
- **Over-charging** (best vs. always-charge): 42× degradation — catastrophic.

The primary learning signal is **avoid over-charging** (don't send AGVs to
chargers too often).  The secondary signal is **find a good proactive
threshold** (570 s vs. 864 s — a 34 % improvement from smart proactive
charging).

## Reassessment of learning potential

### CrossStacks

The earlier claim that "CrossStacks has no learning signal because battery=100
lasts the full episode" was **wrong**.  The battery capacity is a configurable
parameter.  With `battery_capacity=100` Ah, depletion is slow and the
emergency-only baseline nearly matches the best fixed policy.  But with a
lower capacity (e.g., 52 Ah or less), CrossStacks would also face depletion
pressure and the trade-off would sharpen.

The learning potential depends on the **configured capacity**, not the use
case itself.  CrossStacks with `battery_capacity=52` would have a similar
depletion rate to WEPAStacks and a similar (but not identical — different
layout, fleet, storage policy) trade-off.

### WEPAStacks

With `battery_capacity=52` Ah, the trade-off is clear:
- Emergency-only is 1.5× worse than the best fixed policy.
- Always-charge is 42× worse.
- The agent must learn: (1) don't over-charge (primary), (2) proactively
  charge before battery hits 20 (secondary, 34 % improvement available).

The learning signal is dominated by the **cost of over-charging**.  The
reward for finding the optimal proactive threshold is modest (570 vs 864 s)
compared to the penalty for over-charging (23 900 s).

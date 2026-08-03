# Flow-Time Reward (Setting 8)

> **Shared document**: This reward formulation applies to both `crossstacks_bm`
> and `wepastacks_bm`.  Use-case-specific diagnostics and training setups are
> in `docs/rl/crossstacks_battery_management.md` and
> `docs/rl/wepastacks_battery_management.md` respectively.

## Service-Time Definition

For each order $i \in O$, the service time $ST_i$ is the difference between
its completion time and its arrival time:

$$ST_i = t^{completion}_i - t^{arrival}_i$$

The average service time over all completed orders is:

$$ST_{avg} = \frac{1}{|O|} \sum_{i \in O} ST_i
           = \frac{1}{|O|} \sum_{i \in O} (t^{completion}_i - t^{arrival}_i)$$

## The Unfinished-Order-Time Identity

Let $n_{active}(t)$ be the number of orders that have arrived but not yet
completed at simulation time $t$.  The total service time can be expressed
as the integral of active orders over time:

$$\sum_{i \in O} ST_i = \int_0^{t_{end}} n_{active}(t) \, dt$$

**Proof**: Each order $i$ contributes 1 to $n_{active}(t)$ for exactly the
interval $[t^{arrival}_i, t^{completion}_i)$.  Integrating over $t$ yields
the sum of all interval lengths, which is $\sum_i ST_i$.

## Event-Level Implementation in SLAPStack

SLAPStack is a discrete-event simulation.  Between RL decisions, the
simulation processes multiple events (travel completions, order arrivals,
charging, etc.).  The flow-time area is accumulated at **every** simulation
time advance, not just at RL decision points.

### Accumulation

In `handle_event_and_update_env` (`core.py`), before each event is handled:

```python
old_state_time = self.state.time
n_active_before = self.state.trackers.n_active_orders
# ... event is handled (may advance state.time) ...
delta_state_time = self.state.time - old_state_time
if delta_state_time > 0:
    self.state.trackers.flow_time_area += n_active_before * delta_state_time
```

### Order counting

- `n_active_orders` is incremented in `Order.handle()` (first handle only,
  guarded by `_handled` flag) and decremented in
  `Trackers.update_on_order_completion()`.
- `State.time` only moves forward (via `Event.handle`), ensuring
  `delta_state_time >= 0` always.

### Why `State.time` not `Trackers.time`

`Trackers.time` follows raw `elapsed_time` which can be negative (queued
events have past arrival times).  `State.time` only advances forward.
Using `Trackers.time` causes a desync; using `State.time` guarantees
correct accumulation.

## Equality: Undiscounted Reward = Negative Average Service Time

The reward at each RL decision step is:

$$r_t = -\frac{\Delta A_t}{|O|}$$

where $\Delta A_t$ is the flow-time area accumulated between RL decisions
$t-1$ and $t$, and $|O|$ is the episode order count.

For a **completed** episode ($n_{active}(t_{end}) = 0$):

$$\sum_t r_t = -\frac{1}{|O|} \sum_t \Delta A_t = -\frac{1}{|O|}
  \int_0^{t_{end}} n_{active}(t) \, dt = -ST_{avg}$$

This holds **exactly**, with no approximation.

## Conditions

### Complete episodes

The identity holds exactly when:
- All orders complete: $n_{active}(t_{end}) = 0$
- No flow-time state leaks between episodes: `flow_time_area` and
  `n_active_orders` are reset in `Trackers.__init__` via `_reinit_state()`
- `episode_order_count` is set correctly from `state.params.n_orders`

### Incomplete episodes

For incomplete episodes, $\sum r_t = -\frac{A_{partial}}{|O|}$ where
$A_{partial}$ is the flow-time area up to termination.  This underestimates
the true average service time because orders still in progress have not
contributed their full service time yet.

## Constant Reward Scaling

The division by $|O|$ (episode order count) makes the reward scale
invariant to episode length.  The per-step reward magnitude decreases as
$|O|$ grows, but the sum remains $-ST_{avg}$ regardless of episode size.

## Effect of Discounting

With discount factor $\gamma < 1$:

$$G = \sum_t \gamma^t r_t$$

The discounting compresses the reward range:
- $\gamma = 1.0$: $G = -ST_{avg}$ (no compression)
- $\gamma = 0.99$: $G$ is heavily compressed for long episodes

For episodes with ~30,000 steps (WEPAStacks), $\gamma^{30000} \approx 0$,
meaning late-episode rewards are effectively ignored.  The policy ranking
is preserved (lower ST → higher return) but the signal-to-noise ratio
decreases.

### Gamma assessment (from diagnostics)

**CrossStacks pt=0** (~7,000 steps):
- $\gamma=1.0$: best-worst spread = 23,543
- $\gamma=0.99$: best-worst spread = 17.1

**WEPAStacks pt=3** (~37,000 steps):
- $\gamma=1.0$: best-worst spread = 23,036
- $\gamma=0.99$: best-worst spread = 0.0067

The compression at $\gamma=0.99$ is extreme for WEPAStacks.  The ranking is
preserved but the learning signal is weak.  **$\gamma=1.0$ is recommended**
for the flow-time reward to preserve signal strength.

## References

- Implementation: `1_environment/slapstack/slapstack/core.py`
  (`handle_event_and_update_env`)
- Trackers: `1_environment/slapstack/slapstack/core_state.py`
  (`Trackers.flow_time_area`, `n_active_orders`)
- Reward: `2_control/slapstack-controls/slapstack_controls/output_converters.py`
  (`calculate_reward`, setting 8)
- Tests: `tests/test_flow_time_reward.py` (4 tests, exact equality verified)
- Diagnostics: `experiments/diagnose_tradeoff.py`,
  `experiments/run_crossstacks_diag.py`, `experiments/run_wepastacks_diag.py`

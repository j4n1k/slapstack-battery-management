# RL Training Loop Investigation Plan

## Diagnosis: Why training is inconsistent

### Measured problems (crossstacks_bm, 7 AGVs, 4 CS, reward_setting=6, thresholds=[0,100])

| Metric | Value | Problem |
|--------|-------|---------|
| Episode length | ~7000 decisions | Very long |
| PPO n_steps | 512 | Only 7% of episode per update — can't see long-term effects |
| Reward mean (always-charge) | -0.9928 | Nearly constant |
| Reward std (always-charge) | 0.0679 | Almost no variance — agent can't distinguish good from bad |
| Reward 90th percentile | -1.0000 | 90% of rewards are identical |
| n_free_agvs (mean) | 0.05/7 | Almost never free — base reward term ≈ 0 |
| avg_battery_working | >0.8 always | Triggers penalty -1 for "over-charged" batteries |
| Queue at step 2000 | 1026 orders | Massive backlog, but reward doesn't capture it |

### Root causes

1. **Reward_setting=6 is degenerate**: The base term `n_free/n_agvs ≈ 0` (AGVs are always busy). The penalty `avg_battery_working > 0.8 → -1` fires on virtually every step (because always-charging keeps batteries full). The penalty `n_charging_agvs > 8` never fires (only 7 AGVs). Net: reward ≈ -1 always.

2. **n_steps=512 is far too small**: The episode has ~7000 decisions. PPO collects 512 steps per rollout, sees only 7% of the episode, and updates. The consequence of a charging decision at step 100 manifests at step 300-500 (AGV arrives at CS, charges, returns to circulation). With n_steps=512, the agent may see the effect — but barely.

3. **No terminal reward**: The actual KPI (average_service_time) is not in the per-step reward. The agent gets no direct signal about the episode outcome.

4. **Reward doesn't correlate with KPI**: A random policy gets mean=-0.93, always-charge gets -0.99. The random policy scores *higher* (less negative) despite being worse, because it sometimes skips charging (avoiding the avg_battery>0.8 penalty).

## Proposed reward: Potential-based shaping

### Design rationale

The agent makes one decision: "should this AGV go charge now?" The consequence is delayed — charging takes the AGV out of circulation for travel + charge time, but prevents depletion later. The reward must provide:
- Dense per-step signal (not just at episode end)
- High variance between good and bad decisions
- Correlation with the true KPI (service time)

**Potential-based shaping** preserves the optimal policy (Ng et al. 1999): `R_shaped = R_terminal + γΦ(s') - Φ(s)`. The potential Φ captures "how good is the fleet state" without biasing the optimal policy.

### The potential function

```
Φ(s) = w_avail * fleet_availability(s)
     + w_batt  * battery_safety(s)
     - w_queue * queue_pressure(s)
```

where:
- `fleet_availability = (n_free + n_busy) / n_agvs` (AGVs not charging = available for work)
- `battery_safety = clip(avg_battery_working / 40, 0, 1)` (0 below 40%, 1 at 40%+; sigmoid-like)
- `queue_pressure = total_queued_orders / (n_agvs * 50)` (normalized; 50 ≈ orders per AGV per hour)

### The shaped reward

```
R(s, a, s') = γ * Φ(s') - Φ(s)    [potential-based shaping]
```

No per-step terminal reward needed — the shaping provides dense feedback. If the true KPI should be incorporated, add a terminal bonus:

```
R_terminal = -avg_service_time / 3600    [at episode end only]
```

### Why this works

- **AGV starts charging** → fleet_availability drops → Φ drops → negative reward (immediate feedback for the cost of charging)
- **AGV finishes charging** → fleet_availability rises + battery_safety rises → Φ rises → positive reward
- **Queue grows while AGV charging** → queue_pressure rises → Φ drops → negative reward (captures the throughput cost)
- **Battery drops below 40** → battery_safety drops → Φ drops → negative reward (captures the depletion risk)
- **Optimal policy preserved** by the potential-based shaping theorem

### Expected reward variance

With 7 AGVs, each charging decision changes fleet_availability by ~1/7 ≈ 0.14. Over a queue range of 0-1000, queue changes of ~5-20 per step give queue_pressure changes of ~0.03-0.14. Battery safety changes discretely around the 40% threshold. Expected std: 0.05-0.15 per step — much higher than the current 0.068 (which is mostly noise around -1.0).

## Agent config changes

| Parameter | Current | Proposed | Reason |
|-----------|---------|----------|--------|
| n_steps | 512 | 4096 | See ~60% of episode per update; captures delayed charging effects |
| batch_size | 512 | 256 | More gradient updates per rollout with smaller batches |
| n_epochs | 1 | 4 | Re-use rollout data for better sample efficiency |
| net_arch | [64, 64] | [128, 128] | Better function approximation for 17 features |
| gamma | 0.99 (default) | 0.99 | Keep — long episodes need high discount |
| ent_coef | 0.0 (default) | 0.01 | Encourage exploration early; prevent premature convergence |
| gae_lambda | 0.95 (default) | 0.95 | Keep — standard for PPO |
| learning_rate | 0.0003 (default) | 0.0003 | Keep initially; tune if needed |

## Validation plan: proving a training signal exists

### Test 1: Reward separation between policies
Run 3 fixed policies (always-charge, never-charge, low-threshold) for 500 steps each. The shaped reward must produce **statistically distinct** mean rewards. If the reward can't separate known-good from known-bad policies, no learning signal exists.

### Test 2: Reward correlation with KPI
Run 10 random-policy episodes to completion. Compute correlation between cumulative shaped reward and final average_service_time. Must be negative (higher reward → lower service time) with |r| > 0.3.

### Test 3: Short training run with reward curve
Train MaskablePPO for 50K steps (≈10 rollouts) with the new reward and config. Plot mean episode reward over training. Must show upward trend (reward increasing) within 50K steps. If flat, the signal is too weak or the config is wrong.

### Test 4: Action distribution shift
After 50K steps, compare the action distribution to the initial uniform distribution. Must show non-uniform distribution (agent is learning preferences). If still uniform, no learning.

## Implementation steps

1. Implement `reward_setting=7` (potential-based shaping) in `FeatureConverterCharging.calculate_reward`
2. Write a test validating reward separation (Test 1 above)
3. Create a config override for the proposed PPO hyperparameters
4. Run Test 3 (short training) with WandB disabled
5. Analyze the training curve and action distribution
6. If signal exists, run full 4M-step training; if not, tune Φ weights or try DQN

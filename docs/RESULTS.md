# Results

Held-out evaluation under the harness in `HARNESS.md`. Every number is
**verified** (computed from the batch named beside it under
`Simu5G-python/results/`) unless marked **inferred**. Energy is J per 0.1 s
step. QoS pass means delivery ≥ 99% and p95 packet delay ≤ 150 ms.

## Fixed power (`sweep_v1`, metrics version 1)

Fixed `m` from 0 to 2 in steps of 0.05, on all 50 runs of both scenarios
(4100 episodes). Seeds matter more than anything else: on `Train-Multi`,
`m = 1.0` passes QoS on only 28 of 40 train runs, and every level up to 1.55
fails on at least one.

| Baseline (chosen on runs 0–39, scored on 40–49) | Simple `m` | Simple energy | Multi `m` | Multi energy | QoS pass |
|---|---|---|---|---|---|
| One level for both scenarios | 1.60 | 10.84 | 1.60 | 11.00 | 20/20 |
| One level per scenario | 1.00 | 7.62 | 1.60 | 11.00 | 20/20 |
| Lowest passing level per run (oracle, not a policy) | 0.085 mean | 3.39 | 0.745 mean | 6.53 | 20/20 |

The gap between the per-scenario level and the per-run oracle (7.62 to 3.39,
11.00 to 6.53) is what adapting to each run's radio conditions can save.

## Threshold controller (`rule_tune`, `rule_check`, `rule_test`, metrics version 2)

`rlserver.threshold`: raise `m` by 0.2 when loss > 1% or delay > 50 ms; after
10 calm ticks lower it by 0.05. Starts at 1.0. Chosen from six settings on runs
0–19, checked on 20–39 (40/40 pass), scored once on 40–49.

| Held-out runs 40–49 | Energy | QoS pass | Worst delivery | Worst p95 delay |
|---|---|---|---|---|
| `Train-Simple` | 4.51 | 10/10 | 99.4% | 24 ms |
| `Train-Multi` | 7.11 | 10/10 | 99.9% | 32 ms |

It uses 41% and 35% less energy than the best fixed level per scenario, with
no learning.

## Committed checkpoints (`committed_eval`, metrics version 1, greedy)

Each outputs one constant on every held-out run (within-episode spread of `m`
≤ 0.02). None passes QoS on all `Train-Multi` runs.

| Checkpoint | `m` | Simple energy | Simple pass | Multi energy | Multi pass | Worst Multi delivery |
|---|---|---|---|---|---|---|
| `ppo_stage1.pt` | 0.533 | 5.46 | 10/10 | 5.51 | 3/10 | 0.0% |
| `ppo_stage2.pt` | 1.161 | 8.39 | 10/10 | 8.51 | 9/10 | 94.4% |
| `dqn_stage1.pt` | 0.799 | 6.68 | 10/10 | 6.76 | 5/10 | 29.5% |
| `dqn_stage2.pt` | 0.900 | 7.15 | 10/10 | 7.24 | 6/10 | 53.0% |

## Learning agents, five seeds (`train_<agent>_v<metrics>`)

Each seed trains 200 episodes from scratch, alternating the two scenarios on
runs drawn from 0–39, then is scored greedy on runs 40–49. "Seeds all pass" counts
seeds that pass QoS on all 10 held-out runs of that scenario.

| Agent | Metrics | Scenario | Seeds all pass | Energy mean ± sd | QoS pass rate | Worst delivery | `m` spread in episode |
|---|---|---|---|---|---|---|---|
| `ppo` (dissertation) | 1 | Simple | 2/5 | 5.68 ± 1.21 | 94% | 98.1% | 0.000 |
| `ppo` (dissertation) | 1 | Multi | 0/5 | 6.12 ± 0.90 | 34% | 7.0% | 0.088 |
| `dqn` (dissertation) | 1 | Simple | 5/5 | 7.92 ± 2.25 | 100% | 99.6% | 0.030 |
| `dqn` (dissertation) | 1 | Multi | 2/5 | 8.02 ± 2.30 | 68% | 5.8% | 0.032 |
| `ppo2` (step 3 fixes) | 2 | Simple | 1/5 | 4.12 ± 0.56 | 88% | 55.6% | 0.116 |
| `ppo2` (step 3 fixes) | 2 | Multi | 4/5 | 9.70 ± 1.11 | 98% | 98.9% | 0.125 |
| `dqn2` (step 3 fixes) | 2 | Simple | 0/5 | 4.02 ± 0.66 | 62% | 90.2% | 0.196 |
| `dqn2` (step 3 fixes) | 2 | Multi | 0/5 | 7.18 ± 0.28 | 76% | 94.5% | 0.217 |

What this shows:

- Retrained from scratch under the harness, the dissertation's agents still
  output a constant per seed, and the constant depends on the seed (DQN: 0.50
  to 1.60). They do not use the state.
- With normalised observations and the version 2 measurements, both agents
  use the state. `ppo2` picks a different level per scenario (0.24 on Simple,
  1.36 on Multi) and moves within episodes. Neither yet meets QoS reliably, and
  neither beats the threshold controller.
- **Inferred:** the reward, not the learning, now limits them. The C++
  reward's loss tiers still pay for 1–3% loss, so its optimum sits below the
  99% delivery floor. Not yet tested.

Not yet separated: how much of the step-3 change comes from the agent fixes
and how much from the version 2 measurements. `train_ppo2_v1` and
`train_dqn2_v1` (new agents, old measurements) answer that.

## Ablation: new agents on the old measurements (`train_ppo2_v1`, `train_dqn2_v1`)

The same `rlserver` agents with metrics version 1, five seeds, held-out runs 40–49.

| Agent | Metrics | Scenario | Seeds all pass | Energy mean ± sd | QoS pass rate | Worst delivery |
|---|---|---|---|---|---|---|
| `ppo2` | 1 | Simple | 1/5 | 4.12 ± 0.62 | 88% | 44.7% |
| `ppo2` | 1 | Multi | 3/5 | 9.47 ± 0.75 | 92% | 98.0% |
| `dqn2` | 1 | Simple | 2/5 | 4.76 ± 1.98 | 84% | 59.9% |
| `dqn2` | 1 | Multi | 1/5 | 7.25 ± 1.22 | 68% | 39.2% |

**Inferred:** normalisation is what lets the agents use the state; `ppo2`
behaves much the same on either measurement version. Version 2 mainly lifts
DQN's worst case on `Train-Multi` (39% to 94.5% worst delivery).

## Step 4, round one (`s4_*`, metrics version 2, validation runs 30–39)

Three seeds per setting, 200 episodes on fit runs 0–29, greedy on runs 30–39.
Controller F on the same runs (`rule_check`): Simple 4.69, Multi 7.81, 20/20 pass.

| Setting | Simple energy | Simple seeds all pass | Multi energy | Multi seeds all pass |
|---|---|---|---|---|
| PPO, absolute `m`, `budget` reward | 5.00 | 0/3 | 10.43 | 3/3 |
| PPO, Δm per tick, `budget` reward | 4.26 | 0/3 | 10.25 | 3/3 |
| PPO, Δm per tick, C++ reward | 3.34 | 0/3 | 7.45 | 2/3 |
| DQN, Δm per tick, `budget` reward | 3.60 | 0/3 | 6.98 | 0/3 |

None beats the controller. Checks on these runs:

1. **They adapt per run.** Each policy's per-run mean `m` correlates 0.67–0.99
   with that run's lowest passing fixed level (controller: 0.85 and 0.94).
2. **They do not react to loss.** After a tick with more than 1% loss, the
   mean change in `m` over the next three ticks is between −0.09 and +0.04 in
   every failing episode; the controller adds 0.2 at once. On Simple run 33
   PPO (C++ reward) holds `m` near 0.4 through 505 lossy ticks.
3. **PPO is still improving at 200 episodes** (Multi energy 11.7 to 9.7 over
   the last 120 training episodes at 99.5% delivery); DQN has levelled off.
4. **PPO's exploration is large at the end of training:** about 0.07 change in
   `m` per tick from noise alone.

## Controller retune on the agents' split (`rule_fit`, `rule_val`)

Ten settings around F on fit runs 0–29, the best two then checked on runs 30–39.
I (hold 5) and G (step down 0.1) beat F on fit runs, 5.66 and 5.69 J/step
against 5.96 averaged over both scenarios, but each fails one validation Simple
run by a hair (98.9% and 99.0% delivery). F passes 20/20 and stays the bar:
4.69 (Simple) and 7.81 (Multi) J/step on runs 30–39.

## Step 4, round two (`r2_*`, validation runs 30–39)

One factor changed per batch from PPO with Δm per tick and the `budget` reward,
three seeds each.

| Setting | Simple energy | Simple seeds all pass | Multi energy | Multi seeds all pass | Δm in 3 ticks after loss > 1% |
|---|---|---|---|---|---|
| Base (round one) | 4.26 | 0/3 | 10.25 | 3/3 | |
| a: 400 episodes instead of 200 | 4.04 | 0/3 | 8.70 | 3/3 | +0.001 |
| b: last 3 observations stacked | 4.59 | 0/3 | 10.83 | 3/3 | +0.036 |
| c: steps up to +0.2, down to −0.05 | 3.89 | 0/3 | 6.86 | 0/3 | +0.003 |
| d: loss deadline 50 ms | 4.37 | 0/3 | 9.84 | 3/3 | 0.000 |

## Conclusion (stop rule reached)

No learned policy beats the threshold controller on the validation runs, so
none was scored on the held-out runs 40–49. The closest, 400 episodes (a),
passes every Multi run at 8.70 J/step against the controller's 7.81, and fails
QoS on some Simple runs for every seed.

What holds up, all verified:

- A fixed power level that is safe on every seed costs 7.62 (Simple) and
  11.00 (Multi) J/step. The dissertation's comparison used one seed and
  understated that bar.
- A threshold controller on the version 2 measurements meets QoS on every
  held-out run at 4.51 and 7.11 J/step, 41% and 35% below the best fixed level.
- With normalised observations the learning agents do adapt their power level
  to each run (correlation 0.67–0.99 with the run's lowest passing level), but
  in eight settings over two rounds none learned to raise power when loss
  appears, and that feedback is what the controller has and they lack.

**Inferred, not tested:** likely next steps would be a constrained objective
(Lagrangian PPO) that prices the 99% delivery floor directly, or a learned
correction on top of the controller. The second changes what "beats the
controller" means.

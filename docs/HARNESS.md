# Evaluation harness

How results are produced and scored from 28 November 2026 on. The
dissertation's own scripts (`run.sh`, `serverppo.py`, `serverdqn.py`,
`server_fixed.py`) are unchanged and still reproduce its numbers.

## What it does

`Simu5G-python/harness/` runs many episodes in parallel. Each job is one gym
server and a sequence of simulator runs on its own port, so about 13 jobs run
at once on this machine. Every batch writes to `Simu5G-python/results/<batch>/`
and starts by copying the bridge executable, its NED files, `omnetpp.ini` and
`demo.xml` into `pinned/`. A rebuild or an ini edit while a batch runs therefore
cannot mix two environments.

Scores come from the simulator's own counters, not from the observation, so
they stay comparable when the observation, the loss measure or the reward
changes. The harness turns on three extra recordings for this; recording does
not touch the random streams, and a harness run of fixed `m = 1` on
`Train-Multi` run 0 matches the committed `fixed_stage2_1.csv` in every column.

## Definitions

All of them live in `harness/config.py` and `harness/score.py`.

| Name | Definition |
|---|---|
| Train runs | Run indices 0–39 (`seed-set` = run index). Runs 0–3 were inspected while writing `MAP.md`, so they are on the train side |
| Held-out runs | Run indices 40–49. Nothing is chosen or tuned on them |
| Delivery | Bytes received / bytes generated over the episode, summed over every CBR app (`.sca`) |
| p95 delay | 95th percentile of every delivered packet's one-way delay (`cbrFrameDelay` vectors) |
| QoS pass | Delivery ≥ 99% and p95 delay ≤ 150 ms (ITU-T G.114) |
| Return | Sum of the C++ reward over every logged step, as in `MAP.md` |
| Energy | Mean `stepEnergyJ` over steps 1–600 (J per 0.1 s step) |
| Mbps/J | Mean throughput in Mbps over mean J per step, the dissertation's figure |

A seed of a learning agent is one training run with that Python seed. Its score
is the mean over the 20 held-out episodes (10 runs × 2 scenarios); spread is
reported across seeds, not across pooled episodes.

## Measurement versions

`GymConnection` takes `metricsVersion` (NED default 1).

| | Version 1 (dissertation) | Version 2 |
|---|---|---|
| Loss | Per-tick ratio of sent and received bytes | Per flow (sender to UE), frames not delivered within `lossDeadline` (100 ms) over the frames that reached it this tick |
| Delay | Mean over packets received in the tick, 0 if none | The same, raised to the age of the oldest undelivered frame while any active flow is starved |
| SINR | Uplink and downlink signals mixed | Downlink only, last value held |
| Observation | 8 values | The same 8, then offered load in bps |
| Zero-throughput penalty | Skips windows at 19.5–20.5 s and 39.5–40.5 s | Whenever a flow is starved |

Version 2 needs a server that accepts 9 values: `rlserver` (below). The
dissertation's servers accept only 8.

## Servers

`Simu5G-python/rlserver/` has one episode loop (`loop.py`) and one module per
policy:

| Module | Policy |
|---|---|
| `rlserver.fixed` | Constant `m` |
| `rlserver.threshold` | Raise `m` when loss or delay is over a limit, lower it slowly when calm |
| `rlserver.ppo` | The dissertation's PPO network, with normalised observations, time-limit bootstrapping, updates on whole episodes, a save every episode |
| `rlserver.dqn` | The dissertation's Double DQN network, with the same fixes; the replay keeps raw observations and normalises when it samples |

## Commands

Run from `Simu5G-python/`.

```bash
# Fixed-power sweep over every run, both scenarios
.venv/bin/python -m harness sweep --batch sweep_v1 --levels 0:2:0.05 --runs all

# Greedy evaluation of a checkpoint on the held-out runs
.venv/bin/python -m harness eval --batch committed_eval --ckpt ppo:ppo_stage2:$PWD/checkpoints/ppo_stage2.pt

# Five training seeds, 200 episodes each, then greedy evaluation of each seed
.venv/bin/python -m harness train --batch train_ppo2_v2 --agent ppo2 --metrics 2 --seeds 0,1,2,3,4 --episodes 200

# Threshold controller settings
.venv/bin/python -m harness rule --batch rule_tune --runs train --rule 'A:--up 0.2 --down 0.02 --hold 10'

# Tables: sweep, fixed baselines chosen on train runs and scored on held-out runs, agents
.venv/bin/python -m harness report --batch train_ppo2_v2 --sweep_batch sweep_v1
```

`--agent` takes `ppo` and `dqn` (the dissertation's servers) or `ppo2` and
`dqn2` (`rlserver`). A finished job is skipped when a batch is run again, so an
interrupted batch resumes where it stopped.

# System map

How the project works, what it needs to run, and where it falls short. Written
28 November 2026 from the dissertation, the poster, the code and the committed logs.
Each claim is marked **verified** (I ran or recomputed it) or **inferred** (read from
code, not yet tested).

## What the project claims

The dissertation asks whether an RL agent can cut a gNodeB's transmit power without
hurting QoS. It trains PPO (continuous) and Double DQN (21 bins) in Simu5G and compares
them with two fixed-power baselines.

Its own conclusion is mixed: RL beats full power, PPO beats DQN, but a fixed half-power
policy beats both in stage 2. It lists these limits: no held-out evaluation, unstable
training, a sensitive reward, a simple energy model and weak baselines. Stage 3
(mobility) was dropped from the evaluation as unreliable.

## How one step works

```
OMNeT++ process (one per episode)                     Python server (lives across episodes)
──────────────────────────────────                    ─────────────────────────────────────
GymConnection::initialize
  REQ connect tcp://127.0.0.1:5555  ── init ───────►  reset per-episode state
  subscribe to app and SINR signals
every tickInterval (0.1 s):
  updateEnergy()        energy of last interval
  read CBR byte and delay counters
  compute reward
  build obs[8]          ── step(obs, reward) ─────►   store (s, a, r, s'), maybe train
                        ◄─ action m in [0, 2] ─────   act(obs)
  applyMultiplier(m)    gnbPhy->setTxPowerDbm(...)
at 60 s:
  finish()              ── shutdown ──────────────►   PPO update, save checkpoint
```

- Transport is ZeroMQ REQ/REP with the veins-gym Protobuf messages. The simulator blocks
  on every reply and has no timeout.
- An episode is one OMNeT++ run of 60 s, so 600 steps. `run.sh` starts the server once,
  then starts the simulator once per episode.
- The reward is computed in C++, not in Python. Changing it means rebuilding the bridge.

## File map

| Path | What it is |
|---|---|
| `Simu5G-Gym/src/gym/GymConnection.cc` | The environment: signals, metrics, energy, reward, action. 629 lines, one class |
| `Simu5G-Gym/src/gym/GymEnergyConsumer.cc` | Reports the modelled power to INET's energy framework. Not used by the agent |
| `Simu5G-Gym/src/gym/protobuf/` | veins-gym messages: `.proto`, generated C++, and a copy of the Python module |
| `Simu5G-Gym/ned/` | `StandaloneGym` network, `GymGNodeB`, module declarations and energy defaults |
| `Simu5G-Gym/simulations/standalone/omnetpp.ini` | The only scenarios that exist: `Train-Simple`, `Train-Multi`, `Train-Mobile` |
| `Simu5G-Gym/src/Makefile`, `makefrag` | Tracked build files. Do not regenerate the Makefile |
| `Simu5G/` | Simu5G 1.4.2, vendored, with local edits (`gymPaused` in `VoipSender`, `setTxPowerDbm` in `LtePhyEnb` and `LtePhyUe`) |
| `Simu5G-python/serverppo.py` | PPO agent and server loop in one file |
| `Simu5G-python/serverdqn.py` | Double DQN agent and server loop in one file |
| `Simu5G-python/server_fixed.py` | Constant-action baseline |
| `Simu5G-python/run.sh` | Starts a server and N simulator runs. The main entry point |
| `Simu5G-python/run_fixed_multi.sh` | Runs the fixed baseline for actions 0, 1 and 2 |
| `Simu5G-python/plot_rollout.py` | All plots, 751 lines |
| `Simu5G-python/logs/`, `fixed_stage*.csv` | The logs behind the dissertation's Table 4 |
| `omnetpp-6.3.0/`, `inet/` | Third party, not in git. Installed by the setup below |

## The RL problem as built

**Observation** (8 raw values, no normalisation): throughput in bps, delay in s, jitter
in s, loss fraction, number of UEs, step energy in J, TX power in dBm, SINR in dB.

**Action**: multiplier `m` in [0, 2]. TX power is `txPowerMin + (m/2)(txPowerMax − txPowerMin)`
with min 0 dBm and max 46 dBm, so power is linear in dB: `m = 1` is 23 dBm, which is
0.5% of full RF power, not half.

**Energy** (`updateEnergy`), with α = m/2 and N UEs, per 0.1 s step:

```
P = 10 + 90α            base: pSleep + α(pActive − pSleep)
  + 20 + 2Nα            compute
  + 0.001 · 10^(dBm/10) transmit, in W
E = 0.1 · P
```

Energy depends on the action alone. The transmit term is 0.2 W at 23 dBm and 39.8 W at
46 dBm, so below about 40 dBm energy is a straight line in `m`. **Verified**: this gives
7.62 and 16.18 J for one UE and 7.72 and 16.38 J for two, the Table 4 values.

**Reward** (`handleMessage`): `Q = delay term + loss term + jitter term`, at most 1.75.
If `Q ≥ −1` the reward is `Q − E/10`, otherwise `Q − 1`. A further −1 applies when
throughput is zero outside the phase-change windows. The energy penalty runs from 0.30
(`m = 0`) to 1.62 (`m = 2`), so it is as large as the whole QoS score.

**Metrics**: throughput and loss come from CBR sent and received bytes within the tick.
Delay is the mean over packets received in the tick, and jitter is their standard
deviation. The scenarios use CBR only; the VoIP paths in the code are unused.

## Scenarios

All three share a 60 s, three-phase traffic pattern per UE: light (0–20 s, 0.41 Mbps),
heavy (20–40 s, 2.4 Mbps), then bursts (40–47 s and 52–60 s at 3.2 Mbps) around a quiet
window (47–52 s, 0.21 Mbps).

| Config | UEs | Background cells | Notes |
|---|---|---|---|
| `Train-Simple` | 1 | 1 at 20 dBm | SINR 30 dB at 23 dBm |
| `Train-Multi` | 2 | 2 at 30 dBm | SINR 7 dB at 23 dBm |
| `Train-Mobile` | 2, random waypoint | 3 | Excluded from the dissertation |

## Agents

- **PPO**: one shared 64-64 tanh trunk, a mean head, a value head, one learned log-std.
  Tanh-squashed Gaussian mapped to [0, 2]. 10 epochs, batch 64, lr 3e-4, γ 0.99,
  λ 0.95. Trained with an update every 256 steps (`training.txt`); the default is 512.
- **DQN**: 128-128 ReLU, 21 actions, replay 50 000, one gradient step per 4 env steps,
  ε down to 0.05. Trained with a hard target copy every 1000 steps; the default is 500.
- Both are single-file custom PyTorch. Neither uses Gymnasium or a library.

## Setup on this machine

Arch, GCC 16, clang 23, flex 2.7.9, protobuf 36.1, system Python 3.14. Done on
28 November 2026. Everything below is uncommitted.

| Step | What I did | Why it differs from the README |
|---|---|---|
| OMNeT++ 6.3.0 | Core tarball into `omnetpp-6.3.0/`, own `.venv`, `./configure WITH_QTENV=no WITH_OSG=no` | No GUI: Qt 6.12 and OSG are untested with 6.3.0 and training does not need them |
| OMNeT++ patch | `yy_buffer_state *` to `YY_BUFFER_STATE` in `expression.y`, `ned2.y`, `msg2.y` | flex 2.7 renamed the struct |
| INET 4.5.4 | Source tarball into `inet/`, `make makefiles`, `make MODE=release` | The CMake `all_release` target skips `makefiles` |
| Simu5G | Restored `setTxPowerDbm` in `LtePhyEnb` and `LtePhyUe` from the submitted copy, then `make makefiles`, `make MODE=release` | See the first finding below |
| Bridge | Regenerated `veinsgym.pb.cc` and `.pb.h` with `protoc`, removed `-loppqtenv` from `src/Makefile`, `make MODE=release` | The committed C++ code was generated for protobuf 34.1; Qtenv is not built |
| Python | `uv sync --python 3.12` in `Simu5G-python/` | `numpy==1.26.4` has no Python 3.14 wheel |

Still missing from the system: `uv` and `cppzmq`. I had no sudo, so I copied cppzmq
4.10.0's `zmq.hpp` into `omnetpp-6.3.0/include/`, which keeps the bridge building, and
used a temporary `uv` to create `Simu5G-python/.venv`. The `.venv` works without `uv`.
`sudo pacman -S uv cppzmq` installs both properly; `uv` is needed only to change the
Python dependencies.

Rebuild the bridge after a C++ change (from the repo root):

```bash
source omnetpp-6.3.0/setenv -q && make -C Simu5G-Gym MODE=release
```

Rebuild Simu5G after a change under `Simu5G/src`, then rebuild the bridge:

```bash
source omnetpp-6.3.0/setenv -q && cd inet && source setenv -q && cd ../Simu5G && make -j14 MODE=release
```

Never run `make makefiles` in `Simu5G-Gym`: it overwrites the tracked Makefile and
drops the INET, Simu5G, protobuf and zmq flags. Leave `veinsgym_pb2.py` alone: it pairs
with the pinned `protobuf==3.20.3`.

Run from `Simu5G-python/`. Give `--checkpoint` and `--log` absolute paths, because
`run.sh` changes into the simulation folder before it starts the server:

```bash
./run.sh --agent ppo --mode train --episodes 100 --scenario Train-Simple --checkpoint "$PWD/checkpoints/x.pt" --log "$PWD/logs/x.csv"
```

Check a build against the committed baseline. After a change that should not alter
the environment, the last line must print `True`:

```bash
cd Simu5G-python && rm -f /tmp/oracle.csv && (.venv/bin/python server_fixed.py --action 1 --out /tmp/oracle.csv & SP=$!; sleep 2; cd ../Simu5G-Gym/simulations/standalone && LD_LIBRARY_PATH=../../../omnetpp-6.3.0/lib ../../src/Simu5G-Gym -u Cmdenv -n ../../ned:../../src:../../../Simu5G/src/simu5g:../../../inet/src omnetpp.ini -c Train-Multi -r 0 --result-dir=/tmp/oracle-results >/dev/null; kill $SP)
```

```bash
cd Simu5G-python && .venv/bin/python -c "import pandas as pd; a=pd.read_csv('/tmp/oracle.csv').drop(columns='ts'); b=pd.read_csv('fixed_stage2_1.csv').query('episode==0').drop(columns='ts'); print((a.values==b.values).all())"
```

The logs behind the findings below are in `Simu5G-python/logs/fixed_sweep/`: the
sweep as `<scenario>_m<action>_r<run>.csv` and the greedy runs as
`eval_<agent>_s<stage>_greedy.csv`.

Training runs here too. Two PPO episodes from scratch on `Train-Simple` return 412.8
and 413.8, the same as the first two episodes of the committed `ppo_stage1.csv`.

With a fixed action one episode takes 2 s on `Train-Simple` and 5 s on `Train-Multi`.
The committed logs show 11 s per episode for PPO and 28 s for DQN on stage 2. Only one environment can run at a time, because the
port is fixed at 5555.

## Findings that change the conclusions

All **verified** on 28 November 2026 unless marked. Returns are sums of the C++ reward
over one 60 s episode. "Last 20" means the final 20 training episodes, as in Table 4.

1. **The repository did not build as committed.** `GymConnection.cc` calls
   `LtePhyEnb::setTxPowerDbm`, which was never committed. I restored it, and the
   matching `LtePhyUe` setter, from the submitted copy in
   `~/Downloads/ECM3401LogBookCode.zip`. Those four files are the only source
   difference between the submission and the repository. With them, a fixed `m = 1`
   episode on `Train-Multi` run 0 matches episode 0 of the committed
   `fixed_stage2_1.csv` in every column of all 601 rows (return 543.677). The
   toolchain reproduces the dissertation's environment exactly.

2. **The trained policies do not adapt. Each one outputs a single constant.** Greedy
   evaluation of the committed checkpoints gives the same action on all 600 steps:

   | Checkpoint | Scenario | Greedy `m` | Return | Energy (J/step) | Mbps/J |
   |---|---|---|---|---|---|
   | `ppo_stage1.pt` | `Train-Simple` | 0.533 | 648.4 | 5.455 | 0.322 |
   | `dqn_stage1.pt` | `Train-Simple` | 0.800 | 607.9 | 6.683 | 0.263 |
   | `ppo_stage2.pt` | `Train-Multi` | 1.162 | 495.6 | 8.505 | 0.413 |
   | `dqn_stage2.pt` | `Train-Multi` | 0.900 | 277.0 | 7.243 | 0.476 |

   Fed the 12 020 observations from the last 20 training episodes, `ppo_stage1.pt`
   answers 0.533 for every one and `ppo_stage2.pt` answers 1.162 for over 95% of them.
   All of PPO's last hidden layer is saturated (98% to 100% of units beyond ±0.99), so
   the network cannot see the state. In training, PPO's mean `m` in the five traffic
   phases of stage 2 is 1.200, 1.196, 1.201, 1.196 and 1.202. The dissertation reads
   the spread in its phase plots as adaptation; it is exploration noise around a fixed
   level.

   DQN is a constant that wanders. Each saved network picks one bin for nearly every
   observation (0.8 and 0.9), but during training, with ε already at 0.05, the chosen
   bin moved through 19 or 20 of the 21 bins inside a single episode. The Q-values
   never settled, so the "more conservative" level in Table 4 (1.16 and 1.43) is the
   average of that drift, not a learned operating point.

3. **Everything ran on one seed.** `run.sh` and the baseline scripts always pass
   `-r 0`, so each episode replays the same UE positions and traffic. The 100 baseline
   episodes are identical to the last digit. `repeat = 50` in the configs is never
   used. Seeds matter: fixed `m = 1` on `Train-Multi` returns 543.7, −444.0, 545.1 and
   565.7 on runs 0 to 3.

4. **A fixed power level beats both agents, and the best one was never tried.** Only
   `m = 1` and `m = 2` were logged as baselines. A sweep on run 0:

   | `Train-Simple`, fixed `m` | 0.1 | 0.2 | 0.3 | 0.5 | 1.0 | 2.0 | PPO last 20 | DQN last 20 |
   |---|---|---|---|---|---|---|---|---|
   | Return | 635.1 | 657.3 | 671.2 | 652.4 | 555.9 | 70.0 | 599.0 | 468.6 |
   | Energy (J/step) | 3.46 | 3.92 | 4.38 | 5.30 | 7.62 | 16.18 | 5.51 | 8.92 |
   | Mbps/J | 0.474 | 0.436 | 0.399 | 0.331 | 0.231 | 0.109 | 0.314 | 0.197 |
   | Delivered | 93.4% | 97.1% | 99.5% | 99.9% | 100% | 100% | | |

   | `Train-Multi`, fixed `m` | 0.6 | 0.8 | 1.0 | 1.2 | 1.6 | 2.0 | PPO last 20 | DQN last 20 |
   |---|---|---|---|---|---|---|---|---|
   | Return | −3896.8 | −2817.4 | 543.7 | 489.6 | 372.3 | 56.0 | 440.7 | 333.8 |
   | Energy (J/step) | 5.82 | 6.77 | 7.72 | 8.70 | 11.00 | 16.38 | 8.72 | 10.57 |
   | Mbps/J | 0.364 | 0.433 | 0.455 | 0.404 | 0.320 | 0.215 | 0.399 | 0.331 |
   | Delivered | 60.3% | 83.3% | 100% | 100% | 100% | 100% | | |

   In stage 1 a fixed `m = 0.3` beats PPO on return, energy and efficiency. In stage 2
   the usable range ends in a cliff just below `m = 1.0`: 0.9 returns 275.4 and 0.95
   returns 418.3. The numbers to beat are 671.2 and 543.7, the best on this grid and
   on run 0 only.

   Mbps/J alone is not a safe score. It rises while delivery falls: 0.481 at `m = 0`
   on `Train-Simple` with 82% delivered, and 0.476 at `m = 0.9` on `Train-Multi` with
   90 ms delay. Pair it with a delivery or QoS floor.

5. **Adapting within an episode looks worth little under this reward (inferred).**
   Picking the best sampled level per traffic phase gives about 694 on `Train-Simple`
   and 567 on `Train-Multi`, 3% to 5% above the best fixed level. I composed this from
   separate fixed-power episodes on one seed and did not run it as a schedule. The larger prize is one policy
   that finds the right level across scenarios and seeds: the best level is 0.3 in one
   scenario and 1.0 in the other, and run 1 of `Train-Multi` needs more than run 0.

6. **The loss measure has a floor that power cannot remove.** In the quiet window
   (47–52 s) loss reads 4.57% at both 23 dBm and 46 dBm. The sender emits 6.67 packets
   per tick, so the per-tick byte ratio alternates between 0 and 0.143. At full power
   12% of ticks still show loss. The reward's 1% and 3% loss tiers react to this noise.

7. **Stage 2's "collapse and recovery" is the warm start, not exploration (inferred
   from matching levels).** Stage 2
   began at mean `m = 0.597`, the level stage 1 ended on (0.50 to 0.60). That level
   delivers about 60% of the traffic in `Train-Multi`. At episode 25 the return was
   still −649; by episode 50 it was 358.

8. **Table 4 compares noisy agents with noise-free baselines.** Its learned-agent rows
   come from training episodes with exploration on (PPO standard deviation 0.18 to
   0.36, DQN ε = 0.05). I recomputed every Table 4 value from the committed logs and
   they match. Greedy, PPO stage 2 scores 495.6 instead of 440.7.

9. **Stage 3 never settled.** Returns over the last 20 episodes have a standard
   deviation of 211 (PPO) and 227 (DQN).

## Defects, most important first

Inferred from the code unless a finding above verifies it.

**Environment (`GymConnection.cc`)**

1. One seed for everything (finding 3).
2. Loss is a per-tick byte ratio, so it aliases with the packet period (finding 6).
3. A tick with no received packets reports delay 0 and earns the best delay score. A
   full outage scores `Q = 1.0 − 2.0 + 0.25 = −0.75`, which is above the −1 cut-off,
   so the "QoS collapsed, ignore energy" branch does not fire. **Verified**: all 645
   zero-throughput ticks in the PPO stage 2 log have delay 0.
4. The SINR value mixes uplink and downlink. Four signals write to one map entry per
   channel model and the last one wins. Uplink SINR does not depend on gNodeB power.
5. The observation has no offered load and no time or phase. The agent cannot tell a
   quiet period from a failing link except through loss, which is noisy.
6. Step energy and TX power in the observation only repeat the previous action.
7. The reward jumps at `Q = −1` and the delay penalty has no floor. The lowest logged
   reward is −38.4.
8. The phase-change windows (19.5–20.5 s, 39.5–40.5 s) are hard-coded in C++ and miss
   the burst edges at 47 s and 52 s.
9. Base power scales with the TX multiplier instead of load, so "efficiency" in Mbps/J
   is close to delivered load divided by a line in `m`.
10. The socket blocks with no timeout. If the server dies the simulator hangs.

**Agents**

11. No observation normalisation. Throughput enters the network as raw bps, up to
    1.9e7, next to delays near 0.005. This is the likely reason the policies ignore the
    state (finding 2).
12. The 60 s time limit is stored as a terminal state in both agents, so the value
    target at the end of every episode is wrong.
13. PPO updates on 256 steps at a time, then on the 88 left at episode end. Advantages
    are normalised over those small buffers.
14. A checkpoint is written only when `episode % N == 0`. With `--save_every 10` and
    100 episodes the last save is episode 90, and the final nine episodes are lost.
15. Checkpoints hold weights only. The optimiser, the replay buffer and ε restart with
    every stage.
16. `run.sh` never passes `--seed`, so the Python seed is always 0.

**Scripts and repository**

17. The repository did not build as committed (finding 1).
18. `run.sh` defaults to `CBR-DL-PPO` and lists 24 scenarios; only three exist.
    `run_ppo_eval.sh`, `run_ppo_train.sh` and `runscript.sh` point at missing configs
    and at `/home/edward/test-workspace`.
19. Relative `--checkpoint` and `--log` paths land in
    `Simu5G-Gym/simulations/standalone/`, not `Simu5G-python/`. That is why two copies
    of the logs exist and the DQN checkpoints are only in the simulation folder.
20. `serverppo.py` and `serverdqn.py` each hold a network, an agent, a logger and the
    same ZMQ loop. `GymConnection.cc` (629 lines), `plot_rollout.py` (751) and `run.sh`
    (469) are over the 300-line cap.

## Where to improve

In the order I would do it. Each step makes the next one measurable.

1. **Make the evaluation honest.** Train on a set of run indices and test on held-out
   ones. Evaluate greedy. Report mean and spread over seeds. Sweep fixed power to find
   the best static level, and add a per-phase static oracle as the ceiling for what
   adapting can gain.
2. **Fix the measurements.** Count loss by matching the frame ids in `cbrSentPkt` and
   `cbrRcvdPkt`, report an outage as bad delay, use downlink SINR only, add offered
   load to the observation.
3. **Fix the agents' basics.** Normalise observations, bootstrap through the time
   limit, save the final checkpoint, pass seeds.
4. **Add the baselines the dissertation asks for.** A SINR-target controller and a
   loss or delay threshold controller with hysteresis.
5. **Rework the objective.** Minimise energy under explicit QoS limits (Lagrangian
   PPO) instead of the tiered score.
6. **Then generalise.** Frame stacking or a recurrent policy, randomised UE positions,
   interference and phase timing, and a port parameter so several environments run at
   once on the 16 cores. Moving the reward to Python removes the rebuild per change.
7. **Make the energy model credible.** An EARTH-style model where base power follows
   load, not the action.
8. **Split the long files** as part of the work above, not as a separate pass: one
   shared server loop, one module per agent, the reward and energy model out of
   `GymConnection.cc`.

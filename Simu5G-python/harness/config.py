"""Fixed choices of the evaluation: paths, scenarios, the train/test split and the QoS limits.

Every number a result depends on is set here, once.
"""
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent.parent          # Simu5G-python/
ROOT = PY_DIR.parent                                     # repository root
GYM_DIR = ROOT / "Simu5G-Gym"
SIM_DIR = GYM_DIR / "simulations" / "standalone"         # cwd of every simulator run
EXE = GYM_DIR / "src" / "Simu5G-Gym"
OMNETPP_LIB = ROOT / "omnetpp-6.3.0" / "lib"
PYTHON = PY_DIR / ".venv" / "bin" / "python"
RESULTS = PY_DIR / "results"

SCENARIOS = ("Train-Simple", "Train-Multi")
SIM_TIME_S = 60.0
TICK_S = 0.1

# omnetpp.ini sets repeat = 50, so run indices 0-49 exist and seed-set = run index.
# Runs 0-3 were inspected while writing docs/MAP.md, so they stay on the train side.
TRAIN_RUNS = tuple(range(0, 40))
TEST_RUNS = tuple(range(40, 50))
# For tuning (reward, action space, hyperparameters): fit on FIT_RUNS, choose on
# VAL_RUNS, and score TEST_RUNS once, for the final configuration only.
FIT_RUNS = tuple(range(0, 30))
VAL_RUNS = tuple(range(30, 40))

# QoS limits an episode must meet to count as acceptable.
# Delivery: bytes received / bytes offered over the episode, from the .sca counters.
# Delay: 95th percentile of the per-tick mean CBR delay. A tick that delivers nothing
# while traffic is offered counts as an outage and takes infinite delay.
# 150 ms is the ITU-T G.114 one-way bound the reward's 0.5 tier already uses.
MIN_DELIVERY = 0.99
MAX_P95_DELAY_S = 0.150
WARMUP_STEPS = 5   # the first 0.5 s, before the first packets arrive, is not scored for outage

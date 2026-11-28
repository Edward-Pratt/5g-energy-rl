"""Rewards computed in Python from the version 2 observation.

"cpp" keeps the reward GymConnection sends (the dissertation's tiered score,
or its version 2 form). "budget" is a bounded alternative for step 4:

    r = -E / E_full  -  w_loss * min(1, loss / loss_ref)  -  w_delay * min(1, excess / delay_ref)

E_full is the energy of a full-power step, so the energy term lies in about
[-1, -0.18]. Both QoS terms saturate, so an outage costs at most w_loss + w_delay
per tick instead of the unbounded delay penalty of the C++ reward.
"""
from .obs import V2

I = {k: i for i, k in enumerate(V2)}
E_FULL = 16.4   # J per step at m = 2 with two UEs (MAP.md energy model)


def add_args(ap):
    ap.add_argument("--reward", choices=["cpp", "budget"], default="cpp")
    ap.add_argument("--w_loss", type=float, default=4.0)
    ap.add_argument("--loss_ref", type=float, default=0.05, help="loss fraction that costs the full w_loss")
    ap.add_argument("--w_delay", type=float, default=2.0)
    ap.add_argument("--delay_ok", type=float, default=0.05, help="s; delay above this is penalised")
    ap.add_argument("--delay_ref", type=float, default=0.10, help="s of excess delay that costs the full w_delay")


def make(a):
    if a.reward == "cpp":
        return lambda obs, cpp_reward: cpp_reward
    if a.obs_dim != len(V2):
        raise SystemExit("--reward budget needs the version 2 observation (--obs_dim 9)")

    def budget(obs, cpp_reward):
        energy = obs[I["stepEnergyJ"]] / E_FULL
        loss = min(1.0, obs[I["loss"]] / a.loss_ref)
        delay = min(1.0, max(0.0, obs[I["delay"]] - a.delay_ok) / a.delay_ref)
        return -energy - a.w_loss * loss - a.w_delay * delay
    return budget

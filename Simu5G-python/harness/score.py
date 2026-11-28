"""Score one episode from the server's per-step log and the simulator's own counters.

Return, energy and Mbps/J follow the dissertation's definitions so old numbers stay
comparable. Delivery and delay come from the .sca/.vec files, not from the observation,
so they stay the same however the observation or the reward changes.
"""
import numpy as np
import pandas as pd

from . import config


def sim_summary(sca: dict, delays: np.ndarray) -> dict:
    sent = sca["sent_bytes"]
    return {
        "sent_bytes": sent,
        "rcvd_bytes": sca["rcvd_bytes"],
        "delivery": sca["rcvd_bytes"] / sent if sent > 0 else float("nan"),
        "pkts_sent": sca["sent_pkts"],
        "pkts_rcvd": sca["rcvd_pkts"],
        "delay_mean_ms": 1e3 * float(delays.mean()) if delays.size else float("nan"),
        "delay_p95_ms": 1e3 * float(np.percentile(delays, 95)) if delays.size else float("inf"),
        "delay_max_ms": 1e3 * float(delays.max()) if delays.size else float("inf"),
    }


def step_summary(rows: pd.DataFrame) -> dict:
    """rows: one episode of a server log (columns as written by the servers)."""
    body = rows.iloc[1:]   # row 0 is the observation before any action took effect
    m = rows["act_m"].astype(float)
    late = rows.iloc[config.WARMUP_STEPS:]
    return {
        "steps": len(rows),
        "return": float(rows["rew"].sum()),   # every row, as in docs/MAP.md
        "energy_j_step": float(body["stepEnergyJ"].mean()),
        "mbps_per_j": float(body["thr"].mean() / 1e6 / body["stepEnergyJ"].mean()),
        "m_mean": float(m.mean()),
        "m_std": float(m.std()),
        "outage_ticks": int((late["thr"] <= 0).sum()),
    }


def qos_ok(s: dict) -> bool:
    return s["delivery"] >= config.MIN_DELIVERY and s["delay_p95_ms"] <= 1e3 * config.MAX_P95_DELAY_S

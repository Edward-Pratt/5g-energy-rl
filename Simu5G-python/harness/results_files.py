"""Read the simulator's own counters from one run's .sca and .vec files."""
from pathlib import Path

import numpy as np


def read_sca(path: Path) -> dict:
    """Sum the CBR byte and packet counters over every sender and receiver app."""
    out = {"sent_bytes": 0.0, "sent_pkts": 0.0, "rcvd_bytes": 0.0, "rcvd_pkts": 0.0}
    keys = {
        "cbrGeneratedBytes:sum": "sent_bytes", "cbrGeneratedBytes:count": "sent_pkts",
        "cbrReceivedBytes:sum": "rcvd_bytes", "cbrReceivedBytes:count": "rcvd_pkts",
    }
    with open(path) as f:
        for line in f:
            if not line.startswith("scalar "):
                continue
            _, _module, name, value = line.split(maxsplit=3)
            if name in keys:
                out[keys[name]] += float(value)
    return out


def read_delays(path: Path) -> np.ndarray:
    """Every delivered CBR packet's one-way delay in seconds, from the cbrFrameDelay vectors."""
    ids, vals = set(), []
    with open(path) as f:
        for line in f:
            c = line[:1]
            if c == "v" and line.startswith("vector ") and "cbrFrameDelay:vector" in line:
                ids.add(line.split()[1])
            elif c.isdigit():
                parts = line.split()
                if parts[0] in ids:
                    vals.append(float(parts[3]))
    return np.asarray(vals)

"""Observation layouts sent by GymConnection (see GymMetrics.h)."""
V1 = ("thr", "delay", "jitter", "loss", "numUe", "stepEnergyJ", "txPowerDbm", "sinr")
V2 = V1 + ("offered",)


def names(n: int) -> tuple[str, ...]:
    if n == len(V1):
        return V1
    if n == len(V2):
        return V2
    raise ValueError(f"unknown observation length {n}")

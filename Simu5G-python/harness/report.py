"""Turn a batch's episodes.csv files into the tables the results are read from."""
from pathlib import Path

import pandas as pd

from . import config


def load(bdir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(bdir.glob("*/episodes.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _split(df, runs):
    return df[df["run"].isin(runs)]


def sweep_table(df: pd.DataFrame, runs) -> pd.DataFrame:
    d = _split(df[df["policy"] == "fixed"], runs)
    g = d.groupby(["scenario", "m"])
    return pd.DataFrame({
        "runs": g.size(),
        "qos_ok_frac": g["qos_ok"].mean(),
        "return": g["return"].mean(),
        "energy_j_step": g["energy_j_step"].mean(),
        "delivery_min": g["delivery"].min(),
        "delivery_mean": g["delivery"].mean(),
        "p95_ms_max": g["delay_p95_ms"].max(),
        "mbps_per_j": g["mbps_per_j"].mean(),
    }).reset_index()


def lowest_safe_level(df: pd.DataFrame, runs, scenarios) -> float | None:
    """Lowest fixed m that meets QoS on every given run of every given scenario."""
    d = _split(df[(df["policy"] == "fixed") & df["scenario"].isin(scenarios)], runs)
    ok = d.groupby("m")["qos_ok"].all()
    ok = ok[ok]
    return float(ok.index.min()) if len(ok) else None


def per_run_oracle(df: pd.DataFrame, runs) -> pd.DataFrame:
    """For each scenario and run, the lowest fixed m that meets QoS, and its energy."""
    d = _split(df[(df["policy"] == "fixed") & df["qos_ok"]], runs)
    idx = d.groupby(["scenario", "run"])["m"].idxmin()
    return d.loc[idx, ["scenario", "run", "m", "energy_j_step", "return", "delivery", "delay_p95_ms"]]


def fixed_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Levels chosen on the train runs, scored on the held-out runs."""
    rows = []
    choices = {"one level for both": config.SCENARIOS}
    choices.update({f"per scenario ({sc})": (sc,) for sc in config.SCENARIOS})
    for label, scs in choices.items():
        m = lowest_safe_level(df, config.TRAIN_RUNS, scs)
        for sc in scs:
            rows.append({"baseline": label, "scenario": sc, "m": m,
                         **_score_level(df, sc, m, config.TEST_RUNS)})
    orc = per_run_oracle(df, config.TEST_RUNS)
    for sc, g in orc.groupby("scenario"):
        rows.append({"baseline": "per-run oracle (test)", "scenario": sc, "m": g["m"].mean(),
                     "energy_j_step": g["energy_j_step"].mean(), "return": g["return"].mean(),
                     "qos_ok_frac": 1.0, "runs": len(g)})
    return pd.DataFrame(rows)


def _score_level(df, sc, m, runs) -> dict:
    if m is None:
        return {}
    d = _split(df[(df["policy"] == "fixed") & (df["scenario"] == sc)
                  & ((df["m"] - m).abs() < 1e-9)], runs)
    return {"energy_j_step": d["energy_j_step"].mean(), "return": d["return"].mean(),
            "qos_ok_frac": d["qos_ok"].mean(), "delivery_min": d["delivery"].min(),
            "p95_ms_max": d["delay_p95_ms"].max(), "runs": len(d)}


def agent_table(df: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """Mean over the split's runs per seed, then mean and std over seeds.

    seeds_all_pass: how many seeds passed QoS on every run of that scenario.
    """
    d = df[(df["policy"] != "fixed") & (df["split"] == split)]
    if d.empty:
        return d
    per_seed = d.groupby(["policy", "scenario", "seed"]).agg(
        energy_j_step=("energy_j_step", "mean"), ret=("return", "mean"),
        qos_ok_frac=("qos_ok", "mean"), delivery_min=("delivery", "min"),
        p95_ms_max=("delay_p95_ms", "max"), m_mean=("m_mean", "mean"),
        m_std_in_ep=("m_std", "mean")).reset_index()
    per_seed["all_pass"] = per_seed["qos_ok_frac"] == 1.0
    g = per_seed.groupby(["policy", "scenario"])
    out = g.agg(seeds=("seed", "nunique"), seeds_all_pass=("all_pass", "sum"),
                energy_mean=("energy_j_step", "mean"), energy_std=("energy_j_step", "std"),
                return_mean=("ret", "mean"), return_std=("ret", "std"),
                qos_ok_frac=("qos_ok_frac", "mean"), delivery_min=("delivery_min", "min"),
                p95_ms_max=("p95_ms_max", "max"), m_mean=("m_mean", "mean"),
                m_std_in_ep=("m_std_in_ep", "mean")).reset_index()
    return out

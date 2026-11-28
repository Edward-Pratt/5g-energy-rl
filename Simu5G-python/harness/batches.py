"""Build the job chains for a sweep, a checkpoint evaluation or a multi-seed training batch."""
import random
from pathlib import Path

from . import config, servers


class Ports:
    def __init__(self, base: int):
        self.next = base

    def take(self) -> int:
        self.next += 1
        return self.next - 1


def sim_options(metrics: int) -> list[str]:
    return [f"--*.gym.metricsVersion={metrics}"] if metrics != 1 else []


def _spec(name, bdir, port, cmd, episodes, pinned, meta, copy_in=(), metrics=1):
    return {"name": name, "dir": str(bdir / name), "port": port, "server_cmd": cmd,
            "episodes": [list(e) for e in episodes], "pinned": str(pinned),
            "meta": {**meta, "metrics": metrics}, "sim_extra": sim_options(metrics),
            "server_cwd": str(Path(pinned) / "py") if (Path(pinned) / "py").is_dir() else None,
            "copy_in": [list(c) for c in copy_in]}


def held_out(runs=config.TEST_RUNS):
    return [(sc, r) for sc in config.SCENARIOS for r in runs]


def sweep(bdir: Path, pinned: Path, ports: Ports, levels, runs, scenarios=config.SCENARIOS,
          metrics=1):
    chains = []
    for sc in scenarios:
        for m in levels:
            name = f"fixed_{sc}_m{m:.3f}"
            jd = bdir / name
            port = ports.take()
            cmd = servers.fixed(m, port, jd / "steps.csv", legacy=metrics == 1)
            chains.append([_spec(name, bdir, port, cmd, [(sc, r) for r in runs], pinned,
                                 {"policy": "fixed", "m": m, "split": "sweep"}, metrics=metrics)])
    return chains


def _obs_args(agent: str, metrics: int) -> list[str]:
    return ["--obs_dim", "9" if metrics >= 2 else "8"] if agent.endswith("2") else []


def eval_checkpoint(bdir, pinned, ports, agent, ckpt: Path, label, seed=0, runs=config.TEST_RUNS,
                    metrics=1, extra=()):
    name = f"eval_{label}"
    jd = bdir / name
    local = jd / ckpt.name   # evaluate a copy, so the source checkpoint is never written
    port = ports.take()
    cmd = servers.BUILDERS[agent]("eval", seed, port, local, jd / "steps.csv",
                                  [*_obs_args(agent, metrics), *extra])
    split = "test" if set(runs) <= set(config.TEST_RUNS) else "val"
    return _spec(name, bdir, port, cmd, held_out(runs), pinned,
                 {"policy": label, "agent": agent, "seed": seed, "split": split},
                 copy_in=[(ckpt, local)], metrics=metrics)


def train_schedule(seed: int, episodes: int, runs=config.TRAIN_RUNS, scenarios=config.SCENARIOS):
    """Episodes alternate scenarios; run indices are drawn from the train set by the seed."""
    rng = random.Random(10_000 + seed)
    return [(scenarios[i % len(scenarios)], rng.choice(runs)) for i in range(episodes)]


def train_then_eval(bdir, pinned, ports, agent, seed, episodes, extra=(), tag="", metrics=1,
                    train_runs=config.TRAIN_RUNS, eval_runs=config.TEST_RUNS, sim_args=()):
    label = f"{agent}{tag}_s{seed}"
    name = f"train_{label}"
    jd = bdir / name
    ckpt = jd / f"{label}.pt"
    port = ports.take()
    args = [*_obs_args(agent, metrics), *extra]
    cmd = servers.BUILDERS[agent]("train", seed, port, ckpt, jd / "steps.csv", args)
    train = _spec(name, bdir, port, cmd, train_schedule(seed, episodes, train_runs), pinned,
                  {"policy": f"{agent}{tag}", "agent": agent, "seed": seed, "split": "train"},
                  metrics=metrics)
    ev = eval_checkpoint(bdir, pinned, ports, agent, ckpt, label, seed, eval_runs, metrics, extra)
    ev["meta"]["policy"] = f"{agent}{tag}"
    for spec in (train, ev):
        spec["sim_extra"] = spec["sim_extra"] + list(sim_args)
    return [train, ev]


def rule(bdir, pinned, ports, label: str, args: list[str], runs, scenarios=config.SCENARIOS):
    """The threshold controller with the given flags, over the given runs; needs metrics v2."""
    chains = []
    for sc in scenarios:
        name = f"rule_{label}_{sc}"
        jd = bdir / name
        port = ports.take()
        cmd = [str(config.PYTHON), "-m", "rlserver.threshold", "--port", str(port),
               "--out", str(jd / "steps.csv"), *args]
        split = "test" if set(runs) <= set(config.TEST_RUNS) else "train"
        chains.append([_spec(name, bdir, port, cmd, [(sc, r) for r in runs], pinned,
                             {"policy": f"rule_{label}", "seed": 0, "split": split}, metrics=2)])
    return chains

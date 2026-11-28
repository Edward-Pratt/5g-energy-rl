"""Command lines for the gym servers the harness drives (the existing CLIs, unchanged)."""
from pathlib import Path

from . import config


def fixed(m: float, port: int, log: Path, legacy: bool = True) -> list[str]:
    """legacy: the dissertation's server_fixed.py (8 observation values only)."""
    entry = ["server_fixed.py"] if legacy else ["-m", "rlserver.fixed"]
    return [str(config.PYTHON), *entry, "--action", f"{m}", "--port", str(port), "--out", str(log)]


def ppo(mode: str, seed: int, port: int, ckpt: Path, log: Path, extra=()) -> list[str]:
    cmd = [str(config.PYTHON), "serverppo.py", "--mode", mode, "--seed", str(seed),
           "--port", str(port), "--checkpoint", str(ckpt), "--log", str(log)]
    if mode == "eval":
        cmd.append("--greedy_eval")
    else:
        # As the dissertation trained (training.txt), and a save after every episode.
        cmd += ["--update_every", "256", "--save_every_episodes", "1"]
    return cmd + list(extra)


def dqn(mode: str, seed: int, port: int, ckpt: Path, log: Path, extra=()) -> list[str]:
    cmd = [str(config.PYTHON), "serverdqn.py", "--mode", mode, "--seed", str(seed),
           "--port", str(port), "--checkpoint", str(ckpt), "--log", str(log)]
    if mode == "train":
        cmd += ["--target_update", "1000", "--save_every_episodes", "1"]
    return cmd + list(extra)


def _rl(module: str):
    def build(mode: str, seed: int, port: int, ckpt: Path, log: Path, extra=()) -> list[str]:
        return [str(config.PYTHON), "-m", f"rlserver.{module}", "--mode", mode, "--seed", str(seed),
                "--port", str(port), "--checkpoint", str(ckpt), "--log", str(log), *extra]
    return build


# ppo, dqn: the dissertation's servers. ppo2, dqn2: rlserver, with the step-3 fixes.
BUILDERS = {"ppo": ppo, "dqn": dqn, "ppo2": _rl("ppo"), "dqn2": _rl("dqn")}

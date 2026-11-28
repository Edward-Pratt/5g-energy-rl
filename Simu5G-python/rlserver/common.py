"""Command-line options and setup shared by the learning servers."""
import argparse
import os
import random

import numpy as np
import torch


def parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--obs_dim", type=int, default=9, help="8: metricsVersion 1, 9: version 2")
    ap.add_argument("--reward_scale", type=float, default=1.0, help="rewards are multiplied by this for learning")
    ap.add_argument("--no_norm", action="store_true", help="feed raw observations, as the dissertation did")
    ap.add_argument("--stack", type=int, default=1, help="observations of the last N ticks fed to the network")
    return ap


def setup(seed: int):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save(obj: dict, path: str):
    """Write then rename, so a crash never leaves a half-written checkpoint."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=True)


def add_action_args(ap):
    ap.add_argument("--action", choices=["abs", "delta"], default="abs",
                    help="abs: the policy output is m; delta: it moves m by up to --delta_max per tick")
    ap.add_argument("--delta_max", type=float, default=0.2, help="delta: largest step up")
    ap.add_argument("--delta_down", type=float, default=None, help="delta: largest step down (default: delta_max)")
    ap.add_argument("--m_start", type=float, default=1.0, help="delta: m at the start of each episode")


class ActionMap:
    """Turns a policy output in [0, 2] into the multiplier m sent to the simulator."""

    def __init__(self, a):
        self.delta = a.action == "delta"
        self.up, self.start = a.delta_max, a.m_start
        self.down = a.delta_max if a.delta_down is None else a.delta_down
        self.m = self.start

    def reset(self):
        self.m = self.start

    def __call__(self, raw: float) -> float:
        if self.delta:
            d = raw - 1.0
            self.m = min(2.0, max(0.0, self.m + d * (self.up if d > 0 else self.down)))
        else:
            self.m = raw
        return self.m


class Stacker:
    """Concatenates the last `k` observations, newest first (the episode's first one repeats).

    The newest observation stays at the front, so code that indexes the
    observation by name (rewards) still reads the current tick.
    """

    def __init__(self, k: int):
        self.k, self.hist = k, []

    def reset(self):
        self.hist = []

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.k == 1:
            return obs
        self.hist = [obs] + (self.hist or [obs] * self.k)[: self.k - 1]
        return np.concatenate(self.hist)

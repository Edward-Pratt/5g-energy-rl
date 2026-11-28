"""Running mean and variance of the observation (Welford), applied as a clipped z-score.

Statistics update only while training and are saved with the checkpoint, so a
greedy evaluation sees the same scaling the policy was trained with.
"""
import numpy as np


class RunningNorm:
    def __init__(self, dim: int, clip: float = 5.0):
        self.n = 0
        self.mean = np.zeros(dim)
        self.m2 = np.zeros(dim)
        self.clip = clip

    def update(self, x: np.ndarray):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        std = np.sqrt(self.m2 / self.n) if self.n > 1 else np.ones_like(self.mean)
        z = (x - self.mean) / np.maximum(std, 1e-8)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def state(self) -> dict:
        return {"n": self.n, "mean": self.mean.tolist(), "m2": self.m2.tolist(), "clip": self.clip}

    def load(self, s: dict):
        self.n, self.clip = s["n"], s["clip"]
        self.mean, self.m2 = np.array(s["mean"]), np.array(s["m2"])

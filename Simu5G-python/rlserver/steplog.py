"""Per-step CSV log in the column layout the harness and plot_rollout.py read."""
import csv
import os
import time

from . import obs as obs_layout


class StepLog:
    def __init__(self, path: str, extra_cols: tuple[str, ...] = ()):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.f = open(path, "a", newline="")
        self.w = csv.writer(self.f)
        self.extra = extra_cols
        self.header_done = os.path.getsize(path) > 0

    def write(self, episode: int, step: int, obs, rew: float, m: float, extra=()):
        if not self.header_done:
            self.w.writerow(["ts", "episode", "step", *obs_layout.names(len(obs)),
                             "rew", "act_m", *self.extra])
            self.header_done = True
        self.w.writerow([time.time(), episode, step, *obs.tolist(), rew, m, *extra])

    def flush(self):
        self.f.flush()

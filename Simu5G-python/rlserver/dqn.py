"""Double DQN server: python -m rlserver.dqn --mode train|eval --checkpoint X --log Y [...]

Same network, replay and Double-DQN target as serverdqn.py, with these fixes:
  - observations are normalised; the replay keeps raw observations and scales
    them with the current statistics when it samples
  - the 60 s time limit is a truncation, never stored as a terminal state
  - the checkpoint (network, target, optimiser, normaliser, step counters) is
    saved after every training episode, so a resumed run keeps its epsilon
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from serverdqn import QNet   # the dissertation's Q-network, reused unchanged

from . import common, reward as rewards
from .loop import Policy, serve
from .normalize import RunningNorm
from .steplog import StepLog
from .wire import GymSocket


class DQN(Policy):
    log_cols = ("act_idx", "epsilon", "q_max")

    def __init__(self, a):
        self.a, self.train = a, a.mode == "train"
        self.reward = rewards.make(a)
        self.amap = common.ActionMap(a)
        self.stack = common.Stacker(a.stack)
        n_in = a.obs_dim * a.stack
        self.values = np.linspace(0.0, 2.0, a.n_actions)
        self.online, self.target = QNet(n_in, a.n_actions), QNet(n_in, a.n_actions)
        self.opt = Adam(self.online.parameters(), lr=a.lr)
        self.norm = None if a.no_norm else RunningNorm(n_in)
        self.buf = deque(maxlen=a.buf_size)
        self.train_steps = self.grad_steps = 0
        ck = common.load(a.checkpoint)
        if ck:
            self.online.load_state_dict(ck["online"])
            self.target.load_state_dict(ck["target"])
            if self.norm and ck.get("norm"):
                self.norm.load(ck["norm"])
            if self.train:
                self.opt.load_state_dict(ck["opt"])
                self.train_steps, self.grad_steps = ck["train_steps"], ck["grad_steps"]
            print(f"[dqn] loaded {a.checkpoint}", flush=True)
        elif not self.train:
            raise SystemExit(f"[dqn] eval needs a checkpoint: {a.checkpoint}")
        else:
            self.target.load_state_dict(self.online.state_dict())
        self.prev = None

    def _scale(self, obs: np.ndarray) -> np.ndarray:
        return obs.astype(np.float32) if self.norm is None else self.norm(obs)

    def epsilon(self) -> float:
        frac = min(self.train_steps / max(self.a.eps_decay, 1), 1.0)
        return self.a.eps_start + frac * (self.a.eps_end - self.a.eps_start)

    def begin_episode(self, episode):
        self.prev = None
        self.amap.reset()
        self.stack.reset()

    def act(self, obs, reward, first):
        obs = self.stack(obs)
        if self.train:
            if self.norm:
                self.norm.update(obs)
            if not first:
                self.buf.append((self.prev[0], self.prev[1], self.reward(obs, reward) * self.a.reward_scale, obs))
            self.train_steps += 1
            if self.train_steps % self.a.update_every == 0:
                self._update()
        with torch.no_grad():
            q = self.online(torch.as_tensor(self._scale(obs)).unsqueeze(0))[0]
        eps = self.epsilon() if self.train else 0.0
        idx = random.randrange(self.a.n_actions) if random.random() < eps else int(q.argmax())
        self.prev = (obs, idx)
        self._log = (idx, round(eps, 4), round(float(q.max()), 4))
        return self.amap(float(self.values[idx]))

    def log_values(self):
        return self._log

    def _update(self):
        if len(self.buf) < max(self.a.batch_size, self.a.learn_start):
            return
        batch = random.sample(self.buf, self.a.batch_size)
        o, act, r, no = zip(*batch)
        o = torch.as_tensor(np.stack([self._scale(x) for x in o]))
        no = torch.as_tensor(np.stack([self._scale(x) for x in no]))
        act = torch.as_tensor(act, dtype=torch.int64)
        r = torch.as_tensor(r, dtype=torch.float32)
        q = self.online(o).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best = self.online(no).argmax(1, keepdim=True)
            target = r + self.a.gamma * self.target(no).gather(1, best).squeeze(1)   # never terminal
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.opt.step()
        self.grad_steps += 1
        if self.grad_steps % self.a.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())

    def end_episode(self, episode, ret):
        if self.train:
            common.save({"online": self.online.state_dict(), "target": self.target.state_dict(),
                         "opt": self.opt.state_dict(), "norm": self.norm.state() if self.norm else None,
                         "train_steps": self.train_steps, "grad_steps": self.grad_steps,
                         "args": vars(self.a)}, self.a.checkpoint)


def main():
    ap = common.parser("Double DQN server for Simu5G-Gym")
    ap.add_argument("--n_actions", type=int, default=21)
    ap.add_argument("--update_every", type=int, default=4, help="gradient step every N env steps")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--buf_size", type=int, default=50_000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--learn_start", type=int, default=1000)
    ap.add_argument("--target_update", type=int, default=1000, help="gradient steps")
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay", type=int, default=10_000)
    rewards.add_args(ap)
    common.add_action_args(ap)
    a = ap.parse_args()
    common.setup(a.seed)
    serve(GymSocket(a.host, a.port), DQN(a), StepLog(a.log, DQN.log_cols), "dqn")


if __name__ == "__main__":
    main()

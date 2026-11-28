"""PPO server: python -m rlserver.ppo --mode train|eval --checkpoint X --log Y [...]

Same network and loss as serverppo.py (the dissertation's agent), with these fixes:
  - observations are normalised (RunningNorm)
  - the 60 s time limit is a truncation: the last state bootstraps from V(s_T)
  - updates run on whole episodes (default two, one per scenario), not 256-step slices
  - the checkpoint, with the normaliser, is saved after every training episode
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.optim import Adam

from serverppo import PolicyNet   # the dissertation's actor-critic, reused unchanged

from . import common, reward as rewards
from .loop import Policy, serve
from .normalize import RunningNorm
from .steplog import StepLog
from .wire import GymSocket


class PPO(Policy):
    log_cols = ("v", "std")

    def __init__(self, a):
        self.a, self.train = a, a.mode == "train"
        self.reward = rewards.make(a)
        self.amap = common.ActionMap(a)
        self.stack = common.Stacker(a.stack)
        n_in = a.obs_dim * a.stack
        self.model = PolicyNet(n_in, a.hidden)
        self.opt = Adam(self.model.parameters(), lr=a.lr)
        self.norm = None if a.no_norm else RunningNorm(n_in)
        self.segments, self.seg = [], None
        self.last = None
        ck = common.load(a.checkpoint)
        if ck:
            self.model.load_state_dict(ck["model"])
            if self.norm and ck.get("norm"):
                self.norm.load(ck["norm"])
            if self.train and ck.get("opt"):
                self.opt.load_state_dict(ck["opt"])
            print(f"[ppo] loaded {a.checkpoint}", flush=True)
        elif not self.train:
            raise SystemExit(f"[ppo] eval needs a checkpoint: {a.checkpoint}")

    def _x(self, obs):
        if self.norm is None:
            return obs.astype(np.float32)
        if self.train:
            self.norm.update(obs)
        return self.norm(obs)

    def begin_episode(self, episode):
        self.seg = {"x": [], "u": [], "logp": [], "r": [], "v": []}
        self.last = None
        self.amap.reset()
        self.stack.reset()

    @torch.no_grad()
    def act(self, obs, reward, first):
        obs = self.stack(obs)
        x = self._x(obs)
        if not first and self.train:
            px, pu, plogp, pv = self.last
            for k, val in zip(("x", "u", "logp", "r", "v"), (px, pu, plogp, self.reward(obs, reward) * self.a.reward_scale, pv)):
                self.seg[k].append(val)
        mu, v = self.model(torch.as_tensor(x).unsqueeze(0))
        std = self.model.get_std().expand_as(mu)
        z = mu if not self.train else Normal(mu, std).rsample()
        z = torch.clamp(z, -5.0, 5.0)
        u = torch.tanh(z)
        logp = (Normal(mu, std).log_prob(z) - torch.log(1.0 - u.pow(2) + 1e-6)).sum(-1)
        self.last = (x, float(u), float(logp), float(v))
        self._log = (float(v), float(std))
        return self.amap(float(u) + 1.0)

    def log_values(self):
        return self._log

    def end_episode(self, episode, ret):
        if not self.train:
            return
        if self.seg["r"]:
            self.seg["boot"] = self.last[3]   # truncated, not terminal: bootstrap from V(s_T)
            self.segments.append(self.seg)
        if sum(len(s["r"]) for s in self.segments) >= self.a.update_every:
            self._update()
            self.segments = []
        common.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                     "norm": self.norm.state() if self.norm else None, "args": vars(self.a)},
                    self.a.checkpoint)

    def _gae(self, s):
        r = np.array(s["r"], dtype=np.float32)
        v = np.array(s["v"] + [s["boot"]], dtype=np.float32)
        adv, g = np.zeros_like(r), 0.0
        for t in reversed(range(len(r))):
            delta = r[t] + self.a.gamma * v[t + 1] - v[t]
            g = delta + self.a.gamma * self.a.lam * g
            adv[t] = g
        return adv, adv + v[:-1]

    def _update(self):
        parts = [self._gae(s) for s in self.segments]
        adv = torch.as_tensor(np.concatenate([p[0] for p in parts]))
        ret = torch.as_tensor(np.concatenate([p[1] for p in parts]))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        cat = lambda k: np.concatenate([np.asarray(s[k], dtype=np.float32) for s in self.segments])
        x = torch.as_tensor(np.stack([xx for s in self.segments for xx in s["x"]]))
        u = torch.clamp(torch.as_tensor(cat("u")).unsqueeze(1), -0.9999, 0.9999)
        old = torch.as_tensor(cat("logp"))
        n, a = len(adv), self.a
        for _ in range(a.epochs):
            idx = np.random.permutation(n)
            for i in range(0, n, a.batch_size):
                mb = idx[i:i + a.batch_size]
                mu, v = self.model(x[mb])
                dist = Normal(mu, self.model.get_std().expand_as(mu))
                logp = (dist.log_prob(torch.atanh(u[mb])) - torch.log(1 - u[mb].pow(2) + 1e-6)).sum(-1)
                ratio = torch.exp(logp - old[mb])
                pi = -torch.min(ratio * adv[mb], torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv[mb]).mean()
                loss = pi + a.vf_coef * F.mse_loss(v.squeeze(1), ret[mb]) - a.ent_coef * dist.entropy().sum(-1).mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.opt.step()


def main():
    ap = common.parser("PPO server for Simu5G-Gym")
    ap.add_argument("--update_every", type=int, default=1200, help="steps; updates wait for episode end")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent_coef", type=float, default=0.01)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=64)
    rewards.add_args(ap)
    common.add_action_args(ap)
    a = ap.parse_args()
    common.setup(a.seed)
    serve(GymSocket(a.host, a.port), PPO(a), StepLog(a.log, PPO.log_cols), "ppo")


if __name__ == "__main__":
    main()

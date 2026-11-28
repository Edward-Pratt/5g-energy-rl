"""Rule-based power controller, a baseline for the learned policies.

Each tick: if loss or delay is over its limit, raise m by `up` at once;
after `hold` calm ticks in a row, lower it by `down`. Needs metricsVersion 2
(frame-id loss, outage reported as delay).

python -m rlserver.threshold --port P --out steps.csv [--up 0.2 --down 0.02 ...]
"""
import argparse

from .loop import Policy, serve
from .obs import V2
from .steplog import StepLog
from .wire import GymSocket

DELAY, LOSS = V2.index("delay"), V2.index("loss")


class Threshold(Policy):
    def __init__(self, a):
        self.a = a

    def begin_episode(self, episode):
        self.m, self.calm = self.a.start, 0

    def act(self, obs, reward, first):
        a = self.a
        if not first:
            if obs[LOSS] > a.loss_hi or obs[DELAY] > a.delay_hi:
                self.m, self.calm = min(2.0, self.m + a.up), 0
            else:
                self.calm += 1
                if self.calm >= a.hold:
                    self.m, self.calm = max(a.m_min, self.m - a.down), 0
        return self.m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=1.0)
    ap.add_argument("--up", type=float, default=0.2)
    ap.add_argument("--down", type=float, default=0.02)
    ap.add_argument("--hold", type=int, default=10, help="calm ticks before each step down")
    ap.add_argument("--loss_hi", type=float, default=0.01)
    ap.add_argument("--delay_hi", type=float, default=0.05, help="s")
    ap.add_argument("--m_min", type=float, default=0.0)
    a = ap.parse_args()
    serve(GymSocket(a.host, a.port), Threshold(a), StepLog(a.out), "threshold")


if __name__ == "__main__":
    main()

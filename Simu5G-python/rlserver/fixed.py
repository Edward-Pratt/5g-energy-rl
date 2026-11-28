"""Constant-power policy: python -m rlserver.fixed --action M --port P --out steps.csv"""
import argparse

from .loop import Policy, serve
from .steplog import StepLog
from .wire import GymSocket


class Fixed(Policy):
    def __init__(self, m: float):
        self.m = min(2.0, max(0.0, m))

    def act(self, obs, reward, first):
        return self.m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--action", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    serve(GymSocket(a.host, a.port), Fixed(a.action), StepLog(a.out), "fixed")


if __name__ == "__main__":
    main()

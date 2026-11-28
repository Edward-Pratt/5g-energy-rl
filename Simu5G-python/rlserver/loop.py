"""The episode loop every server shares.

The simulator sends one step per tick: the observation after the previous action
and the reward that action earned. A policy sees:
  begin_episode()
  act(obs, reward, first) -> m    first: no action has been taken yet, reward is not one
  end_episode()                   after the final step; train and save here
"""
from .steplog import StepLog
from .wire import GymSocket


class Policy:
    log_cols: tuple[str, ...] = ()

    def begin_episode(self, episode: int): ...
    def act(self, obs, reward: float, first: bool) -> float: raise NotImplementedError
    def end_episode(self, episode: int, ret: float): ...
    def log_values(self) -> tuple: return ()


def serve(sock: GymSocket, policy: Policy, log: StepLog, name: str = "server"):
    episode, step, ret = 0, 0, 0.0
    while True:
        ev = sock.recv()
        if ev.kind == "init":
            step, ret = 0, 0.0
            policy.begin_episode(episode)
            sock.reply(ev)
        elif ev.kind == "step":
            m = policy.act(ev.obs, ev.reward, step == 0)
            ret += ev.reward          # every step, as the harness scores it
            log.write(episode, step, ev.obs, ev.reward, m, policy.log_values())
            step += 1
            sock.reply(ev, m)
        elif ev.kind == "shutdown":
            log.flush()
            policy.end_episode(episode, ret)
            print(f"[{name}] episode {episode} return={ret:.3f} steps={step}", flush=True)
            episode += 1
            sock.reply(ev)
        else:
            sock.reply(ev)

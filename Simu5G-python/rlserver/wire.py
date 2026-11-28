"""The veins-gym protocol over ZeroMQ: decode requests, send replies."""
from dataclasses import dataclass

import numpy as np
import zmq

import veinsgym_pb2 as pb


@dataclass
class Event:
    kind: str                       # "init", "step", "shutdown" or "other"
    req: object
    obs: np.ndarray | None = None
    reward: float = 0.0


class GymSocket:
    def __init__(self, host: str, port: int):
        self.sock = zmq.Context.instance().socket(zmq.REP)
        self.sock.bind(f"tcp://{host}:{port}")

    def recv(self) -> Event:
        req = pb.Request()
        req.ParseFromString(self.sock.recv())
        if req.HasField("init"):
            return Event("init", req)
        if req.HasField("shutdown"):
            return Event("shutdown", req)
        if req.HasField("step"):
            obs = np.array(req.step.observation.box.values, dtype=np.float64)
            r = req.step.reward
            rew = float(r.box.values[0]) if r.HasField("box") and len(r.box.values) else 0.0
            return Event("step", req, obs, rew)
        return Event("other", req)

    def reply(self, ev: Event, action: float | None = None):
        rep = pb.Reply()
        rep.id = ev.req.id
        if action is not None:
            rep.action.box.values[:] = [action]
        self.sock.send(rep.SerializeToString())

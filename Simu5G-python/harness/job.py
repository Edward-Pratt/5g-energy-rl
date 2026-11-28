"""Run one job: a gym server plus a sequence of simulator episodes on one port.

A job writes into its own directory:
  steps.csv     the server's per-step log
  episodes.csv  one scored row per episode (scenario, run, metrics)
  server.log, sim.log
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

from . import results_files, score, sim

EPISODE_TIMEOUT_S = 900


class JobError(RuntimeError):
    pass


def _server_env() -> dict:
    # One thread per process: many servers share the CPU with the simulators.
    return dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")


def _wait(simp: subprocess.Popen, server: subprocess.Popen, what: str):
    t0 = time.monotonic()
    while simp.poll() is None:
        if server.poll() is not None:
            simp.kill()
            raise JobError(f"{what}: server exited with {server.returncode}")
        if time.monotonic() - t0 > EPISODE_TIMEOUT_S:
            simp.kill()
            raise JobError(f"{what}: episode timed out")
        time.sleep(0.05)
    if simp.returncode != 0:
        raise JobError(f"{what}: simulator exited with {simp.returncode}")


def run(spec: dict) -> Path:
    """spec: name, dir, port, server_cmd, episodes [[scenario, run], ...], pinned, meta.

    Skips the job if episodes.csv already exists (a finished job), so a batch can resume.
    """
    jdir = Path(spec["dir"])
    done = jdir / "episodes.csv"
    if done.exists():
        return done
    if jdir.exists():
        shutil.rmtree(jdir)   # an unfinished job restarts clean: logs and checkpoints append
    jdir.mkdir(parents=True)
    (jdir / "spec.json").write_text(json.dumps(spec, indent=1, default=str))
    for src, dst in spec.get("copy_in", []):
        shutil.copy2(src, dst)

    port, res = spec["port"], jdir / "sim-results"
    srv_log = open(jdir / "server.log", "wb")
    cwd = spec.get("server_cwd") or Path(__file__).resolve().parent.parent
    server = subprocess.Popen(spec["server_cmd"], cwd=cwd,
                              env=_server_env(), stdout=srv_log, stderr=subprocess.STDOUT)
    sims = []
    try:
        for i, (scenario, run_idx) in enumerate(spec["episodes"]):
            what = f"{spec['name']} episode {i} ({scenario} r{run_idx})"
            p = sim.start(Path(spec["pinned"]), scenario, run_idx, port, res, jdir / "sim.log",
                          tuple(spec.get("sim_extra", ())))
            _wait(p, server, what)
            sca, vec = sim.result_files(res, scenario, run_idx)
            s = score.sim_summary(results_files.read_sca(sca), results_files.read_delays(vec))
            sims.append({"episode": i, "scenario": scenario, "run": run_idx, **s})
            vec.unlink()   # the .vec files are large; the summary keeps what is scored
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
        srv_log.close()

    steps = pd.read_csv(jdir / "steps.csv")
    rows = []
    for s in sims:
        ep = steps[steps["episode"] == s["episode"]]
        st = score.step_summary(ep)
        row = {**spec.get("meta", {}), **s, **st}
        row["qos_ok"] = score.qos_ok(row)
        rows.append(row)
    tmp = jdir / "episodes.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.rename(done)
    return done

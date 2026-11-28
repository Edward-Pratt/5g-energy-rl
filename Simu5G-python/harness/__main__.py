"""python -m harness <sweep|eval|train|report> ...  (run from Simu5G-python/)"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import batches, config, pool, report, sim


def _levels(text: str) -> list[float]:
    out = []
    for part in text.split(","):
        if ":" in part:
            a, b, step = (float(x) for x in part.split(":"))
            out += [round(x, 4) for x in np.arange(a, b + step / 2, step)]
        else:
            out.append(float(part))
    return sorted(set(out))


def _runs(text: str):
    return {"train": config.TRAIN_RUNS, "test": config.TEST_RUNS, "fit": config.FIT_RUNS,
            "val": config.VAL_RUNS, "all": config.TRAIN_RUNS + config.TEST_RUNS}.get(text) or \
        tuple(int(x) for x in text.split(","))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="harness")
    ap.add_argument("cmd", choices=["sweep", "eval", "train", "rule", "report"])
    ap.add_argument("--batch", required=True, help="results/<batch>/")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--port_base", type=int, default=5600)
    ap.add_argument("--levels", default="0:2:0.05", help="sweep: a:b:step and/or values, comma-separated")
    ap.add_argument("--runs", default="all", help="sweep/rule: train, fit, val, test, all or a list")
    ap.add_argument("--train_runs", default="train", help="train: runs to train on (train or fit)")
    ap.add_argument("--eval_runs", default="test", help="train: runs to evaluate on (test or val)")
    ap.add_argument("--scenarios", default=",".join(config.SCENARIOS))
    ap.add_argument("--ckpt", action="append", default=[], help="eval: agent:label:path")
    ap.add_argument("--rule", action="append", default=[], help='rule: label:"--up 0.2 --down 0.02"')
    ap.add_argument("--agent", choices=["ppo", "dqn", "ppo2", "dqn2"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--tag", default="", help="train: suffix for the policy name")
    ap.add_argument("--server_args", default="", help="train: extra server flags, quoted")
    ap.add_argument("--sim_args", default="", help="train: extra simulator options, quoted")
    ap.add_argument("--metrics", type=int, default=1, help="GymConnection metricsVersion")
    ap.add_argument("--sweep_batch", default=None, help="report: batch holding the fixed sweep")
    a = ap.parse_args(argv)

    bdir = config.RESULTS / a.batch
    if a.cmd == "report":
        return _report(bdir, config.RESULTS / a.sweep_batch if a.sweep_batch else None)

    bdir.mkdir(parents=True, exist_ok=True)
    pinned = sim.pin(bdir)
    ports = batches.Ports(a.port_base)
    if a.cmd == "sweep":
        chains = batches.sweep(bdir, pinned, ports, _levels(a.levels), _runs(a.runs),
                               tuple(a.scenarios.split(",")), a.metrics)
    elif a.cmd == "rule":
        chains = [c for item in a.rule for c in batches.rule(
            bdir, pinned, ports, item.split(":", 1)[0], item.split(":", 1)[1].split(), _runs(a.runs),
            tuple(a.scenarios.split(",")))]
    elif a.cmd == "eval":
        chains = []
        for item in a.ckpt:
            agent, label, path = item.split(":", 2)
            chains.append([batches.eval_checkpoint(bdir, pinned, ports, agent, Path(path), label,
                                                   metrics=a.metrics)])
    else:
        extra = tuple(a.server_args.split())
        chains = [batches.train_then_eval(bdir, pinned, ports, a.agent, int(s), a.episodes, extra, a.tag,
                                          a.metrics, _runs(a.train_runs), _runs(a.eval_runs),
                                          tuple(a.sim_args.split()))
                  for s in a.seeds.split(",")]
    print(f"[harness] {len(chains)} chains, {a.workers} workers -> {bdir}", flush=True)
    return 1 if pool.run(chains, a.workers) else 0


def _report(bdir: Path, sweep_dir: Path | None) -> int:
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 500)
    df = report.load(bdir)
    sw = report.load(sweep_dir) if sweep_dir else df
    if not sw.empty and (sw["policy"] == "fixed").any():
        print("## Fixed-power sweep, train runs\n")
        print(report.sweep_table(sw, config.TRAIN_RUNS).round(3).to_string(index=False))
        print("\n## Fixed-power baselines: chosen on train runs, scored on held-out runs\n")
        print(report.fixed_baselines(sw).round(3).to_string(index=False))
    for split, title in (("val", "validation runs 30-39"), ("test", "held-out runs 40-49")):
        ag = report.agent_table(df, split)
        if not ag.empty:
            print(f"\n## Policies, greedy on {title} (mean and std over seeds)\n")
            print(ag.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

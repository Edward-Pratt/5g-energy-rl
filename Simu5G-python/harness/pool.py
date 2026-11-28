"""Run jobs in parallel. Each job gets its own port; a chain of jobs runs in order in one slot."""
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import job


def _run_chain(chain: list[dict]) -> list[str]:
    out = []
    for spec in chain:
        out.append(str(job.run(spec)))
        print(f"[harness] done {spec['name']}", flush=True)
    return out


def run(chains: list[list[dict]], workers: int) -> int:
    """chains: lists of job specs; jobs inside one chain depend on each other. Returns failures."""
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_chain, c): c[0]["name"] for c in chains}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception:
                failures += 1
                print(f"[harness] FAILED {futs[f]}", file=sys.stderr, flush=True)
                traceback.print_exc()
    return failures

"""Job guard for queue scripts: wait until every named run is finished (RUNS/<run>/DONE).

Exits 0 when all are DONE. Exits 2 (the job fails, so the watcher alerts) if for TIMEOUT
minutes in a row some run is still missing and no job whose script name starts with one of
the given producer prefixes is pending or running in the queue.
Usage: python3.13 -m icml27.diversity.waitfor --runs A B --producers 090_x_e3b_r4a 090_x_e3b_r4b
"""

import argparse
import sys
import time

from icml27.diversity import queue as Q
from icml27.diversity.train import RUNS


def live(prefixes):
    names = [p.name for d in ("pending", "running") for p in (Q.QUEUE / d).glob("*.sh")]
    return [n for n in names if any(n.startswith(pr) for pr in prefixes)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--producers", nargs="+", required=True)
    ap.add_argument("--timeout-min", type=float, default=30.0)
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--proceed-if-orphan", action="store_true",
                    help="exit 0 as soon as no producer is pending or running (the job then trains the run itself)")
    a = ap.parse_args(argv)
    orphan = None
    while True:
        missing = [r for r in a.runs if not (RUNS / r / "DONE").exists()]
        if not missing:
            print("waitfor: ready", a.runs, flush=True)
            return 0
        if live(a.producers):
            orphan = None
        elif a.proceed_if_orphan:
            print("waitfor: no live producer; proceeding, the job trains", missing, "itself", flush=True)
            return 0
        else:
            orphan = orphan or time.time()
            if time.time() - orphan > a.timeout_min * 60:
                print(f"waitfor: FAIL, {missing} missing and no pending or running producer {a.producers} "
                      f"for {a.timeout_min} min", file=sys.stderr, flush=True)
                return 2
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())

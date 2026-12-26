"""One watcher for the real queue. Exits (printing why) as soon as one of these happens:
  FAILED   a new script appears in failed/
  DONE     a watched script (pending, running or held when the watcher started) reaches done/ AND its output
           is complete (verify.py); done/ with incomplete output exits as INCOMPLETE
  HELD     a watched script that was pending or running moves to held/ (RAM guard stop or hold); the guard moves a
           stopped script out of failed/ within seconds, so failed/ alone can miss it
  STALLED  a running job's script waits on a file (`until [ -f PATH ]` or waitfor --runs) that has
           been missing for 30 minutes while no other job is pending or running that could produce it
Run in the background: python3.13 -m icml27.diversity.watch [--all]
  --all: DONE only when EVERY watched job is verified done (failures, holds and incomplete outputs still exit at once)
"""

import re
import sys
import time
from pathlib import Path

from icml27.diversity import queue as Q
from icml27.diversity import verify
from icml27.diversity.train import RUNS

STALL_MIN = 30


def names(d):
    return {p.name for p in (Q.QUEUE / d).glob("*.sh")}


def awaited(script):
    text = script.read_text()
    files = [Path(m) for m in re.findall(r"until \[ -f (\S+) \]", text)]
    for m in re.finditer(r"waitfor --runs (.+?) --producers", text):
        files += [RUNS / r / "DONE" for r in m.group(1).split()]
    return files


def main():
    wait_all = "--all" in sys.argv[1:]
    failed0, active0 = names("failed"), names("pending") | names("running")
    watched = active0 | names("held")
    missing_since = {}
    print("watching", sorted(watched), flush=True)
    while True:
        new_failed = names("failed") - failed0
        if new_failed:
            print("FAILED", sorted(new_failed), flush=True)
            return 1
        finished = watched & names("done")
        if wait_all and finished:
            bad = sorted(n for n in finished if verify.output_check(n)[0] is False)
            if bad:
                print("INCOMPLETE", [verify.status(n) for n in bad], flush=True)
                return 3
            if finished == watched:
                print("ALL DONE", len(finished), "jobs verified", flush=True)
                return 0
            finished = set()
        if finished:
            bad = sorted(n for n in finished if verify.output_check(n)[0] is False)
            if bad:
                print("INCOMPLETE", [verify.status(n) for n in bad], flush=True)
                return 3
            print("DONE", [verify.status(n) for n in sorted(finished)], flush=True)
            return 0
        newly_held = (active0 & names("held"))
        if newly_held:
            print("HELD", [verify.status(n) for n in sorted(newly_held)], flush=True)
            return 4
        run, pend = names("running"), names("pending")
        for s in run:
            path = Q.QUEUE / "running" / s
            if not path.exists():
                continue
            for f in awaited(path):
                key = (s, str(f))
                if f.exists():
                    missing_since.pop(key, None)
                    continue
                missing_since.setdefault(key, time.time())
                others = (run - {s}) | pend
                if not others and time.time() - missing_since[key] > STALL_MIN * 60:
                    print("STALLED", s, "waits for", f, "and no other job is pending or running", flush=True)
                    return 2
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())

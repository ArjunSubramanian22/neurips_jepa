"""Keep free RAM above 30% while the queue runs (user rule). Runs alongside the queue runner; restartable.

Every 60 s it reads `memory_pressure`'s free percentage:
  - free < 30% twice in a row: hold new starts (move every pending job to queue/held/).
  - free still < 30% three minutes later: stop the newest running job (SIGTERM to the job shell's process tree, never the runner; jobs
    checkpoint atomically and resume), and move its script back to queue/held/ so it restarts unchanged.
  - free >= 45% and nothing stopped in the last 5 minutes: release one held job (oldest name first) to pending;
    a job the guard has stopped is released only when at most one other job is running (no stop/restart loop).
Every action is appended to queue/ram_guard.log. Never touches jobs it did not hold or stop.
"""

import os
import re
import signal
import subprocess
import time
from pathlib import Path

Q = Path("/Users/Arjun/icml27_durable/queue")
HELD = Q / "held"
LOG = Q / "ram_guard.log"
LOW, HIGH = 30, 45


def free_pct():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")


def stop_newest():
    running = sorted((Q / "running").glob("*.sh"), key=lambda p: p.stat().st_ctime)  # rename into running/ updates ctime
    if not running:
        return
    job = running[-1]
    # jobs share the runner's process group, so never killpg: kill the job shell's descendants, then the shell
    shells = subprocess.run(["pgrep", "-f", f"^/bin/zsh {job}"], capture_output=True, text=True).stdout.split()

    def descendants(pid):
        kids = subprocess.run(["pgrep", "-P", pid], capture_output=True, text=True).stdout.split()
        return [d for k in kids for d in descendants(k)] + kids

    for sh in shells:
        for pid in descendants(sh) + [sh]:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
    for _ in range(60):  # the runner moves a stopped job to failed/
        time.sleep(2)
        f = Q / "failed" / job.name
        if f.exists():
            f.replace(HELD / job.name)
            break
    (HELD / (job.name + ".stopped")).write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    log(f"stopped {job.name} (free below {LOW}%); held for restart")


def main():
    HELD.mkdir(exist_ok=True)
    low_count, last_stop = 0, 0.0
    log("guard started")
    while True:
        p = free_pct()
        if p < LOW:
            low_count += 1
            if low_count == 2:
                for job in sorted((Q / "pending").glob("*.sh")):
                    job.replace(HELD / job.name)
                    log(f"held {job.name} (free {p}%)")
            if low_count >= 5 and time.time() - last_stop > 300:
                stop_newest()
                last_stop = time.time()
        else:
            low_count = 0
            if p >= HIGH and time.time() - last_stop > 300:
                held = sorted(HELD.glob("*.sh"))
                n_run = len(list((Q / "running").glob("*.sh")))
                # a job the guard stopped once restarts only next to at most one other job (no stop/restart loop)
                ok = held and n_run < (2 if (HELD / (held[0].name + ".stopped")).exists() else 3)
                if ok:
                    (HELD / (held[0].name + ".stopped")).unlink(missing_ok=True)
                    held[0].replace(Q / "pending" / held[0].name)
                    log(f"released {held[0].name} (free {p}%)")
                    time.sleep(240)  # let it start and settle before the next decision
        time.sleep(60)


if __name__ == "__main__":
    main()

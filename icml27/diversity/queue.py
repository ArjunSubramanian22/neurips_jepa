"""Restartable job queue for the diversity program.

Jobs are shell scripts in QUEUE/pending named <priority>_<name>.sh (lower
priority runs first). Each job declares its resources on a comment line,
e.g. "# gpu=1 mem=3" (gpu slots, GB). The runner moves a job to running/,
then done/ or failed/, appends every event to QUEUE/queue.log and writes the
job's output to QUEUE/logs/<name>.log. Jobs must be idempotent: on restart,
anything left in running/ goes back to pending/.

  python3.13 -m icml27.diversity.queue run     # start or resume the runner
  python3.13 -m icml27.diversity.queue status
  python3.13 -m icml27.diversity.queue add <priority> <name> <command...>
"""

import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from icml27.diversity import smoke

QUEUE = smoke.path(Path("/Users/Arjun/icml27_durable/queue"), "queue")
GPU_SLOTS = 3
MEM_GB = 16
REPO = Path(__file__).resolve().parents[2]
ENV = "/private/tmp/icml-stage5-env.sh"


def dirs():
    for d in ("pending", "running", "done", "failed", "logs"):
        (QUEUE / d).mkdir(parents=True, exist_ok=True)


def log(msg):
    with open(QUEUE / "queue.log", "a") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")


def resources(path):
    text = path.read_text()
    gpu = re.search(r"#\s*gpu=(\d+)", text)
    mem = re.search(r"mem=(\d+(?:\.\d+)?)", text)
    return int(gpu.group(1)) if gpu else 1, float(mem.group(1)) if mem else 2.0


def add(priority, name, command, gpu=1, mem=2):
    dirs()
    body = f"#!/bin/zsh\n# gpu={gpu} mem={mem}\nset -e\ncd {REPO}\nsource {ENV}\n{command}\n"
    p = QUEUE / "pending" / f"{int(priority):03d}_{name}.sh"
    p.write_text(body)
    p.chmod(0o755)
    log(f"added {p.name}")
    return p


def run():
    dirs()
    for p in (QUEUE / "running").glob("*.sh"):
        p.rename(QUEUE / "pending" / p.name)
        log(f"requeued {p.name} after restart")
    procs = {}
    log("runner started")
    while True:
        for name, (proc, path, res) in list(procs.items()):
            code = proc.poll()
            if code is None:
                continue
            dest = "done" if code == 0 else "failed"
            path.rename(QUEUE / dest / path.name)
            log(f"{dest} {path.name} exit={code}")
            del procs[name]
        used_gpu = sum(r[0] for _, _, r in procs.values())
        used_mem = sum(r[1] for _, _, r in procs.values())
        for path in sorted((QUEUE / "pending").glob("*.sh")):
            gpu, mem = resources(path)
            if used_gpu + gpu > GPU_SLOTS or used_mem + mem > MEM_GB:
                continue
            running = QUEUE / "running" / path.name
            path.rename(running)
            out = open(QUEUE / "logs" / (path.stem + ".log"), "a")
            proc = subprocess.Popen(["caffeinate", "-i", "-s", "/bin/zsh", str(running)], stdout=out,
                                    stderr=subprocess.STDOUT, cwd=REPO)
            procs[path.name] = (proc, running, (gpu, mem))
            used_gpu, used_mem = used_gpu + gpu, used_mem + mem
            log(f"started {path.name} gpu={gpu} mem={mem}")
        (QUEUE / "heartbeat").write_text(datetime.now().isoformat(timespec="seconds"))
        time.sleep(15)


def status():
    dirs()
    for d in ("running", "pending", "failed"):
        names = sorted(p.name for p in (QUEUE / d).glob("*.sh"))
        print(f"{d} ({len(names)}):", *names, sep="\n  ")
    print("done:", len(list((QUEUE / "done").glob("*.sh"))))
    hb = QUEUE / "heartbeat"
    print("heartbeat:", hb.read_text() if hb.exists() else "none")


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "run":
        run()
    elif op == "status":
        status()
    elif op == "add":
        add(sys.argv[2], sys.argv[3], " ".join(sys.argv[4:]))

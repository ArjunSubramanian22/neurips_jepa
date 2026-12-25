"""Speculative encoder starts while 085_x_e2_repair_tv3_K64_s0 finishes (docs/ICML_DIVERSITY_E2_REPAIR.md,
"Speculative starts"). Reads only training logs (sec_per_step, loss finiteness) and memory; never a result.

Order: (a) e2_enc_K8_s0_tv3, (b) e2_enc_K64_s0_tv3idm. Each is added to the queue only when a GPU slot is
free and RAM free >= START_FREE %. After each start, tv3_K64's seconds per step on its active run log is
compared with the same log's rows from before the start. If it rises > 15%, or RAM free < 30%, the
newest running speculative job is stopped (its python process is killed; the runner records it failed).
The seed-1 swap is never touched. Exits when job 085 tv3_K64 leaves running/ and no speculative job is
pending. Log: /Users/Arjun/icml27_durable/queue/spec_monitor.log
"""

import json
import math
import re
import subprocess
import time
from pathlib import Path

from icml27.diversity import queue as Q
from icml27.diversity.train import RUNS

JOB = "085_x_e2_repair_tv3_K64_s0.sh"
STAGES = ["e2_enc_K64_s0_tv3", "e2_dyn_E64tv3_D64_s0", "e2_cost_E64tv3_C64_s0"]
SPEC = [("086_x_e2_spec_enc_tv3_K8_s0", "x_e2_spec_enc_tv3_K8_s0", 8, "tv3"),
        ("087_x_e2_spec_enc_tv3idm_K64_s0", "x_e2_spec_enc_tv3idm_K64_s0", 64, "tv3idm")]
START_FREE, STOP_FREE, SLOW = 40, 30, 1.15
LOG = Q.QUEUE / "spec_monitor.log"


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def ram_free():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


def rows(run):
    p = RUNS / run / "log.jsonl"
    if not p.exists():
        return []
    out = []
    for l in p.read_text().splitlines():
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if "sec_per_step" in r:
            out.append(r)
    return out


def active_stage():
    cand = [(RUNS / r / "log.jsonl").stat().st_mtime if (RUNS / r / "log.jsonl").exists() else 0 for r in STAGES]
    i = max(range(len(STAGES)), key=lambda k: cand[k])
    return STAGES[i] if cand[i] else None


def running_names():
    return {p.name for p in (Q.QUEUE / "running").glob("*.sh")}


def stop(prefix, k, tag):
    pat = f"explore renc --env e2 --seed 0 --rtag {tag} --k {k}"
    pids = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True).stdout.split()
    for pid in pids:
        subprocess.run(["kill", pid])
    log(f"STOPPED {prefix} (pids {pids})")


def finite_losses(run):
    return all(math.isfinite(r.get("loss", 0.0)) for r in rows(run))


def main():
    started = []  # (prefix, k, tag, stage, baseline_sps, n_rows_at_start)
    queue_left = list(SPEC)
    while JOB in running_names() or any((Q.QUEUE / "pending" / f"{p}.sh").exists() for p, *_ in SPEC):
        free = ram_free()
        live = [s for s in started if any(n.startswith(s[0]) for n in running_names())]
        if live and free < STOP_FREE:
            s = live[-1]
            log(f"RAM free {free}% < {STOP_FREE}%")
            stop(s[0], s[1], s[2])
            started.remove(s)
            queue_left = []  # no further speculative starts after a stop
        for s in list(live):
            st, base, n0 = s[3], s[4], s[5]
            r = rows(st) if st else []
            new = [x["sec_per_step"] for x in r[n0:]]
            if base and len(new) >= 3:
                now = sum(new[-3:]) / 3
                if now > SLOW * base:
                    log(f"{st}: {now:.3f} s/step vs {base:.3f} before {s[0]} (> {SLOW:.2f}x)")
                    stop(s[0], s[1], s[2])
                    started.remove(s)
                    queue_left = []
                    break
        for s in live:
            run = f"e2_enc_K{s[1]}_s0_{s[2]}"
            if not finite_losses(run):
                log(f"non-finite loss in {run}")
        if queue_left and JOB in running_names() and len(running_names()) < Q.GPU_SLOTS and free >= START_FREE:
            prefix, name, k, tag = queue_left.pop(0)
            st = active_stage()
            r = rows(st) if st else []
            base = sum(x["sec_per_step"] for x in r[-3:]) / 3 if len(r) >= 3 else None
            Q.add(int(prefix[:3]), name, f"python3.13 -m icml27.diversity.explore renc --env e2 --seed 0 --rtag {tag} --k {k}",
                  gpu=1, mem=3)
            started.append((prefix, k, tag, st, base, len(r)))
            log(f"queued {prefix}: stage {st}, baseline {base} s/step, RAM free {free}%")
        time.sleep(60)
    log("tv3_K64 job finished; monitor exits. Speculative jobs still running continue: " +
        str([s[0] for s in started if any(n.startswith(s[0]) for n in running_names())]))


if __name__ == "__main__":
    main()

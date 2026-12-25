"""Smoke test of every queue job type, launched as the queue launches it.

Run with ICML_SMOKE set (refuses otherwise):
  ICML_SMOKE=/Users/Arjun/icml27_durable/smoke python3.13 -m icml27.diversity.smoke_run
Each job script is written by the same code that writes real ones (step4_jobs / queue.add) into
$ICML_SMOKE/queue/pending, then started one at a time with
  caffeinate -i -s /bin/zsh <script>   (cwd = repo, as queue.run does)
after a memory check. Afterwards the harness checks that every run each job should produce has
DONE (and final.pt) and every plan/swap output has the expected number of rows and keys. It never
reads or reports success values. Report: $ICML_SMOKE/report.json.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from icml27.diversity import smoke

if not smoke.on():
    sys.exit("refusing to run: ICML_SMOKE is not set")

from icml27.diversity import explore as X  # noqa: E402
from icml27.diversity import queue as Q  # noqa: E402
from icml27.diversity import step4_jobs as J  # noqa: E402
from icml27.diversity.train import RUNS  # noqa: E402

REAL_RUNS = Path("/Users/Arjun/icml27_durable/runs")
ROOT = Path(smoke.ROOT)
REPORT = []


def memory_ok():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    free = int(re.search(r"free percentage: (\d+)%", out).group(1))
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    swfree = float(re.search(r"free = ([\d.]+)M", sw).group(1))
    # RAM pressure decides; macOS swap grows and rarely shrinks, so free swap is logged only
    return free >= 30, free, swfree


def link_pilot(run):
    """Read-only use of a real pilot run: per-file symlinks into a fresh smoke run directory, so
    anything written there (e.g. a latent cache) lands in the smoke folder, never in the real run."""
    dst = RUNS / run
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("final.pt", "config.json", "DONE"):
        if (REAL_RUNS / run / f).exists() and not (dst / f).exists():
            (dst / f).symlink_to(REAL_RUNS / run / f)


def cells_of(cmd):
    out = []
    for m in re.finditer(r'--env (\S+) --seed (\d+) --rtag (\S+) --cells "([^"]+)" --goalsets (\S+)', cmd):
        e, s, tag, cells, goals = m.groups()
        for c in cells.split(";"):
            ke, kd, kc = c.split(",")
            out.append((e, int(s), tag, int(ke), kd, int(kc), goals.split(",")))
    return out


def expected(cmd):
    runs, plans = set(), []
    for e, s, tag, ke, kd, kc, goals in cells_of(cmd):
        runs |= {X.r_enc(e, ke, s, tag), X.r_dyn(e, ke, kd, s, tag), X.r_cst(e, ke, kc, s, tag)}
        plans += [X.OUT / e / f"plan_R{tag}_E{ke}_D{kd}_C{kc}_{g}_s{s}.jsonl" for g in goals]
    from icml27.diversity import pilot as P
    for m in re.finditer(r"pilot (encoder|dynamics|cost|eval) --env (\S+) --seed (\d+) --(k|cell) (\S+)", cmd):
        op, e, s, _, v = m.groups()
        s = int(s)
        if op == "encoder":
            runs.add(P.enc(e, int(v), s))
        elif op == "dynamics":
            runs.add(P.dyn(e, *map(int, v.split(",")), s))
        elif op == "cost":
            runs.add(P.cst(e, *map(int, v.split(",")), s))
        else:
            ke, kd, kc = v.split(",")
            plans.append(P.WRITE / e / f"E{ke}_D{kd}_C{kc}_s{s}.jsonl")
    for m in re.finditer(r"swap --env (\S+) --seed (\d+) --cell (\S+) --arms (\S+)", cmd):
        e, s, cell, arms = m.groups()
        plans += [X.OUT / e / f"swap_{cell}_s{s}_val_{a}.jsonl" for a in arms.split(",")]
    return sorted(runs), plans


def check(cmd):
    runs, outs = expected(cmd)
    problems = []
    for r in runs:
        for f in ("DONE", "final.pt"):
            if not (RUNS / r / f).exists():
                problems.append(f"missing {r}/{f}")
    for p in outs:
        if not p.exists():
            problems.append(f"missing {p.name}")
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        if len(rows) != 2 or not all({"goal_index", "unit", "success"} <= set(r) for r in rows):
            problems.append(f"{p.name}: {len(rows)} rows (want 2) or missing keys")
    return runs, [p.name for p in outs], problems


def run_script(path, timeout_h=2.0):
    while True:
        ok, free, swfree = memory_ok()
        if ok:
            break
        print(f"memory wait: free {free}%, swap free {swfree:.0f}M", flush=True)
        time.sleep(300)
    running = Q.QUEUE / "running" / path.name
    path.rename(running)
    log = open(Q.QUEUE / "logs" / (path.stem + ".log"), "a")
    t0 = time.time()
    proc = subprocess.Popen(["caffeinate", "-i", "-s", "/bin/zsh", str(running)], stdout=log,
                            stderr=subprocess.STDOUT, cwd=Q.REPO, env=os.environ.copy())
    try:
        code = proc.wait(timeout=timeout_h * 3600)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "timeout"
    dest = "done" if code == 0 else "failed"
    running.rename(Q.QUEUE / dest / path.name)
    return code, time.time() - t0


def main():
    for d in ("pending", "running", "done", "failed", "logs"):
        (Q.QUEUE / d).mkdir(parents=True, exist_ok=True)
    for r in ("e3b_dyn_E64_D1_s0", "e3b_cost_E64_C1_s0", "e2_dyn_E1_D1_s0", "e2_cost_E1_C1_s0"):
        link_pilot(r)
    jobs = []
    jobs += J.repair("e2", 0, "tv1")                                  # step 3 (as jobs 085)
    jobs += [J.narrow("e2", 0, "tv1", 1), J.rich("e2", 0, "tv1", 1)]   # step 4/5, N = 1, remedy 1p5
    jobs += [J.narrow("e2", 0, "tv1", 8), J.rich("e2", 0, "tv1", 8)]   # K = 8 backup, remedy 8p5
    jobs += [J.narrow("e3b", 0, "tv3", 1), J.rich("e3b", 0, "tv3", 1)]
    jobs += J.repair("e2", 0, "tv3idm")                               # IDM fallback
    jobs += [J.narrow("e2", 1, "tv1", 1), J.rich("e3b", 1, "tv3", 1, remedy=False)]  # second seed
    jobs += [("x_e3b_swap_E64_D1_C1_s0",
              "until [ -f /Users/Arjun/icml27_durable/runs/e3b_dyn_E64_D1_s0/final.pt ]; do sleep 300; done\n"
              "python3.13 -m icml27.diversity.explore swap --env e3b --seed 0 --cell E64_D1_C1 --arms LL,TL --limit 2"),
             ("x_e2_swap_E1_D1_C1_s0",
              "python3.13 -m icml27.diversity.explore swap --env e2 --seed 0 --cell E1_D1_C1 --arms LL,TL,TP --limit 2")]
    jobs += [J.rich("e3b", 0, "tv1", 1, validity=True)]               # E3b tv1 branch (21:58 amendment)
    jobs += J.e1_train(0) + J.e1_eval(0)                              # E1 exploratory plan
    only = set(sys.argv[1:])
    paths = [Q.add(100 + i, name, cmd) for i, (name, cmd) in enumerate(jobs) if not only or name in only]
    for path in paths:
        cmd = path.read_text()
        print(f"--- {path.name}", flush=True)
        code, sec = run_script(path)
        runs, outs, problems = check(cmd) if code == 0 else ([], [], ["job failed, see log"])
        r = {"job": path.name, "exit": code, "seconds": round(sec), "runs": runs, "outputs": outs, "problems": problems}
        REPORT.append(r)
        print(json.dumps(r), flush=True)
        (ROOT / "report.json").write_text(json.dumps(REPORT, indent=1))
        if code != 0:
            print("stopping after a failure", flush=True)
            break
    # guard: exits 0 when DONE exists, 2 when nothing will produce the run
    done_run = next(iter(expected(jobs[0][1])[0]), None)
    g_ok = subprocess.run([sys.executable, "-m", "icml27.diversity.waitfor", "--runs", done_run, "--producers", "zzz",
                           "--timeout-min", "0.02", "--poll", "0.5"], cwd=Q.REPO).returncode if done_run else None
    g_orphan = subprocess.run([sys.executable, "-m", "icml27.diversity.waitfor", "--runs", "no_such_run",
                               "--producers", "zzz", "--timeout-min", "0.02", "--poll", "0.5"], cwd=Q.REPO).returncode
    REPORT.append({"job": "waitfor", "ready_exit": g_ok, "orphan_exit": g_orphan,
                   "problems": [] if (g_ok == 0 and g_orphan == 2) else ["guard exit codes wrong"]})
    (ROOT / "report.json").write_text(json.dumps(REPORT, indent=1))
    print(json.dumps(REPORT[-1]), flush=True)


if __name__ == "__main__":
    main()

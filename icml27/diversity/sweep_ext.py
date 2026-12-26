"""Item 2 POST-HOC extension (user decision 26 December 2026; docs/ICML_DIVERSITY_SIGREG_ITEMS.md).

Resumes sweep cells S15, S12, S6, S3 and S9 (both seeds) from their saved 5,000-step state to 20,000 steps on
the ORIGINAL 20,000-step schedule. Separates "not yet escaped" from "stays collapsed". Post hoc: it cannot change
the frozen sweep verdict (scored at 5,000 steps).

The frozen sweep runs are never written: state.pt and log.jsonl are copied into a new run directory
sweep_e2_{cell}_s{seed}_ext, which then resumes (same optimiser, scheduler and sampler RNG state).

  python3.13 -m icml27.diversity.sweep_ext train   --cell S15 --seed 0
  python3.13 -m icml27.diversity.sweep_ext metrics --cell S15 --seed 0
  python3.13 -m icml27.diversity.sweep_ext score
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from icml27.diversity import kill_test as KT
from icml27.diversity import smoke
from icml27.diversity import sweep as SW
from icml27.diversity import train as T

CELLS = ("S15", "S12", "S6", "S3", "S9")
CKPTS = (7500, 10000, 15000, 20000)
METRICS = SW.OUT / "sweep_ext_metrics.jsonl"
PRED = Path("reports/icml27/diversity/sigreg/sweep_ext_predictions.json")


def run_name(cell, seed):
    return SW.run_name(cell, seed) + "_ext"


def prepare(cell, seed):
    """Copy the paused state of the frozen run into the extension run (once; atomic per file)."""
    src, dst = T.RUNS / SW.run_name(cell, seed), T.RUNS / run_name(cell, seed)
    assert (src / f"PAUSED_{smoke.pick(5000, 20)}").exists(), f"{src} is not paused"
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "state.pt").exists():
        return dst
    for f in ("log.jsonl", "state.pt"):  # state.pt last: its presence marks a complete copy
        tmp = dst / (f + ".tmp")
        shutil.copyfile(src / f, tmp)
        os.replace(tmp, dst / f)
    return dst


def do_train(cell, seed):
    K, N, G, lam = SW.CELLS[cell]
    prepare(cell, seed)
    T.train(run_name(cell, seed), f"e2_K64_s{seed}", smoke.pick(20000, 40), batch=N, seed=seed,
            layouts_per_batch=G, layout_subset=KT.subset(seed, K), stop_at=None,
            ckpt_steps=smoke.pick(CKPTS, (30, 40)), sigreg_weight=lam)


def do_metrics(cell, seed, device):
    run = run_name(cell, seed)
    done = set()
    if METRICS.exists():
        done = {(r["run"], r["checkpoint"]) for r in map(json.loads, METRICS.read_text().splitlines())}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    for which in smoke.pick(CKPTS, (30, 40)):
        if (run, which) in done:
            continue
        row = dict(KT.measure(run, which, device), cell=cell, seed=seed)
        print(json.dumps(row), flush=True)
        with open(METRICS, "a") as f:
            f.write(json.dumps(row) + "\n")


def score():
    P = json.loads(PRED.read_text())
    ext = {(r["cell"], r["seed"], r["checkpoint"]): r for r in map(json.loads, METRICS.read_text().splitlines())}
    base = {(r["cell"], r["seed"], r["checkpoint"]): r for r in map(json.loads, SW.METRICS.read_text().splitlines())}
    runs = []
    for cell in CELLS:
        for s in (0, 1):
            traj = [(ck, base[(cell, s, ck)]["class"]) for ck in SW.CKPTS if (cell, s, ck) in base]
            traj += [(ck, ext[(cell, s, ck)]["class"]) for ck in CKPTS if (cell, s, ck) in ext]
            end = ext.get((cell, s, 20000))
            pc = P["cells"][cell]
            runs.append({"cell": cell, "seed": s, "class_20000": end and end["class"],
                         "share_20000": end and end["within_layout_share"], "r2_20000": end and end["r2_min"],
                         "price_prediction": pc["price_prediction"], "EPL_prediction": pc["EPL_prediction"],
                         "price_correct": end is not None and end["class"] == pc["price_prediction"],
                         "EPL_correct": end is not None and end["class"] == pc["EPL_prediction"],
                         "trajectory": traj})
    out = {"post_hoc": True, "runs": runs,
           "correct": {"price": sum(r["price_correct"] for r in runs), "EPL": sum(r["EPL_correct"] for r in runs),
                       "of": len(runs)}}
    (SW.OUT / "sweep_ext_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["train", "metrics", "score"])
    ap.add_argument("--cell", choices=CELLS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    if a.op == "train":
        do_train(a.cell, a.seed)
    elif a.op == "metrics":
        do_metrics(a.cell, a.seed, a.device)
    else:
        score()


if __name__ == "__main__":
    main()

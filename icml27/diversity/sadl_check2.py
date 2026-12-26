"""SADL check 2 (approved 26 December 2026; protocol docs/ICML_DIVERSITY_SADL_CHECK2_PROTOCOL.md, predictions
reports/icml27/diversity/sadl/check2_predictions.json): LayerNorm in place of BatchNorm1d in the projector and pred_proj
of M1. Nothing else changes: E2 K64, original loss, lambda 0.09, batch 128, 20,000-step schedule paused at 5,000.
Cells: LR random batches (as sweep S1 / kill cell 1), LB block batches G = 8 (as kill cell 2); seeds 0 and 1.
Metrics: kill_test.measure (classes unchanged) plus SADL's H / Z statistics (sadl_check1.measure).
"""

import argparse
import json
from pathlib import Path

from icml27.diversity import kill_test as KT
from icml27.diversity import sadl_check1 as C1
from icml27.diversity import smoke
from icml27.diversity import train as T

OUT = smoke.path(Path("reports/icml27/diversity/sadl"), "sadl")
METRICS = OUT / "check2_metrics.jsonl"
PRED = Path("reports/icml27/diversity/sadl/check2_predictions.json")
CELLS = {"LR": None, "LB": 8}
CKPTS = (500, 1000, 2000, 5000)


def run_name(cell, seed):
    return f"sadl2_{cell}_s{seed}"


def do_train(cell, seed):
    T.train(run_name(cell, seed), f"e2_K64_s{seed}", smoke.pick(20000, 30), seed=seed, layouts_per_batch=CELLS[cell],
            stop_at=smoke.pick(5000, 20), ckpt_steps=smoke.pick(CKPTS, (10, 20)), norm="layer")


def do_metrics(cell, seed, device="mps"):
    run = run_name(cell, seed)
    done = {(r["run"], r["checkpoint"]) for r in map(json.loads, METRICS.read_text().splitlines())} if METRICS.exists() else set()
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    for which in smoke.pick(CKPTS, (10, 20)):
        if (run, which) in done:
            continue
        row = dict(KT.measure(run, which, device), cell=cell, seed=seed)
        hz = C1.measure(run, which, device)
        row.update({f"{u}_{k}": hz[u][k] for u in ("H", "Z") for k in ("f", "erank", "cos", "within_group_share", "r2_min")},
                   sadl_class_H=hz["sadl_class_H"])
        print(json.dumps(row), flush=True)
        with open(METRICS, "a") as f:
            f.write(json.dumps(row) + "\n")


def score():
    last = smoke.pick(5000, 20)
    rows = [json.loads(l) for l in METRICS.read_text().splitlines()] if METRICS.exists() else []
    c = {(r["cell"], r["seed"]): r for r in rows if r["checkpoint"] == last}
    cls = lambda x, s: c[(x, s)]["class"] if (x, s) in c else "not run"  # noqa: E731
    runs = {f"{x}_s{s}": cls(x, s) for x in CELLS for s in (0, 1)}
    lb_healthy = all(cls("LB", s) == "healthy" for s in (0, 1))
    lr_not = all(cls("LR", s) in ("partial", "collapsed") for s in (0, 1))
    lr_healthy = all(cls("LR", s) == "healthy" for s in (0, 1))
    if not lb_healthy:
        verdict = "inconclusive: block not healthy under LayerNorm (propose the no-normalisation variant; not run)"
    elif lr_not:
        verdict = "composition: random not healthy and block healthy without BatchNorm (prediction P1)"
    elif lr_healthy:
        verdict = "BatchNorm-dependent: random healthy under LayerNorm in both seeds (P2)"
    else:
        verdict = "mixed: seeds disagree on random (P3)"
    out = {"runs": runs, "verdict": verdict,
           "LR_strictly_collapsed": {f"s{s}": cls("LR", s) == "collapsed" for s in (0, 1)},
           "detail": {f"{x}_s{s}": {k: c[(x, s)].get(k) for k in ("within_layout_share", "r2_min", "H_f", "H_erank",
                                                                   "Z_f", "Z_erank", "H_within_group_share")}
                      for x in CELLS for s in (0, 1) if (x, s) in c},
           "predictions": json.loads(PRED.read_text()) if PRED.exists() else None}
    (OUT / "check2_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["train", "metrics", "score"])
    ap.add_argument("--cell", choices=list(CELLS))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    {"train": lambda: do_train(a.cell, a.seed), "metrics": lambda: do_metrics(a.cell, a.seed), "score": score}[a.op]()


if __name__ == "__main__":
    main()

"""Item 5: VICReg in place of SIGReg (docs/ICML_DIVERSITY_SIGREG_ITEMS.md, item 5; predictions in
reports/icml27/diversity/sigreg/vicreg_predictions.json). M1 model, our loop, everything else as kill-test cells 1-3.

Tuning (development layouts only; amendment V1, 26 December 2026, before any run): VICReg weight w in WEIGHTS on E2
K = 8 random batches (kill_test's K = 8 subset, as sweep S11, which was healthy in both seeds with SIGReg), seed 0,
class at 5,000 steps. Selection, fixed before training: among healthy runs the highest R2min, ties to the weight
closest to 1 (VICReg's default ratio). If no weight is healthy, item 5 stops: "inconclusive", main cells not run.
Main cells at the selected weight, seeds 0 and 1: VR = E2 K64 random batches, VB = E2 K64 block batches (G = 8).
Prediction (one, both seeds): VR not healthy (partial or collapsed) and VB healthy.
"""

import argparse
import json
from pathlib import Path

from icml27.diversity import kill_test as KT
from icml27.diversity import smoke
from icml27.diversity import train as T

OUT = smoke.path(Path("reports/icml27/diversity/sigreg"), "sigreg")
METRICS = OUT / "vicreg_metrics.jsonl"
SELECTED = OUT / "vicreg_selected.json"
PRED = Path("reports/icml27/diversity/sigreg/vicreg_predictions.json")
WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
CKPTS = (500, 1000, 2000, 5000)
MAIN = {"VR": None, "VB": 8}


def run_name(cell, seed, w=None):
    return f"vicreg_tune_w{w:g}_s{seed}" if cell == "T" else f"vicreg_{cell}_s{seed}"


def weight(cell, w):
    if cell == "T":
        return w
    w = json.loads(SELECTED.read_text())["weight"]
    assert w is not None or smoke.on(), "item 5 stopped: no weight healthy on the tuning setting"
    return 1.0 if w is None else w  # smoke only: exercise the main cells whatever the 30-step tuning gave


def do_train(cell, seed, w=None):
    K, G = (8, None) if cell == "T" else (64, MAIN[cell])
    T.train(run_name(cell, seed, w), f"e2_K64_s{seed}", smoke.pick(20000, 30), seed=seed,
            layouts_per_batch=G, layout_subset=KT.subset(seed, K), stop_at=smoke.pick(5000, 20),
            ckpt_steps=smoke.pick(CKPTS, (10, 20)), sigreg_weight=weight(cell, w), sigreg_mode="vicreg")


def rows():
    return list(map(json.loads, METRICS.read_text().splitlines())) if METRICS.exists() else []


def stopped_collapsed(run):
    log = T.RUNS / run / "log.jsonl"
    return log.exists() and any(r.get("latent_std", 1.0) < 1e-3 for r in map(json.loads, log.read_text().splitlines()))


def do_metrics(cell, seed, w=None, device="mps"):
    run = run_name(cell, seed, w)
    done = {(r["run"], r["checkpoint"]) for r in rows()}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    for which in smoke.pick(CKPTS, (10, 20)):
        if (run, which) in done:
            continue
        if not (T.RUNS / run / f"ckpt_{which}.pt").exists():  # train.py stops a run whose latent std falls below 1e-3
            assert stopped_collapsed(run), f"{run}: checkpoint {which} missing and no collapse stop logged"
            row = {"run": run, "checkpoint": which, "class": "collapsed", "note": "no checkpoint: training stopped on collapsed latents"}
        else:
            row = KT.measure(run, which, device)
        row.update(cell=cell, seed=seed, weight=weight(cell, w))
        print(json.dumps(row), flush=True)
        with open(METRICS, "a") as f:
            f.write(json.dumps(row) + "\n")


def select():
    last = smoke.pick(5000, 20)
    tune = {r["weight"]: r for r in rows() if r["cell"] == "T" and r["checkpoint"] == last}
    assert set(tune) == set(WEIGHTS), sorted(tune)
    healthy = [w for w in WEIGHTS if tune[w]["class"] == "healthy"]
    w = max(healthy, key=lambda w: (tune[w]["r2_min"], -abs(w - 1))) if healthy else None
    out = {"weight": w, "rule": "healthy -> max R2min, ties to w closest to 1",
           "decision": "RUN_MAIN" if healthy else "INCONCLUSIVE: no weight healthy on E2 K8 random; main cells not run",
           "tuning": {str(k): {"class": v["class"], "share": v.get("within_layout_share"), "r2_min": v.get("r2_min")}
                      for k, v in tune.items()}}
    SELECTED.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("SELECT_" + ("RUN_MAIN" if healthy else "INCONCLUSIVE"))


def score():
    last = smoke.pick(5000, 20)
    r = {(x["cell"], x["seed"]): x["class"] for x in rows() if x["cell"] in MAIN and x["checkpoint"] == last}
    runs = {f"{c}_s{s}": r.get((c, s), "not run") for c in MAIN for s in (0, 1)}
    ok = lambda c, want: all(runs[f"{c}_s{s}"] in want for s in (0, 1))  # noqa: E731
    sel = json.loads(SELECTED.read_text())
    if sel["weight"] is None:
        out = {"selected": sel, "verdict": "inconclusive: no VICReg weight healthy on E2 K8 random", "runs": runs}
        (OUT / "vicreg_score.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return
    out = {"selected": sel, "runs": runs,
           "prediction_met": ok("VR", ("partial", "collapsed")) and ok("VB", ("healthy",)),
           "VR_strictly_collapsed": {s: runs[f"VR_s{s}"] == "collapsed" for s in (0, 1)},
           "predictions": json.loads(PRED.read_text())["cells"] if PRED.exists() else None}
    (OUT / "vicreg_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["train", "metrics", "select", "score"])
    ap.add_argument("--cell", choices=["T", *MAIN])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--w", type=float)
    a = ap.parse_args(argv)
    if a.op == "train":
        do_train(a.cell, a.seed, a.w)
    elif a.op == "metrics":
        do_metrics(a.cell, a.seed, a.w)
    elif a.op == "select":
        select()
    else:
        score()


if __name__ == "__main__":
    main()

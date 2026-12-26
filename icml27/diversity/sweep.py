"""Item 2: sweep over K, N, layouts per batch G and lambda (docs/ICML_DIVERSITY_SIGREG_ITEMS.md, item 2).

E2, original loss, existing K64 pools, seeds 0 and 1, 20,000-step schedule paused at 5,000, checkpoints at
250, 500, 1,000, 2,000, 3,500 and 5,000. Metrics and classes as in kill_test.measure.

  python3.13 -m icml27.diversity.sweep train   --cell S3 --seed 0
  python3.13 -m icml27.diversity.sweep metrics --cell S3 --seed 0
  python3.13 -m icml27.diversity.sweep score
The kill-test runs (cells 1-4) are used only to fit the simple-rule thresholds; they are not scored here.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from icml27.diversity import kill_test as KT
from icml27.diversity import smoke
from icml27.diversity import train as T

OUT = smoke.path(Path("reports/icml27/diversity/sigreg"), "sigreg")
METRICS = OUT / "sweep_metrics.jsonl"
PRED = Path("reports/icml27/diversity/sigreg/sweep_predictions.json")
CKPTS = (250, 500, 1000, 2000, 3500, 5000)

# id: K, N, G (None = random batches), lambda
CELLS = {
    "S1": (64, 128, None, 0.09), "S2": (64, 128, 64, 0.09), "S3": (64, 128, 32, 0.09), "S4": (64, 128, 16, 0.09),
    "S5": (64, 128, 4, 0.09),
    "S6": (64, 32, 8, 0.09), "S7": (64, 64, 8, 0.09), "S8": (64, 256, 8, 0.09),
    "S9": (64, 64, 32, 0.09), "S10": (64, 256, 32, 0.09),
    "S11": (8, 128, None, 0.09), "S12": (32, 128, None, 0.09),
    "S13": (16, 16, None, 0.09), "S14": (16, 32, None, 0.09), "S15": (16, 64, None, 0.09),
    "S16": (64, 128, None, 0.03), "S17": (64, 128, None, 0.27), "S18": (64, 128, 8, 0.03), "S19": (64, 128, 8, 0.27),
}
# kill-test runs used to fit simple-rule thresholds: cell -> (K, N, G, lambda)
FIT = {1: (64, 128, None, 0.09), 2: (64, 128, 8, 0.09), 3: (16, 128, None, 0.09), 4: (16, 8, None, 0.09)}


def run_name(cell, seed):
    return f"sweep_e2_{cell}_s{seed}"


def epl(K, N, G):
    """Episodes per layout per batch: N / (expected number of distinct layouts in a batch)."""
    if G is not None:
        return N / G
    return N / (K * (1 - (1 - 1 / K) ** N))


def features(K, N, G, lam):
    return {"K": K, "N": N, "N/K": N / K, "EPL": epl(K, N, G)}


def do_train(cell, seed):
    K, N, G, lam = CELLS[cell]
    T.train(run_name(cell, seed), f"e2_K64_s{seed}", smoke.pick(20000, 30), batch=N, seed=seed,
            layouts_per_batch=G, layout_subset=KT.subset(seed, K), stop_at=smoke.pick(5000, 20),
            ckpt_steps=smoke.pick(CKPTS, (10, 20)), sigreg_weight=lam)


def do_metrics(cell, seed, device):
    run = run_name(cell, seed)
    done = set()
    if METRICS.exists():
        done = {(r["run"], r["checkpoint"]) for r in map(json.loads, METRICS.read_text().splitlines())}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    for which in smoke.pick(CKPTS, (10, 20)):
        if (run, which) in done:
            continue
        row = dict(KT.measure(run, which, device), cell=cell, seed=seed)
        print(json.dumps(row), flush=True)
        with open(METRICS, "a") as f:
            f.write(json.dumps(row) + "\n")


def balanced_accuracy(pred, obs):
    """Over runs observed healthy or collapsed; partial runs are excluded here and counted separately."""
    rec = []
    for c in ("healthy", "collapsed"):
        idx = [i for i, o in enumerate(obs) if o == c]
        if idx:
            rec.append(np.mean([pred[i] == c for i in idx]))
    return float(np.mean(rec)) if rec else float("nan")


def kendall_tau_b(x, y):
    n, num, tx, ty = len(x), 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            num += dx * dy
            tx += dx != 0
            ty += dy != 0
    return float(num / math.sqrt(tx * ty)) if tx and ty else float("nan")


def score():
    P = json.loads(PRED.read_text())
    rows = {(r["cell"], r["seed"], r["checkpoint"]): r for r in map(json.loads, METRICS.read_text().splitlines())}
    rules = P["simple_rules"]
    runs = []
    for cell in CELLS:
        for s in (0, 1):
            r = rows.get((cell, s, 5000))
            if r is None:
                continue
            esc = next((ck for ck in CKPTS if rows.get((cell, s, ck), {}).get("class") == "healthy"), None)
            pc = P["cells"][cell]
            f = features(*CELLS[cell])
            simple = {name: ("healthy" if (f[name] >= rl["threshold"]) == rl["healthy_if_above"] else "collapsed")
                      for name, rl in rules.items()}
            runs.append({"cell": cell, "seed": s, "observed": r["class"], "close": pc["close"],
                         "price_prediction": pc["prediction"], "simple": simple, "pressure": pc["pressure"],
                         "first_healthy_checkpoint": esc})
    primary = [x for x in runs if not x["close"]]
    out = {"runs": runs, "n_primary": len(primary), "n_close": len(runs) - len(primary)}
    for name, sel in (("primary", primary), ("close_calls", [x for x in runs if x["close"]])):
        obs = [x["observed"] for x in sel]
        res = {"price": balanced_accuracy([x["price_prediction"] for x in sel], obs)}
        for rn in rules:
            res[rn] = balanced_accuracy([x["simple"][rn] for x in sel], obs)
        res["partial_runs"] = sum(o == "partial" for o in obs)
        res["raw_accuracy_price"] = float(np.mean([x["price_prediction"] == x["observed"] for x in sel])) if sel else None
        out[f"balanced_accuracy_{name}"] = res
    # paired bootstrap over cells of BA(price) - BA(rule), primary runs
    cells = sorted({x["cell"] for x in primary})
    rng = np.random.default_rng(0)
    diffs = {rn: [] for rn in rules}
    for _ in range(10000):
        pick = rng.choice(cells, len(cells))
        sel = [x for c in pick for x in primary if x["cell"] == c]
        obs = [x["observed"] for x in sel]
        bp = balanced_accuracy([x["price_prediction"] for x in sel], obs)
        for rn in rules:
            diffs[rn].append(bp - balanced_accuracy([x["simple"][rn] for x in sel], obs))
    out["ba_difference_price_minus_rule"] = {
        rn: {"est": out["balanced_accuracy_primary"]["price"] - out["balanced_accuracy_primary"][rn],
             "ci": [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]} for rn, v in diffs.items()}
    # escape ordering: higher pressure -> earlier first healthy checkpoint (non-escapers = beyond 5,000)
    esc = [x["first_healthy_checkpoint"] or 10 ** 6 for x in runs]
    tau = kendall_tau_b([x["pressure"] for x in runs], [-e for e in esc])
    bs = []
    for _ in range(10000):
        pick = rng.choice(sorted({x["cell"] for x in runs}), len({x["cell"] for x in runs}))
        sel = [x for c in pick for x in runs if x["cell"] == c]
        bs.append(kendall_tau_b([x["pressure"] for x in sel], [-(x["first_healthy_checkpoint"] or 10 ** 6) for x in sel]))
    out["escape_order_kendall_tau_b"] = {"est": tau, "ci": [float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))]}
    (OUT / "sweep_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["train", "metrics", "score"])
    ap.add_argument("--cell")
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

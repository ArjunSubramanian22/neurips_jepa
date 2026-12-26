"""Reduced SIGReg kill test (docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md, "Kill test (reduced)").

Original loss (pred MSE + 0.09 SIGReg, no time-variance term, no IDM), 20,000-step learning-rate schedule,
seeds 0 and 1, existing K = 64 pools only (no rendering).

  python3.13 -m icml27.diversity.kill_test train   --cell 2 --seed 0
  python3.13 -m icml27.diversity.kill_test metrics --cell 2 --seed 0
  python3.13 -m icml27.diversity.kill_test verdict

Metrics (per checkpoint): variance split of the latents of the run's held-out episodes (the 5% split of
split_episodes, restricted to the run's layouts) into within episode / between episodes of a layout /
between layouts; within-layout share = the first two; position R^2 with the pilot probe (ridge 1e-2 on raw
latents, explore/probe_diag "episodes" split: fit on every other held-out episode of each layout, score on
the rest), minimum over the two coordinates; pred, SIGReg and total training loss, mean of the logged rows
in the last 500 steps up to the checkpoint.
Class: collapsed if share < 0.05; healthy if share >= 0.30 and R^2 >= 0.80; else partial.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import data, smoke, swap
from icml27.diversity import train as T
from icml27.diversity.model import WorldModel

OUT = smoke.path(Path("reports/icml27/diversity/sigreg"), "sigreg")
METRICS = OUT / "kill_metrics.jsonl"
PRED = Path("reports/icml27/diversity/sigreg/kill_predictions.json")
STEPS = 20000
CKPTS = (500, 1000, 2000, 5000)
SUBSET_SEED = 16000  # layout subset for K = 16 cells: default_rng(16000 + seed).choice(64, 16, replace=False)

# cell: env, K, batch N, layouts per batch G (None = default random batches), pause step (None = full run)
CELLS = {
    1: dict(env="e2", K=64, N=128, G=None, stop=None),   # reference: the finished pilot runs e2_enc_K64_s{s}
    2: dict(env="e2", K=64, N=128, G=8, stop=None),      # decisive
    3: dict(env="e2", K=16, N=128, G=None, stop=5000),
    4: dict(env="e2", K=16, N=8, G=None, stop=5000),     # moved from N = 16 before training (close call)
    5: dict(env="e1", K=64, N=128, G=None, stop=5000),   # E1, reported separately
    6: dict(env="e1", K=64, N=128, G=8, stop=5000),      # E1, reported separately
    # Item 1 (equal-data control, docs/ICML_DIVERSITY_SIGREG_ITEMS.md): cell 4's setting trained on as many
    # sequences as cell 3 saw at 5,000 steps (640,000). Learning rate matched per sequence seen: the cosine
    # schedule and the warmup are stretched 16x (320,000 and 8,000 steps), pause at 80,000.
    7: dict(env="e2", K=16, N=8, G=None, stop=80000, steps=320000, warmup=8000, ckpts=(8000, 16000, 32000, 80000)),
}
VERDICT_CELLS = (1, 2, 3, 4, 5, 6)


def subset(seed, K):
    if K == 64:
        return None
    return sorted(int(u) for u in np.random.default_rng(SUBSET_SEED + seed).choice(64, K, replace=False))


def run_name(cell, seed):
    if cell == 1:
        return f"e2_enc_K64_s{seed}"
    return f"kill_{CELLS[cell]['env']}_c{cell}_s{seed}"


def ckpts(cell):
    if cell == 1:
        return ("final",)
    if "ckpts" in CELLS[cell]:
        return smoke.pick(CELLS[cell]["ckpts"], (10, 20))
    c = CKPTS + ((STEPS,) if CELLS[cell]["stop"] is None else ())
    return smoke.pick(c, (10, 20))


def do_train(cell, seed):
    assert cell != 1, "cell 1 reuses the finished pilot runs"
    c = CELLS[cell]
    steps = smoke.pick(c.get("steps", STEPS), 30)
    stop = None if c["stop"] is None else smoke.pick(c["stop"], 20)
    T.train(run_name(cell, seed), f"{c['env']}_K64_s{seed}", steps, batch=c["N"], seed=seed,
            warmup=smoke.pick(c.get("warmup", 500), 500),
            layouts_per_batch=c["G"], layout_subset=subset(seed, c["K"]), stop_at=stop,
            ckpt_steps=tuple(x for x in ckpts(cell) if x != "final"))


def log_window(run, step):
    rows = [r for r in map(json.loads, (T.RUNS / run / "log.jsonl").read_text().splitlines()) if "pred" in r]
    by = {}
    for r in rows:  # a resumed run may repeat steps: keep the last row written for each step
        by[r["step"]] = r
    w = [by[s] for s in sorted(by) if step - 500 < s <= step]
    return {k: float(np.mean([r[k] for r in w])) for k in ("pred", "sigreg", "loss")} if w else {}


def ridge_r2(xa, ya, xb, yb, lam=1e-2):
    A = np.c_[xa, np.ones(len(xa))]
    B = np.c_[xb, np.ones(len(xb))]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ya)
    p = B @ w
    return (1 - ((p - yb) ** 2).sum(0) / ((yb - yb.mean(0)) ** 2).sum(0)).tolist()


@torch.no_grad()
def measure(run, which, device):
    path = T.RUNS / run / ("final.pt" if which == "final" else f"ckpt_{which}.pt")
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    ds = data.Episodes(cfg["dataset"])
    model = WorldModel(cfg["encoder"], size=ds.meta["size"], action_dim=5 * ds.meta["action_dim"],
                       norm=cfg.get("norm", "batch")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    _, val = T.split_episodes(ds.meta["episodes"], cfg["seed"])
    if cfg.get("layout_subset") is not None:
        val = val[np.isin(ds.units[val], cfg["layout_subset"])]
    val = smoke.pick(val, val[:40])
    z = np.empty((len(val), data.LENGTH + 1, 192), np.float64)
    for i in range(0, len(val), 16):
        pix = torch.from_numpy(np.ascontiguousarray(ds.pixels[val[i : i + 16]])).to(device)
        z[i : i + 16] = model.encode(pix).float().cpu().numpy()
    u = ds.units[val]
    g = z.reshape(-1, 192).mean(0)
    tot = ((z - g) ** 2).sum(-1).mean()
    epm = z.mean(1)
    laym = np.stack([epm[u == v].mean(0) for v in u])
    within_ep = float(((z - epm[:, None]) ** 2).sum(-1).mean() / tot)
    between_ep = float(((epm - laym) ** 2).sum(-1).mean() / tot)
    between_lay = float(((laym - g) ** 2).sum(-1).mean() / tot)
    y = swap.state_features(ds.meta["env"], np.asarray(ds.states[val]))[..., :2]
    fit = np.zeros(len(val), bool)
    for v in np.unique(u):
        idx = np.flatnonzero(u == v)
        fit[idx[::2]] = True
    r2 = ridge_r2(z[fit].reshape(-1, 192), y[fit].reshape(-1, 2), z[~fit].reshape(-1, 192), y[~fit].reshape(-1, 2))
    share = within_ep + between_ep
    cls = "collapsed" if share < 0.05 else ("healthy" if share >= 0.30 and min(r2) >= 0.80 else "partial")
    step = STEPS if which == "final" else which  # training step (cell 7 counts N = 8 steps)
    return {"run": run, "checkpoint": which, "step": step, "held_out_episodes": int(len(val)),
            "layouts": int(len(np.unique(u))), "within_episode": within_ep, "between_episodes_within_layout": between_ep,
            "between_layouts": between_lay, "within_layout_share": share, "r2": r2, "r2_min": float(min(r2)),
            "class": cls, **{f"train_{k}": v for k, v in log_window(run, step).items()}}


def do_metrics(cell, seed, device):
    run = run_name(cell, seed)
    done = set()
    if METRICS.exists():
        done = {(r["run"], r["checkpoint"]) for r in map(json.loads, METRICS.read_text().splitlines())}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    for which in ckpts(cell):
        if (run, which) in done:
            continue
        row = dict(measure(run, which, device), cell=cell, seed=seed)
        print(json.dumps(row), flush=True)
        with open(METRICS, "a") as f:
            f.write(json.dumps(row) + "\n")


def verdict():
    pred = json.loads(PRED.read_text())["predictions"]
    rows = {(r["cell"], r["seed"], r["checkpoint"]): r for r in map(json.loads, METRICS.read_text().splitlines())}
    final = {1: "final", 2: STEPS, 3: 5000, 4: 5000, 5: 5000, 6: 5000}
    out = {"runs": []}
    for cell in VERDICT_CELLS:
        for s in (0, 1):
            r = rows.get((cell, s, final[cell]))
            p = pred[str(cell)]
            out["runs"].append({"cell": cell, "seed": s, "prediction": p,
                                "observed": r["class"] if r else "not run", "correct": bool(r and r["class"] == p)})
    get = {(x["cell"], x["seed"]): x for x in out["runs"]}
    c2 = [get[(2, s)]["observed"] == "healthy" for s in (0, 1)]
    c34 = sum(get[(c, s)]["correct"] for c in (3, 4) for s in (0, 1))
    if all(c2) and c34 >= 3:
        v = "PASS"
    elif not any(c2):
        v = "FAIL"
    else:
        v = "UNCLEAR"
    out.update(cell2_healthy=c2, cells34_correct=c34, verdict=v,
               e1_separate={f"{c},{s}": get[(c, s)]["correct"] for c in (5, 6) for s in (0, 1)})
    (OUT / "kill_verdict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["train", "metrics", "verdict"])
    ap.add_argument("--cell", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    if a.op == "train":
        do_train(a.cell, a.seed)
    elif a.op == "metrics":
        do_metrics(a.cell, a.seed, a.device)
    else:
        verdict()


if __name__ == "__main__":
    main()

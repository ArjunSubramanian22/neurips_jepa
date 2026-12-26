"""Item 3: background test (docs/ICML_DIVERSITY_SIGREG_ITEMS.md, item 3).

E3b K64 pools (e3b_K64_s{seed}); every episode gets one of K static backgrounds composited at load time
(backgrounds.py; dataset name "e3b_K64_s{seed}@bg{K}"). Original loss, lambda 0.09, seeds 0 and 1, 20,000-step
schedule paused at 5,000, checkpoints 500 / 1,000 / 2,000 / 5,000.

Metrics per checkpoint (eval mode):
  variance split w.r.t. BACKGROUND identity on a fixed sample of 2,048 episodes balanced over backgrounds (2048/K
  per background, drawn from all episodes, rng 515100 + K), frames every 5th: within episode / between episodes of
  a background / between backgrounds; within-background share = first two. Also the same split w.r.t. SHAPE.
  position R^2: the pilot probe (ridge 1e-2, raw latents) on the run's held-out episodes (5% split), fit on
  even-indexed and scored on odd-indexed held-out episodes, block position (x, y), minimum over the two.
Class: collapsed if within-background share < 0.05; healthy if share >= 0.30 and R^2 >= 0.80; else partial.

  python3.13 -m icml27.diversity.bg_test train   --cell B64 --seed 0
  python3.13 -m icml27.diversity.bg_test metrics --cell B64 --seed 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import data, smoke, swap
from icml27.diversity import kill_test as KT
from icml27.diversity import train as T
from icml27.diversity.model import WorldModel

OUT = smoke.path(Path("reports/icml27/diversity/sigreg"), "sigreg")
METRICS = OUT / "bg_metrics.jsonl"
CKPTS = (500, 1000, 2000, 5000)
# cell: K backgrounds, layouts(backgrounds) per batch G (None = random)
CELLS = {"B16": (16, None), "B32": (32, None), "B48": (48, None), "B64": (64, None), "B256": (256, None), "B1024": (1024, None), "B1024G32": (1024, 32)}  # 8 x 16 infeasible: 5-10 training episodes per background at K = 1024


def run_name(cell, seed):
    return f"bg_e3b_{cell}_s{seed}"


def do_train(cell, seed):
    K, G = CELLS[cell]
    T.train(run_name(cell, seed), f"e3b_K64_s{seed}@bg{K}", smoke.pick(20000, 30), seed=seed,
            layouts_per_batch=G, stop_at=smoke.pick(5000, 20), ckpt_steps=smoke.pick(CKPTS, (10, 20)))


def split(z, groups):
    g = z.reshape(-1, z.shape[-1]).mean(0)
    tot = ((z - g) ** 2).sum(-1).mean()
    epm = z.mean(1)
    gm = np.stack([epm[groups == v].mean(0) for v in groups])
    we = float(((z - epm[:, None]) ** 2).sum(-1).mean() / tot)
    be = float(((epm - gm) ** 2).sum(-1).mean() / tot)
    bg = float(((gm - g) ** 2).sum(-1).mean() / tot)
    return {"within_episode": we, "between_episodes_within_group": be, "between_groups": bg, "within_group_share": we + be}


@torch.no_grad()
def encode(model, ds, eps, device, frames=slice(None)):
    out = []
    for i in range(0, len(eps), 16):
        pix = torch.from_numpy(np.ascontiguousarray(ds.pixels[eps[i : i + 16]][:, frames])).to(device)
        out.append(model.encode(pix).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def measure(run, which, device):
    ck = torch.load(T.RUNS / run / f"ckpt_{which}.pt", map_location=device, weights_only=False)
    cfg = ck["config"]
    ds = data.Episodes(cfg["dataset"])
    K = ds.meta["backgrounds"]
    model = WorldModel(cfg["encoder"], size=ds.meta["size"], action_dim=5 * ds.meta["action_dim"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    rng = np.random.default_rng(515100 + K)
    per = max(2, 2048 // K)
    bal = np.concatenate([rng.choice(np.flatnonzero(ds.units == b), per, replace=False) for b in range(K)])
    bal = smoke.pick(bal, bal[:40])
    z = encode(model, ds, bal, device, slice(None, None, 5))
    by_bg = split(z, ds.units[bal])
    by_shape = split(z, ds.shape_units[bal])
    _, val = T.split_episodes(ds.meta["episodes"], cfg["seed"])
    val = smoke.pick(val, val[:40])
    zv = encode(model, ds, val, device)
    y = swap.state_features("e3b", np.asarray(ds.states[val]))[..., :2]
    fit = np.arange(len(val)) % 2 == 0
    r2 = KT.ridge_r2(zv[fit].reshape(-1, 192), y[fit].reshape(-1, 2), zv[~fit].reshape(-1, 192), y[~fit].reshape(-1, 2))
    share = by_bg["within_group_share"]
    cls = "collapsed" if share < 0.05 else ("healthy" if share >= 0.30 and min(r2) >= 0.80 else "partial")
    return {"run": run, "checkpoint": which, "K": K, "balanced_episodes": int(len(bal)), "held_out_episodes": int(len(val)),
            "by_background": by_bg, "by_shape": by_shape, "within_background_share": share, "r2": r2,
            "r2_min": float(min(r2)), "class": cls, **{f"train_{k}": v for k, v in KT.log_window(run, which).items()}}


def do_metrics(cell, seed, device):
    run = run_name(cell, seed)
    done = set()
    if METRICS.exists():
        done = {(r["run"], r["checkpoint"]) for r in map(json.loads, METRICS.read_text().splitlines())}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    for which in smoke.pick(CKPTS, (10, 20)):
        if (run, which) in done:
            continue
        row = dict(measure(run, which, device), cell=cell, seed=seed)
        print(json.dumps(row), flush=True)
        with open(METRICS, "a") as f:
            f.write(json.dumps(row) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["train", "metrics"])
    ap.add_argument("--cell")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    do_train(a.cell, a.seed) if a.op == "train" else do_metrics(a.cell, a.seed, a.device)


if __name__ == "__main__":
    main()

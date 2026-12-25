"""Diagnostic for the U1 ball probe (docs/ICML_DIVERSITY_E2_REPAIR.md, amendment of 24 Dec 21:58).
No rule changes: the frozen U1 verdicts stand unless a code bug is found.

For each encoder and probe set it reports the ridge-probe R^2 of the ball position under
  frozen   : exactly as explore.content_runs (fit on half the layouts, score on the other half,
             raw latents, ridge 1e-2) - must reproduce the logged U1 numbers;
  episodes : fit and score on different episodes of the SAME layouts (every other episode within
             each layout), raw latents, ridge 1e-2;
  plus both splits with standardized latents and ridge in {1e-2, 1, 100} x n_fit (diagnostic only).
Probe sets: val (16 unseen layouts) and tr64_s0 (16 of the K = 64 pool's own training layouts,
fresh episodes). CPU only.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from icml27.diversity import cost as costs
from icml27.diversity import data, explore, smoke, swap

OUT_DIR = smoke.path(Path("reports/icml27/diversity/explore"), "explore")


def ridge_r2(xa, ya, xb, yb, lam, standardize):
    mu = xa.mean(0)
    sd = xa.std(0) + 1e-8 if standardize else np.ones(xa.shape[1])
    A = np.c_[(xa - mu) / sd, np.ones(len(xa))]
    B = np.c_[(xb - mu) / sd, np.ones(len(xb))]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ya)
    pred = B @ w
    return (1 - ((pred - yb) ** 2).sum(0) / ((yb - yb.mean(0)) ** 2).sum(0)).tolist()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--probes", nargs="+", default=["val", "tr64_s0"])
    ap.add_argument("--env", default="e2")
    a = ap.parse_args(argv)
    OUT = OUT_DIR / f"probe_diag_{a.env}.jsonl"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        model, _ = costs.load_world_model(run, "cpu")
        for probe in a.probes:
            pr = data.Episodes(explore.probe_dataset(a.env, probe))
            n = pr.meta["episodes"]
            z = costs.encode_episodes(model, pr, range(n), "cpu").double().numpy()
            y = swap.state_features(a.env, np.asarray(pr.states))
            u = np.asarray(pr.units)
            by_layout = np.isin(u, np.unique(u)[::2])
            within = np.zeros(n, bool)
            for v in np.unique(u):
                idx = np.flatnonzero(u == v)
                within[idx[::2]] = True
            r = {"env": a.env, "run": run, "probe": probe, "episodes": int(n), "layouts": int(len(np.unique(u))),
                 "frames_per_episode": int(z.shape[1])}
            for split, tr in (("layouts", by_layout), ("episodes", within)):
                xa, ya = z[tr].reshape(-1, z.shape[-1]), y[tr].reshape(-1, 2)
                xb, yb = z[~tr].reshape(-1, z.shape[-1]), y[~tr].reshape(-1, 2)
                r[f"{split}_raw_1e-2"] = ridge_r2(xa, ya, xb, yb, 1e-2, False)
                for c in (1e-2, 1.0, 100.0):
                    r[f"{split}_std_{c:g}n"] = ridge_r2(xa, ya, xb, yb, c * len(xa), True)
                # in-sample fit, to separate "no linear ball signal" from "does not transfer"
                r[f"{split}_insample_raw"] = ridge_r2(xa, ya, xa, ya, 1e-2, False)
            print(json.dumps(r), flush=True)
            with open(OUT, "a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

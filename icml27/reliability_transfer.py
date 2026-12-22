"""Test selective ranking on attained goals, without updating any weights."""

import numpy as np
import pandas as pd
import torch

from icml27.reliability import (
    DEST,
    calibrate,
    decision,
    estimate,
    fit_train_context_stats,
    frozen,
    mask,
)
from icml27.visual import ROOT, SEEDS, read


@torch.inference_mode()
def predictions(env, split, stats):
    x, u, ids, y = read(env, split)
    mu, v, s = torch.load(ROOT / f"{env}_basis.pt", weights_only=True)

    def project(a):
        return (a - mu) @ v[:, :48] / s[:48].mean()

    src = x[:, 0, 0]
    goal = project(x[:, :, -1])
    sources = [src]
    if split == "selective":
        im = src.view(-1, 24, 24, 3).permute(0, 3, 1, 2)
        sources.append(mask(im, stats).permute(0, 2, 3, 1).flatten(1))
    inputs = project(torch.stack(sources))[:, :, None, :].expand(-1, -1, 4, -1)
    scores = []
    for seed in SEEDS:
        ck = torch.load(ROOT / f"{env}_mlp_{seed}.pt", weights_only=True)
        assert ck["epoch"] == 30
        model = torch.nn.Sequential(
            torch.nn.Linear(48 + u.shape[-1], 96),
            torch.nn.SiLU(),
            torch.nn.Linear(96, 96),
            torch.nn.SiLU(),
            torch.nn.Linear(96, 48),
        )
        model.load_state_dict(ck["model"])
        model.eval()
        z = inputs
        for _ in range(6):
            z = z + model(torch.cat([z, u.expand(len(sources), *u.shape)], -1))
        scores.append(
            (z[:, :, None].double() - goal[None, :, :, None].double())
            .square()
            .mean(-1)
            .flatten(1, 2)
        )
    return torch.stack(scores, dim=1).numpy(), ids, y[:, :, -1]


def physical(pos):
    return np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1).reshape(-1, 4)


def outcomes(scores, ids, cost):
    best, d, g, ensemble = decision(scores)
    idx = np.arange(len(cost))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "state": ids.repeat(4),
                    "task": np.tile(np.arange(4), len(ids)),
                    "seed": seed,
                    "regret": cost[idx, best[i]],
                    "ensemble": cost[idx, ensemble],
                    "vary": cost.max(1) > 1e-8,
                    "disagreement": d[i],
                    "gap": g[i],
                    "choice": best[i],
                    "consensus": ensemble,
                }
            )
            for i, seed in enumerate(SEEDS)
        ]
    )


def main():
    torch.set_num_threads(1)
    records = []
    curves = []
    for env in ["push", "pend_clean"]:
        raw = np.load(ROOT / f"{env}_train.npz")["x"][:, 0, 0].reshape(-1, 576, 3)
        stats = fit_train_context_stats(raw.astype("f") / 255.0)
        for split in ["evaluation", "selective"]:
            scores, ids, y = predictions(env, split, stats)
            if split == "evaluation":
                prior = set(ids)
                cal = {}
            else:
                assert not prior.intersection(ids) and len(ids) == 256
            costs = (
                {"pendulum": physical(y[:, :, :2])}
                if env == "pend_clean"
                else {
                    "block": physical(y[:, :, 2:4] / 512.0),
                    "pusher": physical(y[:, :, :2] / 512.0),
                }
            )
            for name, cost in costs.items():
                for condition, score in zip(["clean", "masked"], scores):
                    g = outcomes(score, ids, cost)
                    if split == "evaluation":
                        cal[name] = calibrate(g)
                        cal[name].to_csv(DEST / f"{name}_thresholds.csv", index=False)
                    else:
                        curves.append(
                            frozen(g, cal[name]).assign(
                                family=name, condition=condition
                            )
                        )
                        records.append(g.assign(family=name, condition=condition))
    full = pd.concat(records)
    full.to_csv(DEST / "transfer_outcomes.csv", index=False)
    pd.concat(curves).to_csv(DEST / "transfer_curves.csv", index=False)
    results = []
    for subset, data in [("all", full), ("vary", full[full.vary])]:
        # No spread intervention in this experiment.
        summary = estimate(data).assign(subset=subset)
        results.append(summary)
    table = pd.concat(results)
    table.to_csv(DEST / "transfer_estimates.csv", index=False)
    print(
        table.query(
            "method=='disagreement' and metric in ['regret','benefit','coverage','retained'] and (subset=='all' or family=='block')"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

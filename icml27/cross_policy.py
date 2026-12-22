"""Evaluate non-oracle common displacements and deferral on a held-out proposal bank."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from icml27.cross import OUT
from icml27.reliability import (
    decision,
    fit_train_context_stats,
    load_model_from_checkpoint,
    mask,
    panel,
)


def center(v):
    return v - v.mean(1, keepdim=True)


def energy(v):
    return center(v).double().square().sum((1, 2))


def proxy(step, z, shift):
    base, tangent = torch.func.jvp(step, (z,), (shift.expand_as(z),))
    score = energy(base + tangent - z) - energy(base - z)
    return base, step(z + shift), score


@torch.no_grad()
def forecast(m, q, stats, masked):
    def stack(k):
        return torch.tensor(np.stack([r[k] for r in q])).float()

    x = stack(2) / 255
    if masked:
        x = mask(x, stats)
    target = m.encode(stack(3) / 255, target=True)
    a = stack(4)

    def advance(z, u):
        return m.predictor(z.flatten(0, 1), u.flatten(0, 1)).reshape_as(z)

    z = m.encode(x)[:, None].expand(-1, a.size(1) + 1, -1)
    for t in range(3):
        u = a[:, :, t]
        z = advance(z, torch.cat([u, u.mean(1, keepdim=True)], 1))
        if t == 0:
            first = energy(z[:, :-1])
    z, common = z[:, :-1], z[:, -1:]
    growth = torch.log((energy(z) + 1e-12) / (first + 1e-12))
    base, shifted, score = proxy(
        lambda w: advance(w, a[:, :, 3]), z, common - z.mean(1, keepdim=True)
    )

    def costs(v):
        for t in (4, 5):
            v = advance(v, a[:, :, t])
        return (v.double() - target.double()[:, None]).square().mean(2)

    return torch.cat(
        [costs(base), costs(shifted), score[:, None], growth[:, None]], 1
    ).numpy()


def readouts(fam, data, stats, label):
    cache = OUT / f"policy_{fam}_{label}.npz"
    if not cache.exists():
        scores = []
        for seed in range(42, 47):
            model, _ = load_model_from_checkpoint(
                Path(f"outputs/mpm_high_runs/{fam}_s{seed}/last.pt"),
                torch.device("cpu"),
            )
            scores.append(
                np.concatenate(
                    [
                        forecast(model, data[i : i + 24], stats, label == "masked")
                        for i in range(0, len(data), 24)
                    ]
                )
            )
        np.savez_compressed(cache, scores=scores)
    scores = np.load(cache)["scores"]
    assert scores.shape == (5, len(data), 50) and np.isfinite(scores).all()
    best, d, g, e = decision(scores[:, :, :24])
    shifted = scores[:, :, 24:48].argmin(-1)
    truth = np.stack([r[5] for r in data])
    loss = (truth - truth.min(1, keepdims=True)) / np.array([r[6] for r in data])[
        :, None
    ]
    ids = np.arange(len(data))
    rows = []
    for i in range(5):
        score = scores[i, :, 48]
        move = np.where(score < 0, shifted[i], best[i])
        rows.append(
            pd.DataFrame(
                {
                    "state": [r[0] for r in data],
                    "task": [r[1] for r in data],
                    "seed": 42 + i,
                    "base": loss[ids, best[i]],
                    "ensemble": loss[ids, e],
                    "always": loss[ids, shifted[i]],
                    "gate": loss[ids, move],
                    "score": score,
                    "applied": score < 0,
                    "changed": move != best[i],
                    "gap": g[i],
                    "disagreement": d[i],
                    "growth": scores[i, :, 49],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def main():
    torch.set_num_threads(1)
    x = np.load("outputs/physics_mpm_high/observations.npy", mmap_mode="r")[:1440, 0]
    stats = fit_train_context_stats(
        np.moveaxis(x, 1, -1).reshape(1440, -1, 3).astype("f") / 255
    )
    cal, test = panel(73000), panel(76000)
    print(len(cal), len(test))
    records = []
    for fam in ["jepa", "mse"]:
        c = readouts(fam, cal, stats, "cal")
        c.to_csv(OUT / f"policy_{fam}_cal.csv", index=False)
        for label in ["clean", "masked"]:
            d = readouts(fam, test, stats, label)
            for name, cols in {
                "rank": ["disagreement"],
                "margin": ["gap"],
                "both": ["gap", "disagreement"],
                "full": ["gap", "disagreement", "growth"],
            }.items():
                model = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(
                    c[cols], c.base - c.ensemble
                )
                d[name] = np.where(model.predict(d[cols]) > 0, d.ensemble, d.base)
            records.append(d.assign(family=fam, condition=label))
    data = pd.concat(records)
    data.to_csv(OUT / "decisions.csv", index=False)
    effects = []
    for k, q in data.groupby(["family", "condition"]):
        names = [
            "base",
            "gate",
            "always",
            "ensemble",
            "margin",
            "rank",
            "both",
            "full",
            "applied",
            "changed",
        ]
        print(k, q[names].mean().round(5).to_dict())
        arr = q.assign(n=1).groupby("state")[names + ["n"]].sum()
        rng = np.random.default_rng(202712)
        w = np.vstack(
            [
                np.ones(len(arr)),
                rng.multinomial(len(arr), [1 / len(arr)] * len(arr), size=5000),
            ]
        )
        avg = pd.DataFrame(
            (w @ arr.to_numpy()) / (w @ arr.n.to_numpy())[:, None], columns=arr.columns
        )
        for name in names[:-2]:
            for ref in ["base", "ensemble", "always", "both"]:
                diff = avg[name] - avg[ref]
                effects.append(
                    [
                        *k,
                        name,
                        ref,
                        len(arr),
                        len(q) // 5,
                        avg[name][0],
                        diff[0],
                        *np.quantile(diff, [0.025, 0.975]),
                    ]
                )
    pd.DataFrame(
        effects,
        columns=[
            "family",
            "condition",
            "method",
            "reference",
            "resets",
            "tasks",
            "regret",
            "delta",
            "lo",
            "hi",
        ],
    ).to_csv(OUT / "policy.csv", index=False)


if __name__ == "__main__":
    main()

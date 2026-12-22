"""Post hoc dose sensitivity at fixed original coordinate scales."""

import sys

import numpy as np
import pandas as pd
import torch

from icml27.account import ci
from icml27.variance_goals import (
    ARCH,
    DEST,
    DIR,
    ENVS,
    SEEDS,
    basis,
    evaluate,
    read,
    train,
)


def run(env):
    x, u, _, _ = read(env, "train")
    mu, v, s = basis(env, x)
    z = ((x[:, 0] - mu) @ v[:, :48]) / s[:48].mean()
    for arch in ARCH:
        for seed in SEEDS:
            for arm, w in [("low", 0.01), ("mid", 0.1)]:
                path = DEST / f"{env}_{arch}_{seed}_{arm}.pt"
                if path.exists():
                    continue
                m, h = train(z, u[:, 0], arch, seed, "unit", None, weight=w)
                assert np.isfinite(h).all()
                torch.save(
                    {"model": m.state_dict(), "history": h, "weight": w},
                    path.with_suffix(".tmp"),
                )
                path.with_suffix(".tmp").replace(path)
                print(path, flush=True)
    evaluate(env, dose=True).to_csv(DIR / f"{env}_dose.csv.gz", index=False)


def report():
    q = pd.read_csv(DIR / "rows.csv.gz")
    frame = pd.concat(
        [
            q[(~q.scaled) & q.arch.isin(ARCH)],
            *[pd.read_csv(DIR / f"{env}_dose.csv.gz") for env in ENVS],
        ]
    )
    rows = []
    for (env, arch), g in frame.groupby(["env", "arch"]):
        tab = g.pivot(index=["state", "seed"], columns="arm", values="regret")
        assert tab.shape == (768, 5) and not tab.isna().any().any()
        for arm in ["low", "mid", "unit", "target"]:
            d = (tab[arm] - tab.none).unstack()
            rows.append([env, arch, arm, tab.none.mean(), tab[arm].mean(), *ci(d)])
    out = pd.DataFrame(
        rows,
        columns=[
            "env",
            "arch",
            "arm",
            "baseline",
            "regret",
            "change",
            "lo",
            "hi",
            "min",
            "max",
            "median",
        ],
    )
    out.to_csv(DIR / "dose.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1])

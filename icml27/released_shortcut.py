"""Exploratory privileged pusher-only control and terminal rendering ablation."""

import numpy as np
import pandas as pd

from icml27.released_audit import contrast
from icml27.released_control import OUT, TEST, TRAIN, bank, chase


def train():
    x, y = [], []
    k = np.arange(2, 16)
    for seed in TRAIN:
        b = bank("jepa", seed)
        s, u = b["y"].numpy().astype(float), b["u"].numpy()
        x.append(np.c_[s[k // 2, 5:], u[k], np.ones(len(k))])
        y.append(np.c_[s[k, :2] - s[k // 2, :2], s[k, 5:]])
    w = np.linalg.lstsq(np.vstack(x), np.vstack(y), rcond=None)[0]
    np.savetxt(
        OUT / "pusher_weights.csv", w, delimiter=",", header="dx,dy,vx,vy", comments=""
    )
    return w


def pusher(s, u, w):
    k = np.arange(2, 16)

    def predict(p, v, a):
        z = np.c_[v, a, np.ones(len(a))] @ w
        return p + z[:, :2], z[:, 2:]

    p, v = predict(s[k // 2, :2], s[k // 2, 5:], u[k])
    j = k[2:] // 2 - 2
    q, _ = predict(p[j], v[j], u[k[2:]])
    return chase(
        *[np.linalg.norm(t[:, None] - s[None, 8:, :2], axis=-1) for t in (p, q)], "mpc"
    )


def run():
    w = train()
    rows = []
    for seed in TEST:
        b = bank("jepa", seed)
        s = b["y"].numpy().astype(float)

        def record(key, leaf, s=s, seed=seed):
            for goal, node in enumerate(leaf, 8):
                rows.append(
                    [seed, goal, key, node, np.linalg.norm(s[node, 2:4] - s[goal, 2:4])]
                )

        record("pusher", pusher(s, b["u"].numpy(), w))
        for name in ["jepa", "dino"]:
            d = pd.read_csv(OUT / name / f"{seed}.csv")
            record(
                name,
                d.query("arm=='released' and policy=='mpc'").sort_values("goal").leaf,
            )
            if seed not in TEST[-32:]:
                continue
            with np.load(OUT / (name + "_hidden") / f"{seed}.npz") as hidden:
                for arm in ["unit", "mse"]:
                    record(
                        name + "_" + arm + "_hidden",
                        chase(hidden[arm + "_first"], hidden[arm + "_second"], "mpc"),
                    )
                    with np.load(
                        OUT / f"{name}_tuned_{arm}" / f"{seed}.npz"
                    ) as visible:
                        record(
                            name + "_" + arm,
                            chase(visible["first"], visible["second"], "mpc"),
                        )
    d = pd.DataFrame(rows, columns=["seed", "goal", "condition", "leaf", "pixels"])
    d["miss"] = (d.pixels >= 10).astype(float)
    d.to_csv(OUT / "shortcut_choices.csv", index=False)
    results = []
    for metric in ["pixels", "miss"]:
        v = d.groupby(["seed", "condition"])[metric].mean().unstack()
        for name in ["jepa", "dino"]:
            for a, r in [
                ("pusher", name),
                (name + "_unit_hidden", name + "_mse_hidden"),
            ] + [
                (name + "_" + arm + "_hidden", name + "_" + arm)
                for arm in ["unit", "mse"]
            ]:
                pair = v[[a, r]].dropna()
                assert len(pair) == (96 if a == "pusher" else 32)
                results.append(contrast(name, a, r, metric, pair[a], pair[r]))
    summary = pd.DataFrame(results)
    summary.to_csv(OUT / "shortcut.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    run()

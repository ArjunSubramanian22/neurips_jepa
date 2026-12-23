"""Replay and exact paired test. No checkpoint required."""

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from icml27.contrast import ARMS, MOVES, OUT, TwoRoomEnv, layout, move, reset


def check(folder, seeds):
    torch.set_num_threads(1)
    env = TwoRoomEnv()
    d = pd.read_csv(folder / "episodes.csv").set_index(["seed", "arm"])
    trace = pd.read_csv(folder / "trace.csv")
    assert d.index.is_unique and set(d.index) == {(s, a) for s in seeds for a in ARMS}
    assert set(trace.groupby(["seed", "arm"]).groups) == set(d.index)
    for (seed, arm), g in trace.groupby(["seed", "arm"]):
        start, goal, _ = layout(seed, 1)
        reset(env, seed, start, goal)
        r = d.loc[(seed, arm)]
        assert list(g.stage) == list(range(int(r.steps)))
        c = g.filter(regex="^cost").to_numpy()
        assert np.isfinite(c).all()
        np.testing.assert_allclose(
            c[np.arange(len(c)), g.action.to_numpy()], c.min(1), atol=1e-6
        )
        path = np.stack([move(env, MOVES[i]) for i in g.action])
        np.testing.assert_allclose(path, g[["x", "y"]].values, atol=1e-5)
        dist = np.linalg.norm(path - goal, axis=1)
        np.testing.assert_allclose(dist, g.distance)
        assert np.all(dist[:-1] >= 16) and (len(dist) == 14 or dist[-1] < 16)
        assert r.success == int(dist[-1] < 16) and np.isclose(dist[-1], r.pixels)
    y = d.success.unstack()
    rows = []
    for ref in ARMS:
        delta = y.corrected - y[ref]
        wins = int((delta > 0).sum())
        losses = int((delta < 0).sum())
        rows.append(
            [
                ref,
                int(y[ref].sum()),
                wins,
                losses,
                binomtest(wins, wins + losses).pvalue if wins + losses else 1,
            ]
        )
    out = pd.DataFrame(
        rows, columns=["reference", "solved", "wins", "losses", "exact_p"]
    )
    out.to_csv(folder / "paired.csv", index=False)
    print(folder, len(d), len(trace))
    print(out.to_string(index=False))


if __name__ == "__main__":
    check(OUT, range(97100, 97132))
    check(OUT / "confirm", range(97200, 97328))

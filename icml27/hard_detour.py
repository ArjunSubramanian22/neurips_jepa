"""New detour layouts, crossing penalty and immediate reversal constraints."""

import numpy as np
import pandas as pd
import torch

from icml27.hard_results import estimate
from icml27.hard_room import CACHE, MOVES, OUT, TwoRoomEnv, evaluate, move, reset, setup

ARMS = ["mse", "unit", "mse_mask", "unit_mask"]


def verify(env, b, seed, arm):
    reset(env, seed, b["start"], b["goal"])
    ids = b[arm + "_actions"]
    states = [b["start"]]
    for t, i in enumerate(ids):
        scores = b[arm + "_costs"][t, : 8 if t == 13 else 64].reshape(8, -1).min(1)
        assert np.isfinite(scores).all()
        if arm.endswith("_mask") and t:
            # MOVES is in lexicographic order with the origin omitted.
            scores[7 - ids[t - 1]] = np.inf
        assert i == scores.argmin()
        states.append(move(env, MOVES[i]))
        np.testing.assert_array_equal(states[-1], b[arm + "_states"][t])
    states = np.stack(states)
    err = np.linalg.norm(states - b["goal"], axis=1)
    assert (err[:-1] >= 16).all() and (len(ids) == 14 or err[-1] < 16)
    return [
        seed,
        arm,
        err[-1],
        float(err[-1] < 16),
        np.mean(np.linalg.norm(states[2:] - states[:-2], axis=1) < 0.01),
    ]


def run():
    _, encode, step = setup("room")
    env = TwoRoomEnv()
    folder = OUT / "detour"
    folder.mkdir(exist_ok=True)
    w = {
        a: torch.load(CACHE / f"tuned_room_{a.split('_')[0]}.pt", weights_only=True)
        for a in ARMS
    }
    rows = []
    for s in range(96800, 96832):
        path = folder / f"{s}.npz"
        if not path.exists():
            data = evaluate(env, encode, step, w, s, 1)
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(path)
        with np.load(path) as b:
            for a in ARMS:
                rows.append(verify(env, b, s, a))
            for a in ARMS[:2]:
                np.testing.assert_array_equal(
                    b[a + "_costs"][0], b[a + "_mask_costs"][0]
                )
        print(s, *[round(r[2], 2) for r in rows[-4:]], flush=True)
    d = pd.DataFrame(rows, columns=["seed", "arm", "pixels", "success", "returns"])
    d.to_csv(OUT / "fresh.csv", index=False)
    results = []
    for metric in ["pixels", "success", "returns"]:
        v = d.pivot(index="seed", columns="arm", values=metric)
        for a, r in [
            ("mse_mask", "mse"),
            ("unit_mask", "unit"),
            ("unit", "mse"),
            ("unit_mask", "mse_mask"),
        ]:
            results.append(
                [metric, a, r, v[a].mean(), v[r].mean(), *estimate(v[a] - v[r])]
            )
        results.append(
            [
                metric,
                "interaction",
                "difference_in_differences",
                np.nan,
                np.nan,
                *estimate((v.unit_mask - v.mse_mask) - (v.unit - v.mse)),
            ]
        )
    table = pd.DataFrame(
        results,
        columns=["metric", "arm", "ref", "mean", "baseline", "delta", "lo", "hi"],
    )
    table.to_csv(OUT / "fresh_summary.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    run()

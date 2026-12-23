"""Post-hoc stability of MPC decisions on baseline histories. Uses saved costs only."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("reports/icml27/released")


def margins(a, b):
    # Rows ordered by first action, then continuation. Offset-invariant sufficient condition.
    a, b = a.reshape(2, -1), b.reshape(2, -1)
    gap = abs(np.diff(a.min(axis=1)).item())
    shift = np.ptp(b - a)
    flip = a.min(axis=1).argmin() != b.min(axis=1).argmin()
    assert not (gap > shift and flip)
    return gap, shift, flip


def run():
    choices = (
        pd.read_csv(OUT / "choices.csv.gz")
        .query("policy=='mpc'")
        .set_index(["model", "seed", "arm", "goal"])
    )
    rows = []
    for model in ["dino", "jepa"]:
        for seed in range(95248, 95344):
            with np.load(OUT / model / f"{seed}.npz") as s:
                arms = {
                    "head": [
                        [s[k][i].astype(float) for k in ["second", "first"]]
                        for i in [1, 2]
                    ]
                }
            if seed >= 95312:
                arms["tuned"] = []
                for arm in ["mse", "unit"]:
                    with np.load(OUT / f"{model}_tuned_{arm}" / f"{seed}.npz") as s:
                        arms["tuned"].append(
                            [s[k].astype(float) for k in ["second", "first"]]
                        )
            for mode, (a, b) in arms.items():
                for goal in range(8, 16):
                    leaf, alt = [
                        int(
                            choices.loc[
                                (
                                    model,
                                    seed,
                                    ("tuned_" if mode == "tuned" else "") + arm,
                                    goal,
                                ),
                                "leaf",
                            ]
                        )
                        for arm in ["mse", "unit"]
                    ]
                    node = 1
                    flips = []
                    for t, n in enumerate([4, 4, 2]):
                        sl = slice(n * (node - 1), n * node)
                        x, y = [s[int(t == 2)][sl, goal - 8] for s in (a, b)]
                        gap, shift, flip = margins(x, y)
                        node = node * 2 + int(x.argmin()) // (n // 2)
                        flips.append(flip)
                        rows.append(
                            [
                                model,
                                mode,
                                seed,
                                goal,
                                t + 1,
                                gap,
                                shift,
                                gap > shift,
                                flip,
                            ]
                        )
                    assert node == leaf and any(flips) == (leaf != alt)
    d = pd.DataFrame(
        rows,
        columns=[
            "model",
            "mode",
            "seed",
            "goal",
            "stage",
            "gap",
            "shift_range",
            "certified",
            "changed_on_baseline",
        ],
    )
    d.to_csv(OUT / "margins.csv.gz", index=False)
    r = (
        d.groupby(["model", "mode", "seed", "goal"])
        .agg(certified=("certified", "all"), changed=("changed_on_baseline", "any"))
        .groupby(["model", "mode"])
        .agg(
            goals=("changed", "size"),
            certified=("certified", "sum"),
            changed=("changed", "sum"),
        )
    )
    r.to_csv(OUT / "stability.csv")
    print(r)


if __name__ == "__main__":
    run()

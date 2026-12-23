"""Within-layout contrasts for horizon and penalty sensitivity in TwoRoom."""

import numpy as np
import pandas as pd

from icml27.hard_results import OUT, estimate


def run():
    rows = []
    for seed in range(96700, 96732):
        for k in (0, 1):
            for h, folder in [(1, "room_greedy"), (3, "room")]:
                with np.load(OUT / folder / f"{seed}_{k}.npz") as b:
                    if h == 1:
                        layout = np.r_[b["start"], b["goal"]]
                    np.testing.assert_array_equal(layout, np.r_[b["start"], b["goal"]])
                    for arm in ["released", "mse", "unit"]:
                        s = np.vstack([b["start"], b[arm + "_states"]])
                        err = np.linalg.norm(s - b["goal"], axis=1)
                        assert (err[:-1] >= 16).all() and (len(s) == 15 or err[-1] < 16)
                        reversal = np.linalg.norm(s[2:] - s[:-2], axis=1) < 0.01
                        rows.append(
                            [
                                seed,
                                "detour" if k else "straight",
                                arm,
                                h,
                                err[-1],
                                float(err[-1] < 16),
                                reversal.mean(),
                                len(s) - 1,
                                float(b[arm + "_paired_mse"]),
                            ]
                        )
    d = pd.DataFrame(
        rows,
        columns=[
            "seed",
            "task",
            "arm",
            "horizon",
            "pixels",
            "success",
            "returns",
            "moves",
            "paired_mse",
        ],
    )
    d.to_csv(OUT / "navigation.csv", index=False)
    out = []
    for task in ["detour", "straight", "both"]:
        sub = d if task == "both" else d[d.task == task]
        for metric in ["pixels", "success", "returns"]:
            v = (
                sub.groupby(["seed", "arm", "horizon"])[metric]
                .mean()
                .unstack(["arm", "horizon"])
            )
            for a, b in [
                ((arm, 1), (arm, 3)) for arm in ["released", "mse", "unit"]
            ] + [(("unit", 1), ("mse", 1)), (("unit", 3), ("mse", 3))]:
                out.append(
                    [
                        task,
                        metric,
                        *a,
                        *b,
                        v[a].mean(),
                        v[b].mean(),
                        *estimate(v[a] - v[b]),
                    ]
                )
    table = pd.DataFrame(
        out,
        columns=[
            "task",
            "metric",
            "arm",
            "horizon",
            "ref",
            "ref_horizon",
            "mean",
            "baseline",
            "delta",
            "lo",
            "hi",
        ],
    )
    table.to_csv(OUT / "horizon.csv", index=False)
    print(table.query("task=='both'").round(4).to_string(index=False))


if __name__ == "__main__":
    run()

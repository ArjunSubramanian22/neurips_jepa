"""Paired analyses using only saved simulator trajectories and candidate costs."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("reports/icml27/hard")
PUSH = ["dino", "jepa", "lewm"]


def pose(s, t):
    def pts(y):
        theta = float(y[4])
        return (
            np.array([-55 + 15j, 55 + 15j, 115j]) * np.exp(1j * theta)
            + float(y[2])
            + 1j * float(y[3])
        )

    return np.abs(pts(s) - pts(t)).mean()


def decisions(b, arm, n):
    ids = b[arm + "_actions"]
    c = b[arm + "_costs"]
    assert len(ids) == len(c) == len(b[arm + "_states"])
    horizon = 14 if n == 8 else len(ids)
    assert 1 <= len(ids) <= horizon
    for t, (i, row) in enumerate(zip(ids, c)):
        width = n if t == horizon - 1 else n * n
        assert np.isfinite(row[:width]).all() and np.isnan(row[width:]).all()
        assert row[:width].reshape(n, -1).min(1).argmin() == i
    return ids


def analyze_pair(b, n):
    a, z = [decisions(b, arm, n) for arm in ("mse", "unit")]
    # Compare on shared histories only. The first disagreement ends the comparison.
    gaps = []
    for t, (i, j) in enumerate(zip(a, z)):
        x, y = [b[arm + "_costs"][t].astype(float) for arm in ("mse", "unit")]
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        gap = np.diff(np.sort(x.reshape(n, -1).min(1))[:2]).item()
        span = np.ptp(y - x)
        assert not (gap > span and i != j)
        gaps.append([t + 1, gap, span, int(i != j)])
        if i != j:
            break
        np.testing.assert_array_equal(b["mse_states"][t], b["unit_states"][t])
    assert bool(gaps[-1][-1]) == bool(not np.array_equal(a, z))
    return gaps


def estimate(a, level=0.95):
    a = np.asarray(a, dtype=float)
    assert np.isfinite(a).all()
    if a.ndim == 1:
        a = a[None]
    rng = np.random.default_rng(20261223)
    vals = np.mean(
        [v[rng.integers(len(v), size=(5000, len(v)))].mean(1) for v in a], axis=0
    )
    return a.mean(), *np.quantile(vals, [(1 - level) / 2, (1 + level) / 2])


def push_rows(model, seed):
    task = "oblique" if seed < 96500 else "redirect"
    rows = []
    with (
        np.load(OUT / model / f"{seed}.npz") as b,
        np.load(OUT / (model + "_released") / f"{seed}.npz") as orig,
    ):
        target = b["target"]
        assert pose(b["start"], target) >= 40
        assert len(b["witness"]) == (6 if task == "oblique" else 8)
        for key in [
            "start",
            "target",
            "commands",
            "random_state",
            "random_actions",
            "witness",
        ]:
            np.testing.assert_array_equal(orig[key], b[key])
        gaps = analyze_pair(b, 3)
        decisions(orig, "released", 3)
        for arm in ["random", "released", "mse", "unit"]:
            d = orig if arm == "released" else b
            s = d["random_state"] if arm == "random" else d[arm + "_states"][-1]
            loss = pose(s, target)
            rows.append(
                [
                    model,
                    task,
                    seed,
                    arm,
                    loss,
                    float(loss < 10),
                    np.linalg.norm(s[2:4] - target[2:4]),
                    abs(np.rad2deg(np.angle(np.exp(1j * float(s[4] - target[4]))))),
                    float(d[arm + "_paired_mse"]) if arm in ["mse", "unit"] else np.nan,
                    pose(b["start"], target),
                ]
            )
        return (
            rows,
            gaps,
            np.concatenate([target, b["start"], b["witness"], b["random_state"]]),
        )


def room_rows(seed, detour):
    task = "detour" if detour else "straight"
    with np.load(OUT / "room" / f"{seed}_{detour}.npz") as b:
        gaps = analyze_pair(b, 8)
        decisions(b, "released", 8)
        rows = []
        for arm in ["released", "mse", "unit"]:
            states = b[arm + "_states"]
            err = np.linalg.norm(states - b["goal"], axis=1)
            assert np.all(err[:-1] >= 16) and (len(err) == 14 or err[-1] < 16)
            rows.append(
                [
                    "room",
                    task,
                    seed,
                    arm,
                    err[-1],
                    float(err[-1] < 16),
                    err[-1],
                    np.nan,
                    float(b[arm + "_paired_mse"]),
                    np.linalg.norm(b["start"] - b["goal"]),
                ]
            )
        return rows, gaps


def summaries(d):
    rows = []
    for model, group in d.groupby("model"):
        for task in [*sorted(group.task.unique()), "both"]:
            sub = group if task == "both" else group[group.task == task]
            for metric in ["pixels", "success", "position", "angle", "paired_mse"]:
                v = sub.pivot(index=["task", "seed"], columns="arm", values=metric)
                if v.mse.isna().all():
                    continue
                assert np.isfinite(v[["mse", "unit"]]).all().all()
                delta = v.unit - v.mse
                level = (
                    1 - 0.05 / 3
                    if model != "room" and task == "both" and metric == "pixels"
                    else 0.95
                )
                if task == "both":
                    arr = (
                        delta.unstack("task").mean(axis=1).values
                        if model == "room"
                        else delta.to_numpy().reshape(2, -1)
                    )
                else:
                    arr = delta.to_numpy()
                rows.append(
                    [
                        model,
                        task,
                        metric,
                        len(delta.index.get_level_values("seed").unique()),
                        v.get("random", pd.Series(dtype=float)).mean(),
                        v.released.mean(),
                        v.mse.mean(),
                        v.unit.mean(),
                        *estimate(arr, level),
                        level,
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "task",
            "metric",
            "starts",
            "random",
            "released",
            "mse",
            "unit",
            "delta",
            "lo",
            "hi",
            "level",
        ],
    )


def run():
    rows, steps = [], []
    for seed in [*range(96400, 96432), *range(96500, 96532)]:
        for model in PUSH:
            r, g, y = push_rows(model, seed)
            if model == "dino":
                reference = y
            np.testing.assert_array_equal(reference, y)
            rows.extend(r)
            steps.extend([[model, r[0][1], seed, *v] for v in g])
    for seed in range(96700, 96732):
        for detour in [0, 1]:
            r, g = room_rows(seed, detour)
            rows.extend(r)
            steps.extend([["room", r[0][1], seed, *v] for v in g])
    d = pd.DataFrame(
        rows,
        columns=[
            "model",
            "task",
            "seed",
            "arm",
            "pixels",
            "success",
            "position",
            "angle",
            "paired_mse",
            "initial",
        ],
    )
    d.to_csv(OUT / "episodes.csv", index=False)
    s = summaries(d)
    s.to_csv(OUT / "summary.csv", index=False)
    print(
        s.query("metric in ['pixels','success','paired_mse']")
        .round(6)
        .to_string(index=False)
    )
    m = pd.DataFrame(
        steps, columns=["model", "task", "seed", "stage", "gap", "span", "changed"]
    )
    m["certified"] = m.gap > m.span
    m.to_csv(OUT / "shared_decisions.csv", index=False)
    paths = m.groupby(["model", "task", "seed"]).agg(
        changed=("changed", "max"),
        certified=("certified", "all"),
        first_gap=("gap", "first"),
        first_span=("span", "first"),
    )
    effects = d.pivot(index=["model", "task", "seed"], columns="arm", values="pixels")
    paths["delta"] = effects.unit - effects.mse
    paths["helped"] = paths.delta < 0
    paths["hurt"] = paths.delta > 0
    assert (paths.loc[paths.changed == 0, "delta"] == 0).all()
    paths.to_csv(OUT / "paths.csv")
    switches = paths.changed.unstack("model").dropna(subset=PUSH)
    assert len(switches) == 64
    comparisons = []
    for ref in ["dino", "jepa"]:
        delta = (switches.lewm - switches[ref]).to_numpy().reshape(2, 32)
        comparisons.append(
            ["lewm", ref, switches.lewm.mean(), switches[ref].mean(), *estimate(delta)]
        )
    pd.DataFrame(
        comparisons,
        columns=["model", "reference", "rate", "baseline", "delta", "lo", "hi"],
    ).to_csv(OUT / "switches.csv", index=False)
    print(
        paths.groupby(["model", "task"])[
            ["changed", "certified", "helped", "hurt"]
        ].sum()
    )
    for task in ["straight", "detour"]:
        print(task, d.query("task==@task and arm=='mse'").initial.mean())
    room = d[d.model == "room"]
    difficulty = []
    for arm in ["released", "mse", "unit"]:
        for metric in ["pixels", "success"]:
            v = room[room.arm == arm].pivot(index="seed", columns="task", values=metric)
            difficulty.append([arm, metric, *estimate(v.detour - v.straight)])
    pd.DataFrame(
        difficulty, columns=["arm", "metric", "detour_minus_straight", "lo", "hi"]
    ).to_csv(OUT / "difficulty.csv", index=False)


if __name__ == "__main__":
    run()

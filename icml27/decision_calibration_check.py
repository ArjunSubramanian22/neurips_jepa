"""Replay committed actions and test paired differences on fresh goals."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from icml27.decision_calibration import (
    ARMS,
    FEATURES,
    OUT,
    SPLITS,
    Domain,
    advantage,
    fit,
)
from icml27.dino import module
from icml27.hard_results import estimate
from icml27.hard_room import TwoRoomEnv


def replay(name, pilot):
    folder = OUT / name / "pilot" if pilot else OUT / name
    cal, test = SPLITS[name]
    if pilot:
        cal, test = [cal.start - 2, cal.start - 1], [test.start - 2, test.start - 1]
    data = pd.read_csv(folder / "calibration.csv")
    assert set(data.seed) <= set(cal)
    assert not set(data.seed) & set(test)
    reg = fit(data)
    if reg is not None:
        with np.load(folder / "regression.npz") as fitted:
            np.testing.assert_array_equal(fitted["features"], FEATURES)
            for key, value in zip(
                ["mean", "scale", "standard_mean", "coefficient", "bias"], reg
            ):
                np.testing.assert_allclose(fitted[key], value, atol=1e-9, rtol=1e-6)
    # Simulator only. Replay does not read weights, reference banks or future goals' latent states.
    domain = Domain.__new__(Domain)
    domain.name = name
    domain.env = (
        TwoRoomEnv()
        if name == "room"
        else module("evals/simu_env_planning/envs/pusht_env/pusht_env.py").PushTEnv(
            with_velocity=True, with_target=True
        )
    )
    rows = []
    count = 0
    for seed in test:
        restart, execute, moves, _, loss, horizon, threshold = domain.episode(seed)
        table = pd.read_csv(folder / f"{seed}.csv")
        assert not table.duplicated(["arm", "stage"]).any()
        assert set(table.arm) == set(ARMS) and (table.seed == seed).all()
        for arm in ARMS:
            trace = table[table.arm == arm]
            assert list(trace.stage) == list(range(len(trace)))
            restart()
            switches = 0
            for row in trace.itertuples(index=False):
                feat = np.array([getattr(row, k) for k in FEATURES])
                pred = advantage(feat, reg) if arm == "calibrated" else 0.0
                np.testing.assert_allclose(row.advantage, pred, atol=1e-9, rtol=1e-6)
                expected = row.model if arm == "model" or pred > 0 else row.retrieval
                assert row.action == expected
                switches += int(row.action != row.retrieval)
                _, state = execute(moves[row.action].numpy())
                error = loss(state)
                np.testing.assert_allclose(error, row.error, atol=1e-6)
                assert row.stage == len(trace) - 1 or error >= threshold
            assert len(trace) == horizon or error < threshold
            rows.append(
                [
                    name,
                    seed,
                    arm,
                    error,
                    int(error < threshold),
                    len(trace),
                    switches,
                    (trace.model != trace.retrieval).sum(),
                ]
            )
            count += len(trace)
    print(name, len(rows), "verified episodes,", count, "verified commands")
    d = pd.DataFrame(
        rows,
        columns=[
            "environment",
            "seed",
            "arm",
            "error",
            "success",
            "decisions",
            "model_overrides",
            "disagreements",
        ],
    )
    d.to_csv(folder / "episodes.csv", index=False)
    return d


def report(d):
    rows = []
    for name, task in d.groupby("environment"):
        for metric in ["success", "error"]:
            v = task.pivot(index="seed", columns="arm", values=metric)
            for ref in ["model", "retrieval"]:
                paired = v.calibrated - v[ref]
                wins = int((paired > 0).sum())
                losses = int((paired < 0).sum())
                if metric == "error":
                    wins, losses = losses, wins
                p = (
                    (binomtest(wins, wins + losses).pvalue if wins + losses else 1.0)
                    if metric == "success"
                    else np.nan
                )
                rows.append(
                    [
                        name,
                        metric,
                        ref,
                        len(v),
                        v.calibrated.mean(),
                        v[ref].mean(),
                        *estimate(paired),
                        wins,
                        losses,
                        p,
                    ]
                )
    out = pd.DataFrame(
        rows,
        columns=[
            "environment",
            "metric",
            "reference",
            "goals",
            "calibrated",
            "baseline",
            "delta",
            "lo",
            "hi",
            "wins",
            "losses",
            "p_exact",
        ],
    )
    ix = out.p_exact.dropna().sort_values().index
    out.loc[ix, "p_holm"] = np.maximum.accumulate(
        (out.loc[ix, "p_exact"] * np.arange(len(ix), 0, -1)).clip(upper=1)
    )
    out.to_csv(OUT / "summary.csv", index=False)
    print(out.round(6).to_string(index=False))
    print(
        d.groupby(["environment", "arm"])[
            ["success", "error", "model_overrides", "disagreements"]
        ].sum()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    all_rows = pd.concat(
        [replay(name, args.pilot) for name in SPLITS], ignore_index=True
    )
    if not args.pilot:
        report(all_rows)

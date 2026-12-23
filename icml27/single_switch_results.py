"""Replay decisions and regenerate paired summaries for the frozen development comparison."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from icml27.decision_calibration import Domain, advantage, fit
from icml27.dino import module
from icml27.hard_results import estimate
from icml27.hard_room import TwoRoomEnv
from icml27.single_switch import (
    ARMS,
    DIRECTIONS,
    FEATURES,
    FIXED,
    OUT,
    SPLITS,
    THRESHOLDS,
    TRIGGERS,
    choose_thresholds,
    split,
)


def simulator(name):
    domain = Domain.__new__(Domain)
    domain.name = name
    if name == "room":
        domain.env = TwoRoomEnv()
    else:
        env_file = "evals/simu_env_planning/envs/pusht_env/pusht_env.py"
        domain.env = module(env_file).PushTEnv(with_velocity=True, with_target=True)
    return domain


def review_fit(folder, name, calibration, assessment):
    frozen = json.loads((folder / "fit.json").read_text())
    assert frozen["seeds"] == list(calibration)
    assert frozen["features"] == list(FEATURES)
    data = pd.read_csv(folder / "calibration.csv", float_precision="round_trip")
    goals = pd.read_csv(
        folder / "calibration_goals.csv", float_precision="round_trip"
    ).set_index("seed")
    assert list(goals.index) == list(calibration)
    assert set(data.seed) <= set(calibration) and not set(data.seed) & set(assessment)
    assert not data.duplicated(["seed", "stage"]).any()
    reg = fit(data, FEATURES)
    if reg is None:
        assert frozen["regression"] is None
    else:
        for expected, actual in zip(reg, frozen["regression"]):
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    rules, sweep = choose_thresholds(data, goals, THRESHOLDS[name])
    assert rules == {
        k: float(v) if v is not None else np.inf
        for k, v in frozen["thresholds"].items()
    }
    logged = pd.read_csv(folder / "threshold_sweep.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(logged, sweep, check_dtype=False)
    return reg, rules


def check(name, pilot, replay):
    folder = OUT / name / "pilot" if pilot else OUT / name
    calibration, assessment = split(name, pilot)
    reg, rules = review_fit(folder, name, calibration, assessment)
    incumbent, alternative = DIRECTIONS[name]
    domain = simulator(name) if replay else None
    metrics = []
    n_steps = 0
    for seed in assessment:
        data = pd.read_csv(folder / f"{seed}.csv", float_precision="round_trip")
        assert (data.seed == seed).all() and set(data.arm) == set(ARMS)
        assert not data.duplicated(["arm", "stage"]).any()
        threshold = THRESHOLDS[name]
        horizon = 14 if name == "room" else 8
        if domain is not None:
            restart, execute, moves, _, loss, horizon, threshold = domain.episode(seed)
        for arm in ARMS:
            trace = data[data.arm == arm]
            np.testing.assert_array_equal(trace.stage, np.arange(len(trace)))
            if domain is not None:
                restart()
            switched = False
            for row in trace.itertuples(index=False):
                proposals = {a: getattr(row, a) for a in FIXED}
                features = np.array([getattr(row, k) for k in FEATURES])
                value = 0.0
                if arm in FIXED:
                    active = arm
                    switch = False
                else:
                    if arm == "calibrated":
                        value = advantage(features, reg)
                        request = value > 0
                    else:
                        value = getattr(row, arm)
                        request = value >= rules[arm]
                    switch = (
                        not switched
                        and request
                        and proposals[incumbent] != proposals[alternative]
                    )
                    switched |= switch
                    active = alternative if switched else incumbent
                np.testing.assert_allclose(row.score, value, atol=1e-9, rtol=1e-9)
                assert (
                    row.switch == switch
                    and row.active == active
                    and row.action == proposals[active]
                )
                if domain is not None:
                    _, state = execute(moves[row.action].numpy())
                    np.testing.assert_allclose(row.error, loss(state), atol=1e-6)
                n_steps += 1
            assert (trace.error.iloc[:-1] >= threshold).all()
            err = trace.error.iloc[-1]
            assert len(trace) == horizon or err < threshold
            metrics.append(
                [
                    name,
                    seed,
                    arm,
                    err,
                    int(err < threshold),
                    len(trace),
                    int(trace.switch.sum()),
                    trace.stage[trace.switch.astype(bool)].min(),
                    trace.seconds.iloc[0],
                ]
            )
        if not pilot:
            oracle = pd.read_csv(folder / f"{seed}_oracle.csv").iloc[0]
            fixed = data[data.arm == incumbent].error.iloc[-1]
            np.testing.assert_allclose(oracle.incumbent_error, fixed)
            assert oracle.oracle_error <= fixed + 1e-8
            assert all(
                row[3] >= oracle.oracle_error - 1e-8
                for row in metrics[-len(ARMS) :]
                if row[2] in (*TRIGGERS, "calibrated")
            )
            metrics.append(
                [
                    name,
                    seed,
                    "oracle",
                    oracle.oracle_error,
                    int(oracle.oracle_error < threshold),
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                ]
            )
    label = "simulator-replayed" if replay else "verified"
    print(name, len(assessment), "goals,", n_steps, label, "commands", flush=True)
    return pd.DataFrame(
        metrics,
        columns=[
            "environment",
            "seed",
            "arm",
            "error",
            "success",
            "steps",
            "switched",
            "switch_stage",
            "seconds",
        ],
    )


def summarize(d):
    forward = []
    contrasts = []
    headroom = []
    for name, task in d.groupby("environment"):
        y = task.pivot(index="seed", columns="arm", values="success")
        err = task.pivot(index="seed", columns="arm", values="error")
        fixed = y[list(FIXED)].sum()
        triggers = y[list(TRIGGERS)].sum()
        for ref in (*FIXED, *TRIGGERS):
            delta = y.calibrated - y[ref]
            discordant = int((delta != 0).sum())
            p = (
                binomtest(int((delta > 0).sum()), discordant).pvalue
                if discordant
                else 1.0
            )
            diff, lo, hi = estimate(delta)
            group = "fixed" if ref in FIXED else "trigger"
            scores = fixed if group == "fixed" else triggers
            strongest = scores[ref] == scores.max()
            if strongest:
                forward.append(
                    [
                        name,
                        group,
                        ref,
                        int(y.calibrated.sum()),
                        int(y[ref].sum()),
                        diff,
                        lo,
                        hi,
                        bool(diff >= 0.05 and lo > 0),
                    ]
                )
            contrasts.append(
                [
                    name,
                    ref,
                    len(y),
                    int(y.calibrated.sum()),
                    int(y[ref].sum()),
                    diff,
                    lo,
                    hi,
                    int((delta > 0).sum()),
                    int((delta < 0).sum()),
                    p,
                    *estimate(err.calibrated - err[ref]),
                ]
            )
        incumbent = DIRECTIONS[name][0]
        headroom.append(
            [
                name,
                int(y.oracle.sum()),
                int(y.calibrated.sum()),
                int(y[incumbent].sum()),
                *estimate(y.oracle - y[incumbent]),
            ]
        )
    comparisons = pd.DataFrame(
        contrasts,
        columns=[
            "environment",
            "reference",
            "goals",
            "gate_successes",
            "reference_successes",
            "delta",
            "lo",
            "hi",
            "wins",
            "losses",
            "p_exact",
            "error_delta",
            "error_lo",
            "error_hi",
        ],
    )
    ranking = pd.DataFrame(
        forward,
        columns=[
            "environment",
            "group",
            "reference",
            "gate_successes",
            "reference_successes",
            "delta",
            "lo",
            "hi",
            "passes",
        ],
    )
    budget = pd.DataFrame(
        headroom,
        columns=[
            "environment",
            "oracle",
            "calibrated",
            "incumbent",
            "delta",
            "lo",
            "hi",
        ],
    )
    d.to_csv(OUT / "episodes.csv", index=False)
    comparisons.to_csv(OUT / "comparisons.csv", index=False)
    ranking.to_csv(OUT / "advance.csv", index=False)
    budget.to_csv(OUT / "oracle.csv", index=False)
    result = bool(ranking.passes.all())
    (OUT / "decision.json").write_text(
        json.dumps({"advance": result, "comparisons": len(ranking)}, indent=2) + "\n"
    )
    print(
        d.groupby(["environment", "arm"])[["success", "error", "switched"]]
        .agg(["sum", "mean"])
        .round(4)
    )
    print(ranking.round(6).to_string(index=False))
    print("advance", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--replay-environment", choices=SPLITS)
    args = cli.parse_args()
    import torch

    torch.set_num_threads(1)
    d = pd.concat(
        [
            check(name, args.pilot, args.replay or args.replay_environment == name)
            for name in SPLITS
        ],
        ignore_index=True,
    )
    if not args.pilot:
        summarize(d)

"""Verify saved plans and compute paired success and optimizer-budget diagnostics."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from icml27.decision_calibration import Domain
from icml27.dino import module
from icml27.hard_results import estimate
from icml27.hard_room import TwoRoomEnv
from icml27.path_b import ARMS, FIXED, HEADS, OUT, SPLITS, THRESHOLD, split


def replay_domain(name):
    d = Domain.__new__(Domain)
    d.name = name
    if name == "room":
        d.env = TwoRoomEnv()
    else:
        d.env = module("evals/simu_env_planning/envs/pusht_env/pusht_env.py").PushTEnv(
            with_velocity=True, with_target=True
        )
    return d


def verify(name, replay, pilot):
    training, seeds = split(name, pilot)
    folder = OUT / name / "pilot" if pilot else OUT / name
    d = replay_domain(name) if replay else None
    confidence = []
    rank = []
    states = 0
    threshold = THRESHOLD[name]
    assert not set(training) & set(seeds)
    for seed in seeds:
        frame = pd.read_csv(folder / f"{seed}.csv", float_precision="round_trip")
        truth = pd.read_csv(folder / f"{seed}_rank.csv", float_precision="round_trip")
        assert set(frame.arm) == set(ARMS) and frame.seed.eq(seed).all()
        assert not frame.duplicated(["arm", "stage"]).any()
        assert truth.seed.eq(seed).all() and not truth.duplicated("sequence").any()
        assert np.isfinite(truth[["oracle", "model", "empirical", *HEADS]]).all().all()
        if d is not None:
            restart, execute, moves, _, loss, budget, threshold = d.episode(seed)
        else:
            budget = 14 if name == "room" else 8
        for arm, trace in frame.groupby("arm", sort=False):
            np.testing.assert_array_equal(trace.stage, np.arange(len(trace)))
            assert trace.candidates.between(0, 24).all()
            if arm in ("model", *HEADS):
                best = truth.loc[truth[arm].idxmin()]
                assert int(best.sequence.split()[0]) == trace.action.iat[0]
            if arm == "elapsed":
                changes = trace.active.ne(trace.active.shift()).sum() - 1
                assert changes <= 1 and set(trace.active) <= {"model", "retrieval"}
            else:
                assert trace.active.eq(arm).all()
            if d is not None:
                restart()
                for row in trace.itertuples(index=False):
                    _, state = execute(moves[row.action].numpy())
                    np.testing.assert_allclose(
                        state,
                        [getattr(row, f"state{i}") for i in range(len(state))],
                        atol=1e-6,
                    )
                    np.testing.assert_allclose(row.error, loss(state), atol=1e-6)
                    states += 1
            err = trace.error.iat[-1]
            assert (trace.error.iloc[:-1] >= threshold).all()
            assert len(trace) == budget or err < threshold
            confidence.append(
                [
                    name,
                    seed,
                    arm,
                    err,
                    int(err < threshold),
                    len(trace),
                    int(trace.candidates.sum()),
                    trace.seconds.iat[0],
                ]
            )
        for n in [min(8, len(truth)), len(truth)]:
            bank = truth.iloc[:n]
            measured = bank.oracle.to_numpy()
            i, j = np.triu_indices(len(bank), 1)
            order = np.sign(measured[i] - measured[j])
            distinct = order != 0
            for arm in ("model", "empirical", *HEADS):
                cost = bank[arm].to_numpy()
                best = int(cost.argmin())
                pred = np.sign(cost[i] - cost[j])
                concordance = (
                    (order[distinct] == pred[distinct]).mean()
                    if distinct.any()
                    else np.nan
                )
                rank.append(
                    [
                        name,
                        seed,
                        arm,
                        n,
                        concordance,
                        measured[best],
                        measured.min(),
                        measured[best] - measured.min(),
                        cost[best],
                    ]
                )
    print(
        name,
        len(confidence),
        "episodes",
        states,
        "simulator-replayed commands" if replay else "trace-only validation",
    )
    return confidence, rank


def summarize(episodes):
    rows = []
    for name, group in episodes.groupby("environment"):
        y = group.pivot(index="seed", columns="arm", values="success")
        err = group.pivot(index="seed", columns="arm", values="error")
        fixed = min(FIXED, key=lambda a: (-y[a].sum(), err[a].mean(), a))
        for arm in (*FIXED, "absolute"):
            v = y.difference - y[arm]
            wins = int((v > 0).sum())
            losses = int((v < 0).sum())
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
            rows.append(
                [
                    name,
                    arm,
                    len(y),
                    int(y.difference.sum()),
                    int(y[arm].sum()),
                    *estimate(v),
                    *estimate(err.difference - err[arm]),
                    wins,
                    losses,
                    p,
                    arm in (fixed, "absolute"),
                ]
            )
    out = pd.DataFrame(
        rows,
        columns=[
            "environment",
            "reference",
            "goals",
            "difference_successes",
            "reference_successes",
            "delta",
            "lo",
            "hi",
            "error_delta",
            "error_lo",
            "error_hi",
            "wins",
            "losses",
            "p_exact",
            "primary",
        ],
    )
    ix = out[out.primary].p_exact.sort_values().index
    assert len(ix) == 4
    out.loc[ix, "p_holm"] = np.maximum.accumulate(
        (out.loc[ix, "p_exact"] * np.arange(len(ix), 0, -1)).clip(upper=1)
    )
    out.loc[ix, "passes"] = out.loc[ix, "delta"].ge(0.05) & out.loc[ix, "lo"].gt(0)
    out.to_csv(OUT / "paired.csv", index=False)
    print(out.round(5).to_string(index=False))


def rank_summary(ranks):
    rows = []
    for (name, n), g in ranks.groupby(["environment", "budget"]):
        v = g.pivot(index="seed", columns="arm", values="regret")
        for arm in ("absolute", "model", "empirical"):
            rows.append([name, n, arm, *estimate(v.difference - v[arm]), len(v)])
    d = pd.DataFrame(
        rows,
        columns=[
            "environment",
            "budget",
            "reference",
            "difference_regret_delta",
            "lo",
            "hi",
            "goals",
        ],
    )
    d.to_csv(OUT / "paired_rank.csv", index=False)
    # Regret growth can coexist with a lower selected physical score.
    shifts = []
    for (name, arm), g in ranks.groupby(["environment", "arm"]):
        for metric in ("selected", "regret", "best"):
            v = g.pivot(index="seed", columns="budget", values=metric)
            shifts.append([name, arm, metric, *estimate(v.iloc[:, -1] - v.iloc[:, 0])])
    pd.DataFrame(
        shifts, columns=["environment", "arm", "metric", "full_minus_eight", "lo", "hi"]
    ).to_csv(OUT / "budget_effects.csv", index=False)
    ranks.groupby(["environment", "arm", "budget"])[
        ["concordance", "selected", "best", "regret"]
    ].mean().reset_index().to_csv(OUT / "rank_summary.csv", index=False)


def trajectory_summary():
    rows = []
    for name, (_, seeds) in SPLITS.items():
        for seed in seeds:
            d = pd.read_csv(OUT / name / f"{seed}.csv")
            paths = {a: g for a, g in d.groupby("arm")}
            a, b = [paths[key].action.to_numpy() for key in HEADS]
            n = min(len(a), len(b))
            indices = np.flatnonzero(a[:n] != b[:n])
            divergence = float(indices[0]) if len(indices) else np.nan
            goal_side = {}
            for key in ARMS:
                coordinates = paths[key].state0.to_numpy()
                side = np.where(seed % 2, 1, -1)
                goal_side[key] = (
                    int(((coordinates - 112) * side > 0).any())
                    if name == "room"
                    else np.nan
                )
                rows.append([name, seed, key, divergence, goal_side[key]])
    table = pd.DataFrame(
        rows,
        columns=[
            "environment",
            "seed",
            "arm",
            "heads_first_divergence",
            "crossed_wall_plane",
        ],
    )
    table.to_csv(OUT / "trajectory_diagnostics.csv", index=False)
    room = table.query("environment == 'room'").pivot(
        index="seed", columns="arm", values="crossed_wall_plane"
    )
    print("Room wall-plane crossings", room.sum().astype(int).to_dict())
    print(
        "Room difference minus absolute crossing rate",
        estimate(room.difference - room.absolute),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--replay-environment", choices=SPLITS)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--audit-only", choices=SPLITS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.audit_only:
        verify(args.audit_only, True, args.pilot)
    else:
        outcomes, ranking = [], []
        for name in SPLITS:
            x, y = verify(
                name, args.replay or name == args.replay_environment, args.pilot
            )
            outcomes.extend(x)
            ranking.extend(y)
        if not args.pilot:
            episodes = pd.DataFrame(
                outcomes,
                columns=[
                    "environment",
                    "seed",
                    "arm",
                    "error",
                    "success",
                    "decisions",
                    "candidates",
                    "seconds",
                ],
            )
            episodes.to_csv(OUT / "episodes.csv", index=False)
            rr = pd.DataFrame(
                ranking,
                columns=[
                    "environment",
                    "seed",
                    "arm",
                    "budget",
                    "concordance",
                    "selected",
                    "best",
                    "regret",
                    "min_score",
                ],
            )
            rr.to_csv(OUT / "ranking.csv", index=False)
            summarize(episodes)
            rank_summary(rr)
            trajectory_summary()

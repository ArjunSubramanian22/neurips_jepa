"""Replay the learned-cost comparison and regenerate paired tables."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from icml27.hard_results import estimate
from icml27.path_b import THRESHOLD
from icml27.path_b_results import replay_domain
from icml27.path_c import ARMS, BUDGET, FIXED, OUT, SPLITS, split


def verify(name, replay, pilot=False):
    folder = OUT / name / "pilot" if pilot else OUT / name
    train, seeds = split(name, pilot)
    assert not set(train) & set(seeds)
    d = replay_domain(name) if replay else None
    rows = []
    total = 0
    horizon, threshold = BUDGET[name], THRESHOLD[name]
    for seed in seeds:
        trace = pd.read_csv(folder / f"{seed}.csv", float_precision="round_trip")
        assert set(trace.arm) == set(ARMS) and trace.seed.eq(seed).all()
        assert not trace.duplicated(["arm", "stage"]).any()
        if d is not None:
            restart, execute, moves, _, loss, budget, limit = d.episode(seed)
            assert horizon == budget and threshold == limit
        for arm, g in trace.groupby("arm", sort=False):
            np.testing.assert_array_equal(g.stage, np.arange(len(g)))
            assert g.candidates.between(0, 24).all()
            assert np.isfinite(g.error).all() and (g.error.iloc[:-1] >= threshold).all()
            if arm == "elapsed":
                assert set(g.active) <= {"model", "retrieval"}
                assert (
                    len(g.active.drop_duplicates()) <= 2
                    and not (
                        g.active.eq("model").cummax() & g.active.eq("retrieval")
                    ).any()
                )
            else:
                assert g.active.eq(arm).all()
            if replay:
                restart()
                for step in g.itertuples(index=False):
                    _, state = execute(moves[step.action].numpy())
                    np.testing.assert_allclose(
                        state,
                        [getattr(step, f"state{i}") for i in range(len(state))],
                        atol=1e-6,
                    )
                    np.testing.assert_allclose(step.error, loss(state), atol=1e-6)
                total += len(g)
            error = g.error.iat[-1]
            assert error < threshold or len(g) == horizon
            side = 1 if seed % 2 else -1
            crossing = (
                int(((g.state0 - 112) * side > 0).any()) if name == "room" else np.nan
            )
            rows.append(
                [
                    name,
                    seed,
                    arm,
                    error,
                    int(error < threshold),
                    len(g),
                    int(g.candidates.sum()),
                    g.seconds.iat[0],
                    crossing,
                ]
            )
    print(
        name,
        len(rows),
        "episodes",
        total,
        "simulator-replayed commands" if replay else "trace checks",
    )
    return rows


def paired(d):
    rows = []
    for name, group in d.groupby("environment"):
        succ = group.pivot(index="seed", columns="arm", values="success")
        err = group.pivot(index="seed", columns="arm", values="error")
        best = min(FIXED, key=lambda a: (-succ[a].sum(), err[a].mean(), a))
        refs = [*FIXED, "absolute", "temporal"]
        for ref in refs:
            delta = succ.reachability - succ[ref]
            wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
            rows.append(
                [
                    name,
                    ref,
                    len(succ),
                    int(succ.reachability.sum()),
                    int(succ[ref].sum()),
                    *estimate(delta),
                    *estimate(err.reachability - err[ref]),
                    wins,
                    losses,
                    p,
                    ref in ("absolute", best),
                ]
            )
    out = pd.DataFrame(
        rows,
        columns=[
            "environment",
            "reference",
            "goals",
            "reachability_successes",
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
    return out


def summarize(d):
    d.to_csv(OUT / "episodes.csv", index=False)
    result = paired(d)
    result.to_csv(OUT / "paired.csv", index=False)
    counts = d.groupby(["environment", "arm"])[
        ["success", "error", "decisions", "candidates", "seconds", "crossed"]
    ].agg(["sum", "mean"])
    print(counts.round(5))
    print(result.round(5).to_string(index=False))
    room = d.query("environment=='room'").pivot(
        index="seed", columns="arm", values="crossed"
    )
    rows = []
    for arm in ARMS:
        rows.append(
            [arm, int(room[arm].sum()), *estimate(room.reachability - room[arm])]
        )
    pd.DataFrame(
        rows, columns=["reference", "crossings", "reachability_delta", "lo", "hi"]
    ).to_csv(OUT / "crossings.csv", index=False)
    controls = []
    for name, group in d.groupby("environment"):
        wins = group.pivot(index="seed", columns="arm", values="success")
        error = group.pivot(index="seed", columns="arm", values="error")
        best = min(FIXED, key=lambda a: (-wins[a].sum(), error[a].mean(), a))
        for ref in ("absolute", best):
            controls.append(
                [
                    name,
                    ref,
                    int(wins.temporal.sum()),
                    int(wins[ref].sum()),
                    *estimate(wins.temporal - wins[ref]),
                ]
            )
    pd.DataFrame(
        controls,
        columns=[
            "environment",
            "reference",
            "temporal_successes",
            "reference_successes",
            "delta",
            "lo",
            "hi",
        ],
    ).to_csv(OUT / "temporal_control.csv", index=False)
    print("Advance criterion", bool(result[result.primary].passes.all()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--replay-environment", choices=SPLITS)
    cli.add_argument("--audit-only", choices=SPLITS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.audit_only:
        verify(args.audit_only, True, args.pilot)
    else:
        rows = []
        for name in SPLITS:
            rows.extend(
                verify(name, args.replay or name == args.replay_environment, args.pilot)
            )
        if not args.pilot:
            summarize(
                pd.DataFrame(
                    rows,
                    columns=[
                        "environment",
                        "seed",
                        "arm",
                        "error",
                        "success",
                        "decisions",
                        "candidates",
                        "seconds",
                        "crossed",
                    ],
                )
            )

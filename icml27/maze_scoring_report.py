"""Summarize locked maze goals, paired scorer effects, and simulator replays."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from icml27.maze_scoring import ARMS, DOC, LAYOUTS, MACRO, MOVES_INT, OUT, REPORT, SEEDS
from icml27.stage5_protocol import SEED, digest, write_json

COMPARISONS = (
    ("geometry_anytime", "geometry"),
    ("clearance_anytime", "clearance"),
    ("clearance", "geometry"),
    ("contact_geometry", "clearance"),
    ("contact_geometry", "clearance_anytime"),
    ("geometry_anytime", "anytime"),
)


def validated_cases():
    lock = json.loads((REPORT / "freeze.json").read_text())
    assert lock["seeds"] == list(SEEDS)
    assert lock["runner"] == digest(Path("icml27/maze_scoring.py"))
    assert lock["protocol"] == digest(DOC)
    folder = OUT / "test"
    replay = [
        json.loads(p.read_text()) for p in sorted(folder.glob("replay-*-of-*.json"))
    ]
    assert sorted(s for batch in replay for s in batch["seeds"]) == list(SEEDS)
    episodes = sum(batch["episodes"] for batch in replay)
    assert episodes == len(SEEDS) * len(ARMS)
    maximum = max(batch["max_abs_error"] for batch in replay)
    assert maximum == 0.0
    cases = [json.loads((folder / f"{seed}.json").read_text()) for seed in SEEDS]
    distinct = {(c["layout"], tuple(c["start"]), tuple(c["target"])) for c in cases}
    assert len(distinct) == len(SEEDS)
    for i in range(len(LAYOUTS)):
        cells = [c for c in cases if c["layout"] == i]
        assert len(cells) == 20
        dimension = i % 2
        assert sum(c["start"][dimension] < c["target"][dimension] for c in cells) == 10
    for seed, c, length in zip(SEEDS, cases, lock["witness_lengths"]):
        assert seed == c["seed"] and len(c["witness"]) == length
        assert set(c["runs"]) == set(ARMS)
    write_json(
        REPORT / "verification.json",
        {
            "goals": len(cases),
            "episodes": episodes,
            "max_abs_error": maximum,
            "smoke_goals": 8,
            "freeze_sha256": digest(REPORT / "freeze.json"),
        },
    )
    return cases


def outcomes(cases):
    rows = []
    for c in cases:
        for arm, trace in c["runs"].items():
            route = c["route_available"].get(arm)
            rows.append(
                [
                    c["seed"],
                    c["layout"],
                    c["family"],
                    arm,
                    int(trace[-1][1] < c["threshold"]),
                    len(trace),
                    min(r[1] for r in trace),
                    sum(r[2] for r in trace),
                    sum(r[3] for r in trace),
                    np.nan if route is None else sum(not x for x in route),
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "seed",
            "layout",
            "family",
            "arm",
            "success",
            "steps",
            "best_error",
            "forecast_candidates",
            "planning_seconds",
            "disconnected_decisions",
        ],
    )


def failure_diagnostics(cases):
    rows = []
    for c in cases:
        for arm, trace in c["runs"].items():
            previous = np.asarray(c["start"])
            contact_moves = 0
            for action, _, _, _, state in trace:
                state = np.asarray(state)
                contact_moves += int(
                    np.any(state - previous != MACRO * MOVES_INT[action])
                )
                previous = state
            available = c["route_available"].get(arm)
            rows.append(
                [
                    c["seed"],
                    c["layout"],
                    c["family"],
                    arm,
                    int(trace[-1][1] < c["threshold"]),
                    contact_moves,
                    None
                    if available is None
                    else int(any(not flag for flag in available)),
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "seed",
            "layout",
            "family",
            "arm",
            "success",
            "non_nominal_moves",
            "ever_disconnected",
        ],
    )


def paired(cases, goals):
    rng = np.random.default_rng(SEED)
    rows = []
    for family in ("all", "shortcut", "offset"):
        data = goals if family == "all" else goals[goals.family == family]
        grid = data.pivot(index=["layout", "seed"], columns="arm", values="success")
        action_steps = data.pivot(
            index=["layout", "seed"], columns="arm", values="steps"
        )
        allowed = set(data.seed)
        selected = [case for case in cases if case["seed"] in allowed]
        for learned, geometry in COMPARISONS:
            delta = grid[learned] - grid[geometry]
            sampled = np.zeros(20000)
            for layout in sorted(data.layout.unique()):
                cohort = delta.loc[layout].to_numpy()
                z = rng.multinomial(
                    len(cohort),
                    np.bincount(cohort + 1, minlength=3) / len(cohort),
                    size=len(sampled),
                )
                sampled += (z[:, 2] - z[:, 0]) / len(delta)
            lo, hi = np.quantile(sampled, [0.025, 0.975])
            plus, minus = int(sum(delta == 1)), int(sum(delta == -1))
            both = (grid[learned] == 1) & (grid[geometry] == 1)
            moves = (
                action_steps.loc[both, learned] - action_steps.loc[both, geometry]
            ).mean()
            changes = sum(
                [x[0] for x in case["runs"][learned]]
                != [x[0] for x in case["runs"][geometry]]
                for case in selected
            )
            rows.append(
                [
                    family,
                    learned,
                    geometry,
                    len(delta),
                    plus,
                    minus,
                    100 * delta.mean(),
                    100 * lo,
                    100 * hi,
                    binomtest(plus, plus + minus).pvalue if plus + minus else 1,
                    int(both.sum()),
                    moves,
                    changes,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "family",
            "method",
            "baseline",
            "n",
            "wins",
            "losses",
            "difference_pp",
            "ci95_low",
            "ci95_high",
            "p_exact",
            "both_succeed",
            "mean_steps_difference_on_joint_success",
            "different_action_sequences",
        ],
    )


def main():
    cases = validated_cases()
    goals = outcomes(cases)
    goals.to_csv(REPORT / "goals.csv", index=False)
    failure_diagnostics(cases).to_csv(REPORT / "failure_diagnostics.csv", index=False)
    result = goals.groupby("arm").agg(
        successes=("success", "sum"),
        goals=("seed", "size"),
        disconnected_decisions=("disconnected_decisions", "sum"),
        mean_steps=("steps", "mean"),
        mean_forecast_candidates=("forecast_candidates", "mean"),
        mean_planning_seconds=("planning_seconds", "mean"),
    )
    result.to_csv(REPORT / "summary.csv")
    goals.groupby(["family", "layout", "arm"]).success.agg(["sum", "size"]).to_csv(
        REPORT / "per_layout.csv"
    )
    effects = paired(cases, goals)
    effects.to_csv(REPORT / "paired.csv", index=False)
    with gzip.open(REPORT / "traces.jsonl.gz", "wt", encoding="utf-8") as output:
        for c in cases:
            output.write(json.dumps(c, separators=(",", ":")) + "\n")
    print(result.round(4).to_string())
    print(goals.groupby(["family", "arm"]).success.sum().unstack().to_string())
    print(effects[effects.family == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

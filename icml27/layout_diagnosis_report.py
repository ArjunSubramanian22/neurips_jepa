"""Export layout counterfactuals, paired outcomes, and replay checks."""

import gzip
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from icml27.layout_diagnosis import ARMS, CONFIG, OUT, REPORT, seeds
from icml27.stage5_protocol import SEED, digest, write_json


def diagnostics():
    rows = []
    for panel in CONFIG:
        paths = sorted((OUT / "diagnostic" / panel).glob("[0-9]*.json"))
        assert len(paths) == 12
        for path in paths:
            case = json.loads(path.read_text())
            assert case["panel"] == panel and len(case["probes"]) == 2
            for name, result in zip(("root", "near_crossing"), case["probes"]):
                rows.append(
                    {"panel": panel, "seed": case["seed"], "probe": name, **result}
                )
    data = pd.DataFrame(rows)
    data["witness_match_forecast"] = data.predicted_action == data.witness
    data["witness_match_simulator"] = data.simulator_action == data.witness
    data["counterfactual_action_change"] = (
        data.predicted_action != data.simulator_action
    )
    data.to_csv(REPORT / "diagnostic.csv", index=False)
    counts = [
        "witness_present",
        "witness_match_forecast",
        "witness_match_simulator",
        "counterfactual_action_change",
        "predicted_route_action",
        "simulator_route_action",
        "witness_route_action",
        "route_exists",
    ]
    data.groupby(["panel", "probe"])[counts].sum().to_csv(
        REPORT / "diagnostic_totals.csv"
    )


def report():
    diagnostics()
    cases = []
    lock = json.loads((REPORT / "freeze.json").read_text())
    for panel in CONFIG:
        folder = OUT / "test" / panel
        declared = list(seeds(panel))
        assert lock["seeds"][panel] == declared
        audit = json.loads((folder / "replay.json").read_text())
        assert audit["seeds"] == declared and audit["max_abs_error"] == 0
        assert audit["episodes"] == len(declared) * len(ARMS)
        write_json(REPORT / f"{panel}_replay.json", audit)
        for seed in declared:
            case = json.loads((folder / f"{seed}.json").read_text())
            assert case["panel"] == panel and case["seed"] == seed
            assert set(case["runs"]) == set(ARMS)
            cases.append(case)
    distinct = {
        (c["panel"], c["layout"], tuple(c["start"]), tuple(c["target"])) for c in cases
    }
    assert len(distinct) == len(cases) == 128
    goals = pd.DataFrame(
        [
            (
                c["panel"],
                c["layout"],
                c["seed"],
                a,
                int(trace[-1][1] < c["threshold"]),
                len(trace),
                sum(s[2] for s in trace),
                sum(s[3] for s in trace),
            )
            for c in cases
            for a, trace in c["runs"].items()
        ],
        columns=[
            "panel",
            "layout",
            "seed",
            "arm",
            "success",
            "steps",
            "candidates",
            "planning_seconds",
        ],
    )
    goals.to_csv(REPORT / "goals.csv", index=False)
    overall = goals.groupby(["panel", "arm"]).agg(
        goals=("seed", "size"),
        successes=("success", "sum"),
        mean_steps=("steps", "mean"),
        mean_candidates=("candidates", "mean"),
    )
    overall.to_csv(REPORT / "summary.csv")
    goals.groupby(["panel", "layout", "arm"]).success.agg(["sum", "size"]).to_csv(
        REPORT / "per_layout.csv"
    )
    rng = np.random.default_rng(SEED)
    effects = []
    for panel, data in goals.groupby("panel"):
        grid = data.pivot(index=["layout", "seed"], columns="arm", values="success")
        assert not grid.isna().any().any()
        for candidate, baseline in [
            ("geometry_anytime", "anytime"),
            ("geometry", "anytime"),
            ("geometry_anytime", "geometry"),
            ("geometry_anytime", "reach"),
            ("geometry_anytime", "bc"),
            ("geometry_anytime", "graph"),
            ("geometry_anytime", "retrieval"),
        ]:
            delta = grid[candidate] - grid[baseline]
            all_delta = delta.to_numpy()
            sample = np.zeros(20000)
            for layout in sorted(data.layout.unique()):
                cohort = delta.loc[layout].to_numpy()
                z = rng.multinomial(
                    len(cohort),
                    np.bincount(cohort + 1, minlength=3) / len(cohort),
                    size=len(sample),
                )
                sample += (z[:, 2] - z[:, 0]) / len(delta)
            lo, hi = np.quantile(sample, [0.025, 0.975])
            plus, minus = int(sum(delta == 1)), int(sum(delta == -1))
            p = binomtest(plus, plus + minus).pvalue if plus + minus else 1.0
            effects.append(
                [
                    panel,
                    candidate,
                    baseline,
                    len(delta),
                    plus,
                    minus,
                    100 * all_delta.mean(),
                    100 * lo,
                    100 * hi,
                    p,
                ]
            )
    table = pd.DataFrame(
        effects,
        columns=[
            "panel",
            "method",
            "baseline",
            "n",
            "wins",
            "losses",
            "difference_pp",
            "ci95_low",
            "ci95_high",
            "p_exact",
        ],
    )
    table.to_csv(REPORT / "paired.csv", index=False)
    with gzip.open(REPORT / "traces.jsonl.gz", "wt", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, separators=(",", ":")) + "\n")
    write_json(
        REPORT / "verification.json",
        {
            "goals": len(cases),
            "episodes": len(goals),
            "maximum_replay_error": 0.0,
            "pretest_sha256": digest(REPORT / "freeze.json"),
        },
    )
    print(overall.successes.unstack().to_string())
    print(
        table.query('baseline in ["anytime","geometry"]')
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    report()

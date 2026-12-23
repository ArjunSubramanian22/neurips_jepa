"""Summarize development probes and seal and analyze the fresh paired follow-up."""

import argparse
import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

from icml27.stage5_followup import BASE, DOC, MECHANISMS, OUT, seeds
from icml27.stage5_protocol import PANELS, SEED, digest, write_json

REPORT = Path("reports/icml27/stage5_followup")
RUNNER = Path("icml27/stage5_followup.py")
CHOICES = (
    "anytime",
    "prior",
    "no_prior",
    "combined",
    "precision_only",
    "precision_reach",
    "precision_prior",
)
STRONG = {"room": "retrieval", "push": "reach", "wall": "bc", "reacher": "graph"}
DEVICES = {p: "mps" if p == "wall" else "cpu" for p in PANELS}


def read(part):
    lock = json.loads((OUT / "freeze.json").read_text()) if part == "test" else None
    arms = BASE + (tuple(lock["repair_arms"]) if lock else MECHANISMS)
    for panel in PANELS:
        folder = OUT / part / panel
        allowed = list(seeds(panel, part))
        if lock:
            replay = json.loads((folder / "replay.json").read_text())
            assert replay["seeds"] == allowed
            assert replay["policy_episodes"] == len(arms) * len(allowed)
        for seed in allowed:
            case = json.loads((folder / f"{seed}.json").read_text())
            assert case["seed"] == seed and case["panel"] == panel
            assert set(case["runs"]) == set(arms)
            yield case


def goals(cases):
    return pd.DataFrame(
        [
            [
                c["panel"],
                c["seed"],
                arm,
                int(trace[-1][1] < c["threshold"]),
                len(trace),
                int(trace[0][0] == c["witness"][0]),
                trace[-1][1],
                min(x[1] for x in trace),
                sum(x[2] for x in trace),
                sum(x[3] for x in trace),
            ]
            for c in cases
            for arm, trace in c["runs"].items()
        ],
        columns=[
            "panel",
            "seed",
            "arm",
            "success",
            "steps",
            "witness_first",
            "final_error",
            "best_error",
            "candidates",
            "planning_seconds",
        ],
    )


def summarize(frame):
    return frame.groupby(["panel", "arm"]).agg(
        goals=("seed", "count"),
        successes=("success", "sum"),
        success_rate=("success", "mean"),
        witness_first=("witness_first", "mean"),
        median_best_error=("best_error", "median"),
        mean_steps=("steps", "mean"),
        mean_candidates=("candidates", "mean"),
        mean_planning_seconds=("planning_seconds", "mean"),
    )


def development():
    REPORT.mkdir(parents=True, exist_ok=True)
    cases = list(read("dev"))
    frame = goals(cases)
    frame.to_csv(REPORT / "development_goals.csv", index=False)
    summarize(frame).to_csv(REPORT / "development_summary.csv")
    interventions = [
        [
            c["panel"],
            c["seed"],
            arm,
            p["witness_first"],
            p["num_candidates"],
            p["graph_uses_waypoint"],
            p["bc_action"],
            predicted,
            p["actual_action"][arm],
        ]
        for c in cases
        if (p := c["intervention"]) is not None
        for arm, predicted in p["predicted_action"].items()
    ]
    pd.DataFrame(
        interventions,
        columns=[
            "panel",
            "seed",
            "scorer",
            "witness_first",
            "candidates",
            "graph_uses_waypoint",
            "bc_action",
            "forecasted_action",
            "simulator_action",
        ],
    ).to_csv(REPORT / "development_intervention.csv", index=False)
    overall = frame.groupby("arm").success.sum()
    chosen = max(CHOICES, key=lambda a: overall[a])
    print(summarize(frame).successes.unstack().to_string())
    print("Development selection", chosen, overall[list(CHOICES)].to_dict())
    return chosen


def freeze():
    if (OUT / "freeze.json").exists() or list((OUT / "test").glob("*/*.json")):
        raise FileExistsError("Cannot seal over an existing holdout or lock")
    chosen = development()
    manifest = {
        "sealed_at_utc": datetime.now(UTC).isoformat(),
        "protocol": digest(DOC),
        "runner": digest(RUNNER),
        "analysis": digest(Path(__file__)),
        "devices": DEVICES,
        "chosen": chosen,
        "repair_arms": sorted(
            {
                chosen,
                "anytime",
                "prior",
                "combined",
                "precision_reach",
                "precision_prior",
            }
        ),
        "precision_fits": {p: digest(OUT / "fit" / f"{p}.pt") for p in PANELS},
        "seeds": {name: list(seeds(name, "test")) for name in PANELS},
        "development": digest(REPORT / "development_goals.csv"),
    }
    for panel in PANELS:
        info = json.loads((OUT / "fit" / f"{panel}.json").read_text())
        assert info["sha256"] == manifest["precision_fits"][panel]
        write_json(REPORT / f"{panel}_precision_fit.json", info)
    write_json(OUT / "freeze.json", manifest)
    write_json(REPORT / "freeze.json", manifest)


def paired(frame, chosen):
    table = frame.pivot(index=["panel", "seed"], columns="arm", values="success")
    rng = np.random.default_rng(SEED)
    records = []
    for panel in ("pooled", *PANELS):
        cells = PANELS if panel == "pooled" else (panel,)
        primary_baseline = "reach" if panel == "pooled" else STRONG[panel]
        for base in table.columns:
            if base == chosen:
                continue
            d = [(table.loc[p, chosen] - table.loc[p, base]).to_numpy() for p in cells]
            pools = []
            for cell in d:
                counts = np.bincount(cell + 1, minlength=3)
                samples = rng.multinomial(len(cell), counts / len(cell), size=20_000)
                pools.append((samples[:, 2] - samples[:, 0]) / len(cell))
            distribution = np.mean(pools, axis=0)
            lo, hi = np.quantile(distribution, (0.025, 0.975))
            data = np.concatenate(d)
            plus, minus = int((data == 1).sum()), int((data == -1).sum())
            n = len(data)
            # Conservative simultaneous lower bound on the per-panel difference.
            # Split its error over both discordance rates and the four panel checks.
            tail = 0.05 / 8
            p_plus = 0 if plus == 0 else beta.ppf(tail, plus, n - plus + 1)
            p_minus = 1 if minus == n else beta.ppf(1 - tail, minus + 1, n - minus)
            records.append(
                [
                    panel,
                    chosen,
                    base,
                    n,
                    plus,
                    minus,
                    100 * data.mean(),
                    100 * lo,
                    100 * hi,
                    100 * (p_plus - p_minus) if panel != "pooled" else np.nan,
                    binomtest(plus, plus + minus).pvalue if plus + minus else 1.0,
                    base == primary_baseline,
                ]
            )
    return pd.DataFrame(
        records,
        columns=[
            "panel",
            "method",
            "baseline",
            "n",
            "method_only",
            "baseline_only",
            "difference_pp",
            "ci95_low_pp",
            "ci95_high_pp",
            "simultaneous_lower_pp",
            "p_raw",
            "primary",
        ],
    )


def report():
    lock = json.loads((OUT / "freeze.json").read_text())
    assert digest(Path(__file__)) == lock["analysis"]
    cases = list(read("test"))
    frame = goals(cases)
    frame.to_csv(REPORT / "goals.csv", index=False)
    summarize(frame).to_csv(REPORT / "summary.csv")
    results = paired(frame, lock["chosen"])
    results.to_csv(REPORT / "paired.csv", index=False)
    with gzip.open(REPORT / "traces.jsonl.gz", "wt", encoding="utf-8") as dst:
        for case in cases:
            dst.write(json.dumps(case, separators=(",", ":")) + "\n")
    for panel in PANELS:
        info = json.loads((OUT / "test" / panel / "replay.json").read_text())
        write_json(REPORT / f"{panel}_replay.json", info)
    print(summarize(frame).successes.unstack().to_string())
    print(results[results.primary].round(4).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("dev", "freeze", "report"))
    operation = p.parse_args().operation
    {"dev": development, "freeze": freeze, "report": report}[operation]()


if __name__ == "__main__":
    main()

"""Summarize the locked Push-T geometry and contact-shift test."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from icml27.contact_shift import ARMS, CONDITIONS, DOC, OUT, PER_CONDITION, REPORT, SEEDS, SMOKE
from icml27.stage5_protocol import SEED, digest, write_json

SHIFTED = CONDITIONS[1:]
PRIMARY = (("geometry", "pose_anytime", "shifted"), ("geometry_anytime", "geometry", "all"))
COMPARISONS = (
    ("geometry", "pose_anytime"),
    ("geometry_anytime", "geometry"),
    ("pose_anytime", "reach"),
    ("pose", "geometry"),
    ("oracle", "geometry"),
    ("geometry", "reach"),
    ("pose_anytime", "precision_reach"),
    ("geometry_anytime", "pose_anytime"),
)
GROUPS = ("all", "shifted", *CONDITIONS)


def validated_cases(smoke):
    folder = OUT / ("smoke" if smoke else "test")
    seeds = list(SMOKE if smoke else SEEDS)
    replay = [json.loads(p.read_text()) for p in sorted(folder.glob("replay-*-of-*.json"))]
    assert sorted(s for batch in replay for s in batch["seeds"]) == seeds
    episodes = sum(batch["episodes"] for batch in replay)
    assert episodes == len(seeds) * len(ARMS)
    maximum = max(batch["max_abs_error"] for batch in replay)
    assert maximum == 0.0
    cases = [json.loads((folder / f"{seed}.json").read_text()) for seed in seeds]
    for seed, c in zip(seeds, cases):
        assert c["seed"] == seed and set(c["runs"]) == set(ARMS)
    if not smoke:
        lock = json.loads((REPORT / "freeze.json").read_text())
        assert lock["seeds"] == seeds
        assert lock["runner"] == digest(Path("icml27/contact_shift.py"))
        assert lock["protocol"] == digest(DOC)
        for c in cases:
            assert c["witness"] == lock["witness"][str(c["seed"])]
            assert c["condition"] == lock["conditions"][str(c["seed"])]
            assert c["inertia_scale"] == lock["inertia_scale"]
        for name in CONDITIONS:
            assert sum(c["condition"] == name for c in cases) == PER_CONDITION
        signs = [c["cog_sign"] for c in cases if c["condition"] == "cog"]
        assert signs.count(1) == signs.count(-1) == PER_CONDITION // 2
        write_json(
            REPORT / "verification.json",
            {
                "goals": len(cases),
                "episodes": episodes,
                "max_abs_error": maximum,
                "smoke_goals": len(SMOKE),
                "freeze_sha256": digest(REPORT / "freeze.json"),
            },
        )
    return cases


def outcomes(cases):
    rows = []
    for c in cases:
        for arm, trace in c["runs"].items():
            rows.append(
                [
                    c["seed"],
                    c["condition"],
                    c["cog_sign"],
                    arm,
                    int(trace[-1][1] < c["threshold"]),
                    len(trace),
                    trace[-1][1],
                    min(r[1] for r in trace),
                    sum(r[3] for r in trace),
                ]
            )
    columns = ["seed", "condition", "cog_sign", "arm", "success", "steps",
               "final_error", "best_error", "planning_seconds"]
    return pd.DataFrame(rows, columns=columns)


def select(frame, group):
    if group == "all":
        return frame
    if group == "shifted":
        return frame[frame.condition.isin(SHIFTED)]
    return frame[frame.condition == group]


def stratified(delta, strata, rng, draws=20000):
    """Paired bootstrap of a mean difference, resampling within each stratum."""
    sampled = np.zeros(draws)
    for name in sorted(set(strata)):
        cohort = delta[strata == name]
        if np.issubdtype(cohort.dtype, np.integer) and set(np.unique(cohort)) <= {-1, 0, 1}:
            z = rng.multinomial(len(cohort), np.bincount(cohort + 1, minlength=3) / len(cohort), size=draws)
            sampled += (z[:, 2] - z[:, 0]) / len(delta)
        else:
            idx = rng.integers(len(cohort), size=(draws, len(cohort)))
            sampled += cohort[idx].sum(1) / len(delta)
    return np.quantile(sampled, [0.025, 0.975])


def paired(cases, goals):
    rng = np.random.default_rng(SEED)
    rows = []
    sequences = {c["seed"]: {a: [x[0] for x in t] for a, t in c["runs"].items()} for c in cases}
    for group in GROUPS:
        data = select(goals, group)
        grid = data.pivot(index="seed", columns="arm", values="success")
        steps = data.pivot(index="seed", columns="arm", values="steps")
        strata = data.drop_duplicates("seed").set_index("seed").condition.loc[grid.index].to_numpy()
        for method, baseline in COMPARISONS:
            delta = (grid[method] - grid[baseline]).to_numpy().astype(int)
            lo, hi = stratified(delta, strata, rng)
            plus, minus = int((delta == 1).sum()), int((delta == -1).sum())
            both = ((grid[method] == 1) & (grid[baseline] == 1)).to_numpy()
            moves = (steps[method] - steps[baseline]).to_numpy()[both].mean() if both.any() else np.nan
            changed = sum(sequences[s][method] != sequences[s][baseline] for s in grid.index)
            primary = (method, baseline, group) in PRIMARY
            rows.append([group, method, baseline, len(delta), int(grid[method].sum()),
                         int(grid[baseline].sum()), plus, minus, 100 * delta.mean(),
                         100 * lo, 100 * hi,
                         binomtest(plus, plus + minus).pvalue if plus + minus else 1.0,
                         primary, int(both.sum()), moves, changed])
    columns = ["group", "method", "baseline", "n", "method_successes", "baseline_successes",
               "wins", "losses", "difference_pp", "ci95_low", "ci95_high", "p_exact",
               "primary", "both_succeed", "mean_steps_difference_on_joint_success",
               "different_action_sequences"]
    return pd.DataFrame(rows, columns=columns)


def interaction(goals):
    """Nominal-minus-shifted change of a paired success difference."""
    rng = np.random.default_rng(SEED + 1)
    rows = []
    grid = goals.pivot(index="seed", columns="arm", values="success")
    cond = goals.drop_duplicates("seed").set_index("seed").condition.loc[grid.index]
    for method, baseline in (("pose_anytime", "reach"), ("geometry", "pose_anytime"),
                             ("geometry_anytime", "geometry")):
        delta = (grid[method] - grid[baseline]).to_numpy()
        nominal = delta[(cond == "nominal").to_numpy()]
        shifted = delta[cond.isin(SHIFTED).to_numpy()]
        shifted_cond = cond[cond.isin(SHIFTED)].to_numpy()
        draws = 20000
        a = nominal[rng.integers(len(nominal), size=(draws, len(nominal)))].mean(1)
        b = np.zeros(draws)
        for name in SHIFTED:
            cohort = shifted[shifted_cond == name]
            b += cohort[rng.integers(len(cohort), size=(draws, len(cohort)))].sum(1) / len(shifted)
        lo, hi = np.quantile(a - b, [0.025, 0.975])
        rows.append([method, baseline, 100 * nominal.mean(), 100 * shifted.mean(),
                     100 * (nominal.mean() - shifted.mean()), 100 * lo, 100 * hi])
    return pd.DataFrame(rows, columns=["method", "baseline", "nominal_pp", "shifted_pp",
                                       "nominal_minus_shifted_pp", "ci95_low", "ci95_high"])


def forecasts(cases):
    rows = []
    for c in cases:
        d = c["diagnostic"]
        for s in d["steps"]:
            rows.append([c["seed"], c["condition"], s["step"], s["true_motion"],
                         s["learned_forecast"], s["geometric_forecast"], s["geometric_pose"],
                         d["learned_goal"]])
    frame = pd.DataFrame(rows, columns=["seed", "condition", "step", "true_motion",
                                        "learned_forecast", "geometric_forecast",
                                        "geometric_pose", "learned_goal"])
    per_goal = frame.groupby(["condition", "seed"]).mean(numeric_only=True).reset_index()
    rng = np.random.default_rng(SEED + 2)
    summary = []
    for name in ("all", "shifted", *CONDITIONS):
        data = select(per_goal, name)
        delta = (data.learned_forecast - data.geometric_forecast).to_numpy()
        lo, hi = stratified(delta, data.condition.to_numpy(), rng)
        summary.append([name, len(data), data.true_motion.mean(), data.learned_forecast.mean(),
                        data.learned_forecast.median(), data.geometric_forecast.mean(),
                        data.geometric_forecast.median(), delta.mean(), lo, hi,
                        data.learned_goal.mean(), data.geometric_pose.mean()])
    columns = ["group", "goals", "true_motion_px", "learned_forecast_px",
               "learned_forecast_median_px", "geometric_forecast_px",
               "geometric_forecast_median_px", "learned_minus_geometric_px", "ci95_low",
               "ci95_high", "learned_goal_readout_px", "geometric_pose_px"]
    return frame, pd.DataFrame(summary, columns=columns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cases = validated_cases(a.smoke)
    goals = outcomes(cases)
    target = REPORT / "smoke" if a.smoke else REPORT
    target.mkdir(parents=True, exist_ok=True)
    goals.to_csv(target / "goals.csv", index=False)
    table = goals.pivot_table(index="arm", columns="condition", values="success", aggfunc="sum")
    table = table.reindex(index=list(ARMS), columns=list(CONDITIONS))
    table["shifted"] = table[list(SHIFTED)].sum(1)
    table["total"] = table[list(CONDITIONS)].sum(1)
    table.to_csv(target / "summary.csv")
    goals.groupby(["condition", "cog_sign", "arm"]).success.agg(["sum", "size"]).to_csv(
        target / "per_condition.csv")
    effects = paired(cases, goals)
    effects.to_csv(target / "paired.csv", index=False)
    inter = interaction(goals) if not a.smoke else pd.DataFrame()
    inter.to_csv(target / "interaction.csv", index=False)
    steps, summary = forecasts(cases)
    steps.to_csv(target / "forecast_steps.csv", index=False)
    summary.to_csv(target / "forecast_errors.csv", index=False)
    timing = goals.groupby("arm").agg(mean_steps=("steps", "mean"),
                                      mean_planning_seconds=("planning_seconds", "mean"))
    timing.to_csv(target / "timing.csv")
    if not a.smoke:
        with gzip.open(REPORT / "traces.jsonl.gz", "wt", encoding="utf-8") as output:
            for c in cases:
                output.write(json.dumps(c, separators=(",", ":")) + "\n")
    pd.set_option("display.width", 200)
    print(table.to_string())
    print(effects[effects.group.isin(["all", "shifted"])].round(3).to_string(index=False))
    print(inter.round(2).to_string(index=False))
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

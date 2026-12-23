"""Seal Stage 5 fits, replay physical outcomes, and regenerate statistical tables."""

import argparse
import gzip
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from icml27.stage5_protocol import (
    ARMS,
    PANELS,
    PRIMARY,
    SEED,
    THRESHOLD,
    digest,
    split,
    wall_device,
    write_json,
)

PROTOCOL = Path("docs/ICML_STAGE5_PROTOCOL.md")
CODE = [
    Path("icml27") / name
    for name in (
        "stage5.py",
        "stage5_domains.py",
        "stage5_protocol.py",
        "path_e.py",
    )
]


def freeze(data, report):
    from icml27.released import CACHE
    from icml27.stage5 import GRAPH_SOURCE

    file = data / "freeze.json"
    if file.exists():
        raise FileExistsError("Stage 5 already has a sealed pretest manifest")
    report.mkdir(parents=True, exist_ok=True)
    inputs = [
        Path(f"/private/tmp/icml-{key}.{ext}")
        for key in ("room", "lewm", "reacher")
        for ext in ("json", "pt")
    ]
    inputs.extend(
        (
            Path("/private/tmp/icml-wall.pth.tar"),
            Path("/private/tmp/icml27-enc.pt"),
            CACHE / "tuned_room_mse.pt",
            CACHE / "tuned_lewm_mse.pt",
            GRAPH_SOURCE,
        )
    )
    verified = {}
    for panel in PANELS:
        folder = data / panel
        if any(folder.glob("*_eval.json")):
            raise ValueError(f"Unexpected confirmation output before lock: {panel}")
        train, test = split(panel)
        assert set(train).isdisjoint(test)
        info = json.loads((folder / "fit.json").read_text())
        if info["training_seeds"] != list(train):
            raise ValueError(f"Unexpected training split: {panel}")
        for key, expected in info["source_checksums"].items():
            if digest(folder / f"{key}_data.npz") != expected:
                raise ValueError(f"Training records changed: {panel}/{key}")
        for name, expected in info["checksums"].items():
            if digest(folder / name) != expected:
                raise ValueError(f"Fit changed: {panel}/{name}")
        verified[panel] = digest(folder / "fit.json")
        shutil.copyfile(folder / "fit.json", report / f"{panel}_fit.json")
    lock = {
        "sealed_at_utc": datetime.now(UTC).isoformat(),
        "protocol": digest(PROTOCOL),
        "analysis": digest(Path(__file__)),
        "code": {str(p): digest(p) for p in CODE},
        "fits": verified,
        "input_files": {str(p): digest(p) for p in inputs},
    }
    write_json(file, lock)
    shutil.copyfile(file, report / "freeze.json")


def validate_trace(
    bench, case, seed, expected_arms=ARMS, direct_arms=("bc", "retrieval")
):
    from icml27.stage5 import budget, proposal

    task = bench.task(seed)
    np.testing.assert_allclose(task.start, case["start"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(task.target, case["target"], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(task.witness, case["witness"])
    name = bench.name
    threshold = THRESHOLD[name]
    cap = budget(name, seed)
    assert case["threshold"] == threshold and case["budget"] == cap
    assert set(case["runs"]) == set(expected_arms)
    task.restart()
    witness_errors = [
        task.error(task.move(task.commands[action])[1], task.target)
        for action in task.witness
    ]
    assert len(task.witness) <= cap and min(witness_errors) < threshold
    max_deviation = 0.0
    for arm, trace in case["runs"].items():
        assert 1 <= len(trace) <= cap
        task.restart()
        for i, (act, error, candidates, seconds, y) in enumerate(trace):
            assert 0 <= act < len(task.commands)
            assert np.isfinite(seconds) and seconds >= 0
            expected = 0
            if arm not in direct_arms:
                ids = proposal(name, seed, len(task.commands), i)
                expected = len(ids)
                assert act in ids[:, 0].tolist()
            assert candidates == expected
            _, physical = task.move(task.commands[act])
            np.testing.assert_allclose(y, physical, atol=1e-6, rtol=0)
            e = task.error(physical, task.target)
            max_deviation = max(abs(e - error), max_deviation)
            np.testing.assert_allclose(e, error, atol=1e-6, rtol=0)
            assert e >= threshold or i == len(trace) - 1
        assert len(trace) == cap or trace[-1][1] < threshold
    return max_deviation


def verify(data, panel, pilot=False):
    from icml27.stage5_domains import Benchmark

    folder = data / panel
    _, test = split(panel, pilot)
    start = perf_counter()
    bench = Benchmark(panel, load_model=False)
    deviation = 0.0
    for seed in test:
        case = json.loads((folder / f"{seed}_eval.json").read_text())
        assert case["panel"] == panel and case["seed"] == seed
        if not pilot:
            assert case["backend"] == (wall_device(seed) if panel == "wall" else "cpu")
        deviation = max(deviation, validate_trace(bench, case, seed))
    write_json(
        folder / "replay.json",
        {
            "seeds": list(test),
            "verified_goals": len(test),
            "verified_policy_episodes": len(test) * len(ARMS),
            "max_abs_error_difference": deviation,
            "seconds": perf_counter() - start,
        },
    )


def export_goals(data, report):
    rows, timings = [], []
    with gzip.open(report / "traces.jsonl.gz", "wt", encoding="utf-8") as raw:
        for panel in PANELS:
            folder = data / panel
            _, test = split(panel)
            replay = json.loads((folder / "replay.json").read_text())
            if replay["seeds"] != list(test):
                raise ValueError(f"Incomplete simulator replay for {panel}")
            shutil.copyfile(folder / "replay.json", report / f"{panel}_replay.json")
            for seed in test:
                case = json.loads((folder / f"{seed}_eval.json").read_text())
                assert case["seed"] == seed and set(case["runs"]) == set(ARMS)
                raw.write(json.dumps(case, separators=(",", ":")) + "\n")
                threshold = case["threshold"]
                timings.append([panel, seed, case["backend"], case["seconds"]])
                for arm, trace in case["runs"].items():
                    a = np.array([[m[1], m[2], m[3]] for m in trace])
                    error = a[:, 0]
                    rows.append(
                        [
                            panel,
                            seed,
                            arm,
                            int(error[-1] < threshold),
                            len(trace),
                            float(error[-1]),
                            float(error.min()),
                            threshold,
                            int(a[:, 1].sum()),
                            float(a[:, 2].sum()),
                            int(trace[0][0]),
                        ]
                    )
    pd.DataFrame(
        rows,
        columns=[
            "panel",
            "seed",
            "arm",
            "success",
            "steps",
            "final_error",
            "min_error",
            "threshold",
            "candidates",
            "planning_seconds",
            "first_action",
        ],
    ).to_csv(report / "goals.csv", index=False)
    pd.DataFrame(
        timings, columns=["panel", "seed", "backend", "elapsed_seconds"]
    ).to_csv(report / "goal_wall_clock.csv", index=False)


def paired_bootstrap(differences, rng):
    strata = []
    for d in differences:
        counts = np.bincount(d + 1, minlength=3)
        sample = rng.multinomial(len(d), counts / len(d), size=20_000)
        strata.append((sample[:, 2] - sample[:, 0]) / len(d))
    return np.mean(strata, axis=0)


def contrasts(goals):
    rng = np.random.default_rng(SEED)
    paired = goals.pivot(index=["panel", "seed"], columns="arm", values="success")
    if paired.isna().any().any():
        raise ValueError("All arms must be paired on every goal")
    records = []
    for panel in ("pooled", *PANELS):
        members = PANELS if panel == "pooled" else (panel,)
        primary_family = 3 if panel == "pooled" else 12
        for baseline in (a for a in ARMS if a != "reach"):
            d = [
                (paired.loc[p, "reach"] - paired.loc[p, baseline]).to_numpy()
                for p in members
            ]
            merged = np.concatenate(d)
            plus, minus = int((merged > 0).sum()), int((merged < 0).sum())
            boot = paired_bootstrap(d, rng)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            primary = baseline in PRIMARY
            simultaneous = (
                np.quantile(boot, [0.025 / primary_family, 1 - 0.025 / primary_family])
                if primary
                else (np.nan, np.nan)
            )
            p = binomtest(plus, plus + minus).pvalue if plus + minus else 1.0
            records.append(
                [
                    panel,
                    baseline,
                    len(merged),
                    plus,
                    minus,
                    100 * np.mean([x.mean() for x in d]),
                    lo * 100,
                    hi * 100,
                    simultaneous[0] * 100,
                    simultaneous[1] * 100,
                    p,
                    primary,
                ]
            )
    table = pd.DataFrame(
        records,
        columns=[
            "panel",
            "baseline",
            "n",
            "reach_only",
            "baseline_only",
            "difference_pp",
            "ci95_low_pp",
            "ci95_high_pp",
            "simultaneous_low_pp",
            "simultaneous_high_pp",
            "p_raw",
            "primary",
        ],
    )
    table["p_holm"] = np.nan
    for mask in (table.panel == "pooled", table.panel != "pooled"):
        family = table[mask & table.primary].p_raw.sort_values()
        values = np.minimum(
            1, np.maximum.accumulate(family * np.arange(len(family), 0, -1))
        )
        table.loc[family.index, "p_holm"] = values
    return table


def tables(report):
    goals = pd.read_csv(report / "goals.csv")
    for panel in PANELS:
        _, test = split(panel)
        sub = goals[goals.panel == panel]
        assert set(sub.seed) == set(test) and len(sub) == len(test) * len(ARMS)
    tab = goals.groupby(["panel", "arm"], sort=False).agg(
        goals=("seed", "size"),
        successes=("success", "sum"),
        success_rate=("success", "mean"),
        mean_steps=("steps", "mean"),
        mean_candidates=("candidates", "mean"),
        mean_planning_seconds=("planning_seconds", "mean"),
    )
    seconds = goals.groupby(["panel", "arm"]).planning_seconds.sum()
    steps = goals.groupby(["panel", "arm"]).steps.sum()
    tab["ms_per_executed_action"] = 1000 * seconds / steps
    tab.to_csv(report / "summary.csv")
    contrasts(goals).to_csv(report / "paired.csv", index=False)
    fail = goals[goals.success == 0].copy()
    fail["near_miss"] = (fail.min_error < 2 * fail.threshold).astype(int)
    fail.groupby(["panel", "arm"]).agg(
        failures=("seed", "size"),
        near_misses=("near_miss", "sum"),
        median_final_error=("final_error", "median"),
        median_best_error=("min_error", "median"),
    ).to_csv(report / "failures.csv")
    wall = goals[goals.panel == "wall"].copy()
    wall["condition"] = np.where(wall.seed % 4 < 2, "near", "far")
    wall.groupby(["condition", "arm"]).success.agg(["size", "sum", "mean"]).to_csv(
        report / "wall_strata.csv"
    )
    runtime = (
        pd.read_csv(report / "goal_wall_clock.csv").groupby("panel").elapsed_seconds
    )
    runtime.agg(["size", "sum", "median", "max"]).to_csv(report / "test_runtime.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "verify", "report", "tables"))
    parser.add_argument(
        "--data", type=Path, default=Path("/private/tmp/icml-stage5-data")
    )
    parser.add_argument("--report", type=Path, default=Path("reports/icml27/stage5"))
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.operation == "freeze":
        freeze(args.data, args.report)
    elif args.operation == "verify":
        verify(args.data, args.panel, args.pilot)
    elif args.operation == "report":
        export_goals(args.data, args.report)
        tables(args.report)
    else:
        tables(args.report)


if __name__ == "__main__":
    main()

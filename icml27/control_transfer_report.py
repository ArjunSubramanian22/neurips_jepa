"""Seal precision control and report the two independently verified experiments."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from icml27 import heldout_layouts as layouts
from icml27 import precision_control as precision
from icml27.stage5_protocol import SEED, digest, write_json


def read(root, panels, split, verify=False):
    for panel in panels:
        folder = root / panel
        expected = list(split(panel))
        if verify:
            audit = json.loads((folder / "replay.json").read_text())
            assert audit["seeds"] == expected and audit["max_abs_error"] == 0
        for seed in expected:
            case = json.loads((folder / f"{seed}.json").read_text())
            assert case["seed"] == seed and case["panel"] == panel
            yield case


def summary(cases, report, arm, reference, replay):
    raw = report / "traces.jsonl.gz"
    with gzip.open(raw, "wt", encoding="utf-8") as dst:
        for case in cases:
            dst.write(json.dumps(case, separators=(",", ":")) + "\n")
    goals = pd.DataFrame(
        [
            (
                c["panel"],
                c.get("layout", -1),
                c["seed"],
                a,
                int(t[-1][1] < c["threshold"]),
                len(t),
                min(x[1] for x in t),
                sum(x[2] for x in t),
            )
            for c in cases
            for a, t in c["runs"].items()
        ],
        columns=[
            "panel",
            "layout",
            "seed",
            "arm",
            "success",
            "steps",
            "best_error",
            "candidates",
        ],
    )
    goals.to_csv(report / "goals.csv", index=False)
    group = goals.groupby(["panel", "arm"]).success.agg(["sum", "size"])
    group.to_csv(report / "summary.csv")
    if any(c.get("layout") is not None for c in cases):
        goals.groupby(["panel", "layout", "arm"]).success.agg(["sum", "size"]).to_csv(
            report / "per_layout.csv"
        )
    rng = np.random.default_rng(SEED)
    effects = []
    for panel, frame in goals.groupby("panel"):
        grid = frame.pivot(index="seed", columns="arm", values="success")
        assert not grid.isna().any().any()
        for candidate in grid.columns:
            for base in reference[panel]:
                if candidate == base:
                    continue
                d = (grid[candidate] - grid[base]).to_numpy()
                plus, minus = int((d == 1).sum()), int((d == -1).sum())
                draws = rng.multinomial(
                    len(d), np.bincount(d + 1, minlength=3) / len(d), size=20000
                )
                low, high = np.quantile(
                    (draws[:, 2] - draws[:, 0]) / len(d), [0.025, 0.975]
                )
                effects.append(
                    [
                        panel,
                        candidate,
                        base,
                        len(d),
                        plus,
                        minus,
                        100 * d.mean(),
                        low * 100,
                        high * 100,
                        binomtest(plus, plus + minus).pvalue if plus + minus else 1,
                        candidate == arm,
                    ]
                )
        audit = json.loads((replay / panel / "replay.json").read_text())
        assert audit["episodes"] == len(frame)
        write_json(report / f"{panel}_replay.json", audit)
    paired = pd.DataFrame(
        effects,
        columns=[
            "panel",
            "arm",
            "baseline",
            "n",
            "wins",
            "losses",
            "difference_pp",
            "ci95_low",
            "ci95_high",
            "p_raw",
            "selected",
        ],
    )
    paired.to_csv(report / "paired.csv", index=False)
    print(group["sum"].unstack().to_string())
    print(paired[paired.selected].round(4).to_string(index=False))


def layout_report():
    root = layouts.OUT / "test"
    cases = list(read(root, layouts.CONFIG, layouts.seeds, True))
    assert len(cases) == 192 and all(set(c["runs"]) == set(layouts.ARMS) for c in cases)
    summary(
        cases,
        layouts.REPORT,
        "anytime",
        {"room": ("reach", "retrieval"), "wall": ("reach", "bc")},
        root,
    )


def freeze():
    path = precision.OUT / "freeze.json"
    if path.exists() or list((precision.OUT / "test").glob("*/*.json")):
        raise FileExistsError("Precision control has already been sealed")
    precision.REPORT.mkdir(parents=True, exist_ok=True)
    development = list(
        read(
            precision.OUT / "dev", precision.PANELS, lambda p: precision.seeds(p, True)
        )
    )
    rows = [
        (c["panel"], c["seed"], a, int(t[-1][1] < c["threshold"]))
        for c in development
        for a, t in c["runs"].items()
    ]
    df = pd.DataFrame(rows, columns=["panel", "seed", "arm", "success"])
    df.to_csv(precision.REPORT / "development.csv", index=False)
    print(df.groupby(["panel", "arm"]).success.sum().unstack().to_string())
    scores = df.groupby("arm").success.sum()
    best = max(precision.METHODS, key=lambda arm: scores[arm])
    fits = {}
    for panel in precision.PANELS:
        artifact = precision.OUT / "fits" / f"{panel}.pt"
        info = json.loads((artifact.parent / f"{panel}.json").read_text())
        assert info["sha256"] == digest(artifact)
        write_json(precision.REPORT / f"{panel}_fit.json", info)
        fits[panel] = info["sha256"]
    lock = {
        "runner": digest(Path(precision.__file__)),
        "protocol": digest(precision.DOC),
        "analysis": digest(Path(__file__)),
        "chosen": best,
        "fits": fits,
        "seeds": {p: list(precision.seeds(p, False)) for p in precision.PANELS},
    }
    write_json(path, lock)
    write_json(precision.REPORT / "freeze.json", lock)
    print("Selected", best)


def precision_report():
    root = precision.OUT / "test"
    lock = json.loads((precision.OUT / "freeze.json").read_text())
    assert lock["analysis"] == digest(Path(__file__))
    cases = list(
        read(root, precision.PANELS, lambda p: precision.seeds(p, False), True)
    )
    assert len(cases) == 256 and all(
        set(c["runs"]) == {*precision.BASE, *precision.METHODS} for c in cases
    )
    summary(
        cases,
        precision.REPORT,
        lock["chosen"],
        {
            "reacher": ("graph", "anytime"),
            "push": ("precision_reach", "anytime", "reach"),
        },
        root,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("layouts", "freeze", "precision"))
    {"layouts": layout_report, "freeze": freeze, "precision": precision_report}[
        p.parse_args().operation
    ]()


if __name__ == "__main__":
    main()

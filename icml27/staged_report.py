"""Regenerate the staged baseline and diagnosis summaries from per-goal outputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from icml27.planning_diagnosis import DIAGNOSIS, TUNING, analyze

OUT = Path("reports/icml27")


def baseline():
    folder = OUT / "stage1"
    summaries = []
    for num in range(50):
        df = pd.read_csv(folder / "official" / f"{num:02}.csv")
        assert (df.trial == num).all()
        np.testing.assert_array_equal(df.step, np.arange(1, len(df) + 1))
        assert df.success.iloc[:-1].eq(0).all()
        assert len(df) == 50 or df.success.iloc[-1] == 1
        assert set(df.candidate_scores.unique()) <= {9000, 18000}
        summaries.append(df.iloc[-1])
    d = pd.DataFrame(summaries)
    assert d.row.is_unique and d.row.is_monotonic_increasing
    d.to_csv(folder / "official_summary.csv", index=False)
    n = int(d.success.sum())
    ci = binomtest(n, len(d)).proportion_ci(method="wilson")
    print(
        "Released setting",
        n,
        len(d),
        ci,
        "candidate sequences",
        int(d.candidate_scores.sum()),
    )
    print(
        "Cost parity",
        d.cost_parity_max.dropna().tolist(),
        "RGB MAE",
        d.start_rgb_mae.mean(),
        d.start_rgb_mae.max(),
    )
    print(
        "Mean initial distance",
        d.initial_distance.mean(),
        "serial equivalent seconds",
        d.seconds.sum(),
    )
    for name, seeds in TUNING.items():
        series = [pd.read_csv(folder / "search" / name / f"{s}.csv") for s in seeds]
        t = pd.concat(series, ignore_index=True)
        assert (
            set(t.seed) == set(seeds) and t.groupby(["seed", "arm"]).size().eq(3).all()
        )
        table = (
            t.groupby(["arm", "horizon"])[["success", "error", "candidates", "seconds"]]
            .mean()
            .reset_index()
        )
        table = table.sort_values(
            ["arm", "success", "error", "horizon"], ascending=[True, False, True, True]
        )
        table.to_csv(folder / "search" / name / "summary.csv", index=False)
        print(name, table.to_string(index=False))


if __name__ == "__main__":
    baseline()
    if all(
        (OUT / "stage3" / name / f"{s}_candidates.csv").exists()
        and (OUT / "stage3" / name / f"{s}_oracle.csv").exists()
        for name, seeds in DIAGNOSIS.items()
        for s in seeds
    ):
        analyze()

"""Paired, per-episode summaries of exploratory random repair controls."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def summarize(df, metric, equal=False):
    suffix = "_equal" if equal else ""
    center, contrast = "center" + suffix, "contrast" + suffix
    rc, rt = "random_center" + suffix, "random_contrast" + suffix
    fixed = df[(df.draw == -1) & df.variant.isin([center, contrast])]
    random = df[(df.draw >= 0) & df.variant.isin([rc, rt])]
    f = fixed.pivot(index="episode", columns="variant", values=metric)
    r = random.pivot(index=["episode", "draw"], columns="variant", values=metric)
    if set(f.columns) != {center, contrast} or set(r.columns) != {rc, rt}:
        raise ValueError("missing variant")
    draws = sorted(r.index.get_level_values("draw").unique())
    expected = pd.MultiIndex.from_product([f.index, draws], names=["episode", "draw"])
    if not draws or set(r.index) != set(expected):
        raise ValueError("incomplete episode/draw grid")
    ok_fixed = np.isfinite(f[[center, contrast]]).all(axis=1)
    ok_random = np.isfinite(r[[rc, rt]]).groupby(level="episode").all().all(axis=1)
    valid = ok_fixed & ok_random.reindex(f.index, fill_value=False)
    fixed_gap = (f[contrast] - f[center])[valid]
    random_gap = (r[rt] - r[rc]).groupby(level="episode").mean().reindex(f.index)[valid]
    excess = fixed_gap - random_gap
    return dict(n_valid=int(valid.sum()), n_total=len(f), draws=len(draws),
                fixed_mean=fixed_gap.mean(), random_mean=random_gap.mean(),
                excess_mean=excess.mean(), excess_median=excess.median())

def validate_pairs(df, equal):
    suffix = "_equal" if equal else ""
    fixed = df[(df.draw == -1) & df.variant.isin(["center" + suffix, "contrast" + suffix])]
    random = df[(df.draw >= 0) & df.variant.isin(["random_center" + suffix, "random_contrast" + suffix])]
    if fixed.empty or random.empty:
        raise ValueError("empty comparison")
    if not fixed.groupby("episode").size().eq(2).all() or not random.groupby(["episode", "draw"]).size().eq(2).all():
        raise ValueError("missing or duplicate paired rows")

def check_baseline(df, old):
    base = df[df.draw == -1]
    old = old.rename(columns={"reset": "variant"})
    merged = base.merge(old, on=["episode", "variant"], suffixes=("_new", "_old"), validate="one_to_one")
    if len(merged) != len(base) or len(merged) != len(old):
        raise ValueError("baseline keys differ")
    largest = 0.0
    for col in ["cos", "ratio", "mag", "mse", "mae", "nve", "target_norm", "pred_norm"]:
        a, b = merged[col + "_new"], merged[col + "_old"]
        if not np.allclose(a, b, rtol=1e-5, atol=2e-6, equal_nan=True):
            raise ValueError("baseline mismatch: " + col)
        largest = max(largest, float(np.nanmax(np.abs(a - b))))
    return largest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--fresh-dir", type=Path)
    args = parser.parse_args()
    results = []
    for path in args.files:
        df = pd.read_csv(path)
        baseline_max = float("nan")
        if args.fresh_dir:
            baseline_max = check_baseline(df, pd.read_csv(args.fresh_dir / (path.stem + "_last.csv")))
        for equal in [False, True]:
            validate_pairs(df, equal)
            for metric in ["cos", "mse"]:
                result = summarize(df, metric, equal)
                result.update(file=path.stem, metric=metric, equal=equal, baseline_max_abs=baseline_max)
                results.append(result)
    print(pd.DataFrame(results).to_csv(index=False), end="")

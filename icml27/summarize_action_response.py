"""Paired exploratory summaries of action-conditioned perturbation responses."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def summarize(d, draws=8, n_episodes=128):
    keys = ["episode", "horizon", "scale"]
    if draws < 1 or d.empty or len(d.episode.unique()) != n_episodes:
        raise ValueError("invalid number of draws or episodes")
    if d.duplicated(keys + ["kind", "draw"]).any():
        raise ValueError("duplicate rows")
    expected = {(e, h, s, k, j) for e in sorted(d.episode.unique()) for h in range(1, 6) for s in (0.5, 1.0, 2.0) for k, j in [("error", -1)] + [("random", i) for i in range(draws)]}
    actual = set(d[keys + ["kind", "draw"]].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError("incomplete or unexpected grid")
    for col in ("u_norm", "response_norm", "ratio"):
        if not np.isfinite(d[col]).all() or (d[col] < 0).any():
            raise ValueError("invalid " + col)
    if (d.u_norm <= 1e-8).any() or not np.allclose(d.ratio, d.response_norm / d.u_norm, rtol=1e-5, atol=1e-7):
        raise ValueError("invalid normalization")
    norm = d.groupby(keys).u_norm.agg(["min", "max"])
    if not np.allclose(norm["min"], norm["max"], rtol=1e-5, atol=1e-7):
        raise ValueError("directions are not norm matched")
    err = d[d.kind == "error"].set_index(keys)["ratio"].rename("error")
    rnd = d[d.kind == "random"].groupby(keys)["ratio"].mean().rename("random")
    paired = pd.concat([err, rnd], axis=1).reset_index()
    paired["gap"] = paired.error - paired.random
    rows = []
    for (h, s), g in paired.groupby(["horizon", "scale"], sort=True):
        rows.append(dict(horizon=h, scale=s, n=len(g), error_mean=g.error.mean(), random_mean=g.random.mean(), gap_mean=g.gap.mean(), gap_median=g.gap.median(), gap_q10=g.gap.quantile(0.1), gap_q90=g.gap.quantile(0.9)))
    return pd.DataFrame(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--draws", type=int, default=8)
    args = p.parse_args()
    results = []
    for path in args.inputs:
        d = pd.read_csv(path)
        if d.checkpoint.nunique() != 1 or d.seed.nunique() != 1:
            raise ValueError("mixed checkpoint or random seed")
        s = summarize(d, args.draws)
        s.insert(0, "file", str(path))
        s.insert(1, "checkpoint", d.checkpoint.iloc[0])
        results.append(s)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(results, ignore_index=True).to_csv(args.output, index=False, mode="x")
    print("wrote", args.output, "rows", sum(map(len, results)))

if __name__ == "__main__":
    main()

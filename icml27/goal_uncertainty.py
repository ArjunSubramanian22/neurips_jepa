"""Episode-bootstrap intervals for exploratory common-start contrasts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from icml27.summarize_goal_choice import summarize

def intervals(d, draws=8, reps=2000, seed=20261223):
    if reps < 100:
        raise ValueError("at least 100 bootstrap replicates required")
    summarize(d, draws)
    t = d[d.kind == "true"].set_index("episode").sort_index()
    e = d[d.kind == "error"].set_index("episode").sort_index()
    r = d[d.kind == "random"].groupby("episode")[["accuracy", "regret"]].mean().sort_index()
    if len(t) < 2:
        raise ValueError("at least two episodes required")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(t), size=(reps, len(t)))
    rows = []
    for metric in ("accuracy", "regret"):
        for label, ref in (("true", t), ("random", r)):
            delta = (e[metric] - ref[metric]).to_numpy()
            boot = delta[idx].mean(axis=1)
            low, high = np.quantile(boot, [0.025, 0.975])
            rows.append(dict(contrast=f"error_minus_{label}_{metric}", n=len(delta), mean=delta.mean(), low=low, high=high))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261223)
    a = p.parse_args()
    result = []
    for path in a.inputs:
        d = pd.read_csv(path)
        s = intervals(d, a.draws, a.reps, a.seed)
        s.insert(0, "file", str(path))
        result.append(s)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(result, ignore_index=True).to_csv(a.output, index=False, mode="x")
    print("wrote", a.output, "rows", sum(map(len, result)))

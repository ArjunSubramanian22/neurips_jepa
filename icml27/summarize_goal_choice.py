"""Per-episode paired summaries; random draws are not independent units."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def summarize(d, draws=8):
    keys = ["episode", "kind", "draw"]
    if draws < 1 or d.empty or d.duplicated(keys).any():
        raise ValueError("invalid or duplicate data")
    ids = sorted(d.episode.unique())
    expected = {(e, k, j) for e in ids for k, j in [("true", -1), ("error", -1)] + [("random", i) for i in range(draws)]}
    if set(d[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("incomplete grid")
    cols = ["accuracy", "regret", "physical_gap", "pixel_gap", "response_norm", "u_norm", "margin0", "margin1"]
    if not np.isfinite(d[cols].to_numpy()).all() or not d.accuracy.between(0, 1).all() or (d.physical_gap < 0).any() or (d.pixel_gap < 0).any():
        raise ValueError("invalid measurements")
    if not np.allclose(d.regret, d.physical_gap * (1 - d.accuracy), rtol=1e-6, atol=1e-9):
        raise ValueError("inconsistent regret")
    bounds = d.groupby("episode")[["physical_gap", "pixel_gap"]].agg(["min", "max"])
    for c in ("physical_gap", "pixel_gap"):
        if not np.allclose(bounds[(c, "min")], bounds[(c, "max")]):
            raise ValueError("inconsistent pair metadata")
    norms = d[d.kind != "true"].groupby("episode").u_norm.agg(["min", "max"])
    if not np.allclose(norms["min"], norms["max"], rtol=1e-5, atol=1e-7):
        raise ValueError("random directions not norm matched")
    true = d[d.kind == "true"].set_index("episode")
    err = d[d.kind == "error"].set_index("episode")
    rnd = d[d.kind == "random"].groupby("episode")[["accuracy", "regret", "response_norm"]].mean()
    rows = []
    for name, mask in [("all", np.ones(len(ids), dtype=bool)), ("visible_nonzero", (true.pixel_gap > 0) & (true.physical_gap > 1e-8))]:
        t, e, r = true.loc[mask], err.loc[mask], rnd.loc[mask]
        row = {"subset": name, "n": len(t)}
        for metric in ("accuracy", "regret"):
            row["true_" + metric] = t[metric].mean()
            row["error_" + metric] = e[metric].mean()
            row["random_" + metric] = r[metric].mean()
            row["error_minus_true_" + metric] = (e[metric] - t[metric]).mean()
            row["error_minus_random_" + metric] = (e[metric] - r[metric]).mean()
        row["error_response"] = e.response_norm.mean()
        row["random_response"] = r.response_norm.mean()
        rows.append(row)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--draws", type=int, default=8)
    args = p.parse_args()
    result = []
    for path in args.inputs:
        d = pd.read_csv(path)
        if any(d[c].nunique() != 1 for c in ("cache", "checkpoint", "dump_seed", "random_seed")):
            raise ValueError("mixed provenance")
        s = summarize(d, args.draws)
        s.insert(0, "file", str(path))
        result.append(s)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(result, ignore_index=True).to_csv(args.output, index=False, mode="x")
    print("wrote", args.output, "rows", sum(map(len, result)))

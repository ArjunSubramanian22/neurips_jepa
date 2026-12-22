"""Exploratory fixed time-weighted force/goal-centroid assignment baseline."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from icml27.force_match import force_score, credit
from icml27.match_audit import episode_table, summarize

def weighted_score(frames, suffix):
    a = np.asarray(suffix, dtype=np.float64).copy()
    if a.ndim != 4 or a.shape[1:] != (2, 5, 4):
        raise ValueError("invalid suffix shape")
    a[..., 2:4] *= np.arange(5, 0, -1)[None, None, :, None] / 3.0
    return force_score(frames, a)

def bind(cache, table, draws=8):
    episode_table(table, draws)
    with np.load(cache, allow_pickle=False) as z:
        ids = z["episode"].copy()
        gaps = z["physical_gap"].copy()
        scores = weighted_score(z["frames"], z["suffix"])
    if len(set(ids)) != len(ids) or not np.isfinite(gaps).all():
        raise ValueError("invalid cache ids or gaps")
    if set(ids) != set(table.episode):
        raise ValueError("episode mismatch")
    scoremap = dict(zip(ids, scores))
    gapmap = dict(zip(ids, gaps))
    out = table.copy()
    mask = out.kind.eq("force_centroid")
    eps = out.loc[mask, "episode"]
    if not np.allclose(out.loc[mask, "physical_gap"], eps.map(gapmap), rtol=1e-6, atol=1e-9):
        raise ValueError("physical gap mismatch")
    out.loc[mask, "match_score"] = eps.map(scoremap)
    out.loc[mask, "match_credit"] = credit(out.loc[mask, "match_score"])
    out.loc[mask, "match_regret"] = out.loc[mask, "physical_gap"] * (1 - out.loc[mask, "match_credit"])
    episode_table(out, draws)
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--matches", required=True, nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--reps", type=int, default=2000)
    a = p.parse_args()
    parts = []
    for path in a.matches:
        d = bind(a.cache, pd.read_csv(path), a.draws)
        s = summarize(d, a.draws, a.reps)
        s = s[s.comparison == "error-minus-force_centroid"].copy()
        s["comparison"] = "error-minus-timeweighted"
        baseline = d[d.kind == "force_centroid"]
        s["baseline_mean_credit"] = baseline.match_credit.mean()
        s["baseline_tie_rate"] = (baseline.match_credit == 0.5).mean()
        s["cache"] = str(a.cache)
        s["source"] = str(path)
        parts.append(s)
    result = pd.concat(parts, ignore_index=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        result.to_csv(f, index=False)
    print("wrote", a.output, "rows", len(result), flush=True)

if __name__ == "__main__":
    main()

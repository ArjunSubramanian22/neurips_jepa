"""Transductive force-versus-image-centroid matching baseline."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from icml27.summarize_goal_choice import summarize

def credit(score, tol=1e-8):
    score = np.asarray(score, dtype=float)
    if not np.isfinite(score).all() or tol < 0:
        raise ValueError("invalid score or tolerance")
    return np.where(score > tol, 1.0, np.where(score < -tol, 0.0, 0.5))

def force_score(frames, suffix):
    x = np.asarray(frames)
    a = np.asarray(suffix, dtype=float)
    if x.ndim != 5 or x.shape[1:3] != (4, 3) or a.shape != (len(x), 2, 5, 4):
        raise ValueError("invalid cache shapes")
    if not np.isfinite(x).all() or not np.isfinite(a).all():
        raise ValueError("nonfinite cache")
    w = x[:, 2:4, 0].astype(float)
    h, width = w.shape[-2:]
    mass = w.sum(axis=(-2, -1))
    if h < 2 or width < 2 or np.any(mass <= 0):
        raise ValueError("empty density image")
    cx = (w.sum(axis=-2) * np.linspace(0, 1, width)).sum(axis=-1) / mass
    cy = (w.sum(axis=-1) * np.linspace(0, 1, h)).sum(axis=-1) / mass
    goal_delta = np.stack((cx[:, 0] - cx[:, 1], cy[:, 0] - cy[:, 1]), axis=-1)
    force = a[..., 2:4].sum(axis=2)
    return ((force[:, 0] - force[:, 1]) * goal_delta).sum(axis=-1)

def evaluate(cache, scores, output, draws=8):
    with np.load(cache, allow_pickle=False) as d:
        ids, gaps = d["episode"].copy(), d["physical_gap"].copy()
        s = force_score(d["frames"], d["suffix"])
    model = pd.read_csv(scores)
    summarize(model, draws)
    if model.cache.nunique() != 1 or model.cache.iloc[0] != str(cache):
        raise ValueError("cache provenance mismatch")
    if set(model.episode) != set(ids) or len(set(ids)) != len(ids):
        raise ValueError("episode mismatch")
    baseline = pd.DataFrame(dict(episode=ids, kind="force_centroid", draw=-1, match_score=s, match_credit=credit(s), physical_gap=gaps))
    result = model[["episode", "kind", "draw", "physical_gap"]].copy()
    result["match_score"] = model.margin0 + model.margin1
    result["match_credit"] = credit(result.match_score)
    result = pd.concat([baseline, result], ignore_index=True)
    result["match_regret"] = result.physical_gap * (1 - result.match_credit)
    result.to_csv(output, index=False, mode="x")
    print("wrote", output, "episodes", len(ids), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--draws", type=int, default=8)
    a = p.parse_args()
    evaluate(a.cache, a.scores, a.output, a.draws)

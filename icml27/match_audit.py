"""Paired episode-level audit of transductive goal assignment; exploratory."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

KINDS = ('error', 'true', 'random', 'force_centroid')

def episode_table(d, draws=8):
    needed = {'episode','kind','draw','match_score','match_credit','physical_gap','match_regret'}
    if not needed.issubset(d.columns) or d.empty or d.duplicated(['episode','kind','draw']).any():
        raise ValueError('missing columns, empty data or duplicate key')
    if set(d.kind) != set(KINDS) or not np.isfinite(d[['match_score','match_credit','physical_gap','match_regret']].to_numpy()).all():
        raise ValueError('invalid kinds or nonfinite data')
    if not d.match_credit.isin([0., .5, 1.]).all() or (d.physical_gap < 0).any():
        raise ValueError('invalid credit or physical gap')
    if not np.allclose(d.match_regret, d.physical_gap * (1 - d.match_credit), rtol=1e-6, atol=1e-9):
        raise ValueError('inconsistent regret')
    ids = sorted(d.episode.unique())
    expected = {(e,k,j) for e in ids for k in KINDS for j in (range(draws) if k == 'random' else [-1])}
    if set(map(tuple, d[['episode','kind','draw']].to_numpy())) != expected:
        raise ValueError('incomplete episode/kind/draw grid')
    if (d.groupby('episode').physical_gap.nunique() != 1).any():
        raise ValueError('episode physical gap mismatch')
    return d.groupby(['episode','kind'], as_index=False)[['match_credit','match_regret']].mean().pivot(index='episode', columns='kind')

def summarize(d, draws=8, reps=2000, seed=20261223):
    t = episode_table(d, draws)
    if reps < 1: raise ValueError('reps must be positive')
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(t), (reps, len(t)))
    rows = []
    for metric in ('match_credit','match_regret'):
        for comparator in ('true','random','force_centroid'):
            a = t[metric]['error'].to_numpy() - t[metric][comparator].to_numpy()
            boot = a[ix].mean(axis=1)
            lo, hi = np.quantile(boot, [.025,.975])
            rows.append(dict(metric=metric, comparison='error-minus-'+comparator, n=len(a), mean=a.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('inputs', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--draws', type=int, default=8)
    p.add_argument('--reps', type=int, default=2000)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    frames = []
    for path in a.inputs:
        s = summarize(pd.read_csv(path), a.draws, a.reps)
        s.insert(0, 'source', str(path)); frames.append(s)
    result = pd.concat(frames, ignore_index=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f: result.to_csv(f, index=False)
    print('wrote', a.output, 'rows', len(result), flush=True)

if __name__ == '__main__': main()

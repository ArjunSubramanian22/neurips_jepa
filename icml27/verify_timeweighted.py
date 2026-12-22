"""Independent point-estimate check for time-weighted baseline summaries."""
import sys
import numpy as np
import pandas as pd

checked = 0
maximum = 0.0
for name in sys.argv[1:]:
    summary = pd.read_csv(name)
    assert len(summary) == 20 and summary.cache.nunique() == 1
    with np.load(summary.cache.iloc[0], allow_pickle=False) as z:
        ids = z["episode"].copy()
        gap = z["physical_gap"].astype(float)
        image = z["frames"][:, 2:4, 0].astype(float)
        actions = z["suffix"].astype(float)
    h, w = image.shape[-2:]
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    mass = image.sum(axis=(-2, -1))
    assert np.all(mass > 0) and len(set(ids)) == len(ids)
    cx = (image * xx).sum(axis=(-2, -1)) / mass
    cy = (image * yy).sum(axis=(-2, -1)) / mass
    delta = np.stack((cx[:, 0]-cx[:, 1], cy[:, 0]-cy[:, 1]), axis=1)
    force_delta = ((actions[:, 0, :, 2:4]-actions[:, 1, :, 2:4]) * (np.arange(5, 0, -1)/3)[None, :, None]).sum(axis=1)
    score = (delta * force_delta).sum(axis=1)
    base = pd.Series(np.where(score > 1e-8, 1., np.where(score < -1e-8, 0., .5)), index=ids)
    gaps = pd.Series(gap, index=ids)
    for source, rows in summary.groupby("source"):
        raw = pd.read_csv(source)
        error = raw[raw.kind == "error"].set_index("episode")
        assert error.index.is_unique and set(error.index) == set(ids) and len(rows) == 2
        b = base.loc[error.index]
        g = gaps.loc[error.index]
        expected = {"match_credit": (error.match_credit-b).mean(), "match_regret": (error.match_regret-g*(1-b)).mean()}
        for row in rows.itertuples():
            diff = abs(row.mean - expected[row.metric])
            maximum = max(maximum, diff)
            assert diff < 1e-12
            assert abs(row.baseline_mean_credit-base.mean()) < 1e-12
            assert abs(row.baseline_tie_rate-(base == .5).mean()) < 1e-12
            checked += 1
print("verified", checked, "point estimates; max difference", maximum)

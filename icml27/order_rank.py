"""Exploratory signed rank stability across six fixed coalition paths.
Order is an accounting convention, not the temporal order of repairs.
"""
import argparse
import itertools
import numpy as np
import pandas as pd
from icml27.order_sensitivity import analyze, NAMES, ORDERS
def rank_summary(totals, tol=1e-8, rtol=0):
    if tol < 0 or rtol < 0 or not np.isfinite([tol, rtol]).all() or totals.empty:
        raise ValueError("invalid tolerance or empty totals")
    # Scale by the L1 norm of the order-averaged signed budget per trajectory.
    scale = sum(np.abs(totals[[f"{name}_{i}" for i in range(len(ORDERS))]].to_numpy().mean(axis=1))
                for name in NAMES.values())
    threshold = (tol + rtol * scale)[:, None]
    rows = []
    for a, b in itertools.combinations(NAMES.values(), 2):
        av = totals[[f"{a}_{i}" for i in range(len(ORDERS))]].to_numpy()
        bv = totals[[f"{b}_{i}" for i in range(len(ORDERS))]].to_numpy()
        d = av - bv
        if not np.isfinite(d).all():
            raise ValueError("nonfinite allocation")
        positive = (d > threshold).all(axis=1)
        negative = (d < -threshold).all(axis=1)
        reversal = (d.min(axis=1) < -threshold[:, 0]) & (d.max(axis=1) > threshold[:, 0])
        unresolved = ~(positive | negative | reversal)
        rows.append(dict(pair=f"{a}-{b}", n=len(d), mean_diff=d.mean(),
                         a_always_above=positive.mean(), b_always_above=negative.mean(),
                         reversal=reversal.mean(), ties_or_boundary=unresolved.mean()))
    return pd.DataFrame(rows)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--rtol", type=float, default=0)
    args = parser.parse_args()
    for path in args.files:
        print(path, rank_summary(analyze(pd.read_csv(path), path), args.tol, args.rtol).to_string(index=False), sep="\n")

"""Cross-check fixed-order means against the existing Shapley implementation."""
import argparse
import numpy as np
import pandas as pd
from icml27.account import shapley
from icml27.order_sensitivity import analyze, NAMES, ORDERS

def check(path):
    d = pd.read_csv(path)
    if "pair" not in d:
        d["pair"] = 0
    keys = ["state", "pair"]
    valid = d.groupby(keys).valid.transform("all")
    end = d.loc[valid & d.h.eq(d.h.max())]
    ref = shapley(end).groupby(keys)[list(NAMES.values())].sum()
    totals = analyze(d, str(path))
    if not totals.index.equals(ref.index):
        raise AssertionError("trajectory indices differ")
    worst = 0.0
    for name in NAMES.values():
        observed = totals[[f"{name}_{i}" for i in range(len(ORDERS))]].mean(axis=1)
        np.testing.assert_allclose(observed, ref[name], rtol=1e-6, atol=1e-7)
        worst = max(worst, np.max(np.abs(observed - ref[name])))
    print(f"{path}: {len(totals)} keys; max absolute difference {worst:.3g}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    for path in parser.parse_args().files:
        check(path)

"""Fixed-order sensitivity of signed true-prefix budgets (exploratory).
Reads cached coalition tables only; writes no training outputs.
"""
import argparse
import itertools
import sys
import numpy as np
import pandas as pd

NAMES = {1: "center", 2: "length", 4: "angle"}
ORDERS = tuple(itertools.permutations(NAMES))

def analyze(frame, source):
    df = frame.copy()
    required = {"state", "step", "h", "valid"} | {f"e{i}" for i in range(8)}
    if not required.issubset(df.columns) or df.empty:
        raise ValueError("missing columns or empty input")
    if "pair" not in df:
        df["pair"] = 0
    keys = ["state", "pair"]
    if not df["valid"].isin([True, False]).all():
        raise ValueError("valid must be boolean")
    if df[keys].isna().any().any():
        raise ValueError("missing trajectory key")
    coords = df[["step", "h"]].to_numpy(dtype=float)
    if not np.isfinite(coords).all() or (coords != np.floor(coords)).any():
        raise ValueError("non-integral or non-finite time index")
    horizon = int(df["h"].max())
    if horizon < 1 or not ((df["step"] >= 1) & (df["step"] <= df["h"]) & (df["h"] <= horizon)).all():
        raise ValueError("time indices outside triangular table")
    sizes = df.groupby(keys).size()
    if df.duplicated(keys + ["step", "h"]).any() or not sizes.eq(horizon * (horizon + 1) // 2).all():
        raise ValueError("incomplete or duplicate triangular table")
    keep = df.groupby(keys)["valid"].transform("all")
    end = df.loc[keep & (df["h"] == horizon)].copy().sort_values(keys + ["step"])
    if end.empty or not np.isfinite(end[[f"e{i}" for i in range(8)]].to_numpy()).all():
        raise ValueError("no complete finite trajectories")
    if not end.groupby(keys).size().eq(horizon).all():
        raise ValueError("missing end-horizon rows")
    next_open = end.groupby(keys)["e7"].shift(-1).fillna(0)
    closure = ((end["e0"] - next_open).abs() / (1 + next_open.abs())).max()
    if closure >= 0.002:
        raise ValueError(f"prefix closure failed: {closure}")
    columns = []
    for order_id, order in enumerate(ORDERS):
        mask = 0
        for bit in order:
            col = f"{NAMES[bit]}_{order_id}"
            end[col] = end[f"e{mask | bit}"] - end[f"e{mask}"]
            columns.append(col)
            mask |= bit
    totals = end.groupby(keys)[columns + ["e0", "e7"]].sum()
    net = totals["e7"] - totals["e0"]
    for i in range(len(ORDERS)):
        path = sum(totals[f"{name}_{i}"] for name in NAMES.values())
        if not np.allclose(path, net, rtol=1e-6, atol=1e-7):
            raise AssertionError("coalition path does not telescope")
    return totals
def summarize(totals):
    rows = []
    for name in NAMES.values():
        v = totals[[f"{name}_{i}" for i in range(len(ORDERS))]].to_numpy()
        rows.append({"component": name, "n": len(v), "mean": v.mean(), "range": np.ptp(v, axis=1).mean(), "sign_flip": ((v.min(axis=1) < 0) & (v.max(axis=1) > 0)).mean()})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    for path in parser.parse_args().files:
        print(path, summarize(analyze(pd.read_csv(path), path)).to_string(index=False), sep="\n")
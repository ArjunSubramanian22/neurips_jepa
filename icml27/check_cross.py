"""Check fitted heads, stored paired effects and untouched reset panels."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path("reports/icml27/cross")
heads = [p for p in root.glob("head_*.pt") if "_target_" not in p.name]
assert len(heads) == 30
for f in heads:
    ck = torch.load(f, map_location="cpu", weights_only=True)
    assert len(ck["history"]) == 30 and np.isfinite(ck["history"]).all()
    assert all(torch.isfinite(v).all() for v in ck["model"].values())
print("30 finite refits, 900 epochs")
p = pd.concat([pd.read_csv(f) for f in root.glob("particle_*_test.csv")])
assert len(p) == 128 * 18 and p.valid.all()
p = p[p["head"] != "original"]
assert (p[p["head"] == "vicreg"].harm > 0).all()
s = p.groupby(["encoder", "head", "seed"]).harm.mean().unstack("head")
delta = (s.vicreg - s.mse).groupby("seed").mean()
table = pd.read_csv(root / "factorial.csv").set_index("term")
np.testing.assert_allclose(delta, table.loc["predictor", ["s42", "s43", "s44"]])
print("Matched predictor effect", delta.to_dict())
for env in ["push", "pend_clean"]:
    df = pd.read_csv(root / f"external_{env}_test.csv")
    assert set(df.state) == set(range(89000, 89256)) and len(df) == 2560
    print(env, "eligible", df.valid.sum())
d = pd.read_csv(root / "decisions.csv")
assert set(d.state) == set(range(76000, 76064))
assert (
    len(d) == 238 * 5 * 4
    and not d.duplicated(["family", "condition", "state", "task", "seed"]).any()
)
for _, q in d.groupby(["family", "condition"]):
    np.testing.assert_allclose(q.gate, np.where(q.score < 0, q.always, q.base))
    assert np.isfinite(q.select_dtypes("number")).all().all()
print("Physical decisions verified", len(d))

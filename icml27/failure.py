"""Descriptive detection on the existing scoring subset, cutoff fit on development only."""

import pandas as pd
from sklearn.metrics import roc_auc_score

from icml27.visual import OUT

for env in ("push", "pend_clean"):
    d = pd.concat(
        [pd.read_csv(p) for p in OUT.glob(env + "_evaluation_*.csv.gz")]
    ).query("protocol=='open'")
    results = []
    for h, g in d.groupby("h"):
        dev = g.query("state<30256")
        test = g.query("state>=30256").dropna(subset=["cos", "nve", "ratio"]).copy()
        # Failure = upper quartile physical regret, use strict > in case of ties.
        cut = dev.physical.quantile(0.75)
        y = test.physical > cut
        for metric in (
            "rgb_mse",
            "mae",
            "mse",
            "nve",
            "mag",
            "jac",
            "recon",
            "retrieval",
            "cos",
            "rgb_cos",
        ):
            risk = test[metric] * (
                -1 if metric in ("retrieval", "cos", "rgb_cos") else 1
            )
            results.append(
                dict(
                    env=env,
                    h=h,
                    metric=metric,
                    cut=cut,
                    n=len(test),
                    failures=int(y.sum()),
                    auc=roc_auc_score(y, risk) if y.nunique() == 2 else None,
                )
            )
    pd.DataFrame(results).to_csv(OUT / f"{env}_failure.csv", index=False)
    print(
        pd.DataFrame(results).pivot(index="metric", columns="h", values="auc").round(3)
    )

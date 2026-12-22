"""Replay the generic metric API on cached particle predictions only."""

import numpy as np
import pandas as pd

from icml27.reliability import DEST, panel
from icml27.selective import audit, estimate


def bank(data, family, label):
    with np.load(DEST / f"{family}_{label}.npz") as f:
        scores = f["scores"][:, 0]
    return {
        "scores": scores,
        "costs": np.stack([r[5] for r in data]),
        "resets": np.array([r[0] for r in data]),
        "scale": np.array([r[6] for r in data]),
    }


def verify():
    calibration = panel(73000)
    evaluation = panel(75000)
    rows = pd.read_csv(DEST / "outcomes.csv")
    for family in ("jepa", "mse"):
        for label in ("clean", "masked"):
            a, b = (
                bank(calibration, family, "calibration"),
                bank(evaluation, family, label),
            )
            _, _, d = audit(a, b)
            orig = rows[(rows.family == family) & (rows.condition == label)]
            for key in [
                "choice",
                "consensus",
                "regret",
                "disagreement",
                "gap",
                "keep_disagreement",
                "keep_gap",
                "fallback_disagreement",
                "fallback_gap",
            ]:
                np.testing.assert_allclose(orig[key], d[key], atol=1e-13, rtol=1e-13)
            print(family, label, "verified", len(d))
    raw = pd.read_csv(DEST / "transfer_outcomes.csv")
    orig = pd.read_csv(DEST / "transfer_estimates.csv")
    for subset, g in [("all", raw), ("vary", raw[raw.vary])]:
        ref = orig[orig.subset == subset].drop(columns="subset").reset_index(drop=True)
        pd.testing.assert_frame_equal(estimate(g), ref, atol=1e-12, rtol=1e-12)
        print("Transfer", subset, "verified", len(g))


if __name__ == "__main__":
    verify()

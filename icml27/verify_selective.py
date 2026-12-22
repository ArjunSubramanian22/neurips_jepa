"""Replay the generic metric API on cached particle predictions only."""

from pathlib import Path

import numpy as np
import pandas as pd

from icml27.selective import audit, estimate, frozen

DEST = Path("reports/icml27/reliability")


def bank(family, label):
    split = "calibration" if label == "calibration" else "evaluation"
    with np.load(DEST / f"{family}_{label}.npz", allow_pickle=False) as f:
        scores = f["scores"][:, 0]
    with np.load(DEST / f"{split}_labels.npz", allow_pickle=False) as f:
        return {
            "scores": scores,
            "costs": f["costs"],
            "resets": f["resets"],
            "scale": f["scale"],
        }


def verify():
    rows = pd.read_csv(DEST / "outcomes.csv")
    for family in ("jepa", "mse"):
        for label in ("clean", "masked"):
            a, b = (
                bank(family, "calibration"),
                bank(family, label),
            )
            cal, _, d = audit(a, b)
            cal["seed"] += 42
            pd.testing.assert_frame_equal(
                cal,
                pd.read_csv(DEST / f"{family}_thresholds.csv"),
                atol=1e-12,
                rtol=1e-12,
            )
            np.testing.assert_array_equal(d.state, np.tile(b["resets"], 5))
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
    pd.testing.assert_frame_equal(
        estimate(rows), pd.read_csv(DEST / "estimates.csv"), atol=1e-12, rtol=1e-12
    )
    raw = pd.read_csv(DEST / "transfer_outcomes.csv", float_precision="round_trip")
    for (family, condition), g in raw.groupby(["family", "condition"]):
        cal = pd.read_csv(
            DEST / f"{family}_thresholds.csv", float_precision="round_trip"
        )
        replay = g.drop(
            columns=[
                "keep_gap",
                "keep_disagreement",
                "fallback_gap",
                "fallback_disagreement",
            ]
        ).copy()
        frozen(replay, cal)
        for key in [
            "keep_gap",
            "keep_disagreement",
            "fallback_gap",
            "fallback_disagreement",
        ]:
            np.testing.assert_allclose(g[key], replay[key], atol=1e-12)
        print(family, condition, "frozen decisions verified", len(g))
    orig = pd.read_csv(DEST / "transfer_estimates.csv")
    for subset, g in [("all", raw), ("vary", raw[raw.vary])]:
        ref = orig[orig.subset == subset].drop(columns="subset").reset_index(drop=True)
        pd.testing.assert_frame_equal(estimate(g), ref, atol=1e-12, rtol=1e-12)
        print("Transfer", subset, "verified", len(g))


if __name__ == "__main__":
    verify()

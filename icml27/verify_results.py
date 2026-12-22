"""Offline numerical replay from Git files. Never opens checkpoints or runs training."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from icml27.verify_selective import verify

ROOT = Path("reports/icml27")


def integrity():
    manifest = json.loads((ROOT / "final_manifest.json").read_text())
    checked = 0
    for name, expected in manifest["sha256"].items():
        path = Path(name)
        if path.parts[0] == "outputs":
            continue
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Digest mismatch in {path}")
        checked += 1
    print("Versioned files verified", checked)


def crossed(values):
    rng = np.random.default_rng(202712)
    a = np.asarray(values)
    n, k = a.shape
    w = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
    s = rng.multinomial(k, np.full(k, 1 / k), size=5000) / k
    return np.array([a.mean(), *np.quantile(((w @ a) * s).sum(1), [0.025, 0.975])])


def training():
    folder = ROOT / "learning"
    d = pd.read_csv(folder / "history.csv")
    assert (
        len(d) == 3000
        and d.name.nunique() == 15
        and not d.duplicated(["name", "epoch"]).any()
    )
    assert np.isfinite(d.train).all() and d.validation.isna().sum() == 123
    ck = pd.read_csv(folder / "cpu_validation.csv")
    idx = ["loss", "seed", "epoch"]
    assert len(ck) == 90 and ck.n.eq(2700).all() and np.isfinite(ck.cpu_loss).all()
    assert ck.mps_loss.isna().sum() == 3
    data = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("snap_*.csv"))])
    assert len(data) == 5760 and data.groupby(idx).episode.nunique().eq(64).all()
    np.testing.assert_allclose(
        data.repair_nve - data.local_nve, data.repair_harm, atol=1e-12
    )
    merged = data.merge(ck, on=[*idx, "sha256"], validate="many_to_one")
    assert len(merged) == len(data)
    medians = (
        pd.read_csv(folder / "matched_trajectories.csv").set_index(idx).sort_index()
    )
    keys = [
        "repair_harm",
        "h10_cos",
        "h10_ratio",
        "h1_cos",
        "h1_ratio",
        "decline",
        "h10_nve",
    ]
    pd.testing.assert_frame_equal(medians[keys], data.groupby(idx)[keys].median())
    q = data.pivot(
        index=["epoch", "episode", "seed"], columns="loss", values="repair_harm"
    )
    expected = (
        pd.read_csv(folder / "paired_effects.csv")
        .query("metric=='repair_harm' and not change_since_8")
        .set_index(["epoch", "contrast"])
    )
    a, b, c, j = q.vicreg_inv, q.vicreg_no_cov, q.vicreg_no_var, q.vicreg
    contrasts = {
        "variance": (b - a + j - c) / 2,
        "covariance": (c - a + j - b) / 2,
        "interaction": j - c - b + a,
        "weight": a - q.mse,
        "joint_vs_mse": j - q.mse,
    }
    for name, v in contrasts.items():
        for epoch in [8, 25, 50, 100, 150, 200]:
            arr = v.loc[epoch].unstack()
            ref = expected.loc[(epoch, name)]
            effect = crossed(arr)
            np.testing.assert_allclose(
                effect, ref[["mean", "lo", "hi"]].to_numpy(float), atol=1e-11
            )
            np.testing.assert_allclose(
                arr.mean(), ref[["s42", "s43", "s44"]].to_numpy(float), atol=1e-11
            )
            if epoch == 200:
                print(name, "mean and interval", effect.round(6))
    print("Verified all 90 trajectory summaries and 30 paired repair contrasts")


def physical():
    table = pd.read_csv(ROOT / "endpoint_mechanism.csv").set_index(["family", "metric"])
    for family in ["jepa", "mse"]:
        raw = pd.concat(
            [
                pd.read_csv(ROOT / f"sign/control_{family}_{s}.csv.gz").assign(seed=s)
                for s in range(42, 47)
            ]
        )
        q = raw.query("policy=='local' and reference=='online'").pivot(
            index=["state", "seed"], columns="mode", values="response_error"
        )
        diff = (q.center - q.base).unstack()
        assert diff.shape == (128, 5)
        effect = crossed(diff)
        np.testing.assert_allclose(
            effect, table.loc[(family, "harm"), ["mean", "low", "high"]], atol=1e-12
        )
        print(family, "repair change", effect.round(6))
    tests = pd.read_csv(ROOT / "planning_test.csv")
    d = tests[tests.goal_status == "ready"].copy()
    assert (
        d.seed.nunique() == 20
        and not d.duplicated(["controller", "seed", "task", "training_seed"]).any()
    )
    for controller, expected in {
        "remaining": (77, 77),
        "fixed": (5, 77),
        "mse": (299, 385),
        "jepa": (218, 385),
    }.items():
        g = d[d.controller == controller]
        actual = (int((g.status == "success").sum()), len(g))
        assert actual == expected
        print(controller, "planning", *actual)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable integrity checks")
    integrity()
    training()
    physical()
    verify()
    print("Offline replay passed")

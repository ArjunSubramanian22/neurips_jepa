"""Secondary matched comparisons from portable outputs only. Run after released_results."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("reports/icml27/released")


def contrast(model, arm, ref, metric, a, b):
    # One scalar per reset per condition. Never resample goals separately.
    assert a.index.equals(b.index) and a.index.is_unique
    v = (a - b).to_numpy()
    assert np.isfinite(v).all()
    rng = np.random.default_rng(202712)
    boot = v[rng.integers(len(v), size=(5000, len(v)))].mean(1)
    return {
        "model": model,
        "arm": arm,
        "ref": ref,
        "metric": metric,
        "resets": len(v),
        "mean": a.mean(),
        "baseline": b.mean(),
        "delta": v.mean(),
        "lo": np.quantile(boot, 0.025),
        "hi": np.quantile(boot, 0.975),
        "sd_delta": v.std(ddof=1),
        "improved": int((v < 0).sum()),
        "worse": int((v > 0).sum()),
    }


def run():
    frame = pd.read_csv(OUT / "choices.csv.gz")
    trans = pd.read_csv(OUT / "transfer.csv")
    with np.load(OUT / "physical.npz") as p:
        states, seeds = p["states"].astype(float), p["seeds"]
    np.testing.assert_array_equal(seeds, np.arange(95248, 95344))
    d = frame.query("policy == 'mpc' and arm != 'random'").copy()
    assert not d.duplicated(["model", "arm", "seed", "goal"]).any()
    assert d.groupby(["model", "arm", "seed"]).size().eq(8).all()
    idx = d.seed.to_numpy() - seeds[0]
    diff = states[idx, d.leaf.to_numpy()] - states[idx, d.goal.to_numpy()]
    d["pixel_error"] = np.linalg.norm(diff[:, 2:4], axis=1)
    np.testing.assert_allclose(d.pixel_error, 512 * d.error, atol=1e-8)
    d["angle_deg"] = np.abs(np.rad2deg((diff[:, 4] + np.pi) % (2 * np.pi) - np.pi))
    d["miss"] = (d.pixel_error >= 10).astype(float)
    np.testing.assert_array_equal(d.miss, 1 - d.success)
    rows, changes = [], []
    for model in ["jepa", "dino"]:
        m = d[d.model == model]

        def select(arm, m=m):
            return m[m.arm == arm].set_index(["seed", "goal"]).sort_index()

        for arm, ref in [
            ("unit", "mse"),
            ("mse", "released"),
            ("unit", "released"),
            ("tuned_unit", "tuned_mse"),
            ("tuned_mse", "released"),
            ("tuned_unit", "released"),
        ]:
            a = select(arm)
            b = select(ref).loc[a.index]
            assert len(a) == (32 if arm.startswith("tuned") else 96) * 8
            for col in ["pixel_error", "angle_deg", "miss"]:
                rows.append(
                    contrast(
                        model,
                        arm,
                        ref,
                        col,
                        a[col].groupby(level=0).mean(),
                        b[col].groupby(level=0).mean(),
                    )
                )
            changes.append(
                {
                    "model": model,
                    "arm": arm,
                    "ref": ref,
                    "goals": len(a),
                    "first_changed": int((a.leaf // 4 != b.leaf // 4).sum()),
                    "sequence_changed": int((a.leaf != b.leaf).sum()),
                    "closer": int((a.error < b.error).sum()),
                    "farther": int((a.error > b.error).sum()),
                }
            )
        for col in ["mse1", "response1", "mse2", "response2"]:
            pair = trans[trans.model == model].pivot(
                index="seed", columns="arm", values=col
            )
            np.testing.assert_array_equal(pair.index, seeds[-32:])
            rows.append(
                contrast(model, "tuned_unit", "tuned_mse", col, pair.unit, pair.mse)
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "paired_secondary.csv", index=False)
    pd.DataFrame(changes).to_csv(OUT / "decisions.csv", index=False)
    print(summary.round(6).to_string(index=False))
    print(pd.DataFrame(changes).to_string(index=False))


if __name__ == "__main__":
    run()

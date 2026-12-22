"""Conditional paired comparisons on frozen RGB rollouts and historical rows."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from icml27.visual import MODES, OUT, SEEDS


def crossed(values):
    # balanced state x seed, any other repeats already integrated out
    a = np.asarray(values)
    assert np.isfinite(a).all()
    rng = np.random.default_rng(2027)
    x, y = a.shape
    i = rng.integers(x, size=(2000, x))
    j = rng.integers(y, size=(2000, y))
    boot = a[i[:, :, None], j[:, None, :]].mean((1, 2))
    return [a.mean(), *np.quantile(boot, [0.025, 0.975])]


def external(name):
    d = pd.concat(
        [
            pd.read_csv(OUT / f"{name}_evaluation_{m}_{s}.csv.gz")
            for m in MODES
            for s in SEEDS
        ],
        ignore_index=True,
    )
    assert len(d) == 512 * 2 * 6 * len(MODES) * len(SEEDS)
    assert not d.duplicated(["state", "seed", "model", "pair", "protocol", "h"]).any()
    d["joint"] = ((d.mag <= 0.25) & (d.cos < 0.5)).where(d.cos.notna()).astype(float)
    d["win"] = (d.rgb_mse < d.persist).astype(float)
    d["null"] = d.cos.isna().astype(float)
    by = d.groupby(["model", "protocol", "h", "seed"])
    out = by[
        [
            "cos",
            "ratio",
            "mag",
            "mse",
            "mae",
            "nve",
            "rgb_cos",
            "rgb_ratio",
            "rgb_mse",
            "persist",
            "recon",
            "jac",
            "target_norm",
        ]
    ].median()
    out = out.join(
        by[["regret", "physical", "joint", "retrieval", "win", "null"]].mean()
    )
    out.to_csv(OUT / f"{name}_seeds.csv")
    mid = out.groupby(level=[0, 1, 2]).median()
    mid.to_csv(OUT / f"{name}_summary.csv")
    print(name, mid.xs("open", level=1)[["cos", "ratio", "joint", "win"]].round(3))
    d = d.query("protocol=='open'").copy()
    keys = ["mse", "mae", "ratio", "mag", "target_norm", "recon", "persist", "jac"]
    print("undefined", d.cos.isna().sum())
    d = d.dropna(subset=keys + ["nve", "cos"])
    x = pd.get_dummies(
        d[keys + ["model", "h", "cos", "nve"]], columns=["model", "h"], dtype=float
    )
    train = d.state < 30256
    test = d[~train].copy()
    reports = []
    for target in ("regret", "physical"):
        for nve in (False, True):
            errors = []
            for cosine in (False, True):
                xx = x.drop(
                    columns=([] if nve else ["nve"]) + ([] if cosine else ["cos"])
                )
                fit = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(
                    xx[train], d.loc[train, target]
                )
                errors.append(np.abs(fit.predict(xx[~train]) - test[target].values))
            test["diff"] = errors[0] - errors[1]
            val = (
                test.groupby(["state", "seed"])
                .mean(numeric_only=True)["diff"]
                .unstack()
            )

            def macro(err):
                return test.assign(err=err).groupby(["state", "seed"]).err.mean().mean()

            reports.append(
                dict(
                    target=target,
                    nve=nve,
                    baseline=macro(errors[0]),
                    plus=macro(errors[1]),
                    reduction=crossed(val),
                    n_states=len(val),
                )
            )
    print(reports)
    (OUT / f"{name}_increment.json").write_text(json.dumps(reports, indent=2))


def planning():
    from analysis.metric_planning_relationship import incremental_cosine_report

    oracle = pd.DataFrame(
        [json.loads(p.read_text()) for p in (OUT / "oracle").glob("*.json")]
    )
    learned = pd.DataFrame(
        [r for p in (OUT / "control").glob("*.json") for r in json.loads(p.read_text())]
    )
    assert len(oracle) == 80 and len(learned) == 240
    keys = ["task", "seed"]
    base = oracle.query("mode=='remaining'").set_index(keys)
    fixed = oracle.query("mode=='fixed'").set_index(keys)
    for df, col in [(oracle, "mode"), (learned, "family")]:
        print(df.groupby(col)[["success", "normalized_progress"]].mean())
    source = "experiments/runs/planning_benchmark_v2/"
    old = pd.read_json(source + "learned_validation/episodes.jsonl", lines=True)
    original = (
        old.query("family=='oracle' and horizon==6")
        .rename(columns={"goal_seed": "seed"})
        .set_index(keys)
    )
    np.testing.assert_allclose(
        original.final_distance.sort_index(),
        fixed.final_distance.sort_index(),
        atol=1e-9,
    )
    pairs = [json.loads(l) for l in open(source + "audit_pairs/pairs.jsonl")]
    updated = []
    for r in pairs:
        if r["horizon"] != 6 or r["family"] not in ("mse_action", "vicreg_action"):
            continue
        f = "mse" if r["family"] == "mse_action" else "jepa"
        item = learned.set_index(["family", "training_seed", "task", "seed"]).loc[
            f, r["training_seed"], r["task"], r["goal_seed"]
        ]
        updated.append(
            dict(
                r,
                regret_vs_oracle=item.final_distance
                - base.loc[(r["task"], r["goal_seed"]), "final_distance"],
            )
        )
    results = {}
    for name, data in [("original", pairs), ("revised", updated)]:
        result = incremental_cosine_report(data)
        print(name, result["mae_reduction"])
        results[name] = result
    results["oracle_progress_gain_by_seed"] = crossed(
        (base.normalized_progress - fixed.normalized_progress)
        .groupby(level="seed")
        .mean()
        .values[:, None]
    )
    (OUT / "control_increment.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    planning()
    for name in ("push", "pend_clean"):
        external(name)

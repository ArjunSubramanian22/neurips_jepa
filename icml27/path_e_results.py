"""Freeze the source-only diagnostic and evaluate its predictive transfer."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression

from icml27.decision_calibration import terminal_return
from icml27.path_e import FEATURES, OUT, SPLITS, TEST, TRAIN

CUTOFF = 0.05
FEATURE_SETS = {
    "full": list(FEATURES),
    "support": ["support_difference"],
    "novelty": ["state_novelty"],
    "difficulty": ["far"],
    "prior": [],
}


def collect(names):
    frames = []
    for name in names:
        folder = OUT / name
        for seed in SPLITS[name]:
            row = pd.read_csv(folder / f"{seed}.csv", float_precision="round_trip")
            trace = pd.read_csv(
                folder / f"{seed}_trace.csv", float_precision="round_trip"
            )
            assert (
                len(row) == 1 and row.panel.iat[0] == name and row.seed.iat[0] == seed
            )
            assert set(trace.arm) == {"model", "retrieval"}
            assert (
                not trace.duplicated(["arm", "stage"]).any()
                and (trace.seed == seed).all()
            )
            threshold = row.threshold.iat[0]
            for arm, arm_trace in trace.groupby("arm"):
                np.testing.assert_array_equal(
                    arm_trace.stage, np.arange(len(arm_trace))
                )
                assert (arm_trace.error.iloc[:-1] >= threshold).all()
                np.testing.assert_allclose(
                    arm_trace.error.iloc[-1], row[f"{arm}_error"].iat[0]
                )
            val = terminal_return(
                row.retrieval_error.iat[0], threshold
            ) - terminal_return(row.model_error.iat[0], threshold)
            np.testing.assert_allclose(val, row.advantage.iat[0])
            frames.append(row)
    d = pd.concat(frames, ignore_index=True)
    d["far"] = d.condition.isin(["far", "hidden"]).astype(float)
    d["support_difference"] = d.retrieval_support - d.model_support
    d["decisive"] = d.advantage.abs() > CUTOFF
    d["retrieval_wins"] = (d.advantage > 0).astype(int)
    assert np.isfinite(d[list(FEATURES)]).all().all()
    assert not d.seed.duplicated().any()
    return d


def digest(d):
    return hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()


def fit():
    path = OUT / "fit.json"
    if path.exists():
        raise FileExistsError(f"The source-only fit is frozen at {path}")
    d = collect(TRAIN)
    selected = d[d.decisive]
    size = selected.groupby("panel").panel.transform("size").to_numpy()
    weights = len(selected) / (len(TRAIN) * size)
    assert set(selected.panel) == set(TRAIN)
    target = selected.retrieval_wins.to_numpy()
    predictors = {}
    for name, cols in FEATURE_SETS.items():
        if not cols:
            predictors[name] = {"prior": float(np.average(target, weights=weights))}
            continue
        x = selected[cols].to_numpy()
        mean = np.average(x, axis=0, weights=weights)
        sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights)).clip(1e-8)
        z = ((x - mean) / sd).clip(-5, 5)
        model = LogisticRegression(C=1, max_iter=1000).fit(
            z, target, sample_weight=weights
        )
        predictors[name] = {
            "features": cols,
            "mean": mean.tolist(),
            "scale": sd.tolist(),
            "coef": model.coef_[0].tolist(),
            "bias": float(model.intercept_[0]),
        }
    info = {
        "source_panels": list(TRAIN),
        "source_sha256": digest(d),
        "cutoff": CUTOFF,
        "predictors": predictors,
    }
    (OUT / "fit.partial").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    (OUT / "fit.partial").replace(path)
    d.to_csv(OUT / "source.csv", index=False)
    print(
        "source fit",
        selected.groupby("panel").retrieval_wins.agg(["size", "sum"]).to_dict(),
    )
    print("fit sha256", hashlib.sha256(path.read_bytes()).hexdigest())


def predict(d, model):
    if "prior" in model:
        return np.full(len(d), model["prior"])
    z = ((d[model["features"]].to_numpy() - model["mean"]) / model["scale"]).clip(-5, 5)
    return expit(z @ np.asarray(model["coef"]) + model["bias"])


def auc(y, p):
    n = int(y.sum())
    k = len(y) - n
    if not n or not k:
        return np.nan
    return (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * k)


def intervals(x):
    good = np.asarray(x)
    good = good[np.isfinite(good)]
    return np.quantile(good, [0.025, 0.975]) if len(good) else [np.nan, np.nan]


def evaluate():
    f = json.loads((OUT / "fit.json").read_text())
    source = collect(TRAIN)
    assert digest(source) == f["source_sha256"] and f["source_panels"] == list(TRAIN)
    d = collect(TEST)
    for name, model in f["predictors"].items():
        d["score_" + name] = predict(d, model)
    fitted = f["predictors"]["full"]
    drift = []
    for panel, group in d.groupby("panel"):
        z = (group[fitted["features"]].to_numpy() - fitted["mean"]) / fitted["scale"]
        for j, feature in enumerate(fitted["features"]):
            drift.append(
                [
                    panel,
                    feature,
                    *np.quantile(z[:, j], [0.1, 0.5, 0.9]),
                    float((abs(z[:, j]) > 5).mean()),
                ]
            )
    pd.DataFrame(
        drift, columns=["panel", "feature", "z10", "z50", "z90", "clipped_fraction"]
    ).to_csv(OUT / "feature_shift.csv", index=False)
    d.to_csv(OUT / "heldout_predictions.csv", index=False)
    rows = []
    summaries = []
    policy_contrasts = []
    for panel, group in d.groupby("panel"):
        use = group[group.decisive].reset_index(drop=True)
        y = use.retrieval_wins.to_numpy()
        strata = [a.index.to_numpy() for _, a in use.groupby("condition")]
        rng = np.random.default_rng(20261222)
        bootstrap = np.hstack(
            [rng.choice(g, (5000, len(g)), replace=True) for g in strata]
        )
        r = use.score_full.to_numpy()
        null = np.array(
            [
                auc(
                    y[np.hstack([rng.permutation(s) for s in strata])],
                    r[np.hstack(strata)],
                )
                for _ in range(5000)
            ]
        )
        observed = auc(y, r)
        p = (
            (1 + (null >= observed - 1e-12).sum()) / (1 + len(null))
            if np.isfinite(observed)
            else np.nan
        )
        full_draw = np.array([auc(y[ids], r[ids]) for ids in bootstrap])
        for name in FEATURE_SETS:
            p_hat = use["score_" + name].to_numpy()
            estimate = auc(y, p_hat)
            draws = np.array([auc(y[ids], p_hat[ids]) for ids in bootstrap])
            score = group["score_" + name]
            corr = (
                spearmanr(score, group.advantage).statistic
                if score.nunique() > 1
                else np.nan
            )
            rows.append(
                [
                    panel,
                    name,
                    len(group),
                    len(y),
                    int(y.sum()),
                    int((1 - y).sum()),
                    estimate,
                    *intervals(draws),
                    *(
                        intervals(full_draw - draws)
                        if name != "full"
                        else [np.nan, np.nan]
                    ),
                    float(np.mean((p_hat - y) ** 2)),
                    corr,
                    p if name == "full" else np.nan,
                ]
            )
        for label, sample in [("all", group), *group.groupby("condition")]:
            retrieval = sample.retrieval_error.lt(sample.threshold).to_numpy(dtype=int)
            model = sample.model_error.lt(sample.threshold).to_numpy(dtype=int)
            paired = retrieval - model
            gen = np.random.default_rng(20261222)
            by_condition = [
                retrieval[ids] - model[ids]
                for ids in sample.reset_index(drop=True)
                .groupby("condition")
                .indices.values()
            ]
            boot = np.hstack(
                [gen.choice(s, size=(5000, len(s)), replace=True) for s in by_condition]
            ).mean(1)
            policy_contrasts.append(
                [
                    panel,
                    label,
                    len(sample),
                    int(retrieval.sum()),
                    int(model.sum()),
                    paired.mean(),
                    *intervals(boot),
                    int((paired > 0).sum()),
                    int((paired < 0).sum()),
                ]
            )
        summaries.append(
            [
                panel,
                len(group),
                int((group.model_error < group.threshold).sum()),
                int((group.retrieval_error < group.threshold).sum()),
                (group.model_error / group.threshold).mean(),
                (group.retrieval_error / group.threshold).mean(),
                group.advantage.mean(),
            ]
        )
    out = pd.DataFrame(
        rows,
        columns=[
            "panel",
            "predictor",
            "goals",
            "decisive",
            "retrieval_wins",
            "model_wins",
            "auc",
            "auc_lo",
            "auc_hi",
            "full_minus_ref_lo",
            "full_minus_ref_hi",
            "brier",
            "spearman_all",
            "p_permutation",
        ],
    )
    ix = out.p_permutation.dropna().sort_values().index
    out.loc[ix, "p_holm"] = np.maximum.accumulate(
        (out.loc[ix, "p_permutation"] * np.arange(len(ix), 0, -1)).clip(upper=1)
    )
    out.loc[ix, "passes"] = (
        out.loc[ix, "auc"].ge(0.60)
        & out.loc[ix, "auc_lo"].gt(0.50)
        & out.loc[ix, "p_holm"].lt(0.05)
        & out.loc[ix, "retrieval_wins"].ge(12)
        & out.loc[ix, "model_wins"].ge(12)
    )
    out.to_csv(OUT / "transfer.csv", index=False)
    pd.DataFrame(
        summaries,
        columns=[
            "panel",
            "goals",
            "model_successes",
            "retrieval_successes",
            "mean_model_error_over_threshold",
            "mean_retrieval_error_over_threshold",
            "mean_retrieval_return_advantage",
        ],
    ).to_csv(OUT / "policies.csv", index=False)
    pd.DataFrame(
        policy_contrasts,
        columns=[
            "panel",
            "condition",
            "goals",
            "retrieval_successes",
            "model_successes",
            "success_delta",
            "lo",
            "hi",
            "retrieval_only",
            "model_only",
        ],
    ).to_csv(OUT / "paired_policy_success.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "evaluate"])
    args = parser.parse_args()
    {"fit": fit, "evaluate": evaluate}[args.phase]()

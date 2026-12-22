"""Selective candidate ranking with WMHS thresholds. No simulation or training imports."""

import numpy as np
import pandas as pd

from icml27.wmhs import metrics as wm


def decision(scores):
    # models x tasks x candidates. Scores are prediction-only.
    scores = np.asarray(scores)
    if (
        scores.ndim != 3
        or min(scores.shape[0], scores.shape[2]) < 2
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "Expected finite costs, at least two models and two candidates"
        )
    ranks = np.apply_along_axis(wm.rankdata_average, -1, scores) / (
        scores.shape[-1] - 1
    )
    best = scores.argmin(-1)
    peer = (ranks.sum(0, keepdims=True) - ranks) / (len(ranks) - 1)
    disagreement = np.take_along_axis(peer, best[..., None], axis=2)[..., 0]
    ordered = np.sort(scores, axis=2)
    gap = (ordered[:, :, 0] - ordered[:, :, 1]) / scores.std(axis=2).clip(min=1e-12)
    return best, disagreement, gap, ranks.mean(0).argmin(1)


def calibrate(d):
    rows = []
    for s, q in d.groupby("seed"):
        for method in ["disagreement", "gap"]:
            c = wm.val_calibration(q[method].to_numpy(), q.regret.to_numpy())
            if c["degenerate"]:
                raise ValueError(f"Degenerate {method} on calibration for model {s}")
            rows.append(dict(seed=s, method=method, **c))
    return pd.DataFrame(rows)


def frozen(test, cal):
    records = []
    for row in cal.to_dict("records"):
        mask = test.seed == row["seed"]
        q = test[mask]
        method = row["method"]
        err = q.regret.to_numpy()
        u = q[method].to_numpy()
        roc = wm.high_error_auroc(u, err, error_threshold=row["high_error_threshold"])
        for curve in wm.ranking_risk_coverage(u, err):
            target = curve["coverage_target"]
            kept = wm.apply_threshold(u, row[f"tau_{target:g}"])
            rec = wm.kept_error(err, kept)
            records.append(
                dict(
                    method=method,
                    seed=row["seed"],
                    target=target,
                    auroc=roc,
                    rho=wm.spearman_corr(u, err),
                    rank_only=curve["error_kept"],
                    **rec,
                )
            )
            if target == 0.5:
                test.loc[mask, "keep_" + method] = kept.astype(int)
                test.loc[mask, "fallback_" + method] = np.where(kept, err, q.ensemble)
    return pd.DataFrame(records)


def estimate(d):
    rng = np.random.default_rng(202712)
    rows = []
    compare_bound = "bounded" in d
    for (family, condition), g in d.groupby(["family", "condition"]):
        for method in ("disagreement", "gap"):
            v = g.assign(
                keep=g["keep_" + method],
                fallback=g["fallback_" + method],
                n=1,
                risk=g["keep_" + method] * g.regret,
                score=g[method],
            )
            if not compare_bound:
                v["bounded"] = 0.0
            keys = [
                "regret",
                "keep",
                "risk",
                "n",
                "fallback",
                "ensemble",
                "bounded",
                "score",
            ]
            arr = v.groupby("state")[keys].sum().values
            draws = rng.integers(len(arr), size=(5000, len(arr)))

            def results(t):
                base, k, risk, n, fb, ens, bd, u = t.T
                conditional = np.divide(
                    risk, k, out=np.full_like(risk, np.nan, dtype=float), where=k > 0
                )
                return {
                    "regret": base / n,
                    "coverage": k / n,
                    "retained": conditional,
                    "benefit": base / n - conditional,
                    "fallback": fb / n,
                    "vs_base": (base - fb) / n,
                    "vs_ensemble": (ens - fb) / n,
                    "ensemble": ens / n,
                    "bounded": (bd - base) / n,
                    "score": u / n,
                }

            point = results(arr.sum(0)[None])
            bootstrap = results(arr[draws].sum(1))
            for key in point:
                if key == "bounded" and not compare_bound:
                    continue
                alpha = (
                    0.0125
                    if condition == "clean"
                    and method == "disagreement"
                    and key == "benefit"
                    else 0.025
                )
                rows.append(
                    [
                        family,
                        condition,
                        method,
                        key,
                        len(arr),
                        len(g) // g.seed.nunique(),
                        point[key][0],
                        *np.quantile(bootstrap[key], [alpha, 1 - alpha]),
                        1 - 2 * alpha,
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=[
            "family",
            "condition",
            "method",
            "metric",
            "resets",
            "tasks",
            "estimate",
            "lo",
            "hi",
            "level",
        ],
    )


def choices(scores, costs, resets, scale=None):
    """Map M x T x N predicted costs and T x N true costs to paired regrets.

    Each of T tasks belongs to one reset. Model indices must match calibration.
    Only decision() sees predictions while making the choice. Costs are labels.
    """
    best, d, g, consensus = decision(scores)
    m, t = best.shape
    costs = np.asarray(costs, dtype=float)
    resets = np.asarray(resets)
    scale = np.ones(t) if scale is None else np.asarray(scale, dtype=float)
    if costs.shape != (t, np.shape(scores)[-1]) or not np.isfinite(costs).all():
        raise ValueError("Require one finite reference cost per task and candidate")
    if (
        resets.shape != (t,)
        or pd.isna(resets).any()
        or scale.shape != (t,)
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Supply reset IDs and positive scales per task")
    loss = (costs - costs.min(1, keepdims=True)) / scale[:, None]
    idx = np.arange(t)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "state": resets,
                    "task": idx,
                    "seed": i,
                    "choice": best[i],
                    "consensus": consensus,
                    "regret": loss[idx, best[i]],
                    "ensemble": loss[idx, consensus],
                    "disagreement": d[i],
                    "gap": g[i],
                }
            )
            for i in range(m)
        ],
        ignore_index=True,
    )


def audit(calibration, evaluation):
    """Inputs are argument dictionaries for choices(). Use globally unique reset IDs."""
    if set(calibration["resets"]).intersection(evaluation["resets"]):
        raise ValueError("Overlapping calibration and evaluation resets")
    if np.shape(calibration["scores"])[::2] != np.shape(evaluation["scores"])[::2]:
        raise ValueError("Require matching models and pool size")
    thresholds = calibrate(choices(**calibration))
    rows = choices(**evaluation)
    curves = frozen(rows, thresholds)
    return thresholds, curves, rows

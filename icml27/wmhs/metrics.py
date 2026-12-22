"""Reliability scores. Thresholds are fit on training-side validation only."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.5)
HIGH_ERROR_QUANTILE = 0.90
# MC dropout is omitted if stochastic variance is degenerate on val.
MIN_UNCERTAINTY_STD = 1e-12


def _finite_pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Average ranks, 0-based. Ties share the mean rank."""
    x = np.asarray(x, dtype=np.float64)
    n = int(len(x))
    if n == 0:
        return x.copy()
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and x[order[j]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    a, b = _finite_pair(x, y)
    if len(a) < 3:
        return float("nan")
    ra = rankdata_average(a)
    rb = rankdata_average(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    if denom < 1e-15:
        return float("nan")
    return float(np.sum(ra * rb) / denom)


def high_error_auroc(uncertainty: np.ndarray, error: np.ndarray, *, error_threshold: float) -> float:
    u, e = _finite_pair(uncertainty, error)
    if len(u) < 4:
        return float("nan")
    y = (e > float(error_threshold)).astype(np.int32)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, u))


def uncertainty_is_degenerate(u: np.ndarray) -> bool:
    v = np.asarray(u, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 8:
        return True
    return float(np.std(v)) < MIN_UNCERTAINTY_STD


def coverage_thresholds(uncertainty: np.ndarray, coverages: tuple[float, ...] = COVERAGES) -> dict[str, float]:
    """Keep examples with u <= τ. τ is the coverage-quantile of **val** uncertainty."""
    v = np.asarray(uncertainty, dtype=np.float64)
    v = v[np.isfinite(v)]
    out: dict[str, float] = {}
    for c in coverages:
        c = float(c)
        if c >= 1.0 - 1e-12:
            out[f"tau_{c:g}"] = float("inf")
        elif c <= 0.0:
            out[f"tau_{c:g}"] = float("-inf")
        else:
            out[f"tau_{c:g}"] = float(np.quantile(v, c))
    return out


def apply_threshold(uncertainty: np.ndarray, tau: float) -> np.ndarray:
    u = np.asarray(uncertainty, dtype=np.float64)
    if np.isposinf(tau):
        return np.isfinite(u)
    return np.isfinite(u) & (u <= float(tau))


def kept_error(error: np.ndarray, keep: np.ndarray) -> dict[str, float]:
    e = np.asarray(error, dtype=np.float64)
    k = np.asarray(keep, dtype=bool)
    if k.size != e.size:
        raise ValueError("keep mask length mismatch")
    n = int(len(e))
    n_keep = int(k.sum())
    return {
        "n": n,
        "n_keep": n_keep,
        "coverage": float(n_keep / n) if n else float("nan"),
        "error_kept": float(np.nanmean(e[k])) if n_keep else float("nan"),
        "error_all": float(np.nanmean(e)) if n else float("nan"),
    }


def ranking_risk_coverage(
    uncertainty: np.ndarray,
    error: np.ndarray,
    coverages: tuple[float, ...] = COVERAGES,
) -> list[dict[str, float]]:
    """Sort by increasing uncertainty (label-free). Not used to choose τ."""
    u, e = _finite_pair(uncertainty, error)
    n = int(len(u))
    rows = []
    if n == 0:
        return rows
    order = np.argsort(u, kind="mergesort")
    e_ord = e[order]
    for c in coverages:
        k = max(1, int(np.floor(float(c) * n))) if float(c) < 1.0 else n
        k = min(n, k)
        rows.append(
            {
                "coverage_target": float(c),
                "n_keep": k,
                "coverage_achieved": float(k / n),
                "error_kept": float(np.mean(e_ord[:k])),
            }
        )
    return rows


def val_calibration(
    uncertainty: np.ndarray,
    error: np.ndarray,
    *,
    high_error_quantile: float = HIGH_ERROR_QUANTILE,
    coverages: tuple[float, ...] = COVERAGES,
) -> dict[str, Any]:
    u = np.asarray(uncertainty, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    degenerate = uncertainty_is_degenerate(u)
    thr = float(np.nanquantile(e[np.isfinite(e)], high_error_quantile)) if np.isfinite(e).any() else float("nan")
    taus = coverage_thresholds(u, coverages) if not degenerate else {f"tau_{c:g}": float("nan") for c in coverages}
    rec: dict[str, Any] = {
        "n": int(np.isfinite(u).sum()),
        "degenerate": bool(degenerate),
        "high_error_quantile": float(high_error_quantile),
        "high_error_threshold": thr,
        "spearman": spearman_corr(u, e) if not degenerate else float("nan"),
        "auroc_high_error": high_error_auroc(u, e, error_threshold=thr) if not degenerate else float("nan"),
        "uncertainty_mean": float(np.nanmean(u)),
        "uncertainty_std": float(np.nanstd(u)),
        "error_mean": float(np.nanmean(e)),
        **taus,
    }
    for c in coverages:
        tau = rec[f"tau_{c:g}"]
        if degenerate or not (np.isfinite(tau) or np.isposinf(tau)):
            rec[f"val_error_cov_{c:g}"] = float("nan")
            rec[f"val_coverage_cov_{c:g}"] = float("nan")
            continue
        stats = kept_error(e, apply_threshold(u, tau))
        rec[f"val_error_cov_{c:g}"] = stats["error_kept"]
        rec[f"val_coverage_cov_{c:g}"] = stats["coverage"]
    return rec

"""Coefficient choice and the control decision for the existing alignment loss.

Selection reads validation cosine or log-ratio distance. It does not read
planning regret. A later improvement in cosine without a regret improvement
is a negative result, not a reason to change the weights.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

DIRECTION_GRID = (0.25, 1.0, 4.0)
MAGNITUDE_GRID = (0.25, 1.0, 4.0)


def assert_train_cache(episodes: Sequence[int], train_stop: int) -> None:
    """Refuse a fork cache that contains a validation or test episode."""
    if int(train_stop) <= 0:
        raise ValueError("train_stop must be positive.")
    leaked = sorted({int(episode) for episode in episodes if int(episode) < 0 or int(episode) >= int(train_stop)})
    if leaked:
        raise ValueError(f"counterfactual cache leaves the train prefix {train_stop}: {leaked[:8]}")


def select_coefficient(rows: Sequence[dict[str, Any]], kind: str) -> dict[str, Any]:
    """Pick one weight from the predeclared grid. Planning columns are ignored."""
    if kind not in ("direction", "magnitude"):
        raise ValueError(f"unknown coefficient kind {kind!r}.")
    grid = DIRECTION_GRID if kind == "direction" else MAGNITUDE_GRID
    eligible = []
    for row in rows:
        if str(row.get("role")) != "selection":
            continue
        if int(row.get("seed", -1)) != 42:
            continue
        if str(row.get("rollout_mode")) != "open_loop" or int(row.get("horizon", -1)) != 1:
            continue
        weight = float(row["lambda_dir"] if kind == "direction" else row["lambda_mag"])
        other = float(row["lambda_mag"] if kind == "direction" else row["lambda_dir"])
        if other != 0.0 or weight not in grid:
            continue
        metric = row.get("cosine_mean") if kind == "direction" else row.get("log_ratio_distance_mean")
        nve = row.get("normalized_vector_error_mean")
        if metric is None or nve is None:
            continue
        if kind == "direction" and int(row.get("n_cosine") or 0) <= 0:
            continue
        eligible.append(row)
    if len(eligible) != len(grid):
        return {"status": "withheld_incomplete_grid", "kind": kind, "selected": None, "n": len(eligible)}
    if kind == "direction":
        ranked = sorted(
            eligible,
            key=lambda row: (-float(row["cosine_mean"]), float(row["normalized_vector_error_mean"]), float(row["lambda_dir"])),
        )
        chosen = ranked[0]
        return {
            "status": "selected_on_validation",
            "kind": kind,
            "selected": float(chosen["lambda_dir"]),
            "cosine_mean": float(chosen["cosine_mean"]),
            "normalized_vector_error_mean": float(chosen["normalized_vector_error_mean"]),
            "planning_was_an_input": False,
        }
    ranked = sorted(
        eligible,
        key=lambda row: (float(row["log_ratio_distance_mean"]), float(row["normalized_vector_error_mean"]), float(row["lambda_mag"])),
    )
    chosen = ranked[0]
    return {
        "status": "selected_on_validation",
        "kind": kind,
        "selected": float(chosen["lambda_mag"]),
        "log_ratio_distance_mean": float(chosen["log_ratio_distance_mean"]),
        "normalized_vector_error_mean": float(chosen["normalized_vector_error_mean"]),
        "planning_was_an_input": False,
    }


def _paired_mean_interval(
    left: Sequence[float],
    right: Sequence[float],
    *,
    draws: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap the mean of left minus right. Clusters are the paired rows."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or a.size < 3 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return {"status": "too_few", "mean": None, "low": None, "high": None}
    delta = a - b
    rng = np.random.default_rng(int(seed))
    index = rng.integers(0, delta.size, size=(int(draws), delta.size))
    samples = delta[index].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"status": "ok", "mean": float(delta.mean()), "low": float(low), "high": float(high), "n": int(delta.size)}


def improvement_flag(interval: dict[str, Any], *, helpful_when_positive: bool) -> str:
    if interval.get("status") != "ok":
        return "not_measured"
    low = float(interval["low"])
    high = float(interval["high"])
    if helpful_when_positive and low > 0.0:
        return "improved"
    if (not helpful_when_positive) and high < 0.0:
        return "improved"
    if low <= 0.0 <= high:
        return "interval_includes_zero"
    return "worse"


def variant_decision(alignment: str, control: str) -> str:
    """Map the two predeclared flags to a research conclusion."""
    if alignment == "not_measured" or control == "not_measured":
        return "withheld_incomplete"
    if alignment == "improved" and control == "improved":
        return "go_for_longer_replication"
    if alignment == "improved" and control != "improved":
        return "no_go_alignment_without_control"
    return "no_go_alignment_not_improved"


def both_seeds(flags: Sequence[str]) -> str:
    if len(flags) != 2 or any(flag == "not_measured" for flag in flags):
        return "not_measured"
    if flags[0] != flags[1]:
        return "seeds_disagree"
    return flags[0]

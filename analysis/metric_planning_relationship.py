"""Do simple audit metrics predict closed-loop planning better than ordinary ones?

The unit is a trained checkpoint. Audit metrics come from legacy validation.
Planning outcomes come from the report seeds of the predeclared CEM benchmark.
Neither source is the cvpr_v1 test split. Univariate fits only.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HORIZON_QUERIES = ROOT / "experiments" / "runs" / "horizon_audit_v1" / "queries.csv"
HELDOUT_DIR = ROOT / "experiments" / "runs" / "heldout_reproduction_v1" / "evaluation"
PLANNING_EPISODES = ROOT / "experiments" / "runs" / "planning_benchmark_v1" / "episodes.json"
PLANNING_PROTOCOL = ROOT / "configs" / "experiments" / "planning_benchmark_v1.yaml"
HEADLINE_CSV = ROOT / "analysis" / "metric_planning_headline.csv"
HEADLINE_JSON = ROOT / "analysis" / "metric_planning_headline.json"
MODEL_CSV = ROOT / "analysis" / "metric_planning_models.csv"
FIGURE = ROOT / "figures" / "metric_planning" / "predictors_vs_planning.png"

# Open-loop persistent reversal at horizon 10. Chosen because it is the
# existing multi-step audit slice, not because of a planning correlation.
CF_PROTOCOL = "persistent_alternative"
CF_HORIZON = "10"
CF_MODE = "open_loop"
CF_ENVIRONMENT = "mpm_legacy"
NORM_TAU = 1e-8
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 0

# Higher values are worse planning. A useful error metric should correlate
# positively with them. A useful alignment metric should correlate negatively.
WORSE_WHEN_LARGER = {
    "one_step_latent_mse": True,
    "multi_step_latent_mse": True,
    "variance_normalized_mse": True,
    "effective_rank": None,
    "magnitude_response_ratio": None,
    "directional_cosine": False,
    "normalized_vector_error": True,
    "retrieval_accuracy": False,
    "multi_step_counterfactual_fidelity": True,
}
CONVENTIONAL = (
    "one_step_latent_mse",
    "multi_step_latent_mse",
    "variance_normalized_mse",
    "effective_rank",
)
COUNTERFACTUAL = (
    "magnitude_response_ratio",
    "directional_cosine",
    "normalized_vector_error",
    "retrieval_accuracy",
    "multi_step_counterfactual_fidelity",
)
PLOT_METRICS = (
    "one_step_latent_mse",
    "effective_rank",
    "directional_cosine",
    "retrieval_accuracy",
    "normalized_vector_error",
)


def family_and_seed(name: str) -> tuple[str, int]:
    family, seed = name.rsplit("_s", 1)
    return family, int(seed)


def average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks. Tied values share the average of their ranks."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        rank = 0.5 * (start + stop) + 1.0
        ranks[order[start : stop + 1]] = rank
        start = stop + 1
    return ranks


def _finite_pair(x: Sequence[float], y: Sequence[float]) -> tuple[np.ndarray, np.ndarray] | None:
    left = np.asarray(list(x), dtype=np.float64)
    right = np.asarray(list(y), dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("x and y must be one-dimensional and the same length.")
    keep = np.isfinite(left) & np.isfinite(right)
    if int(keep.sum()) < 3:
        return None
    return left[keep], right[keep]


def pearson(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    pair = _finite_pair(x, y)
    if pair is None:
        return {"value": None, "n": 0, "status": "too_few"}
    left, right = pair
    if float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return {"value": None, "n": int(left.size), "status": "undefined_zero_variance"}
    value = float(np.corrcoef(left, right)[0, 1])
    return {"value": value, "n": int(left.size), "status": "ok"}


def spearman(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    pair = _finite_pair(x, y)
    if pair is None:
        return {"value": None, "n": 0, "status": "too_few"}
    left, right = pair
    if float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return {"value": None, "n": int(left.size), "status": "undefined_zero_variance"}
    ranked = pearson(average_ranks(left), average_ranks(right))
    ranked["n"] = int(left.size)
    return ranked


def bootstrap_spearman_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    point = spearman(x, y)
    if point["value"] is None:
        return {"low": None, "high": None, "status": point["status"], "n": point["n"]}
    pair = _finite_pair(x, y)
    assert pair is not None
    left, right = pair
    rng = np.random.default_rng(int(seed))
    samples = []
    for _ in range(int(draws)):
        index = rng.integers(0, left.size, size=left.size)
        draw = spearman(left[index], right[index])
        if draw["value"] is not None:
            samples.append(draw["value"])
    if len(samples) < int(draws) * 0.8:
        return {"low": None, "high": None, "status": "unstable_bootstrap", "n": point["n"]}
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "status": "ok", "n": point["n"]}


def loo_r2(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Leave-one-checkpoint-out R^2 of a univariate line. Negative means worse than the mean."""
    pair = _finite_pair(x, y)
    if pair is None:
        return {"value": None, "n": 0, "status": "too_few"}
    left, right = pair
    if left.size < 4 or float(np.std(right)) == 0.0:
        return {"value": None, "n": int(left.size), "status": "undefined_zero_variance" if float(np.std(right)) == 0.0 else "too_few"}
    predicted = np.empty(left.size, dtype=np.float64)
    for index in range(left.size):
        train = np.ones(left.size, dtype=bool)
        train[index] = False
        x_train, y_train = left[train], right[train]
        if float(np.std(x_train)) == 0.0:
            predicted[index] = float(np.mean(y_train))
            continue
        slope = float(np.cov(x_train, y_train, ddof=1)[0, 1] / np.var(x_train, ddof=1))
        intercept = float(np.mean(y_train) - slope * np.mean(x_train))
        predicted[index] = intercept + slope * left[index]
    residual = float(np.sum((right - predicted) ** 2))
    total = float(np.sum((right - np.mean(right)) ** 2))
    return {"value": 1.0 - residual / total, "n": int(left.size), "status": "ok"}


def _column(rows: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [float(row[key]) if row.get(key) is not None else np.nan for row in rows]


def leave_one_label_out(
    rows: Sequence[dict[str, Any]],
    metric: str,
    outcome: str,
    label: str,
) -> dict[str, Any]:
    groups = sorted({str(row[label]) for row in rows})
    values = []
    for group in groups:
        kept = [row for row in rows if str(row[label]) != group]
        result = spearman(_column(kept, metric), _column(kept, outcome))
        values.append({"left_out": group, "spearman": result["value"], "n": result["n"], "status": result["status"]})
    finite = [item["spearman"] for item in values if item["spearman"] is not None]
    return {
        "folds": values,
        "min": None if not finite else float(min(finite)),
        "max": None if not finite else float(max(finite)),
    }


def _median(values: list[float]) -> float | None:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    return float(np.median(array))


def _mean(values: list[float]) -> float | None:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    return float(np.mean(array))


def load_conventional(names: Sequence[str]) -> dict[str, dict[str, float | None]]:
    loaded: dict[str, dict[str, float | None]] = {}
    for name in names:
        path = HELDOUT_DIR / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("evaluation_scope", "").find("1800") < 0:
            raise ValueError(f"{name} is not the legacy held-out evaluation.")
        mse = payload["rollout_mse"]
        vn = payload["vn_mse"]
        loaded[name] = {
            "one_step_latent_mse": float(mse[0]),
            "multi_step_latent_mse": float(mse[9]),
            "variance_normalized_mse": float(vn[9]),
            "effective_rank": float(payload["effective_rank"]["pred"]["participation_ratio"]),
        }
    return loaded


def load_counterfactual(names: Sequence[str]) -> dict[str, dict[str, float | None]]:
    buckets: dict[str, dict[str, list[float]]] = {
        name: {"ratio": [], "cosine": [], "vector": [], "retrieval": [], "fidelity": []} for name in names
    }
    with HORIZON_QUERIES.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["model"] not in buckets:
                continue
            if row["environment"] != CF_ENVIRONMENT or row["rollout_mode"] != CF_MODE:
                continue
            if row["protocol"] != CF_PROTOCOL or row["horizon"] != CF_HORIZON:
                continue
            if row["is_test_set"] != "False":
                raise ValueError("horizon audit row is marked as a test set.")
            slot = buckets[row["model"]]
            slot["fidelity"].append(float(row["rollout_mse_counterfactual"]))
            if row["contrast_status"] != "valid_directional_contrast":
                continue
            target = float(row["target_delta_l2"])
            if target <= NORM_TAU:
                continue
            slot["ratio"].append(float(row["pred_delta_l2"]) / target)
            slot["vector"].append(float(row["normalized_vector_error"]))
            if row["cosine_status"] == "ok" and row["cosine"] != "":
                slot["cosine"].append(float(row["cosine"]))
            if row["counterfactual_ranking_status"] == "scored" and row["counterfactual_ranking_top1"] != "":
                slot["retrieval"].append(float(row["counterfactual_ranking_top1"]))
    return {
        name: {
            "magnitude_response_ratio": _median(slot["ratio"]),
            "directional_cosine": _median(slot["cosine"]),
            "normalized_vector_error": _median(slot["vector"]),
            "retrieval_accuracy": _mean(slot["retrieval"]),
            "multi_step_counterfactual_fidelity": _median(slot["fidelity"]),
            "n_valid_direction": len(slot["ratio"]),
            "n_cosine": len(slot["cosine"]),
            "n_retrieval": len(slot["retrieval"]),
        }
        for name, slot in buckets.items()
    }


def load_planning(names: Sequence[str], report_seeds: Sequence[int]) -> dict[str, dict[str, float | None]]:
    episodes = json.loads(PLANNING_EPISODES.read_text(encoding="utf-8"))
    seeds = {int(seed) for seed in report_seeds}
    out: dict[str, dict[str, float | None]] = {}
    for name in names:
        rows = [row for row in episodes if row["controller"] == name and int(row["seed"]) in seeds and row["scored"]]
        if not rows:
            raise ValueError(f"no scored planning rows for {name}.")
        success = [1.0 if row["success"] else 0.0 for row in rows]
        out[name] = {
            "mpc_success_rate": float(np.mean(success)),
            "final_goal_distance": float(np.mean([row["final_distance"] for row in rows])),
            "cumulative_cost": float(np.mean([row["cumulative_cost"] for row in rows])),
            "n_scored_planning": len(rows),
        }
    return out


def assemble_rows(names: Sequence[str], report_seeds: Sequence[int]) -> list[dict[str, Any]]:
    conventional = load_conventional(names)
    counterfactual = load_counterfactual(names)
    planning = load_planning(names, report_seeds)
    rows = []
    for name in names:
        family, seed = family_and_seed(name)
        row: dict[str, Any] = {"model": name, "family": family, "training_seed": seed}
        row.update(conventional[name])
        row.update({key: counterfactual[name][key] for key in COUNTERFACTUAL})
        row.update(planning[name])
        rows.append(row)
    return rows


def _sign_status(metric: str, correlation: float | None) -> str:
    expected = WORSE_WHEN_LARGER[metric]
    if correlation is None or expected is None:
        return "no_predeclared_direction" if expected is None else "undefined"
    agrees = (correlation > 0.0) if expected else (correlation < 0.0)
    return "matches_predeclared_direction" if agrees else "opposite_predeclared_direction"


def evaluate_metric(rows: Sequence[dict[str, Any]], metric: str, outcome: str) -> dict[str, Any]:
    x = _column(rows, metric)
    y = _column(rows, outcome)
    rho = spearman(x, y)
    linear = pearson(x, y)
    interval = bootstrap_spearman_ci(x, y)
    held_seed = leave_one_label_out(rows, metric, outcome, "training_seed")
    held_family = leave_one_label_out(rows, metric, outcome, "family")
    fit = loo_r2(x, y)
    supported = bool(
        interval["low"] is not None
        and interval["high"] is not None
        and interval["low"] * interval["high"] > 0.0
        and _sign_status(metric, rho["value"]) == "matches_predeclared_direction"
    )
    return {
        "metric": metric,
        "group": "conventional" if metric in CONVENTIONAL else "counterfactual",
        "outcome": outcome,
        "n": rho["n"],
        "spearman": rho["value"],
        "spearman_status": rho["status"],
        "spearman_ci_low": interval["low"],
        "spearman_ci_high": interval["high"],
        "ci_status": interval["status"],
        "pearson": linear["value"],
        "pearson_status": linear["status"],
        "loo_r2": fit["value"],
        "loo_r2_status": fit["status"],
        "direction": _sign_status(metric, rho["value"]),
        "ci_excludes_zero_and_sign_matches": supported,
        "leave_one_training_seed_out_min": held_seed["min"],
        "leave_one_training_seed_out_max": held_seed["max"],
        "leave_one_training_seed_out": held_seed["folds"],
        "leave_one_family_out_min": held_family["min"],
        "leave_one_family_out_max": held_family["max"],
        "leave_one_family_out": held_family["folds"],
    }


def headline_sentence(distance_rows: Sequence[dict[str, Any]], success_status: str) -> str:
    if success_status == "undefined_zero_variance":
        text = "MPC success is the same for every checkpoint, so it has no correlation with any audit metric. "
    else:
        text = f"MPC success correlations are {success_status}. "
    excluding = [
        row
        for row in distance_rows
        if row.get("spearman_ci_low") is not None
        and row.get("spearman_ci_high") is not None
        and float(row["spearman_ci_low"]) * float(row["spearman_ci_high"]) > 0.0
    ]
    if not excluding:
        text += "No Spearman interval against final goal distance excludes zero."
    else:
        described = []
        for row in excluding:
            sign = "positive" if float(row["spearman"]) > 0.0 else "negative"
            described.append(f"{row['metric']} ({sign}, {float(row['spearman']):.2f})")
        text += "Spearman intervals against final goal distance that exclude zero: " + ", ".join(described) + ". "
    if not any(row.get("ci_excludes_zero_and_sign_matches") for row in distance_rows):
        text += "No interval supports a predeclared better-planning direction. "
    mse_rows = [row for row in distance_rows if row["metric"] in ("one_step_latent_mse", "multi_step_latent_mse")]
    if mse_rows and all(row.get("spearman") is not None and float(row["spearman"]) < 0.0 for row in mse_rows):
        text += "Latent MSE point estimates are negative, opposite to lower error meaning a closer goal, and their intervals include zero. "
    magnitude = next((row for row in distance_rows if row["metric"] == "magnitude_response_ratio"), None)
    if magnitude is not None:
        reduced = next((fold for fold in magnitude.get("leave_one_family_out", []) if fold["left_out"] == "vicreg_noaction"), None)
        if reduced is not None and reduced["spearman"] is not None and magnitude.get("spearman") is not None:
            text += (
                f"Leaving out the no-action family changes the magnitude Spearman from {float(magnitude['spearman']):.2f} "
                f"to {float(reduced['spearman']):.2f}."
            )
    return " ".join(text.split())


def write_headline(rows: Sequence[dict[str, Any]], evaluations: Sequence[dict[str, Any]], sentence: str) -> None:
    HEADLINE_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "metric",
        "group",
        "n",
        "spearman",
        "spearman_ci_low",
        "spearman_ci_high",
        "pearson",
        "loo_r2",
        "direction",
        "ci_excludes_zero_and_sign_matches",
        "leave_one_training_seed_out_min",
        "leave_one_training_seed_out_max",
        "leave_one_family_out_min",
        "leave_one_family_out_max",
    ]
    with HEADLINE_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in evaluations:
            writer.writerow({key: row.get(key) for key in fieldnames})
    payload = {
        "unit": "checkpoint",
        "n_checkpoints": len(rows),
        "audit_split": "legacy validation episodes 1800-1999",
        "is_test_set": False,
        "planning_environment": CF_ENVIRONMENT,
        "counterfactual_slice": {
            "protocol": CF_PROTOCOL,
            "horizon": int(CF_HORIZON),
            "rollout_mode": CF_MODE,
        },
        "planning_outcome": "mean over report seeds, scored episodes only",
        "cumulative_column": "cumulative_cost",
        "reward_logged": False,
        "models_are_univariate": True,
        "headline": sentence,
        "evaluations": evaluations,
        "checkpoints": rows,
    }
    HEADLINE_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    model_fields = [
        "model",
        "family",
        "training_seed",
        *CONVENTIONAL,
        *COUNTERFACTUAL,
        "mpc_success_rate",
        "final_goal_distance",
        "cumulative_cost",
        "n_scored_planning",
    ]
    with MODEL_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=model_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_relationships(rows: Sequence[dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"vicreg_action": "#4c78a8", "vicreg_noaction": "#f58518", "mse_action": "#54a24b"}
    figure, axes = plt.subplots(2, len(PLOT_METRICS), figsize=(14.5, 6.2), squeeze=False)
    outcomes = (("mpc_success_rate", "MPC success"), ("final_goal_distance", "final goal distance"))
    for column, metric in enumerate(PLOT_METRICS):
        for row_index, (outcome, ylabel) in enumerate(outcomes):
            axis = axes[row_index][column]
            for family, color in colors.items():
                subset = [item for item in rows if item["family"] == family and item.get(metric) is not None]
                axis.scatter(
                    [item[metric] for item in subset],
                    [item[outcome] for item in subset],
                    s=28,
                    color=color,
                    label=family if column == 0 and row_index == 0 else None,
                )
            axis.set_title(metric.replace("_", " "), fontsize=8)
            if outcome == "mpc_success_rate":
                axis.set_ylim(-0.05, 1.05)
            if column == 0:
                axis.set_ylabel(ylabel, fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    figure.suptitle("Top row: MPC success is 0 for every checkpoint. Bottom row: final goal distance.", fontsize=10, y=1.14)
    figure.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=140, bbox_inches="tight")
    plt.close(figure)


# Episode-level question for planning_benchmark_v2. Predictors are model-side
# intervention summaries. Particle response and raster visibility are recorded
# elsewhere and are not design-matrix columns.
INCREMENTAL_BASE = ("normalized_vector_error", "log_ratio_distance", "rollout_mse", "horizon")
INCREMENTAL_CATEGORICAL = ("task", "family")
LEAKY_AUDIT_COLUMNS = ("rms_pos", "rms_vel", "fraction_identical", "visibility_mse", "mean_pos", "max_pos")
# Numerical stabilizer only. It is not chosen from planning outcomes.
# A large penalty would reward a duplicated column by splitting its shrinkage.
RIDGE = 1e-4
# Regret is a distance. A smaller MAE change is below the reporting floor.
MIN_MAE_REDUCTION = 1e-3


def goal_key(row: dict[str, Any]) -> str:
    return f"{row['task']}:{int(row['goal_seed'])}"


def _usable_pair(row: dict[str, Any], *, require_cosine: bool) -> bool:
    needed = ("regret_vs_oracle", "normalized_vector_error", "log_ratio_distance", "rollout_mse", "horizon", "task", "family", "goal_seed")
    for key in needed:
        if row.get(key) is None or (isinstance(row.get(key), float) and not np.isfinite(row[key])):
            return False
    if require_cosine:
        if row.get("cosine_status") != "ok" or row.get("cosine") is None:
            return False
        if not np.isfinite(float(row["cosine"])):
            return False
    return True


def assert_predictors_are_not_ground_truth() -> None:
    used = set(INCREMENTAL_BASE) | set(INCREMENTAL_CATEGORICAL) | {"cosine"}
    leaked = used & set(LEAKY_AUDIT_COLUMNS)
    if leaked:
        raise ValueError(f"ground-truth audit columns are in the predictor list: {sorted(leaked)}.")


def _design_matrix(
    rows: Sequence[dict[str, Any]],
    train_index: Sequence[int],
    test_index: Sequence[int],
    *,
    with_cosine: bool,
    include_family: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train-fold scaling and category levels. Leaky particle or raster columns are not used."""
    assert_predictors_are_not_ground_truth()
    numeric_names = list(INCREMENTAL_BASE) + (["cosine"] if with_cosine else [])
    train_rows = [rows[index] for index in train_index]
    tasks = sorted({str(row["task"]) for row in train_rows})
    families = sorted({str(row["family"]) for row in train_rows}) if include_family else []

    def columns(selected: Sequence[dict[str, Any]]) -> np.ndarray:
        numeric = np.column_stack([np.array([float(row[name]) for row in selected], dtype=np.float64) for name in numeric_names])
        task_dummy = np.column_stack(
            [np.array([1.0 if str(row["task"]) == name else 0.0 for row in selected]) for name in tasks[1:]]
        ) if len(tasks) > 1 else np.zeros((len(selected), 0))
        family_dummy = np.column_stack(
            [np.array([1.0 if str(row["family"]) == name else 0.0 for row in selected]) for name in families[1:]]
        ) if len(families) > 1 else np.zeros((len(selected), 0))
        pieces = [numeric]
        if task_dummy.size:
            pieces.append(task_dummy)
        if family_dummy.size:
            pieces.append(family_dummy)
        return np.column_stack(pieces)

    train_x = columns(train_rows)
    test_x = columns([rows[index] for index in test_index])
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    train_x = (train_x - center) / scale
    test_x = (test_x - center) / scale
    train_x = np.column_stack([np.ones(train_x.shape[0]), train_x])
    test_x = np.column_stack([np.ones(test_x.shape[0]), test_x])
    outcome = np.array([float(row["regret_vs_oracle"]) for row in train_rows], dtype=np.float64)
    return train_x, outcome, test_x


def _ridge_fit(features: np.ndarray, outcome: np.ndarray, penalty: float = RIDGE) -> np.ndarray:
    gram = features.T @ features
    shrink = np.eye(features.shape[1]) * float(penalty)
    shrink[0, 0] = 0.0
    return np.linalg.solve(gram + shrink, features.T @ outcome)


def leave_one_goal_predictions(rows: Sequence[dict[str, Any]], *, with_cosine: bool) -> dict[str, Any]:
    """Out-of-sample regret predictions. A goal never appears in its own training fold."""
    # Both models use the defined-cosine rows so the comparison is paired.
    # with_cosine=False still drops undefined cosine; it does not impute it.
    eligible = [row for row in rows if _usable_pair(row, require_cosine=True)]
    excluded = len(rows) - len(eligible)
    if len({goal_key(row) for row in eligible}) < 3:
        return {"status": "too_few_goals", "n_rows": len(eligible), "n_excluded_undefined_cosine": excluded, "predictions": []}
    index_by_goal: dict[str, list[int]] = {}
    for index, row in enumerate(eligible):
        index_by_goal.setdefault(goal_key(row), []).append(index)
    predicted = np.full(len(eligible), np.nan, dtype=np.float64)
    for held, test_index in index_by_goal.items():
        train_index = [index for key, values in index_by_goal.items() if key != held for index in values]
        if len(train_index) < 8:
            return {"status": "too_few_train_rows", "n_rows": len(eligible), "n_excluded_undefined_cosine": excluded, "predictions": []}
        train_x, outcome, test_x = _design_matrix(eligible, train_index, test_index, with_cosine=with_cosine)
        if float(np.std(outcome)) == 0.0:
            predicted[test_index] = float(np.mean(outcome))
            continue
        beta = _ridge_fit(train_x, outcome)
        predicted[test_index] = test_x @ beta
    actual = np.array([float(row["regret_vs_oracle"]) for row in eligible], dtype=np.float64)
    goals = [goal_key(row) for row in eligible]
    records = []
    for index, row in enumerate(eligible):
        records.append(
            {
                "goal_id": goals[index],
                "family": row["family"],
                "task": row["task"],
                "horizon": int(row["horizon"]),
                "training_seed": row.get("training_seed"),
                "actual": float(actual[index]),
                "predicted": float(predicted[index]),
                "abs_error": float(abs(predicted[index] - actual[index])),
            }
        )
    return {
        "status": "ok",
        "n_rows": len(eligible),
        "n_goals": len(index_by_goal),
        "n_excluded_undefined_cosine": excluded,
        "with_cosine": with_cosine,
        "predictions": records,
    }


def goal_cluster_mae(predictions: Sequence[dict[str, Any]]) -> float | None:
    grouped: dict[str, list[float]] = {}
    for row in predictions:
        grouped.setdefault(str(row["goal_id"]), []).append(float(row["abs_error"]))
    if not grouped:
        return None
    return float(np.mean([float(np.mean(values)) for values in grouped.values()]))


def clustered_mae_difference(
    baseline: Sequence[dict[str, Any]],
    augmented: Sequence[dict[str, Any]],
    *,
    draws: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Goal-cluster bootstrap of baseline MAE minus cosine-model MAE.

    Positive means the cosine model has smaller out-of-sample absolute error.
    Goals are resampled. Rows inside a goal stay together.
    """
    base_by: dict[str, list[float]] = {}
    plus_by: dict[str, list[float]] = {}
    for row in baseline:
        base_by.setdefault(str(row["goal_id"]), []).append(float(row["abs_error"]))
    for row in augmented:
        plus_by.setdefault(str(row["goal_id"]), []).append(float(row["abs_error"]))
    keys = sorted(set(base_by) & set(plus_by))
    if len(keys) < 3:
        return {"status": "too_few_goals", "n_goals": len(keys), "mean_mae_reduction": None, "low": None, "high": None}
    base = np.array([float(np.mean(base_by[key])) for key in keys], dtype=np.float64)
    plus = np.array([float(np.mean(plus_by[key])) for key in keys], dtype=np.float64)
    reduction = base - plus
    rng = np.random.default_rng(int(seed))
    index = rng.integers(0, reduction.size, size=(int(draws), reduction.size))
    samples = reduction[index].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "status": "ok",
        "n_goals": int(reduction.size),
        "mean_mae_reduction": float(reduction.mean()),
        "low": float(low),
        "high": float(high),
        "cosine_helps": bool(low > 0.0 and float(reduction.mean()) >= MIN_MAE_REDUCTION),
        "draws": int(draws),
        "seed": int(seed),
    }


def oos_r2(predictions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if len(predictions) < 3:
        return {"value": None, "status": "too_few"}
    actual = np.array([float(row["actual"]) for row in predictions], dtype=np.float64)
    predicted = np.array([float(row["predicted"]) for row in predictions], dtype=np.float64)
    total = float(np.sum((actual - actual.mean()) ** 2))
    if total == 0.0:
        return {"value": None, "status": "undefined_zero_variance"}
    residual = float(np.sum((actual - predicted) ** 2))
    return {"value": 1.0 - residual / total, "status": "ok", "n": int(actual.size)}


def calibration_table(predictions: Sequence[dict[str, Any]], bins: int = 4) -> dict[str, Any]:
    """Quantile bins of out-of-sample predictions. Empty bins are omitted."""
    if len(predictions) < bins:
        return {"status": "too_few", "bins": []}
    predicted = np.array([float(row["predicted"]) for row in predictions], dtype=np.float64)
    actual = np.array([float(row["actual"]) for row in predictions], dtype=np.float64)
    edges = np.quantile(predicted, np.linspace(0.0, 1.0, int(bins) + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    table = []
    for index in range(int(bins)):
        take = (predicted > edges[index]) & (predicted <= edges[index + 1])
        if int(take.sum()) == 0:
            continue
        table.append(
            {
                "bin": index + 1,
                "n": int(take.sum()),
                "mean_predicted": float(predicted[take].mean()),
                "mean_actual": float(actual[take].mean()),
            }
        )
    return {"status": "ok", "bins": table}


def mean_baseline_predictions(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Leave-one-goal-out prediction by the training-goal mean of regret."""
    eligible = [row for row in rows if _usable_pair(row, require_cosine=True)]
    grouped: dict[str, list[int]] = {}
    for index, row in enumerate(eligible):
        grouped.setdefault(goal_key(row), []).append(index)
    records = []
    for held, test_index in grouped.items():
        train = [float(eligible[index]["regret_vs_oracle"]) for key, values in grouped.items() if key != held for index in values]
        if not train:
            continue
        guess = float(np.mean(train))
        for index in test_index:
            actual = float(eligible[index]["regret_vs_oracle"])
            records.append(
                {
                    "goal_id": held,
                    "family": eligible[index]["family"],
                    "actual": actual,
                    "predicted": guess,
                    "abs_error": abs(guess - actual),
                }
            )
    return {"status": "ok" if records else "too_few", "predictions": records, "mae": goal_cluster_mae(records)}


def incremental_cosine_report(rows: Sequence[dict[str, Any]], *, family: str | None = None) -> dict[str, Any]:
    """Compare a ridge without cosine to the same ridge with cosine, by held-out goal."""
    selected = rows if family is None else [row for row in rows if str(row.get("family")) == family]
    base = leave_one_goal_predictions(selected, with_cosine=False)
    plus = leave_one_goal_predictions(selected, with_cosine=True)
    if base.get("status") != "ok" or plus.get("status") != "ok":
        return {"family": family or "all", "status": "not_fit", "baseline": base, "with_cosine": plus}
    difference = clustered_mae_difference(base["predictions"], plus["predictions"])
    return {
        "family": family or "all",
        "status": "ok",
        "n_rows": plus["n_rows"],
        "n_goals": plus["n_goals"],
        "n_excluded_undefined_cosine": plus["n_excluded_undefined_cosine"],
        "baseline_mae": goal_cluster_mae(base["predictions"]),
        "cosine_mae": goal_cluster_mae(plus["predictions"]),
        "baseline_r2": oos_r2(base["predictions"]),
        "cosine_r2": oos_r2(plus["predictions"]),
        "mae_reduction": difference,
        "baseline_calibration": calibration_table(base["predictions"]),
        "cosine_calibration": calibration_table(plus["predictions"]),
        "mean_baseline_mae": mean_baseline_predictions(selected)["mae"],
        "baseline_predictions": base["predictions"],
        "cosine_predictions": plus["predictions"],
    }


def leave_one_family_report(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Train on the other families. Family dummies are absent because the test family is new."""
    families = sorted({str(row["family"]) for row in rows if row.get("family")})
    reports = []
    for held in families:
        train = [row for row in rows if str(row.get("family")) != held]
        test = [row for row in rows if str(row.get("family")) == held]
        # Reuse leave-one-goal machinery by tagging every test row with goals that also exist in train.
        # A direct fit on all training goals, scored on the held-out family, avoids pretending the family was seen.
        eligible_train = [row for row in train if _usable_pair(row, require_cosine=True)]
        eligible_test = [row for row in test if _usable_pair(row, require_cosine=True)]
        if len(eligible_train) < 8 or not eligible_test:
            reports.append({"held_out_family": held, "status": "too_few"})
            continue
        combined = eligible_train + eligible_test
        train_index = list(range(len(eligible_train)))
        test_index = list(range(len(eligible_train), len(combined)))
        actual = np.array([float(row["regret_vs_oracle"]) for row in eligible_test], dtype=np.float64)
        fold = {}
        for name, flag in (("baseline", False), ("with_cosine", True)):
            train_x, outcome, test_x = _design_matrix(
                combined, train_index, test_index, with_cosine=flag, include_family=False
            )
            # Drop family columns: they are the last dummies and the test family is all zeros.
            beta = _ridge_fit(train_x, outcome)
            predicted = test_x @ beta
            records = [
                {
                    "goal_id": goal_key(row),
                    "family": held,
                    "actual": float(actual[index]),
                    "predicted": float(predicted[index]),
                    "abs_error": float(abs(predicted[index] - actual[index])),
                }
                for index, row in enumerate(eligible_test)
            ]
            fold[name] = {"mae": goal_cluster_mae(records), "r2": oos_r2(records), "predictions": records}
        difference = clustered_mae_difference(fold["baseline"]["predictions"], fold["with_cosine"]["predictions"])
        reports.append(
            {
                "held_out_family": held,
                "status": "ok",
                "n_test": len(eligible_test),
                "mean_actual": float(np.mean([row["actual"] for row in fold["baseline"]["predictions"]])),
                "mean_predicted_baseline": float(np.mean([row["predicted"] for row in fold["baseline"]["predictions"]])),
                "mean_predicted_cosine": float(np.mean([row["predicted"] for row in fold["with_cosine"]["predictions"]])),
                "baseline_mae": fold["baseline"]["mae"],
                "cosine_mae": fold["with_cosine"]["mae"],
                "mae_reduction": difference,
            }
        )
    return reports


def incremental_sentence(report: dict[str, Any]) -> str:
    reduction = report.get("mae_reduction") or {}
    if report.get("status") != "ok" or reduction.get("status") != "ok":
        return "The cosine increment was not fit."
    mean = float(reduction["mean_mae_reduction"])
    low = float(reduction["low"])
    high = float(reduction["high"])
    if low > 0.0 and mean >= MIN_MAE_REDUCTION:
        text = "On held-out goals, adding cosine reduced absolute regret error and the goal-cluster interval stayed positive."
    elif high < 0.0 and -mean >= MIN_MAE_REDUCTION:
        text = "On held-out goals, adding cosine increased absolute regret error and the goal-cluster interval stayed negative."
    else:
        text = "On held-out goals, adding cosine did not change absolute regret error by a goal-cluster interval that excludes zero above the reporting floor."
    return (
        f"{text} Mean MAE reduction {mean:.4f}, interval [{low:.4f}, {high:.4f}], "
        f"{int(reduction['n_goals'])} goals, {int(report['n_rows'])} defined-cosine rows, "
        f"{int(report['n_excluded_undefined_cosine'])} rows excluded for undefined cosine."
    )


def main_incremental(pairs_path: Path | None = None) -> dict[str, Any]:
    path = pairs_path or (ROOT / "experiments" / "runs" / "planning_benchmark_v2" / "audit_pairs" / "pairs.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    learned = [row for row in rows if row.get("family") in {"vicreg_action", "mse_action", "vicreg_noaction", "rssm"}]
    defined = [row for row in learned if _usable_pair(row, require_cosine=True)]
    checkpoints = sorted({(str(row["family"]), int(row["training_seed"])) for row in defined})
    overall = incremental_cosine_report(learned)
    within = [incremental_cosine_report(learned, family=family) for family in ("vicreg_action", "mse_action", "vicreg_noaction", "rssm")]
    across = leave_one_family_report(learned)
    headline = [row for row in learned if int(row["horizon"]) == 6]
    headline_report = incremental_cosine_report(headline)
    headline_report.pop("baseline_predictions", None)
    headline_report.pop("cosine_predictions", None)
    statuses: dict[str, int] = {}
    for row in learned:
        statuses[str(row.get("cosine_status"))] = statuses.get(str(row.get("cosine_status")), 0) + 1
    near_zero = sum(1 for row in learned if row.get("target_near_zero") or row.get("contrast_status") == "target_near_zero")
    payload = {
        "unit": "planning goal, with model seeds and horizons kept inside the goal",
        "outcome": "regret_vs_oracle",
        "predictors_without_cosine": list(INCREMENTAL_BASE) + list(INCREMENTAL_CATEGORICAL),
        "leaky_columns_excluded": list(LEAKY_AUDIT_COLUMNS),
        "planner_receives_these_features": False,
        "n_learned_rows": len(learned),
        "n_defined_cosine_rows": len(defined),
        "n_checkpoints_in_incremental_fit": len(checkpoints),
        "checkpoints_in_incremental_fit": [f"{family}:s{seed}" for family, seed in checkpoints],
        "cosine_status_counts": statuses,
        "n_target_near_zero": near_zero,
        "undefined_cosine_note": (
            "Undefined cosine is excluded from both the baseline and the cosine model. "
            "It is not replaced by zero. Rows with a finite normalized vector error and "
            "undefined cosine are prediction displacements at or below the norm floor."
        ),
        "overall": overall,
        "within_family": within,
        "across_family": across,
        "horizon_6_only": headline_report,
        "interpretation": incremental_sentence(overall),
    }
    out = ROOT / "analysis" / "metric_planning_v2_incremental.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _plot_incremental(overall, within, across)
    print(payload["interpretation"])
    print(out)
    return payload


def _plot_incremental(report: dict[str, Any], within: Sequence[dict[str, Any]], across: Sequence[dict[str, Any]]) -> None:
    if report.get("status") != "ok":
        return
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    names = ["training-goal mean", "without cosine", "with cosine"]
    values = [report.get("mean_baseline_mae"), report.get("baseline_mae"), report.get("cosine_mae")]
    axes[0].bar(names, [0.0 if value is None else value for value in values], color=["#9e9e9e", "#4c78a8", "#f58518"])
    axes[0].set_ylabel("Goal-clustered MAE of planning regret")
    axes[0].tick_params(axis="x", labelrotation=15)
    predicted = [float(row["predicted"]) for row in report["cosine_predictions"]]
    actual = [float(row["actual"]) for row in report["cosine_predictions"]]
    axes[1].scatter(predicted, actual, s=12, alpha=0.45, color="#f58518")
    lo = min(predicted + actual)
    hi = max(predicted + actual)
    axes[1].plot([lo, hi], [lo, hi], color="#333333", linewidth=1)
    axes[1].set_xlabel("Out-of-sample predicted regret")
    axes[1].set_ylabel("Actual regret versus oracle")
    figure.tight_layout()
    destination = ROOT / "figures" / "metric_planning" / "cosine_incremental_mae.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=140)
    figure.savefig(destination.with_suffix(".pdf"))
    plt.close(figure)

    labels = []
    without = []
    with_cos = []
    for item in list(within) + list(across):
        if item.get("status") != "ok":
            continue
        label = str(item.get("family") or item.get("held_out_family"))
        if "held_out_family" in item:
            label = "held-out " + label
        labels.append(label)
        without.append(float(item["baseline_mae"]))
        with_cos.append(float(item["cosine_mae"]))
    if not labels:
        return
    figure, axis = plt.subplots(figsize=(8.2, 4.2))
    position = np.arange(len(labels))
    axis.bar(position - 0.18, without, width=0.36, label="without cosine", color="#4c78a8")
    axis.bar(position + 0.18, with_cos, width=0.36, label="with cosine", color="#f58518")
    axis.set_xticks(position, labels, rotation=20, ha="right")
    axis.set_ylabel("Goal-clustered MAE of planning regret")
    axis.legend()
    figure.tight_layout()
    other = destination.with_name("cosine_incremental_by_family.png")
    figure.savefig(other, dpi=140)
    figure.savefig(other.with_suffix(".pdf"))
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    if argv and "--v2" in argv:
        main_incremental()
        return
    _main_v1()


def _main_v1() -> None:
    import yaml

    protocol = yaml.safe_load(PLANNING_PROTOCOL.read_text(encoding="utf-8"))
    report_seeds = [int(seed) for seed in protocol["report_seeds"]]
    names = sorted(
        path.stem
        for path in HELDOUT_DIR.glob("*.json")
        if path.name != "completed_evaluation.json"
    )
    rows = assemble_rows(names, report_seeds)
    distance_evals = [evaluate_metric(rows, metric, "final_goal_distance") for metric in (*CONVENTIONAL, *COUNTERFACTUAL)]
    success = spearman(_column(rows, "one_step_latent_mse"), _column(rows, "mpc_success_rate"))
    cost_spearman = {
        metric: spearman(_column(rows, metric), _column(rows, "cumulative_cost"))
        for metric in (*CONVENTIONAL, *COUNTERFACTUAL)
    }
    sentence = headline_sentence(distance_evals, success["status"])
    write_headline(rows, distance_evals, sentence)
    payload = json.loads(HEADLINE_JSON.read_text(encoding="utf-8"))
    payload["logistic_mpc_success"] = "not_fit_single_class" if success["status"] == "undefined_zero_variance" else "not_in_headline"
    payload["cumulative_cost_spearman"] = cost_spearman
    payload["reward_logged"] = False
    HEADLINE_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    plot_relationships(rows)
    print(sentence)
    print(HEADLINE_CSV)


if __name__ == "__main__":
    main(sys.argv[1:])

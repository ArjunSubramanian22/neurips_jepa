"""Matched-information costs and validation summaries for planning v2.

JEPA goals use the EMA target encoder. RSSM goals use the image only:
a t=0 posterior stochastic mean, not the goal action and not the filtered
recurrent state. Selection helpers refuse final and test rows.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.planning_tasks import TASKS
from src.planning_v2 import normalize_actions

PRIMARY_OUTCOME = "normalized_progress"


def planner_rng(goal_seed: int, task: str, horizon: int) -> np.random.Generator:
    """Same CEM noise for every model on one goal and horizon."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}.")
    key = 90_000_019 * int(goal_seed) + 131 * TASKS.index(task) + 17 * int(horizon)
    return np.random.default_rng(key)


def encode_planning_frame(model: Any, frame: Any, device: Any, *, target: bool) -> Any:
    """Encode one uint8 or float CHW frame. ``target`` selects the EMA encoder."""
    import torch

    tensor = torch.from_numpy(np.asarray(frame)).float()
    if float(tensor.max()) > 1.5:
        tensor = tensor / 255.0
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    with torch.no_grad():
        encoded = model.encode(tensor.to(device), target=target)
    return encoded.squeeze(0)


def rssm_stochastic_cost(model: Any, feature: Any, goal_feature: Any, sequences_norm: Any) -> np.ndarray:
    """MSE of imagined stochastic means against the goal image's t=0 posterior.

    ``sequences_norm`` is ``(population, horizon, action_dim)`` in the training
    z-score. The deterministic recurrent state is not part of the score: the
    goal image's deterministic state under ``encode`` is the initial state.
    """
    import torch

    sequences = torch.as_tensor(np.asarray(sequences_norm), dtype=torch.float32, device=feature.device)
    if sequences.ndim != 3:
        raise ValueError("RSSM costs expect sequences (population, horizon, action_dim).")
    base = feature.reshape(1, -1).expand(sequences.shape[0], -1)
    deter, stochastic = model.split_feature(base)
    predicted = None
    for step in range(sequences.shape[1]):
        deter, stochastic, predicted = model.imagine(deter, stochastic, sequences[:, step])
    if predicted is None:
        raise ValueError("RSSM cost received an empty horizon.")
    predicted_z = predicted[:, model.deter :]
    goal_z = goal_feature.reshape(1, -1)[:, model.deter :]
    return torch.mean((predicted_z - goal_z) ** 2, dim=-1).detach().cpu().numpy()


def jepa_rollout(model: Any, latent: Any, actions_norm: Any) -> np.ndarray:
    """Batched JEPA rollout. Actions are already normalized."""
    import torch

    state = latent.reshape(1, -1).expand(actions_norm.shape[0], -1)
    command = torch.as_tensor(np.asarray(actions_norm), dtype=torch.float32, device=latent.device)
    with torch.no_grad():
        return model.rollout(state, command).detach().cpu().numpy()


def checkpoint_family_ok(payload_config: dict[str, Any], family: dict[str, Any]) -> list[str]:
    """Problems if a checkpoint is not the family declared in the learned protocol."""
    model = payload_config["model"]
    training = payload_config["training"]
    data = payload_config["data"]
    problems = []
    if training.get("loss_type") != family["loss_type"]:
        problems.append(f"loss_type {training.get('loss_type')!r} != {family['loss_type']!r}.")
    conditioned = bool(model.get("condition_on_action", True))
    if conditioned != bool(family["condition_on_action"]):
        problems.append(f"condition_on_action {conditioned} != {family['condition_on_action']}.")
    if data.get("normalize_actions") is not True:
        problems.append("checkpoint was not trained with normalized actions.")
    if data.get("split_version") != "fresh_pool_v2":
        problems.append(f"split_version {data.get('split_version')!r} is not fresh_pool_v2.")
    if "physics_mpm_high" not in str(data.get("dataset_path")):
        problems.append(f"dataset_path {data.get('dataset_path')!r} is not the high-excitation dump.")
    return problems


def choose_qualitative_episode(ready: set[tuple[str, int]], order: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """First ready goal in the predeclared order. Later goals are not inspected for quality."""
    for item in order:
        task, seed = str(item[0]), int(item[1])
        if (task, seed) in ready:
            return {"task": task, "seed": seed, "status": "first_ready_in_predeclared_order"}
    return {"task": None, "seed": None, "status": "no_ready_goal"}


def select_family_highlight(rows: list[dict[str, Any]], *, eligible: Sequence[str], horizon: int) -> dict[str, Any]:
    """Rank families on validation rows at one horizon. Final and test rows raise."""
    leaked = [row for row in rows if str(row.get("split_role")) in {"final", "test"}]
    if leaked:
        raise ValueError("highlight selection must not read final or test rows.")
    eligible_set = set(eligible)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if int(row.get("horizon", -1)) != int(horizon) or not row.get("scored"):
            continue
        if str(row.get("split_role")) != "validation":
            continue
        family = str(row.get("family"))
        if family not in eligible_set:
            continue
        grouped.setdefault(family, []).append(row)
    if not grouped:
        return {
            "highlight": None,
            "highlight_clears_success": False,
            "status": "no_eligible_validation_rows",
            "horizon": int(horizon),
            "candidates": [],
        }
    candidates = []
    for family, group in grouped.items():
        # One number per goal, then the mean over goals. Training seeds are averaged first.
        by_goal: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row in group:
            by_goal.setdefault((str(row["task"]), int(row["goal_seed"])), []).append(row)
        success = []
        progress = []
        distance = []
        for goal_rows in by_goal.values():
            success.append(float(np.mean([bool(row["success"]) for row in goal_rows])))
            progress.append(float(np.mean([float(row["normalized_progress"]) for row in goal_rows])))
            distance.append(float(np.mean([float(row["final_distance"]) for row in goal_rows])))
        candidates.append(
            {
                "family": family,
                "n_goals": len(by_goal),
                "success_rate": float(np.mean(success)),
                "normalized_progress_mean": float(np.mean(progress)),
                "final_distance_mean": float(np.mean(distance)),
            }
        )
    candidates.sort(
        key=lambda item: (
            -item["success_rate"],
            -item["normalized_progress_mean"],
            item["final_distance_mean"],
            item["family"],
        )
    )
    winner = candidates[0]
    return {
        "highlight": winner["family"],
        "highlight_clears_success": bool(winner["success_rate"] > 0.0),
        "status": "selected_on_validation",
        "horizon": int(horizon),
        "candidates": candidates,
    }


def paired_goal_means(rows: list[dict[str, Any]], family: str, horizon: int) -> dict[tuple[str, int], float]:
    """Mean of ``normalized_progress`` over training seeds for each scored goal."""
    grouped: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        if str(row.get("family")) != family or int(row.get("horizon", -1)) != int(horizon) or not row.get("scored"):
            continue
        if row.get("normalized_progress") is None:
            continue
        grouped.setdefault((str(row["task"]), int(row["goal_seed"])), []).append(float(row["normalized_progress"]))
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def paired_bootstrap(
    left: dict[tuple[str, int], float],
    right: dict[tuple[str, int], float],
    *,
    draws: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap the mean paired difference over goals. Goals are the resampled unit."""
    keys = sorted(set(left) & set(right))
    if len(keys) < 2:
        return {"n_goals": len(keys), "mean_difference": None, "low": None, "high": None, "status": "too_few_goals"}
    diff = np.array([left[key] - right[key] for key in keys], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    index = rng.integers(0, diff.size, size=(int(draws), diff.size))
    samples = diff[index].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "n_goals": int(diff.size),
        "mean_difference": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "status": "ok",
        "draws": int(draws),
        "seed": int(seed),
    }


def regret_against(rows: list[dict[str, Any]], reference_family: str) -> list[dict[str, Any]]:
    """Attach physical regret against a reference controller on the same goal and horizon.

    Regret is final distance minus the reference final distance. Positive means
    farther from the goal than the reference.
    """
    reference: dict[tuple[str, int, int], float] = {}
    for row in rows:
        if str(row.get("family")) != reference_family or not row.get("scored"):
            continue
        reference[(str(row["task"]), int(row["goal_seed"]), int(row["horizon"]))] = float(row["final_distance"])
    updated = []
    for row in rows:
        key = (str(row["task"]), int(row["goal_seed"]), int(row.get("horizon", -1)))
        base = reference.get(key)
        regret = None if base is None or row.get("final_distance") is None else float(row["final_distance"]) - base
        copied = dict(row)
        copied[f"regret_vs_{reference_family}"] = regret
        updated.append(copied)
    return updated


def family_horizon_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per family, horizon, and training seed, plus a seeds-averaged row."""
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        if not row.get("scored") or row.get("family") is None:
            continue
        seed_label = "all_seeds" if row.get("training_seed") is None else str(row["training_seed"])
        grouped.setdefault((str(row["family"]), int(row["horizon"]), seed_label), []).append(row)
    # Also pool training seeds after averaging within each goal.
    pooled: dict[tuple[str, int], dict[tuple[str, int], list[dict[str, Any]]]] = {}
    for row in rows:
        if not row.get("scored") or row.get("family") is None or row.get("normalized_progress") is None:
            continue
        pooled.setdefault((str(row["family"]), int(row["horizon"])), {}).setdefault(
            (str(row["task"]), int(row["goal_seed"])), []
        ).append(row)
    summaries = []
    for (family, horizon), goals in sorted(pooled.items()):
        success = [float(np.mean([bool(row["success"]) for row in goal_rows])) for goal_rows in goals.values()]
        progress = [float(np.mean([float(row["normalized_progress"]) for row in goal_rows])) for goal_rows in goals.values()]
        distance = [float(np.mean([float(row["final_distance"]) for row in goal_rows])) for goal_rows in goals.values()]
        cost = [float(np.mean([float(row["cumulative_cost"]) for row in goal_rows])) for goal_rows in goals.values()]
        runtime = [float(np.mean([float(row["planning_runtime_s"]) for row in goal_rows])) for goal_rows in goals.values()]
        progress_array = np.asarray(progress, dtype=np.float64)
        low = high = None
        if progress_array.size >= 2:
            interval_rng = np.random.default_rng(0)
            draw = interval_rng.integers(0, progress_array.size, size=(4000, progress_array.size))
            samples = progress_array[draw].mean(axis=1)
            low, high = (float(value) for value in np.percentile(samples, [2.5, 97.5]))
        summaries.append(
            {
                "family": family,
                "horizon": horizon,
                "training_seed": "mean_over_seeds",
                "n_goals": len(goals),
                "success_rate": float(np.mean(success)),
                "normalized_progress_mean": float(np.mean(progress)),
                "normalized_progress_low": low,
                "normalized_progress_high": high,
                "final_distance_mean": float(np.mean(distance)),
                "cumulative_cost_mean": float(np.mean(cost)),
                "planning_runtime_s_mean": float(np.mean(runtime)),
            }
        )
    for (family, horizon, seed_label), group in sorted(grouped.items()):
        if seed_label == "all_seeds":
            continue
        summaries.append(
            {
                "family": family,
                "horizon": horizon,
                "training_seed": int(seed_label) if seed_label.isdigit() else seed_label,
                "n_goals": len(group),
                "success_rate": float(np.mean([bool(row["success"]) for row in group])),
                "normalized_progress_mean": float(np.mean([float(row["normalized_progress"]) for row in group])),
                "final_distance_mean": float(np.mean([float(row["final_distance"]) for row in group])),
                "cumulative_cost_mean": float(np.mean([float(row["cumulative_cost"]) for row in group])),
                "planning_runtime_s_mean": float(np.mean([float(row["planning_runtime_s"]) for row in group])),
            }
        )
    return summaries


def diagnose_learned(summaries: list[dict[str, Any]], *, primary_horizon: int) -> dict[str, Any]:
    """Say so when no learned family meets the success rule."""
    learned = {
        "vicreg_action",
        "mse_action",
        "vicreg_noaction",
        "rssm",
    }
    primary = [
        row
        for row in summaries
        if row["training_seed"] == "mean_over_seeds" and int(row["horizon"]) == int(primary_horizon) and row["family"] in learned
    ]
    if not primary:
        text = "No scored learned rows were produced at the primary horizon."
    elif all(float(row["success_rate"]) == 0.0 for row in primary):
        text = (
            "No learned family met the success rule on a scored validation goal at the primary horizon. "
            "Normalized progress is reported so a partial reduction is not hidden by the zero success rate."
        )
    else:
        text = "At least one learned family met the success rule on some scored validation goals at the primary horizon."
    return {"primary_horizon": int(primary_horizon), "families": primary, "interpretation": text}

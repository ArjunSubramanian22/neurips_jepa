"""Planning benchmark v2 goals, checks, and oracle-development selection.

v1 goal generation and v1 CEM selection stay in ``src.planning_tasks`` and
``src.metrics.planning_benchmark``. This module does not read validation or
final seeds while choosing a search budget.
"""

from __future__ import annotations

import ast
import struct
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.planning_benchmark import population_action_moments
from src.planning_tasks import TASKS, designated_region, task_distance

SEALED_SPLIT_ROLES = ("validation", "final", "test")
GOAL_STATUS_PRIORITY = (
    "simulation_nonfinite",
    "pressed_into_boundary",
    "observationally_ambiguous",
    "goal_motion_below_floor",
    "ready",
)
PLANNER_KEYS = (
    "task",
    "goal_positions",
    "region",
    "start_frame",
    "goal_frame",
    "initial_distance",
    "goal_status",
)


def assert_disjoint_splits(splits: dict[str, list[int]]) -> None:
    """Smoke, development, validation, and final seeds share no ids."""
    required = ("smoke", "development", "validation", "final")
    missing = [name for name in required if name not in splits]
    if missing:
        raise ValueError(f"planning v2 splits are missing {missing}.")
    sets = {name: {int(seed) for seed in splits[name]} for name in required}
    if any(len(values) < 1 for values in sets.values()):
        raise ValueError("every planning v2 split needs at least one seed.")
    names = list(required)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            shared = sets[left] & sets[right]
            if shared:
                raise ValueError(f"{left} and {right} share seeds {sorted(shared)}.")


def npy_shape_and_dtype(path: Path) -> tuple[tuple[int, ...], str]:
    """Read an ``.npy`` header without mapping the array."""
    with Path(path).open("rb") as handle:
        magic = handle.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path} is not an npy file.")
        major = handle.read(1)[0]
        handle.read(1)
        if major == 1:
            (length,) = struct.unpack("<H", handle.read(2))
        else:
            (length,) = struct.unpack("<I", handle.read(4))
        header = ast.literal_eval(handle.read(length).decode("latin1").strip())
    return tuple(int(value) for value in header["shape"]), str(header["descr"])


def normalize_actions(actions: Any, mean: Any, std: Any) -> np.ndarray:
    """Map raw actions into the training z-score used by the predictor."""
    raw = np.asarray(actions, dtype=np.float64)
    center = np.asarray(mean, dtype=np.float64)
    scale = np.maximum(np.asarray(std, dtype=np.float64), 1e-6)
    if center.shape != scale.shape or center.shape[-1] != raw.shape[-1]:
        raise ValueError("action moments must match the action dimension.")
    return (raw - center) / scale


def train_action_moments(actions: Any, n_train: int, *, sealed_start: int) -> tuple[np.ndarray, np.ndarray]:
    """Moments on a train prefix that stops before the sealed test."""
    array = np.asarray(actions)
    if int(n_train) >= int(sealed_start):
        raise ValueError("action moments must stop before the sealed test prefix.")
    if int(sealed_start) > array.shape[0]:
        raise ValueError("sealed test start is past the dump.")
    return population_action_moments(array, int(n_train))


def check_dump_consistency(
    *,
    action_path: Path,
    observation_path: Path,
    n_episodes: int,
    n_train: int,
    sealed_start: int,
    expected_action_shape: tuple[int, ...],
    expected_observation_shape: tuple[int, ...],
) -> dict[str, Any]:
    """Compare dump headers and train-prefix moments with the protocol."""
    problems: list[str] = []
    action_shape, action_dtype = npy_shape_and_dtype(action_path)
    observation_shape, observation_dtype = npy_shape_and_dtype(observation_path)
    if tuple(action_shape) != tuple(expected_action_shape):
        problems.append(f"actions shape {action_shape} != {tuple(expected_action_shape)}.")
    if tuple(observation_shape) != tuple(expected_observation_shape):
        problems.append(f"observations shape {observation_shape} != {tuple(expected_observation_shape)}.")
    if action_dtype != "<f4":
        problems.append(f"actions dtype {action_dtype} is not float32.")
    if observation_dtype != "|u1":
        problems.append(f"observations dtype {observation_dtype} is not uint8.")
    if not 0 < int(n_train) < int(sealed_start) <= int(n_episodes):
        problems.append("train prefix is empty or reaches the sealed test.")
    moments: dict[str, list[float]] = {}
    if not problems and action_shape[0] == int(n_episodes):
        actions = np.load(action_path)
        mean, std = train_action_moments(actions, int(n_train), sealed_start=int(sealed_start))
        moments = {"mean": mean.tolist(), "std": std.tolist()}
    return {
        "ok": not problems,
        "problems": problems,
        "action_shape": list(action_shape),
        "action_dtype": action_dtype,
        "observation_shape": list(observation_shape),
        "observation_dtype": observation_dtype,
        "n_train_episodes": int(n_train),
        "sealed_test_start": int(sealed_start),
        "uses_validation_or_test": False,
        "action_moments": moments,
    }


def check_environment(spec: Any, expected: dict[str, Any]) -> dict[str, Any]:
    """The loaded integrator must be the predeclared high-excitation config."""
    actual = {
        "environment_id": spec.environment_id,
        "action_gain": float(spec.mpm.action_gain),
        "damping": float(spec.mpm.damping),
        "command_hold": int(spec.command_hold),
        "img_size": int(spec.mpm.img_size),
        "action_dim": int(spec.mpm.action_dim),
        "in_channels": int(spec.mpm.in_channels),
    }
    problems = [
        f"{key}: loaded {actual[key]!r}, protocol {expected[key]!r}."
        for key in expected
        if actual[key] != expected[key]
    ]
    return {"ok": not problems, "problems": problems, "loaded": actual}


def goal_rng(task: str, seed: int) -> np.random.Generator:
    """RNG for one v2 goal. Independent of ``make_reachable_goal``."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}.")
    key = 1_000_003 * (int(seed) + 17) + 97 * TASKS.index(task)
    return np.random.default_rng(key)


def material_for_seed(task: str, seed: int) -> tuple[str, float]:
    """Cycle stiffness and geometry. Bar orientation stays a bar."""
    from scripts.generate_trajectories import GEOMETRIES, STIFFNESS_E

    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}.")
    stiffness = float(STIFFNESS_E[int(seed) % len(STIFFNESS_E)])
    if task == "bar_orientation":
        return "bar", stiffness
    geometry = GEOMETRIES[(int(seed) // len(STIFFNESS_E)) % len(GEOMETRIES)]
    return geometry, stiffness


def classify_goal(
    *,
    initial_distance: float,
    ambiguous: bool,
    nonfinite: bool,
    boundary_fraction: float,
    min_distance: float,
    boundary_limit: float,
) -> str:
    """First matching predeclared status. Ready is the only scorable state."""
    if nonfinite:
        return "simulation_nonfinite"
    if float(boundary_fraction) > float(boundary_limit):
        return "pressed_into_boundary"
    if ambiguous:
        return "observationally_ambiguous"
    if not np.isfinite(initial_distance) or float(initial_distance) < float(min_distance):
        return "goal_motion_below_floor"
    return "ready"


def boundary_fraction(positions: Any) -> float:
    """Share of particles sitting on the integrator's position clip."""
    cloud = np.asarray(positions, dtype=np.float64)
    pinned = np.any((cloud <= 0.021) | (cloud >= 0.979), axis=1)
    return float(np.mean(pinned))


def _offset_bar_contact(action: np.ndarray, offset: float) -> np.ndarray:
    updated = np.array(action, dtype=np.float32, copy=True)
    force = updated[2:4].astype(np.float64)
    norm = float(np.linalg.norm(force))
    direction = np.array([-force[1], force[0]], dtype=np.float64)
    if norm > 1e-8:
        direction /= norm
    else:
        direction = np.array([0.0, 1.0], dtype=np.float64)
    contact = updated[:2].astype(np.float64) + float(offset) * direction
    updated[:2] = np.clip(contact, 0.08, 0.92).astype(np.float32)
    return updated


def make_benchmark_goal(
    task: str,
    seed: int,
    *,
    mpm: Any,
    scripted_steps: int,
    goal_hold: int,
    bar_contact_offset: float,
    min_initial_distance: float,
    boundary_limit: float,
    action_lower: Any | None = None,
    action_upper: Any | None = None,
) -> dict[str, Any]:
    """Start state and a goal reached by in-distribution scripted pushes.

    The returned simulator is the start state. ``scripted_actions`` replay
    to ``goal_positions``. ``planner_view`` omits those actions.
    """
    from scripts.generate_trajectories import MLSMPM2D, apply_action_frames, render_rgb, sample_action, sample_geometry

    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}.")
    if int(scripted_steps) < 1 or int(goal_hold) < 1:
        raise ValueError("scripted_steps and goal_hold must be >= 1.")
    geometry, stiffness = material_for_seed(task, seed)
    rng = goal_rng(task, seed)
    sim = MLSMPM2D(mpm)
    sim.reset(sample_geometry(geometry, mpm.particle_spacing, rng), stiffness)
    start_positions = sim.x.copy()
    region = designated_region(start_positions)
    start_frame = render_rgb(sim.x, sim.v, mpm.img_size, mpm.render_sigma)
    branch = sim.clone()
    actions: list[np.ndarray] = []
    # Match generate_episode: draw once, then redraw whenever t % hold == 0,
    # which includes the first step.
    current = sample_action(rng, branch.x, mpm.action_dim)
    for step in range(int(scripted_steps)):
        if step % int(goal_hold) == 0:
            current = sample_action(rng, branch.x, mpm.action_dim)
            if task == "bar_orientation":
                current = _offset_bar_contact(current, bar_contact_offset)
            if action_lower is not None and action_upper is not None:
                current = clip_action(current, action_lower, action_upper).astype(np.float32)
        actions.append(np.array(current, dtype=np.float32, copy=True))
        apply_action_frames(branch, actions[-1], 1)
    goal_positions = branch.x.copy()
    goal_frame = render_rgb(branch.x, branch.v, mpm.img_size, mpm.render_sigma)
    initial = task_distance(task, start_positions, goal_positions, region)
    nonfinite = not np.all(np.isfinite(goal_positions)) or not np.all(np.isfinite(branch.v))
    status = classify_goal(
        initial_distance=initial,
        ambiguous=bool(np.array_equal(start_frame, goal_frame)),
        nonfinite=bool(nonfinite),
        boundary_fraction=boundary_fraction(goal_positions),
        min_distance=float(min_initial_distance),
        boundary_limit=float(boundary_limit),
    )
    return {
        "task": task,
        "seed": int(seed),
        "geometry": geometry,
        "stiffness": float(stiffness),
        "sim": sim,
        "start_snapshot": sim.snapshot(),
        "goal_positions": goal_positions,
        "region": region,
        "start_frame": start_frame,
        "goal_frame": goal_frame,
        "scripted_actions": np.stack(actions, axis=0),
        "scripted_steps": int(scripted_steps),
        "initial_distance": float(initial),
        "goal_status": status,
        "observationally_ambiguous": status == "observationally_ambiguous",
        "boundary_fraction": boundary_fraction(goal_positions),
    }


def planner_view(spec: dict[str, Any]) -> dict[str, Any]:
    """Fields a controller may see. The script that built the goal is absent."""
    return {key: spec[key] for key in PLANNER_KEYS}


def replay_scripted(spec: dict[str, Any]) -> np.ndarray:
    """Particle positions after replaying the stored script from the start."""
    from scripts.generate_trajectories import apply_action_frames

    branch = spec["sim"].clone()
    branch.restore(spec["start_snapshot"])
    for action in spec["scripted_actions"]:
        apply_action_frames(branch, action, 1)
    return branch.x.copy()


def normalized_progress(initial_distance: float, final_distance: float) -> float:
    """One means the goal was reached. Negative means the state moved away."""
    initial = float(initial_distance)
    final = float(final_distance)
    if not np.isfinite(initial) or not np.isfinite(final) or initial <= 0.0:
        raise ValueError("progress needs a positive finite initial distance.")
    return (initial - final) / initial


def clip_action(action: Any, lower: Any, upper: Any) -> np.ndarray:
    values = np.asarray(action, dtype=np.float64).reshape(-1)
    return np.clip(values, np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64))


def select_oracle_development_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Freeze one search config from development oracle rows.

    Validation, final, and test rows raise. A zero success rate is still a
    selection: the rule records that the oracle cleared no scored goal.
    """
    leaked = [row for row in rows if str(row.get("split_role")) in SEALED_SPLIT_ROLES]
    if leaked:
        raise ValueError("CEM selection must not read validation, final, or test rows.")
    development = [
        row
        for row in rows
        if str(row.get("split_role")) == "development" and str(row.get("controller")) == "oracle"
    ]
    if not development:
        return {
            "selected_config": None,
            "selection_status": "no_development_oracle_rows",
            "oracle_clears_any_development_goal": False,
            "validation_rows_read": False,
            "final_rows_read": False,
            "candidates": [],
        }
    names = sorted({str(row["config"]) for row in development})
    candidates = []
    for name in names:
        group = [row for row in development if row["config"] == name]
        scored = [row for row in group if row["scored"]]
        successes = [row for row in scored if row["success"]]
        ratios = [float(row["normalized_final_error"]) for row in scored]
        costs = [float(row["cumulative_cost"]) for row in scored]
        population = int(group[0]["population"])
        iterations = int(group[0]["n_iterations"])
        rate = None if not scored else len(successes) / len(scored)
        candidates.append(
            {
                "config": name,
                "n_episodes": len(group),
                "n_scored": len(scored),
                "n_success": len(successes),
                "success_rate": rate,
                "normalized_final_error_mean": None if not ratios else float(np.mean(ratios)),
                "cumulative_cost_mean": None if not costs else float(np.mean(costs)),
                "normalized_progress_mean": None
                if not scored
                else float(np.mean([float(row["normalized_progress"]) for row in scored])),
                "population": population,
                "n_iterations": iterations,
            }
        )

    def sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        rate = item["success_rate"]
        ratio = item["normalized_final_error_mean"]
        cost = item["cumulative_cost_mean"]
        return (
            float("inf") if rate is None else -float(rate),
            float("inf") if ratio is None else float(ratio),
            float("inf") if cost is None else float(cost),
            int(item["population"]) * int(item["n_iterations"]),
            str(item["config"]),
        )

    candidates.sort(key=sort_key)
    winner = candidates[0]
    clears = bool(winner["success_rate"] is not None and winner["n_success"] > 0)
    return {
        "selected_config": winner["config"],
        "selection_status": "selected_on_development_oracle",
        "oracle_clears_any_development_goal": clears,
        "oracle_success_rate": winner["success_rate"],
        "validation_rows_read": False,
        "final_rows_read": False,
        "learned_controllers_ran": False,
        "candidates": candidates,
    }


def diagnose_oracle(oracle_rows: list[dict[str, Any]], feasibility_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate an unreachable goal rule from a search that missed a reachable goal."""
    ready = [row for row in feasibility_rows if row.get("goal_status") == "ready" and row.get("scored")]
    scripted_rate = None if not ready else float(np.mean([bool(row["success"]) for row in ready]))
    by_config = []
    for name in sorted({str(row["config"]) for row in oracle_rows}):
        group = [row for row in oracle_rows if row["config"] == name and row["scored"]]
        by_config.append(
            {
                "config": name,
                "n_scored": len(group),
                "success_rate": None if not group else float(np.mean([bool(row["success"]) for row in group])),
                "normalized_progress_mean": None
                if not group
                else float(np.mean([float(row["normalized_progress"]) for row in group])),
                "statuses": _status_counts(row for row in oracle_rows if row["config"] == name),
            }
        )
    by_task: dict[str, list[float]] = {}
    for row in feasibility_rows:
        by_task.setdefault(str(row["task"]), []).append(float(row["initial_distance"]))
    task_scale = {
        task: {"n": len(values), "initial_distance_median": float(np.median(values)), "initial_distance_min": float(min(values))}
        for task, values in sorted(by_task.items())
    }
    if not ready:
        interpretation = "No development goal was scorable, so CEM success is not informative."
    elif scripted_rate is not None and scripted_rate < 1.0:
        interpretation = "The script that built a ready goal did not meet the success rule when replayed."
    elif by_config and all(item["success_rate"] in (0.0, None) for item in by_config):
        interpretation = (
            "Ready goals are reachable by their scripted pushes, and neither predeclared "
            "search succeeded on a scored development goal."
        )
    else:
        interpretation = (
            "Ready goals are reachable by their scripted pushes. The frozen search "
            "recovers some of them under the closed-loop CEM budget and misses others."
        )
    return {
        "scripted_open_loop_success_rate_on_ready_goals": scripted_rate,
        "n_ready_goals": len(ready),
        "by_config": by_config,
        "initial_distance_by_task": task_scale,
        "interpretation": interpretation,
    }


def summarize_controller(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Means over scored rows. Unscored rows stay in the status counts."""
    scored = [row for row in rows if row["scored"]]
    successes = [row for row in scored if row["success"]]

    def _mean(key: str) -> float | None:
        values = [float(row[key]) for row in scored if row.get(key) is not None]
        return None if not values else float(np.mean(values))

    return {
        "n_episodes": len(rows),
        "n_scored": len(scored),
        "n_unscored": len(rows) - len(scored),
        "n_success": len(successes),
        "success_rate": None if not scored else len(successes) / len(scored),
        "normalized_progress_mean": _mean("normalized_progress"),
        "normalized_final_error_mean": _mean("normalized_final_error"),
        "final_distance_mean": _mean("final_distance"),
        "cumulative_cost_mean": _mean("cumulative_cost"),
        "planning_runtime_s_mean": _mean("planning_runtime_s"),
        "actions_to_success_mean": None
        if not successes
        else float(np.mean([int(row["actions_to_success"]) for row in successes if row["actions_to_success"] is not None])),
        "statuses": _status_counts(rows),
    }


def closed_loop_metrics(spec: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Physical metrics for one executed episode. Unready goals are not scored."""
    ready = spec["goal_status"] == "ready"
    scored = bool(ready and result["scored"])
    initial = float(spec["initial_distance"])
    final = float(result["final_distance"]) if scored else None
    progress = normalized_progress(initial, final) if scored and final is not None else None
    threshold = None if not ready or result.get("success_distance") is None else float(result["success_distance"])
    return {
        "goal_status": spec["goal_status"],
        "status": result["status"] if ready else spec["goal_status"],
        "scored": scored,
        "success": bool(result["success"]) if scored else None,
        "initial_distance": initial,
        "final_distance": final,
        "normalized_progress": progress,
        "normalized_final_error": None if final is None else final / initial,
        "success_distance": threshold,
        "cumulative_cost": float(result["cumulative_cost"]) if scored else None,
        "planning_runtime_s": float(result["planning_runtime_s"]) if scored else 0.0,
        "actions_to_success": result["actions_to_success"] if scored and result["success"] else None,
        "n_actions": len(result["actions"]) if ready else 0,
        "actions": [np.asarray(action, dtype=np.float64).tolist() for action in result["actions"]] if ready else [],
        "distances": [float(value) for value in result.get("distances") or []] if ready else [],
        "failure_status": None if scored and result["success"] else (result["status"] if ready else spec["goal_status"]),
        "error": result.get("error"),
    }


def _status_counts(rows: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row["status"])
        counts[key] = counts.get(key, 0) + 1
    return counts

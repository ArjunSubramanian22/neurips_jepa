#!/usr/bin/env python3
"""Planning benchmark v2.

Smoke and oracle development do not score validation or final seeds.
CEM selection reads development oracle rows only. Learned checkpoints are
not loaded during selection.

    python3.13 scripts/run_planning_benchmark_v2.py --role smoke
    python3.13 scripts/run_planning_benchmark_v2.py --role development
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_trajectories import apply_action_frames, render_rgb
from src.environments import environment_from_dict
from src.mpc import heuristic_push, oracle_propose, random_action, run_closed_loop
from src.planning_tasks import task_distance
from src.planning_v2 import (
    assert_disjoint_splits,
    check_dump_consistency,
    check_environment,
    clip_action,
    closed_loop_metrics,
    diagnose_oracle,
    make_benchmark_goal,
    planner_view,
    select_oracle_development_config,
    summarize_controller,
)
from src.registry import to_jsonable

PROTOCOL_PATH = ROOT / "configs/experiments/planning_benchmark_v2.yaml"
RUN_ROOT = ROOT / "experiments/runs/planning_benchmark_v2"


class _SimWorld:
    def __init__(self, sim: object) -> None:
        self.sim = sim

    def snapshot(self) -> dict:
        return self.sim.snapshot()

    def restore(self, snap: dict) -> None:
        self.sim.restore(snap)

    def step_action(self, action: np.ndarray) -> None:
        apply_action_frames(self.sim, np.asarray(action, dtype=np.float32), 1)


def load_protocol() -> dict[str, Any]:
    protocol = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("select_on_test"):
        raise SystemExit("refusing a planning protocol that selects on test.")
    if protocol.get("experiment_id") != "planning_benchmark_v2":
        raise SystemExit("this runner only executes planning_benchmark_v2.")
    assert_disjoint_splits(protocol["splits"])
    task = protocol["task"]
    if int(task["horizon"]) != int(task["max_env_steps"]) or int(task["scripted_steps"]) != int(task["max_env_steps"]):
        raise SystemExit("horizon, scripted_steps, and max_env_steps must match so the script is in budget.")
    return protocol


def protocol_sha256() -> str:
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def seeds_for_role(protocol: dict[str, Any], role: str) -> list[int]:
    if role == "final":
        raise SystemExit(
            "final seeds are sealed. This runner does not score them and does not use them to choose CEM."
        )
    if role not in protocol["splits"]:
        raise SystemExit(f"unknown role {role!r}.")
    return [int(seed) for seed in protocol["splits"][role]]


def cem_from(protocol: dict[str, Any], search: dict[str, Any]) -> dict[str, Any]:
    task = protocol["task"]
    init = protocol["cem_init"]
    return {
        "mean": np.asarray(init["mean"], dtype=np.float64),
        "std": np.asarray(init["std"], dtype=np.float64),
        "horizon": int(task["horizon"]),
        "population": int(search["population"]),
        "n_iterations": int(search["n_iterations"]),
        "elite_fraction": float(init["elite_fraction"]),
        "action_dim": int(protocol["expected_environment"]["action_dim"]),
        "lower": np.asarray(protocol["action_bounds"]["lower"], dtype=np.float64),
        "upper": np.asarray(protocol["action_bounds"]["upper"], dtype=np.float64),
        "temporal_smooth": float(init["temporal_smooth"]),
    }


def verify_consistency(protocol: dict[str, Any]) -> tuple[dict[str, Any], Any, np.ndarray, np.ndarray]:
    spec = environment_from_dict(yaml.safe_load((ROOT / protocol["environment_config"]).read_text(encoding="utf-8")))
    environment = check_environment(spec, protocol["expected_environment"])
    dump = check_dump_consistency(
        action_path=ROOT / protocol["action_dump"],
        observation_path=ROOT / protocol["observation_dump"],
        n_episodes=int(protocol["n_dump_episodes"]),
        n_train=int(protocol["n_train_episodes"]),
        sealed_start=int(protocol["sealed_test_start"]),
        expected_action_shape=tuple(protocol["expected_action_shape"]),
        expected_observation_shape=tuple(protocol["expected_observation_shape"]),
    )
    report = {"environment": environment, "dump": dump, "protocol_sha256": protocol_sha256()}
    if not environment["ok"] or not dump["ok"]:
        raise SystemExit("consistency check failed:\n" + json.dumps(report, indent=2))
    mean = np.asarray(dump["action_moments"]["mean"], dtype=np.float64)
    std = np.asarray(dump["action_moments"]["std"], dtype=np.float64)
    return report, spec, mean, std


def _goal(protocol: dict[str, Any], spec: Any, task: str, seed: int) -> dict[str, Any]:
    task_cfg = protocol["task"]
    return make_benchmark_goal(
        task,
        seed,
        mpm=spec.mpm,
        scripted_steps=int(task_cfg["scripted_steps"]),
        goal_hold=int(task_cfg["goal_hold"]),
        bar_contact_offset=float(task_cfg["bar_contact_offset"]),
        min_initial_distance=float(task_cfg["min_initial_distance"][task]),
        boundary_limit=float(task_cfg["boundary_fraction_limit"]),
        action_lower=protocol["action_bounds"]["lower"],
        action_upper=protocol["action_bounds"]["upper"],
    )


def _execute(spec_goal: dict[str, Any], propose: Any, protocol: dict[str, Any]) -> dict[str, Any]:
    if spec_goal["goal_status"] != "ready":
        return closed_loop_metrics(
            spec_goal,
            {
                "status": spec_goal["goal_status"],
                "scored": False,
                "success": False,
                "final_distance": spec_goal["initial_distance"],
                "success_distance": None,
                "cumulative_cost": 0.0,
                "planning_runtime_s": 0.0,
                "actions_to_success": None,
                "actions": [],
                "error": None,
            },
        )
    sim = spec_goal["sim"]
    sim.restore(spec_goal["start_snapshot"])
    world = _SimWorld(sim)
    fraction = float(protocol["task"]["success_fraction_of_initial"])
    initial = float(spec_goal["initial_distance"])
    threshold = fraction * initial

    def step(action: np.ndarray) -> None:
        world.step_action(action)

    result = run_closed_loop(
        propose,
        step,
        lambda: task_distance(spec_goal["task"], sim.x, spec_goal["goal_positions"], spec_goal["region"]),
        initial_distance=initial,
        max_steps=int(protocol["task"]["max_env_steps"]),
        success_distance=threshold,
        ambiguous=False,
    )
    return closed_loop_metrics(spec_goal, result)


def _base_row(protocol: dict[str, Any], role: str, goal: dict[str, Any], controller: str, config: str | None, search: dict[str, Any] | None) -> dict[str, Any]:
    visible = planner_view(goal)
    row = {
        "experiment_id": protocol["experiment_id"],
        "role": role,
        "split_role": "development" if role == "development" else role,
        "used_for_cem_selection": role == "development" and controller == "oracle",
        "config": config,
        "controller": controller,
        "diagnostic": controller in protocol["diagnostic_controllers"],
        "task": goal["task"],
        "seed": goal["seed"],
        "geometry": goal["geometry"],
        "stiffness": goal["stiffness"],
        "boundary_fraction": goal["boundary_fraction"],
        "information": protocol["information"][controller],
        "planner_saw_scripted_actions": "scripted_actions" in visible,
        "environment_id": protocol["expected_environment"]["environment_id"],
        "population": None if search is None else int(search["population"]),
        "n_iterations": None if search is None else int(search["n_iterations"]),
        "horizon": int(protocol["task"]["horizon"]),
        "max_env_steps": int(protocol["task"]["max_env_steps"]),
    }
    return row


def _scripted_propose(goal: dict[str, Any], lower: np.ndarray, upper: np.ndarray):
    actions = [clip_action(action, lower, upper) for action in goal["scripted_actions"]]
    cursor = {"index": 0}

    def propose(_warm: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, float]:
        action = actions[min(cursor["index"], len(actions) - 1)]
        cursor["index"] += 1
        plan = np.repeat(action.reshape(1, -1), len(actions), axis=0)
        return action, plan, 0.0

    return propose


def run_goals(
    protocol: dict[str, Any],
    *,
    role: str,
    seeds: list[int],
    tasks: list[str],
    controllers: list[str],
    searches: list[dict[str, Any]],
    env_spec: Any,
    action_mean: np.ndarray,
) -> list[dict[str, Any]]:
    lower = np.asarray(protocol["action_bounds"]["lower"], dtype=np.float64)
    upper = np.asarray(protocol["action_bounds"]["upper"], dtype=np.float64)
    goals = {(task, seed): _goal(protocol, env_spec, task, seed) for task in tasks for seed in seeds}
    rows: list[dict[str, Any]] = []
    for task_index, task in enumerate(tasks):
        for seed in seeds:
            goal = goals[(task, seed)]
            if "scripted_open_loop" in controllers:
                propose = _scripted_propose(goal, lower, upper)
                metrics = _execute(goal, propose, protocol)
                row = _base_row(protocol, role, goal, "scripted_open_loop", None, None)
                row.update(metrics)
                rows.append(row)
                print(f"scripted_open_loop {task} seed {seed}: {row['status']}", flush=True)
            for search in searches:
                cem = cem_from(protocol, search)
                for controller in controllers:
                    if controller == "scripted_open_loop":
                        continue
                    if controller == "learned":
                        raise SystemExit("learned controllers stay unrun until a frozen CEM config exists and a later command asks for them.")
                    rng = np.random.default_rng(50_000_003 * int(seed) + 19 * task_index + 23 * int(search["population"]))
                    goal["sim"].restore(goal["start_snapshot"])

                    def random_propose(_warm, rng=rng):
                        action = random_action(rng, lower, upper)
                        return action, np.repeat(action.reshape(1, -1), cem["horizon"], axis=0), 0.0

                    def mean_propose(_warm, action_mean=action_mean):
                        action = clip_action(action_mean, lower, upper)
                        return action, np.repeat(action.reshape(1, -1), cem["horizon"], axis=0), 0.0

                    def heuristic_propose(_warm, goal=goal):
                        action = clip_action(heuristic_push(goal["sim"].x, goal["goal_positions"]), lower, upper)
                        return action, np.repeat(action.reshape(1, -1), cem["horizon"], axis=0), 0.0

                    def oracle_call(warm, goal=goal, rng=rng, cem=cem):
                        world = _SimWorld(goal["sim"])
                        return oracle_propose(
                            world,
                            lambda item: task_distance(task, item.sim.x, goal["goal_positions"], goal["region"]),
                            cem,
                            rng,
                            warm,
                        )

                    propose = {
                        "random": random_propose,
                        "mean_action": mean_propose,
                        "heuristic": heuristic_propose,
                        "oracle": oracle_call,
                    }[controller]
                    metrics = _execute(goal, propose, protocol)
                    row = _base_row(protocol, role, goal, controller, str(search["name"]), search)
                    row.update(metrics)
                    rows.append(row)
                    print(f"{controller} {search['name']} {task} seed {seed}: {row['status']}", flush=True)
    return rows


def _write(directory: Path, name: str, payload: Any) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(to_jsonable(payload), indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(to_jsonable(row)) + "\n")


def _summary(protocol: dict[str, Any], role: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["controller"]), str(row["config"])), []).append(row)
    return {
        "experiment_id": protocol["experiment_id"],
        "role": role,
        "protocol_sha256": protocol_sha256(),
        "validation_rows_read": False,
        "final_rows_read": False,
        "learned_controllers_ran": False,
        "controllers": {
            f"{controller}:{config}": summarize_controller(group) for (controller, config), group in sorted(grouped.items())
        },
    }


def run_smoke(protocol: dict[str, Any], env_spec: Any, action_mean: np.ndarray) -> None:
    out = RUN_ROOT / "smoke"
    rows = run_goals(
        protocol,
        role="smoke",
        seeds=seeds_for_role(protocol, "smoke"),
        tasks=list(protocol["tasks"]),
        controllers=["scripted_open_loop", "random", "mean_action", "heuristic", "oracle"],
        searches=[protocol["smoke_search"]],
        env_spec=env_spec,
        action_mean=action_mean,
    )
    _write_jsonl(out / "episodes.jsonl", rows)
    payload = _summary(protocol, "smoke", rows)
    payload["used_for_cem_selection"] = False
    _write(out, "summary.json", payload)


def run_development(protocol: dict[str, Any], env_spec: Any, action_mean: np.ndarray) -> None:
    out = RUN_ROOT / "development_oracle"
    if (out / "episodes.jsonl").is_file():
        raise SystemExit(f"refusing to overwrite {out}. Development oracle output already exists.")
    rows = run_goals(
        protocol,
        role="development",
        seeds=seeds_for_role(protocol, "development"),
        tasks=list(protocol["tasks"]),
        controllers=["scripted_open_loop", "oracle"],
        searches=list(protocol["cem_grid"]),
        env_spec=env_spec,
        action_mean=action_mean,
    )
    _write_jsonl(out / "episodes.jsonl", rows)
    _write(out, "summary.json", _summary(protocol, "development", rows))
    selection = select_oracle_development_config(rows)
    selection["protocol_sha256"] = protocol_sha256()
    selection["selection_rule"] = protocol["selection_rule"]
    chosen = next(item for item in protocol["cem_grid"] if item["name"] == selection["selected_config"])
    selection["frozen_search"] = chosen
    selection["frozen_task"] = protocol["task"]
    selection["frozen_action_bounds"] = protocol["action_bounds"]
    selection["frozen_cem_init"] = protocol["cem_init"]
    feasibility = [row for row in rows if row["controller"] == "scripted_open_loop"]
    oracle_rows = [row for row in rows if row["controller"] == "oracle"]
    diagnosis = diagnose_oracle(oracle_rows, feasibility)
    _write(out, "selection.json", selection)
    _write(RUN_ROOT, "cem_freeze.json", selection)
    _write(RUN_ROOT, "diagnosis.json", diagnosis)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Planning benchmark v2.")
    parser.add_argument("--role", choices=("smoke", "development", "validation", "final"), required=True)
    args = parser.parse_args(argv)
    if args.role == "final":
        raise SystemExit(
            "final seeds are sealed. This runner does not score them and does not use them to choose CEM."
        )
    if args.role == "validation":
        raise SystemExit(
            "validation is not run by this pass. The frozen config must be chosen from development first."
        )
    protocol = load_protocol()
    consistency, env_spec, action_mean, _std = verify_consistency(protocol)
    _write(RUN_ROOT, "consistency.json", consistency)
    if args.role == "smoke":
        run_smoke(protocol, env_spec, action_mean)
        return
    if args.role == "development":
        run_development(protocol, env_spec, action_mean)
        return
    raise SystemExit(f"unhandled role {args.role!r}.")


if __name__ == "__main__":
    main()

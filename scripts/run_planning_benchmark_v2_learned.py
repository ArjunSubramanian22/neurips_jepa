#!/usr/bin/env python3
"""Validation evaluation of high-excitation world models under the frozen v2 CEM.

Does not read final seeds and does not rewrite the oracle freeze.

    python3.13 scripts/run_planning_benchmark_v2_learned.py --role smoke
    python3.13 scripts/run_planning_benchmark_v2_learned.py --role validation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_trajectories import render_rgb
from scripts.run_planning_benchmark_v2 import (
    RUN_ROOT,
    _execute,
    _goal,
    _scripted_propose,
    load_protocol,
    verify_consistency,
)
from src.mpc import heuristic_push, learned_propose, oracle_propose, random_action
from src.planning import cem_plan_sequence
from src.planning_tasks import task_distance
from src.planning_v2 import clip_action, normalize_actions, planner_view
from src.planning_v2_learned import (
    checkpoint_family_ok,
    choose_qualitative_episode,
    diagnose_learned,
    encode_planning_frame,
    family_horizon_summary,
    paired_bootstrap,
    paired_goal_means,
    planner_rng,
    regret_against,
    rssm_stochastic_cost,
    select_family_highlight,
)
from src.registry import to_jsonable
from src.train import load_model_from_checkpoint

LEARNED_PROTOCOL = ROOT / "configs/experiments/planning_benchmark_v2_learned.yaml"
OUT = RUN_ROOT / "learned_validation"


def load_learned_protocol() -> dict[str, Any]:
    protocol = yaml.safe_load(LEARNED_PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("select_on_test") or protocol.get("is_test_set"):
        raise SystemExit("refusing a learned protocol that selects on or claims a test set.")
    if int(protocol["primary_horizon"]) not in [int(value) for value in protocol["horizons"]]:
        raise SystemExit("primary horizon must be one of the evaluated horizons.")
    return protocol


def load_freeze(protocol: dict[str, Any]) -> dict[str, Any]:
    freeze = json.loads((ROOT / protocol["freeze"]).read_text(encoding="utf-8"))
    if freeze.get("selected_config") != "search_v1":
        raise SystemExit("learned evaluation requires the frozen search_v1 budget.")
    if freeze.get("validation_rows_read") or freeze.get("final_rows_read"):
        raise SystemExit("freeze file says held-out rows were already read during CEM selection.")
    return freeze


def cem_for_horizon(parent: dict[str, Any], freeze: dict[str, Any], horizon: int) -> dict[str, Any]:
    search = freeze["frozen_search"]
    init = parent["cem_init"]
    return {
        "mean": np.asarray(init["mean"], dtype=np.float64),
        "std": np.asarray(init["std"], dtype=np.float64),
        "horizon": int(horizon),
        "population": int(search["population"]),
        "n_iterations": int(search["n_iterations"]),
        "elite_fraction": float(init["elite_fraction"]),
        "action_dim": int(parent["expected_environment"]["action_dim"]),
        "lower": np.asarray(parent["action_bounds"]["lower"], dtype=np.float64),
        "upper": np.asarray(parent["action_bounds"]["upper"], dtype=np.float64),
        "temporal_smooth": float(init["temporal_smooth"]),
    }


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _numpy_encode(model: Any, frame: np.ndarray, device: torch.device, *, target: bool) -> np.ndarray:
    return encode_planning_frame(model, frame, device, target=target).detach().cpu().numpy()


def _jepa_rollout(model: Any, device: torch.device):
    def rollout(latent: np.ndarray, actions: np.ndarray) -> np.ndarray:
        state = torch.as_tensor(np.asarray(latent), dtype=torch.float32, device=device)
        if state.ndim == 1:
            state = state.unsqueeze(0).expand(actions.shape[0], -1)
        command = torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=device)
        with torch.no_grad():
            return model.rollout(state, command).detach().cpu().numpy()

    return rollout


def _current_frame(goal: dict[str, Any]) -> np.ndarray:
    sim = goal["sim"]
    return render_rgb(sim.x, sim.v, sim.cfg.img_size, sim.cfg.render_sigma)


def _row(
    parent: dict[str, Any],
    goal: dict[str, Any],
    metrics: dict[str, Any],
    *,
    split_role: str,
    family: str,
    controller: str,
    horizon: int,
    training_seed: int | None,
    information: str,
    population: int,
    n_iterations: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    visible = planner_view(goal)
    payload = {
        "experiment_id": "planning_benchmark_v2_learned",
        "split_role": split_role,
        "used_for_cem_selection": False,
        "family": family,
        "controller": controller,
        "task": goal["task"],
        "goal_seed": int(goal["seed"]),
        "training_seed": training_seed,
        "horizon": int(horizon),
        "max_env_steps": int(parent["task"]["max_env_steps"]),
        "population": int(population),
        "n_iterations": int(n_iterations),
        "information": information,
        "planner_saw_scripted_actions": "scripted_actions" in visible,
        "geometry": goal["geometry"],
        "stiffness": goal["stiffness"],
    }
    payload.update(metrics)
    if extra:
        payload.update(extra)
    return payload


def _physical_controllers(
    parent: dict[str, Any],
    freeze: dict[str, Any],
    goal: dict[str, Any],
    horizon: int,
    action_mean: np.ndarray,
    *,
    split_role: str,
) -> list[dict[str, Any]]:
    lower = np.asarray(parent["action_bounds"]["lower"], dtype=np.float64)
    upper = np.asarray(parent["action_bounds"]["upper"], dtype=np.float64)
    cem = cem_for_horizon(parent, freeze, horizon)
    population = int(freeze["frozen_search"]["population"])
    iterations = int(freeze["frozen_search"]["n_iterations"])
    rows = []
    scripted = _execute(goal, _scripted_propose(goal, lower, upper), parent)
    rows.append(
        _row(
            parent,
            goal,
            scripted,
            split_role=split_role,
            family="scripted_open_loop",
            controller="scripted_open_loop",
            horizon=horizon,
            training_seed=None,
            information="diagnostic_privileged_script",
            population=population,
            n_iterations=iterations,
        )
    )
    random_rng = np.random.default_rng(90_000_019 * int(goal["seed"]) + 997 * int(horizon))
    oracle_rng = planner_rng(goal["seed"], goal["task"], horizon)

    def random_propose(_warm, rng=random_rng):
        action = random_action(rng, lower, upper)
        return action, np.repeat(action.reshape(1, -1), cem["horizon"], axis=0), 0.0

    def mean_propose(_warm):
        action = clip_action(action_mean, lower, upper)
        return action, np.repeat(action.reshape(1, -1), cem["horizon"], axis=0), 0.0

    def heuristic_propose(_warm, goal=goal):
        action = clip_action(heuristic_push(goal["sim"].x, goal["goal_positions"]), lower, upper)
        return action, np.repeat(action.reshape(1, -1), cem["horizon"], axis=0), 0.0

    def oracle_call(warm, goal=goal, rng=oracle_rng, cem=cem):
        from scripts.run_planning_benchmark_v2 import _SimWorld

        return oracle_propose(
            _SimWorld(goal["sim"]),
            lambda item: task_distance(goal["task"], item.sim.x, goal["goal_positions"], goal["region"]),
            cem,
            rng,
            warm,
        )

    for family, propose, information in (
        ("random", random_propose, "none"),
        ("mean_action", mean_propose, "training_split_mean_action"),
        ("heuristic", heuristic_propose, "particle_positions_and_goal_positions"),
        ("oracle", oracle_call, "true_simulator_and_goal_positions"),
    ):
        metrics = _execute(goal, propose, parent)
        rows.append(
            _row(
                parent,
                goal,
                metrics,
                split_role=split_role,
                family=family,
                controller=family,
                horizon=horizon,
                training_seed=None,
                information=information,
                population=population,
                n_iterations=iterations,
            )
        )
        print(f"{family} h{horizon} {goal['task']} goal {goal['seed']}: {rows[-1]['status']}", flush=True)
    print(f"scripted h{horizon} {goal['task']} goal {goal['seed']}: {rows[0]['status']}", flush=True)
    return rows


def _learned_rows(
    parent: dict[str, Any],
    learned: dict[str, Any],
    freeze: dict[str, Any],
    goal: dict[str, Any],
    horizon: int,
    model: Any,
    family_name: str,
    family: dict[str, Any],
    training_seed: int,
    device: torch.device,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    *,
    split_role: str,
) -> dict[str, Any]:
    cem = cem_for_horizon(parent, freeze, horizon)
    rng = planner_rng(goal["seed"], goal["task"], horizon)
    goal_frame = goal["goal_frame"]
    extra = {
        "action_normalization": "train_episodes_0_1440",
        "goal_encoder": "ema_target" if family["kind"] == "jepa" else "rssm_t0_posterior",
        "context_encoder": "online" if family["kind"] == "jepa" else "rssm_t0_posterior",
        "rssm_receives_goal_actions": False,
        "rssm_receives_goal_trajectory": False,
    }
    if family["kind"] == "rssm":
        extra["rssm_goal_representation"] = learned["rssm_interface"]["goal_representation"]
        extra["latent_geometry_matched_to_jepa"] = False
        goal_feature = encode_planning_frame(model, goal_frame, device, target=True)

        def propose(warm, model=model, goal_feature=goal_feature, cem=cem, rng=rng, goal=goal):
            current = encode_planning_frame(model, _current_frame(goal), device, target=False)
            mean = cem["mean"] if warm is None else warm

            def cost(samples: np.ndarray) -> np.ndarray:
                return rssm_stochastic_cost(model, current, goal_feature, normalize_actions(samples, action_mean, action_std))

            result = cem_plan_sequence(
                cost,
                mean,
                cem["std"],
                horizon=int(cem["horizon"]),
                population=int(cem["population"]),
                n_iterations=int(cem["n_iterations"]),
                elite_fraction=float(cem["elite_fraction"]),
                action_dim=int(cem["action_dim"]),
                lower=cem["lower"],
                upper=cem["upper"],
                temporal_smooth=float(cem["temporal_smooth"]),
                rng=rng,
            )
            return result["action"], result["sequence"], float(result["cost"])

        information = "current_image_goal_image_stochastic_t0_posterior"
    else:
        goal_latent = _numpy_encode(model, goal_frame, device, target=True)
        rollout = _jepa_rollout(model, device)

        def propose(warm, model=model, goal_latent=goal_latent, rollout=rollout, cem=cem, rng=rng, goal=goal):
            latent = _numpy_encode(model, _current_frame(goal), device, target=False)
            return learned_propose(
                latent,
                goal_latent,
                rollout,
                cem,
                rng,
                warm,
                action_mean=action_mean,
                action_std=action_std,
            )

        information = "current_image_online_and_goal_image_ema_target"
    metrics = _execute(goal, propose, parent)
    return _row(
        parent,
        goal,
        metrics,
        split_role=split_role,
        family=family_name,
        controller=f"{family_name}_s{training_seed}",
        horizon=horizon,
        training_seed=training_seed,
        information=information,
        population=int(freeze["frozen_search"]["population"]),
        n_iterations=int(freeze["frozen_search"]["n_iterations"]),
        extra=extra,
    )


def _analysis(learned: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [name for name, family in learned["families"].items() if family["eligible_for_highlight"]]
    highlight = select_family_highlight(rows, eligible=eligible, horizon=int(learned["primary_horizon"]))
    ready = {(str(row["task"]), int(row["goal_seed"])) for row in rows if row.get("goal_status") == "ready"}
    qualitative = choose_qualitative_episode(ready, learned["qualitative_episode_order"])
    summaries = family_horizon_summary(rows)
    paired = []
    for left_name, right_name in learned["paired"]["comparisons"]:
        for horizon in learned["horizons"]:
            result = paired_bootstrap(
                paired_goal_means(rows, left_name, int(horizon)),
                paired_goal_means(rows, right_name, int(horizon)),
                draws=int(learned["paired"]["draws"]),
                seed=int(learned["paired"]["seed"]),
            )
            result.update({"left": left_name, "right": right_name, "horizon": int(horizon), "outcome": "normalized_progress"})
            paired.append(result)
    diagnosis = diagnose_learned(summaries, primary_horizon=int(learned["primary_horizon"]))
    return {
        "highlight": highlight,
        "qualitative_episode": qualitative,
        "qualitative_training_seed": int(learned["qualitative_training_seed"]),
        "family_summaries": summaries,
        "paired_progress": paired,
        "diagnosis": diagnosis,
        "primary_horizon": int(learned["primary_horizon"]),
        "final_rows_read": False,
        "cem_config_changed": False,
    }


def _plot(analysis: dict[str, Any], rows: list[dict[str, Any]], learned: dict[str, Any], directory: Path) -> None:
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    families = ["scripted_open_loop", "oracle", "heuristic", "vicreg_action", "mse_action", "rssm", "vicreg_noaction", "random", "mean_action"]
    horizons = [int(value) for value in learned["horizons"]]
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    offsets = np.linspace(-0.28, 0.28, len(families))
    for offset, family in zip(offsets, families, strict=True):
        xs, ys, lows, highs = [], [], [], []
        for horizon in horizons:
            summary = next(
                (
                    row
                    for row in analysis["family_summaries"]
                    if row["family"] == family and int(row["horizon"]) == horizon and row["training_seed"] == "mean_over_seeds"
                ),
                None,
            )
            if summary is None:
                continue
            xs.append(horizon + offset)
            ys.append(summary["normalized_progress_mean"])
            low = summary.get("normalized_progress_low")
            high = summary.get("normalized_progress_high")
            if low is None or high is None:
                lows.append(0.0)
                highs.append(0.0)
            else:
                lows.append(summary["normalized_progress_mean"] - float(low))
                highs.append(float(high) - summary["normalized_progress_mean"])
        if xs:
            axis.errorbar(xs, ys, yerr=[lows, highs], fmt="o", markersize=4, capsize=2, label=family)
    axis.axhline(0.75, color="#444444", linewidth=0.8, linestyle="--", label="success threshold")
    axis.set_xticks(horizons)
    axis.set_xlabel("Planning horizon")
    axis.set_ylabel("Mean normalized progress")
    axis.set_title("Validation goals. Seeds averaged within a family.")
    axis.legend(frameon=False, fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(directory / "progress_by_horizon.png", dpi=140)
    figure.savefig(directory / "progress_by_horizon.pdf")
    plt.close(figure)
    # The full axis is set by RSSM's negative tail. The zoom is the same points.
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    for offset, family in zip(offsets, families, strict=True):
        xs, ys, lows, highs = [], [], [], []
        for horizon in horizons:
            summary = next(
                (
                    row
                    for row in analysis["family_summaries"]
                    if row["family"] == family and int(row["horizon"]) == horizon and row["training_seed"] == "mean_over_seeds"
                ),
                None,
            )
            if summary is None:
                continue
            xs.append(horizon + offset)
            ys.append(summary["normalized_progress_mean"])
            low = summary.get("normalized_progress_low")
            high = summary.get("normalized_progress_high")
            if low is None or high is None:
                lows.append(0.0)
                highs.append(0.0)
            else:
                lows.append(summary["normalized_progress_mean"] - float(low))
                highs.append(float(high) - summary["normalized_progress_mean"])
        if xs:
            axis.errorbar(xs, ys, yerr=[lows, highs], fmt="o", markersize=4, capsize=2, label=family)
    axis.axhline(0.75, color="#444444", linewidth=0.8, linestyle="--", label="success threshold")
    axis.set_xticks(horizons)
    axis.set_ylim(-0.25, 1.15)
    axis.set_xlabel("Planning horizon")
    axis.set_ylabel("Mean normalized progress")
    axis.set_title("Same validation means, axis limited to [-0.25, 1.15].")
    axis.legend(frameon=False, fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(directory / "progress_by_horizon_zoom.png", dpi=140)
    figure.savefig(directory / "progress_by_horizon_zoom.pdf")
    plt.close(figure)

    episode = analysis["qualitative_episode"]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    if episode.get("task") is not None:
        wanted = {
            "scripted_open_loop": None,
            "oracle": None,
            "heuristic": None,
            "vicreg_action": int(learned["qualitative_training_seed"]),
            "mse_action": int(learned["qualitative_training_seed"]),
            "vicreg_noaction": int(learned["qualitative_training_seed"]),
            "rssm": int(learned["qualitative_training_seed"]),
        }
        for family, training_seed in wanted.items():
            match = [
                row
                for row in rows
                if row["family"] == family
                and row["task"] == episode["task"]
                and int(row["goal_seed"]) == int(episode["seed"])
                and int(row["horizon"]) == int(learned["primary_horizon"])
                and row.get("training_seed") == training_seed
            ]
            if not match or not match[0].get("distances"):
                continue
            initial = float(match[0]["initial_distance"])
            trace = [initial, *match[0]["distances"]]
            axis.plot(range(len(trace)), trace, marker="o", label=family)
        axis.set_title(f"{episode['task']} goal seed {episode['seed']}, horizon {learned['primary_horizon']}")
        axis.set_xlabel("Executed actions")
        axis.set_ylabel("Task distance")
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(directory / "qualitative_distance.png", dpi=140)
    figure.savefig(directory / "qualitative_distance.pdf")
    plt.close(figure)


def run(role: str) -> None:
    if role == "final":
        raise SystemExit("final seeds are sealed and are not scored by the learned evaluation.")
    parent = load_protocol()
    learned = load_learned_protocol()
    freeze = load_freeze(learned)
    if role == "validation":
        seeds = [int(seed) for seed in parent["splits"]["validation"]]
        tasks = list(parent["tasks"])
        horizons = [int(value) for value in learned["horizons"]]
        seed_list = [int(seed) for seed in learned["training_seeds"]]
        families = learned["families"]
        out = OUT
    elif role == "smoke":
        seeds = [int(seed) for seed in parent["splits"]["smoke"]]
        tasks = ["center_target"]
        horizons = [2]
        seed_list = [42]
        families = {"vicreg_action": learned["families"]["vicreg_action"]}
        out = RUN_ROOT / "learned_smoke"
    else:
        raise SystemExit(f"unknown role {role!r}.")
    final_seeds = {int(seed) for seed in parent["splits"]["final"]}
    if set(seeds) & final_seeds:
        raise SystemExit("refusing to score a final seed.")
    if (out / "episodes.jsonl").is_file() and role == "validation":
        raise SystemExit(f"refusing to overwrite {out}.")
    consistency, env_spec, action_mean, action_std = verify_consistency(parent)
    device = _device()
    goals = [_goal(parent, env_spec, task, seed) for task in tasks for seed in seeds]
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        for goal in goals:
            rows.extend(_physical_controllers(parent, freeze, goal, horizon, action_mean, split_role=role))
    manifest = []
    for family_name, family in families.items():
        for training_seed in seed_list:
            path = ROOT / family["path"].format(seed=training_seed)
            record = {"family": family_name, "training_seed": training_seed, "path": str(path.relative_to(ROOT)), "exists": path.is_file()}
            if not path.is_file():
                record["status"] = "missing"
                manifest.append(record)
                continue
            model, loaded = load_model_from_checkpoint(path, device)
            problems = checkpoint_family_ok(loaded.to_dict(), family)
            record["problems"] = problems
            record["epoch"] = int(torch.load(path, map_location="cpu", weights_only=False)["epoch"])
            if problems:
                record["status"] = "rejected"
                manifest.append(record)
                del model
                continue
            model.eval()
            record["status"] = "scored"
            manifest.append(record)
            for horizon in horizons:
                for goal in goals:
                    row = _learned_rows(
                        parent,
                        learned,
                        freeze,
                        goal,
                        horizon,
                        model,
                        family_name,
                        family,
                        training_seed,
                        device,
                        action_mean,
                        action_std,
                        split_role=role,
                    )
                    rows.append(row)
                    print(
                        f"{family_name} s{training_seed} h{horizon} {goal['task']} goal {goal['seed']}: {row['status']}",
                        flush=True,
                    )
            del model
    rows = regret_against(rows, "oracle")
    rows = regret_against(rows, "scripted_open_loop")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(to_jsonable(row)) + "\n")
    (out / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "consistency.json").write_text(json.dumps(to_jsonable(consistency), indent=2) + "\n", encoding="utf-8")
    if role == "smoke":
        print(out / "episodes.jsonl")
        return
    analysis = _analysis(learned, rows)
    analysis["freeze_selected_config"] = freeze["selected_config"]
    analysis["rssm_interface"] = learned["rssm_interface"]
    (out / "analysis.json").write_text(json.dumps(to_jsonable(analysis), indent=2) + "\n", encoding="utf-8")
    _plot(analysis, rows, learned, out / "figures")
    print(analysis["diagnosis"]["interpretation"])
    print(out / "analysis.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Learned planning v2 on validation goals.")
    parser.add_argument("--role", choices=("smoke", "validation", "final"), required=True)
    args = parser.parse_args(argv)
    run(args.role)


if __name__ == "__main__":
    main()

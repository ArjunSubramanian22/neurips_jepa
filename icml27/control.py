"""Validation replay for JEPA checkpoints with exact remaining-step budgets."""

import json
from pathlib import Path

import torch

from scripts.run_planning_benchmark_v2 import (
    _execute,
    _goal,
    cem_from,
    load_protocol,
    verify_consistency,
)
from scripts.run_planning_benchmark_v2_learned import (
    _current_frame,
    _jepa_rollout,
    _numpy_encode,
)
from src.mpc import learned_propose
from src.planning_v2_learned import planner_rng
from src.train import load_model_from_checkpoint


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    p = load_protocol()
    _, spec, mean, std = verify_consistency(p)
    cem = cem_from(p, p["cem_grid"][0])
    folder = Path("reports/icml27/control")
    folder.mkdir(exist_ok=True)
    for family in ("mse", "jepa", "noaction"):
        for seed in range(42, 47):
            path = folder / f"{family}_{seed}.json"
            if path.exists():
                continue
            model, cfg = load_model_from_checkpoint(
                Path(f"outputs/mpm_high_runs/{family}_s{seed}/last.pt"), device
            )
            model.eval()
            assert (
                cfg.training.seed == seed and cfg.data.split_version == "fresh_pool_v2"
            )
            rollout = _jepa_rollout(model, device)
            rows = []
            for task in p["tasks"]:
                for reset in p["splits"]["validation"]:
                    g = _goal(p, spec, task, reset)
                    goal = _numpy_encode(model, g["goal_frame"], device, target=True)
                    rng = planner_rng(reset, task, 6)
                    left = 6

                    def propose(warm):
                        nonlocal left
                        latent = _numpy_encode(
                            model, _current_frame(g), device, target=False
                        )
                        h = left
                        left -= 1
                        return learned_propose(
                            latent,
                            goal,
                            rollout,
                            dict(cem, horizon=h),
                            rng,
                            None if warm is None else warm[:h],
                            action_mean=mean,
                            action_std=std,
                        )

                    row = _execute(g, propose, p)
                    if row["error"]:
                        raise RuntimeError(row)
                    rows.append(
                        dict(
                            family=family,
                            training_seed=seed,
                            task=task,
                            seed=reset,
                            **row,
                        )
                    )
            path.write_text(json.dumps(rows))
            print(path, sum(r["success"] for r in rows))


if __name__ == "__main__":
    run()

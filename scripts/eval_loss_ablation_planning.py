#!/usr/bin/env python3
"""Closed-loop planning for the loss ablation under the frozen v2 budget.

Validation goal seeds only. Final seeds are refused. Oracle rows are the
ones already measured for planning_benchmark_v2; this script does not retune CEM.

    python3.13 scripts/eval_loss_ablation_planning.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_planning_benchmark_v2 import _goal, load_protocol, verify_consistency
from scripts.run_planning_benchmark_v2_learned import _learned_rows, load_freeze
from src.planning_v2_learned import paired_bootstrap, paired_goal_means
from src.registry import to_jsonable
from src.train import load_model_from_checkpoint

PROTOCOL = ROOT / "configs/experiments/loss_ablation_v1.yaml"


def main() -> None:
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    planning = protocol["planning"]
    parent = load_protocol()
    final = {int(seed) for seed in parent["splits"]["final"]}
    goal_seeds = [int(seed) for seed in planning["goal_seeds"]]
    if set(goal_seeds) & final:
        raise SystemExit("refusing final goal seeds.")
    freeze = load_freeze({"freeze": planning["freeze"], "select_on_test": False, "is_test_set": False, "primary_horizon": planning["horizon"], "horizons": [planning["horizon"]]})
    if freeze.get("selected_config") != "search_v1":
        raise SystemExit("planning ablation requires the frozen search_v1 budget.")
    oracle_path = ROOT / planning["oracle_rows"]
    oracle_rows = [
        json.loads(line)
        for line in oracle_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    oracle_rows = [
        row
        for row in oracle_rows
        if row.get("family") == "oracle" and int(row.get("horizon", -1)) == int(planning["horizon"]) and int(row["goal_seed"]) in set(goal_seeds)
    ]
    if not oracle_rows:
        raise SystemExit("no frozen-budget oracle rows for these validation goals.")
    consistency, env_spec, action_mean, action_std = verify_consistency(parent)
    del consistency
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    goals = [_goal(parent, env_spec, task, seed) for task in parent["tasks"] for seed in goal_seeds]
    learned = {"rssm_interface": {}}
    family = {"kind": "jepa"}
    rows = []
    for variant in protocol["variants"]:
        for seed in protocol["seeds"]:
            path = ROOT / protocol["output_root"] / f"{variant}_s{seed}" / "last.pt"
            if not path.is_file():
                print(f"missing {path}", flush=True)
                continue
            model, _loaded = load_model_from_checkpoint(path, device)
            model.eval()
            for goal in goals:
                row = _learned_rows(
                    parent,
                    learned,
                    freeze,
                    goal,
                    int(planning["horizon"]),
                    model,
                    variant,
                    family,
                    int(seed),
                    device,
                    action_mean,
                    action_std,
                    split_role="validation",
                )
                row["variant"] = variant
                rows.append(row)
                print(f"{variant} s{seed} {goal['task']} {goal['seed']}: {row['status']}", flush=True)
            del model
    combined = list(oracle_rows) + rows
    # Family name on ablation rows is the variant. Oracle family is "oracle".
    contrasts = []
    for variant in protocol["variants"]:
        result = paired_bootstrap(
            paired_goal_means(combined, variant, int(planning["horizon"])),
            paired_goal_means(combined, "oracle", int(planning["horizon"])),
            draws=4000,
            seed=0,
        )
        result.update({"variant": variant, "reference": "oracle", "outcome": "normalized_progress"})
        contrasts.append(result)
    out = ROOT / "experiments/runs/loss_ablation_v1/planning"
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.jsonl").write_text("".join(json.dumps(to_jsonable(row)) + "\n" for row in rows), encoding="utf-8")
    (out / "paired_vs_oracle.json").write_text(json.dumps(contrasts, indent=2) + "\n", encoding="utf-8")
    print(out / "paired_vs_oracle.json")


if __name__ == "__main__":
    main()

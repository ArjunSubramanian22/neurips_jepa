#!/usr/bin/env python3
"""Frozen v2 planning for the alignment checkpoints. Final goals are refused.

    python3.13 scripts/eval_action_alignment_planning.py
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

from scripts.run_action_alignment_control import load_protocol
from scripts.run_planning_benchmark_v2 import _goal, load_protocol as load_planning, verify_consistency
from scripts.run_planning_benchmark_v2_learned import _learned_rows, load_freeze
from src.planning_v2_learned import regret_against
from src.registry import to_jsonable
from src.train import load_model_from_checkpoint

RUNS = ROOT / "experiments/runs/action_alignment_control_v1"


def main() -> None:
    protocol = load_protocol()
    frozen_path = RUNS / "coefficients.json"
    if not frozen_path.is_file():
        raise SystemExit("planning requires frozen coefficients.")
    chosen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if chosen.get("planning_was_an_input"):
        raise SystemExit("coefficients record says planning was an input.")
    parent = load_planning()
    planning = protocol["planning"]
    goal_seeds = [int(seed) for seed in planning["goal_seeds"]]
    final = {int(seed) for seed in parent["splits"]["final"]}
    if set(goal_seeds) & final:
        raise SystemExit("refusing final goal seeds.")
    freeze = load_freeze(
        {
            "freeze": planning["freeze"],
            "select_on_test": False,
            "is_test_set": False,
            "primary_horizon": planning["horizon"],
            "horizons": [planning["horizon"]],
        }
    )
    if freeze.get("selected_config") != "search_v1":
        raise SystemExit("alignment planning requires the frozen search_v1 budget.")
    oracle_rows = [
        json.loads(line)
        for line in (ROOT / planning["oracle_rows"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    oracle_rows = [
        row
        for row in oracle_rows
        if row.get("family") == "oracle"
        and int(row.get("horizon", -1)) == int(planning["horizon"])
        and int(row["goal_seed"]) in set(goal_seeds)
    ]
    if len(oracle_rows) != 16:
        raise SystemExit(f"expected 16 frozen oracle rows, found {len(oracle_rows)}.")
    _consistency, env_spec, action_mean, action_std = verify_consistency(parent)
    del _consistency
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    goals = [_goal(parent, env_spec, task, seed) for task in parent["tasks"] for seed in goal_seeds]
    learned = {"rssm_interface": {}}
    family = {"kind": "jepa"}
    output = ROOT / protocol["output_root"]
    rows = list(oracle_rows)
    names = chosen["runs"]
    weights = {
        "base": (0.0, 0.0),
        "direction": (float(chosen["direction"]["selected"]), 0.0),
        "magnitude": (0.0, float(chosen["magnitude"]["selected"])),
        "direction_magnitude": (
            float(chosen["direction"]["selected"]),
            float(chosen["magnitude"]["selected"]),
        ),
    }
    for seed in (int(protocol["seeds"]["selection"]), int(protocol["seeds"]["confirmation"])):
        for label, run_name in names.items():
            path = output / f"{run_name}_s{seed}" / "last.pt"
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
                    label,
                    family,
                    int(seed),
                    device,
                    action_mean,
                    action_std,
                    split_role="validation",
                )
                row["lambda_dir"], row["lambda_mag"] = weights[label]
                rows.append(row)
            del model
            print(f"planned {label} s{seed}", flush=True)
    scored = regret_against(rows, "oracle")
    destination = RUNS / "planning"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "episodes.jsonl").write_text(
        "".join(json.dumps(to_jsonable(row)) + "\n" for row in scored),
        encoding="utf-8",
    )
    print(destination / "episodes.jsonl", len(scored))


if __name__ == "__main__":
    main()

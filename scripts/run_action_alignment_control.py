#!/usr/bin/env python3
"""Train base VICReg and the existing alignment auxiliaries.

Smoke checks that the alignment term is present. The selection grid is seed
42. Confirmation trains seed 43, and the combined auxiliary, only after
coefficients have been frozen.

    python3.13 scripts/run_action_alignment_control.py --role smoke
    python3.13 scripts/run_action_alignment_control.py --role grid
    python3.13 scripts/run_action_alignment_control.py --role confirm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config
from src.metrics.action_alignment_control import DIRECTION_GRID, MAGNITUDE_GRID
from src.train import ACJEPATrainer, apply_dataset_path

PROTOCOL = ROOT / "configs/experiments/action_alignment_control_v1.yaml"
HISTORICAL = ROOT / "outputs/mpm_high_runs"


def load_protocol() -> dict:
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("select_on_test") or protocol.get("select_coefficients_on_planning"):
        raise SystemExit("refusing a protocol that selects on test or planning.")
    output = ROOT / protocol["output_root"]
    if output.resolve() == HISTORICAL.resolve() or HISTORICAL in output.resolve().parents:
        raise SystemExit("refusing to write alignment checkpoints into outputs/mpm_high_runs.")
    return protocol


def lambda_token(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


def grid_runs(protocol: dict) -> list[dict]:
    seed = int(protocol["seeds"]["selection"])
    runs = [{"name": "base", "lambda_dir": 0.0, "lambda_mag": 0.0, "seed": seed}]
    for weight in protocol["coefficient_grid"]["direction"]:
        if float(weight) not in DIRECTION_GRID:
            raise SystemExit(f"direction weight {weight} is outside the declared grid.")
        runs.append({"name": f"direction_l{lambda_token(weight)}", "lambda_dir": float(weight), "lambda_mag": 0.0, "seed": seed})
    for weight in protocol["coefficient_grid"]["magnitude"]:
        if float(weight) not in MAGNITUDE_GRID:
            raise SystemExit(f"magnitude weight {weight} is outside the declared grid.")
        runs.append({"name": f"magnitude_l{lambda_token(weight)}", "lambda_dir": 0.0, "lambda_mag": float(weight), "seed": seed})
    return runs


def confirm_runs(protocol: dict) -> list[dict]:
    frozen = ROOT / "experiments/runs/action_alignment_control_v1/coefficients.json"
    if not frozen.is_file():
        raise SystemExit("confirmation training requires coefficients.json from the selection seed.")
    chosen = json.loads(frozen.read_text(encoding="utf-8"))
    if chosen.get("planning_was_an_input") or chosen.get("confirmation_was_an_input"):
        raise SystemExit("refusing coefficients that used planning or confirmation.")
    direction = float(chosen["direction"]["selected"])
    magnitude = float(chosen["magnitude"]["selected"])
    specs = [
        ("base", 0.0, 0.0),
        (f"direction_l{lambda_token(direction)}", direction, 0.0),
        (f"magnitude_l{lambda_token(magnitude)}", 0.0, magnitude),
        (f"direction_magnitude_l{lambda_token(direction)}_l{lambda_token(magnitude)}", direction, magnitude),
    ]
    runs = []
    for seed in (int(protocol["seeds"]["selection"]), int(protocol["seeds"]["confirmation"])):
        for name, lam_dir, lam_mag in specs:
            runs.append({"name": name, "lambda_dir": lam_dir, "lambda_mag": lam_mag, "seed": seed})
    return runs


def _train_one(protocol: dict, run: dict, epochs: int, output_root: Path) -> dict:
    cfg = load_experiment_config(ROOT / protocol["base_config"])
    cfg.training.loss_type = "vicreg"
    cfg.training.epochs = int(epochs)
    cfg.training.warmup_epochs = int(protocol["warmup_epochs"] if epochs == protocol["epochs"] else 0)
    cfg.training.seed = int(run["seed"])
    cfg.training.batch_size = int(protocol["batch_size"])
    cfg.training.lr = float(protocol["lr"])
    cfg.training.min_lr = float(protocol["min_lr"])
    cfg.training.weight_decay = float(protocol["weight_decay"])
    cfg.training.grad_clip = float(protocol["grad_clip"])
    cfg.training.vicreg_sim_coeff = float(protocol["sim_coeff"])
    cfg.training.vicreg_std_coeff = float(protocol["std_coeff"])
    cfg.training.vicreg_cov_coeff = float(protocol["cov_coeff"])
    cfg.training.cf_lambda_dir = float(run["lambda_dir"])
    cfg.training.cf_lambda_mag = float(run["lambda_mag"])
    cfg.training.cf_lambda_vec = 0.0
    cfg.training.cf_intervention = str(protocol["cf_intervention"])
    cfg.training.cf_batch_fraction = float(protocol["cf_batch_fraction"])
    cfg.training.cf_norm_tau = float(protocol["cf_norm_tau"])
    cfg.training.cf_eps = float(protocol["cf_eps"])
    cfg.training.cf_cache_path = None if run["lambda_dir"] == 0.0 and run["lambda_mag"] == 0.0 else str(ROOT / protocol["cache"])
    cfg.training.output_dir = str(output_root)
    cfg.training.num_workers = 0
    cfg.training.device = "mps"
    cfg.data.augment = True
    cfg.data.crop_scale_min = 1.0
    cfg = apply_dataset_path(cfg, cfg.data.dataset_path, 0)
    if not cfg.data.augment:
        raise SystemExit("apply_dataset_path cleared augmentation.")
    run_name = f"{run['name']}_s{int(run['seed'])}"
    print(
        f"training {run_name} dir={run['lambda_dir']} mag={run['lambda_mag']} epochs={epochs}",
        flush=True,
    )
    trainer = ACJEPATrainer(cfg, run_name=run_name)
    summary = trainer.fit()
    logged = trainer.history[-1] if trainer.history else {}
    return {
        "name": run["name"],
        "seed": int(run["seed"]),
        "lambda_dir": float(run["lambda_dir"]),
        "lambda_mag": float(run["lambda_mag"]),
        "epochs": int(epochs),
        "checkpoint": summary.get("checkpoint"),
        "best_val": summary.get("best_val"),
        "seconds": summary.get("seconds"),
        "cf_dir": logged.get("train_cf_dir"),
        "cf_mag": logged.get("train_cf_mag"),
        "cf_n_valid": logged.get("train_cf_n_valid"),
        "cf_n_excluded": logged.get("train_cf_n_excluded"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the alignment control comparison.")
    parser.add_argument("--role", choices=("smoke", "grid", "confirm"), required=True)
    args = parser.parse_args(argv)
    protocol = load_protocol()
    if args.role == "smoke":
        epochs = 1
        output = ROOT / protocol["output_root"] / "smoke"
        runs = [{"name": "direction_l1", "lambda_dir": 1.0, "lambda_mag": 0.0, "seed": int(protocol["seeds"]["selection"])}]
    elif args.role == "grid":
        epochs = int(protocol["epochs"])
        output = ROOT / protocol["output_root"]
        runs = [
            run
            for run in grid_runs(protocol)
            if not (output / f"{run['name']}_s{run['seed']}" / "last.pt").is_file()
        ]
    else:
        epochs = int(protocol["epochs"])
        output = ROOT / protocol["output_root"]
        runs = [run for run in confirm_runs(protocol) if not (output / f"{run['name']}_s{run['seed']}" / "last.pt").is_file()]
    rows = [_train_one(protocol, run, epochs, output) for run in runs]
    if args.role == "smoke":
        row = rows[0]
        if row.get("cf_dir") is None or float(row.get("cf_n_valid") or 0.0) <= 0.0:
            raise SystemExit(f"smoke did not log a used direction term: {row}")
    destination = output / f"{args.role}_summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"role": args.role, "runs": rows}
    if destination.is_file() and args.role in ("grid", "confirm"):
        previous = json.loads(destination.read_text(encoding="utf-8"))
        payload["runs"] = previous.get("runs", []) + rows
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()

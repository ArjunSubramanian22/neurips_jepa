#!/usr/bin/env python3
"""Train the predeclared high-excitation loss ablation.

Writes under outputs/mpm_high_loss_ablation. Refuses the historical run directory.

    python3.13 scripts/run_loss_ablation.py --role smoke
    python3.13 scripts/run_loss_ablation.py --role train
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
from src.losses import INCLUDED_COMPONENTS
from src.train import ACJEPATrainer, apply_dataset_path

PROTOCOL = ROOT / "configs/experiments/loss_ablation_v1.yaml"
HISTORICAL = ROOT / "outputs/mpm_high_runs"


def load_protocol() -> dict:
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("select_on_test"):
        raise SystemExit("refusing a loss ablation that selects on test.")
    output = ROOT / protocol["output_root"]
    if output.resolve() == HISTORICAL.resolve() or HISTORICAL in output.resolve().parents:
        raise SystemExit("refusing to write ablation checkpoints into outputs/mpm_high_runs.")
    return protocol


def _train_one(protocol: dict, variant: str, seed: int, epochs: int, output_root: Path) -> dict:
    spec = protocol["variants"][variant]
    if tuple(spec["terms"]) != tuple(INCLUDED_COMPONENTS[_loss_name(spec["loss_type"])]):
        raise SystemExit(f"{variant} terms {spec['terms']} do not match the loss implementation.")
    cfg = load_experiment_config(ROOT / protocol["base_config"])
    cfg.training.loss_type = spec["loss_type"]
    cfg.training.epochs = int(epochs)
    cfg.training.warmup_epochs = int(protocol["ablation_warmup_epochs"] if epochs == protocol["ablation_epochs"] else 0)
    cfg.training.seed = int(seed)
    cfg.training.batch_size = int(protocol["batch_size"])
    cfg.training.lr = float(protocol["lr"])
    cfg.training.min_lr = float(protocol["min_lr"])
    cfg.training.weight_decay = float(protocol["weight_decay"])
    cfg.training.grad_clip = float(protocol["grad_clip"])
    cfg.training.vicreg_sim_coeff = float(protocol["sim_coeff"])
    cfg.training.vicreg_std_coeff = float(protocol["std_coeff"])
    cfg.training.vicreg_cov_coeff = float(protocol["cov_coeff"])
    cfg.training.output_dir = str(output_root)
    cfg.training.num_workers = 0
    cfg.training.device = "mps"
    cfg.data.augment = bool(spec["augment"])
    cfg.data.crop_scale_min = 1.0
    if not spec["augment"]:
        cfg.data.color_jitter = 0.0
        cfg.data.blur_prob = 0.0
    cfg = apply_dataset_path(cfg, cfg.data.dataset_path, 0)
    if cfg.data.augment != bool(spec["augment"]):
        raise SystemExit("apply_dataset_path changed the augmentation flag.")
    run_name = f"{variant}_s{seed}"
    print(f"training {run_name} loss={spec['loss_type']} augment={cfg.data.augment} epochs={epochs}", flush=True)
    trainer = ACJEPATrainer(cfg, run_name=run_name)
    summary = trainer.fit()
    return {
        "variant": variant,
        "seed": int(seed),
        "loss_type": spec["loss_type"],
        "augment": bool(cfg.data.augment),
        "epochs": int(epochs),
        "checkpoint": summary.get("checkpoint"),
        "best_val": summary.get("best_val"),
        "seconds": summary.get("seconds"),
    }


def _loss_name(loss_type: str) -> str:
    if loss_type not in INCLUDED_COMPONENTS:
        raise SystemExit(f"{loss_type} has no component map.")
    return loss_type


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the VICReg term ablation.")
    parser.add_argument("--role", choices=("smoke", "train"), required=True)
    args = parser.parse_args(argv)
    protocol = load_protocol()
    if args.role == "smoke":
        epochs = 1
        seeds = [int(protocol["seeds"][0])]
        output = ROOT / protocol["output_root"] / "smoke"
    else:
        epochs = int(protocol["ablation_epochs"])
        seeds = [int(seed) for seed in protocol["seeds"]]
        output = ROOT / protocol["output_root"]
        existing = [path for path in output.glob("*_s*/last.pt") if "smoke" not in path.parts]
        if existing:
            raise SystemExit(f"refusing to overwrite ablation checkpoints, for example {existing[0]}.")
    rows = []
    for variant in protocol["variants"]:
        for seed in seeds:
            rows.append(_train_one(protocol, variant, seed, epochs, output))
    destination = output / "train_summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"role": args.role, "runs": rows}, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()

"""200-epoch particle factorial. Resume from the last atomic epoch."""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.config import load_experiment_config
from src.train import (
    ACJEPATrainer,
    _AverageMeter,
    _unpack_transition_batch,
    apply_dataset_path,
)


def run(loss, seed):
    cfg = load_experiment_config("configs/experiments/mpm_high_jepa_v1.yaml")
    cfg.training.seed = seed
    cfg.training.loss_type = loss
    cfg.training.device = "mps"
    cfg.training.output_dir = "outputs/icml27"
    cfg = apply_dataset_path(cfg, cfg.data.dataset_path, 0)
    assert cfg.training.epochs == 200 and cfg.data.split_version == "fresh_pool_v2"
    name = f"{loss}_{seed}"
    folder = Path(cfg.training.output_dir) / name
    folder.mkdir(exist_ok=True)
    ck = folder / "last.pt"
    if (folder / "done").exists():
        return
    logs = folder / "metrics.jsonl"
    if logs.exists():
        logs.rename(folder / f"prior_{time.time_ns()}.jsonl")
    t = ACJEPATrainer(cfg, run_name=name)
    if ck.exists():
        p = torch.load(ck, map_location="cpu", weights_only=False)
        assert p["config"] == cfg.to_dict()
        for key in ("model", "optimizer", "scheduler", "scaler"):
            getattr(t, key).load_state_dict(p[key])
        t.global_step = p["step"]
        t.history = p["history"]
        torch.set_rng_state(p["cpu"])
        torch.mps.set_rng_state(p["gpu"])
        random.setstate(p["python"])
        np.random.set_state(p["np"])
    print(name, t.device, len(t.train_loader), len(t.history), flush=True)
    for epoch in range(len(t.history) + 1, 201):
        start = time.monotonic()
        meter = _AverageMeter()
        for i, b in enumerate(t.train_loader):
            m = t.training_step(*_unpack_transition_batch(b))
            if not np.isfinite(m["loss"]):
                raise ArithmeticError(m)
            meter.update(m, batch_size=len(b[0]))
            if i % 20 == 0:
                t._log(epoch, t.global_step, m, split="train_step")
        row = dict(
            epoch=epoch,
            train=meter.mean(),
            validation=t.evaluate_loader(t.val_loader),
            seconds=time.monotonic() - start,
        )
        t.history.append(row)
        t.save_checkpoint(
            folder / "tmp.pt",
            epoch,
            dict(
                step=t.global_step,
                cpu=torch.get_rng_state(),
                gpu=torch.mps.get_rng_state(),
                python=random.getstate(),
                np=np.random.get_state(),
            ),
        )
        (folder / "tmp.pt").replace(ck)
        if epoch in (8, 25, 50, 100, 150):
            os.link(ck, folder / f"epoch{epoch}.pt")
        print(name, json.dumps(row), flush=True)
    t.logger.close()
    (folder / "done").touch()


if __name__ == "__main__":
    os.environ.pop("WANDB_API_KEY", None)
    os.environ.pop("TENSORBOARD_LOGDIR", None)
    for seed in (42, 43, 44):
        for loss in ("vicreg_no_var", "vicreg_no_cov", "vicreg_inv", "vicreg", "mse"):
            run(loss, seed)

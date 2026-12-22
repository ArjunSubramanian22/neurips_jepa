import sys
from pathlib import Path

import numpy as np
import torch

from src.losses import prediction_objective
from src.models.ac_jepa import ActionPredictor
from src.train import load_model_from_checkpoint

ROOT = Path("outputs/icml27")
OUT = Path("reports/icml27/cross")
FAMS = ("mse", "vicreg")


def source(family, seed):
    return load_model_from_checkpoint(
        ROOT / f"{family}_{seed}/last.pt", torch.device("cpu")
    )


EXTRA = ("vicreg_inv", "vicreg_no_cov", "vicreg_no_var")


def run(seed):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    actions = (
        torch.tensor(
            np.load("outputs/physics_mpm_high/actions.npy", mmap_mode="r")[:1440]
        )
        .float()
        .reshape(-1, 4)
    )
    a = (actions - actions.mean(0)) / actions.std(0, unbiased=False)
    obs = np.load("outputs/physics_mpm_high/observations.npy", mmap_mode="r")
    for enc in FAMS:
        model, cfg = source(enc, seed)
        path = ROOT / f"frozen_{enc}_{seed}.pt"
        if not path.exists():
            with torch.no_grad():
                z = torch.cat(
                    [
                        model.encode(torch.tensor(x).float() / 255)
                        for x in np.array_split(obs[:1440].reshape(-1, 3, 64, 64), 360)
                    ]
                ).reshape(1440, 16, -1)
                torch.save(z, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
        z = torch.load(path, weights_only=True)
        x = z[:, :-1].flatten(0, 1)
        y = z[:, 1:].flatten(0, 1)
        losses = EXTRA if "--terms" in sys.argv else FAMS
        sd = y.std(0)
        for loss in ("target",) if "--target" in sys.argv else losses:
            dest = OUT / f"head_{enc}_{loss}_{seed}.pt"
            if dest.exists():
                continue
            torch.manual_seed(seed + 500)
            head = ActionPredictor(cfg.model)
            opt = torch.optim.AdamW(head.parameters(), lr=0.0005, weight_decay=0.05)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
            history = []
            for ep in range(30):
                total = 0.0
                for ids in torch.randperm(
                    len(a), generator=torch.Generator().manual_seed(1000 * seed + ep)
                ).split(512):
                    pred = head(x[ids], a[ids])
                    obj = (
                        prediction_objective(
                            pred, y[ids], loss_type="vicreg_no_cov", gamma=sd
                        )[0]
                        if loss == "target"
                        else prediction_objective(pred, y[ids], loss_type=loss)[0]
                        if loss != "mse"
                        else (pred - y[ids]).square().mean()
                    )
                    opt.zero_grad()
                    obj.backward()
                    torch.nn.utils.clip_grad_norm_(
                        head.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    total += float(obj.detach()) * len(ids)
                scheduler.step()
                history.append(total / len(a))
                print(enc, loss, seed, ep + 1, history[-1], flush=True)
            torch.save(
                {"history": history, "model": head.state_dict()},
                dest.with_suffix(".tmp"),
            )
            dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    run(int(sys.argv[1]))

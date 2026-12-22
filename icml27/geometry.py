"""Directional vs radial repair at step 5 on the already examined fresh panel (exploratory)."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from icml27.mechanism import OUT, cache, load_model_from_checkpoint, metrics


def repairs(mid, truth):
    c = mid.mean(1, keepdim=True)
    a = mid - c
    b = truth - truth.mean(1, keepdim=True)
    p = a.flatten(1).norm(dim=1)[:, None, None]
    t = b.flatten(1).norm(dim=1)[:, None, None]
    assert torch.all((p > 1e-8) & (t > 1e-8))
    angular = b * (p / t) - a
    radial = a * (t / p) - a
    la, lr = [x.flatten(1).norm(dim=1)[:, None, None] for x in (angular, radial)]
    size = torch.minimum(la, lr)
    return dict(
        open=mid,
        direction=c + b * (p / t),
        length=c + a * (t / p),
        contrast=c + b,
        angle_partial=mid + angular * (size / la.clamp_min(1e-8)),
        length_partial=mid + radial * (size / lr.clamp_min(1e-8)),
    )


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    x, a = cache(True)
    (OUT / "geometry").mkdir(exist_ok=True)
    for seed in range(42, 47):
        for fam in ("jepa", "mse"):
            path = OUT / "geometry" / f"{fam}_{seed}.csv"
            if path.exists():
                continue
            m, _ = load_model_from_checkpoint(
                Path(f"outputs/mpm_high_runs/{fam}_s{seed}/last.pt"),
                torch.device("cpu"),
            )

            def encode(t, target=False):
                return torch.cat(
                    [m.encode(chunk, target=target) for chunk in x[:, t].split(32)]
                )

            z = encode(0)
            mid = m.rollout(z, a[:, :5])[:, -1].reshape(-1, 2, z.shape[-1])
            final = encode(10, True).reshape_as(mid)
            rows = []
            for key, v in repairs(mid, encode(5).reshape_as(mid)).items():
                pred = m.rollout(v.flatten(0, 1), a[:, 5:])[:, -1].reshape_as(mid)
                row = pd.DataFrame(
                    {k: v.numpy() for k, v in metrics(pred, final).items()}
                )
                row["reset"] = key
                row["size"] = (mid - v).flatten(1).norm(dim=1).numpy()
                row["episode"] = np.arange(len(mid))
                row["run"] = f"{fam}_s{seed}"
                rows.append(row)
            df = pd.concat(rows)
            df.to_csv(path, index=False)
            print(fam, seed, df.groupby("reset").cos.mean().round(4).to_dict())


if __name__ == "__main__":
    run()

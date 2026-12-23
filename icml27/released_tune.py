"""Matched all-block updates from the released weights. Never write to the source checkpoints."""

import hashlib
import sys

import numpy as np
import pandas as pd
import torch

from icml27.released import CACHE, OUT, load
from icml27.released_control import TEST, TRAIN, bank, costs


def schedule():
    rng = np.random.default_rng(20271223)
    pairs = np.array(
        [(s, i) for s in TRAIN for i in rng.choice(np.arange(2, 16), 4, replace=False)]
    )
    return rng.permutation(pairs).reshape(-1, 8, 2)


def fit(name, arm, step):
    model = step.predictor
    save = CACHE / f"tuned_{name}_{arm}.pt"
    if save.exists():
        model.load_state_dict(torch.load(save, weights_only=True))
        return
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    starts = {s: bank(name, s) for s in TRAIN}
    rows = []
    for j, items in enumerate(schedule()):
        x = torch.stack([starts[s]["z"][[i // 4, i // 2]] for s, i in items])
        a = torch.stack([starts[s]["u"][[i // 2, i]] for s, i in items])
        target = torch.stack([starts[s]["z"][i, :, :384] for s, i in items])
        opt.zero_grad(set_to_none=True)
        y = step(x, a)[..., :384]
        mse = (y - target).square().mean()
        std = (y.flatten(0, 1).var(0) + 0.0001).sqrt()
        penalty = (1 - std).relu().mean()
        loss = mse + (penalty if arm == "unit" else 0)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        rows.append(
            [
                j + 1,
                mse.item(),
                penalty.item(),
                (std < 1).float().mean().item(),
                grad.item(),
            ]
        )
        print(name, arm, *rows[-1], flush=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    pd.DataFrame(rows, columns=["update", "mse", "hinge", "active", "grad"]).to_csv(
        OUT / f"{name}_{arm}_updates.csv", index=False
    )
    torch.save(model.state_dict(), save.with_suffix(".tmp"))
    save.with_suffix(".tmp").replace(save)


@torch.no_grad()
def check(name, arm, step):
    folder = OUT / f"{name}_tuned_{arm}"
    folder.mkdir(exist_ok=True)
    for seed in TEST[-32:]:
        path = folder / f"{seed}.npz"
        if path.exists():
            continue
        b = bank(name, seed)
        z, u = b["z"], b["u"]
        k = torch.arange(2, 16)
        x = z[torch.stack([k // 4, k // 2], 1)]
        a = u[torch.stack([k // 2, k], 1)]
        first = torch.cat([step(t, v) for t, v in zip(x.split(7), a.split(7))])
        k = torch.arange(4, 16)
        x = torch.stack([z[k // 4], first[k // 2 - 2]], 1)
        second = torch.cat([step(t, v) for t, v in zip(x.split(6), a[2:].split(6))])
        c1, c2 = costs(first, z[8:]), costs(second, z[8:])
        assert np.isfinite(c1).all() and np.isfinite(c2).all()

        def errors(p, t):
            p = p[..., :384].double()
            t = t[..., :384].double()
            err = p - t
            return [
                (err.square().mean()).item(),
                (
                    (err[1::2] - err[::2]).square().sum()
                    / (t[1::2] - t[::2]).square().sum()
                ).item(),
            ]

        np.savez_compressed(
            path,
            first=c1,
            second=c2,
            errors=errors(first, z[2:]) + errors(second, z[4:]),
        )
        print(name, arm, seed, flush=True)


if __name__ == "__main__":
    name, arm, mode = sys.argv[1:]
    torch.manual_seed(20271223)
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, step = load(name)
    torch.set_num_threads(2)
    fit(name, arm, step)
    print(
        "checksum",
        hashlib.sha256((CACHE / f"tuned_{name}_{arm}.pt").read_bytes()).hexdigest(),
        flush=True,
    )
    if mode == "eval":
        check(name, arm, step)

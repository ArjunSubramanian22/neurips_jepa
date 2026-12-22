"""Isolate the predictor variance floor on two visual dynamics architectures."""

import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

from icml27.visual import OUT, basis, read
from src.losses import variance_loss

DEST = OUT / "variance_transfer"
ENVS = ["push", "pend_clean", "acro"]
SEEDS = [7, 19, 31]
ARCH = ["mlp", "gru"]
ARMS = ["none", "unit", "target"]


class Dynamics(nn.Module):
    def __init__(self, arch, ad):
        super().__init__()
        self.gru = arch == "gru"
        self.direct = arch == "direct"
        self.net = (
            nn.GRU(48 + ad, 96, batch_first=True)
            if self.gru
            else nn.Sequential(
                nn.Linear(48 + ad, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU()
            )
        )
        self.out = nn.Linear(96, 48)

    def forward(self, x, a, h=None):
        u = torch.cat([x, a[:, None].expand(-1, x.shape[1], -1)], 2)
        if self.gru:
            y, h = self.net(u, h)
        else:
            y = self.net(u)
        return (self.out(y) if self.direct else x + self.out(y)), h


def train(z, a, arch, seed, arm, sd, weight=1.0):
    torch.manual_seed(seed)
    model = Dynamics(arch, a.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for ep in range(30):
        total = 0
        for idx in torch.randperm(
            len(z), generator=torch.Generator().manual_seed(seed * 1000 + ep)
        ).split(256):
            y, _ = model(z[idx, :-1], a[idx])
            loss = (y - z[idx, 1:]).square().mean()
            if arm != "none":
                loss = loss + weight * variance_loss(
                    y.flatten(0, 1), gamma=1.0 if arm == "unit" else sd
                )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(idx)
        history.append(total / len(z))
    return model.eval(), history


@torch.no_grad()
def score(model, z, a, ids):
    pred, h = model(z[:, :3], a)
    step = pred[:, -1]
    shift = (z[:, 3] - step).reshape(-1, 2, 48).mean(1).repeat_interleave(2, 0)

    def continue_from(x, h):
        for _ in range(3):
            y, h = model(x[:, None], a, h)
            x = y[:, 0]
        return x

    def chord(t):
        return (t[1::2] - t[::2]).double()

    target = chord(z[:, 6])
    power = target.square().sum(1)
    base = chord(continue_from(step, h))
    repair = chord(continue_from(step + shift, h))
    den = power.clamp_min(1e-16)
    loss = (base - target).square().sum(1) / den
    harm = (repair - target).square().sum(1) / den - loss
    return pd.DataFrame(
        {
            "state": ids,
            "pair": np.tile(np.arange(len(target) // len(set(ids))), len(set(ids))),
            "valid": power > 1e-16,
            "power": power,
            "base": loss,
            "harm": harm,
            "ratio": base.norm(dim=1) / den.sqrt(),
            "one_step": (step - z[:, 3]).square().mean(1).reshape(-1, 2).mean(1),
        }
    )


def run(env, arch):
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    x, u, train_ids, _ = read(env, "train")
    mu, v, s = basis(env, x)

    def project(x):
        return ((x - mu) @ v[:, :48]) / s[:48].mean()

    z = project(x[:, 0])
    sd = z[:, 1:].flatten(0, 1).std(0)
    print(env, arch, "target standard deviations", sd.tolist(), flush=True)
    t, a, ids, _ = read(env, "variance")
    assert not set(ids) & set(train_ids) and len(ids) == 256
    raw = project(t).flatten(0, 1)
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{env}_{arch}_{seed}_{arm}"
            path = DEST / f"{name}.csv"
            if path.exists():
                continue
            ck = DEST / f"{name}.pt"
            if not ck.exists():
                model, history = train(z, u[:, 0], arch, seed, arm, sd)
                torch.save(
                    {"model": model.state_dict(), "history": history, "sd": sd},
                    ck.with_suffix(".tmp"),
                )
                ck.with_suffix(".tmp").replace(ck)
            else:
                model = Dynamics(arch, a.shape[-1])
                model.load_state_dict(torch.load(ck, weights_only=True)["model"])
                model.eval()
            table = score(model, raw, a.flatten(0, 1), ids.repeat(a.shape[1] // 2))
            assert np.isfinite(table.harm).all()
            table.assign(env=env, arch=arch, seed=seed, arm=arm).to_csv(
                path, index=False
            )
            print(name, table.valid.sum(), table[table.valid].harm.mean(), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

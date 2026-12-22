"""RGB-only fixed PCA world models, train-only basis. All action plans constant."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path("outputs/icml27")
OUT = Path("reports/icml27")
SEEDS = [7, 19, 31, 43, 55]
MODES = ["mlp", "linear", "multi", "wide", "white", "dim16", "weak"]
torch.set_num_threads(2)


def metrics(pred, target):
    # N x paired branches x features
    pred, target = pred.double(), target.double()
    a, b = pred[:, 1] - pred[:, 0], target[:, 1] - target[:, 0]
    p, t = a.norm(dim=-1), b.norm(dim=-1)
    t = t.masked_fill(t <= 1e-8, float("nan"))
    r = p / t
    c = (a * b).sum(1) / (p.masked_fill(p <= 1e-8, float("nan")) * t)
    diff = pred - target
    return dict(
        cos=c,
        ratio=r,
        mag=(r - 1).abs(),
        mse=diff.square().mean((1, 2)),
        mae=diff.abs().mean((1, 2)),
        nve=((a - b).norm(dim=1) / t) ** 2,
        target_norm=t,
        pred_norm=p,
    )


def read(name, split):
    f = np.load(ROOT / f"{name}_{split}.npz")
    assert len(np.unique(f["seed"])) == len(f["seed"])
    assert not f["end"].any()
    return (
        torch.tensor(f["x"]).flatten(3).float() / 255,
        torch.tensor(f["u"]).float(),
        f["seed"],
        f["y"],
    )


def basis(name, x):
    path = ROOT / f"{name}_basis.pt"
    if not path.exists():
        torch.manual_seed(123)
        train = x.flatten(0, 2)
        mu = train.mean(0)
        _, s, v = torch.pca_lowrank(train - mu, q=64, niter=4, center=False)
        torch.save((mu, v, s / np.sqrt(len(train))), path)
    return torch.load(path, weights_only=True)


def fit(name, mode, seed, z, u):
    torch.manual_seed(seed)
    d = z.size(-1)
    w = 256 if mode == "wide" else 96
    k = d + u.size(-1)
    model = (
        nn.Linear(k, d)
        if mode == "linear"
        else nn.Sequential(
            nn.Linear(k, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, d)
        )
    )
    path = ROOT / f"{name}_{mode}_{seed}.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = 0
    if path.exists():
        state = torch.load(path, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["epoch"]
    for ep in range(start, 30):
        gen = torch.Generator().manual_seed(seed * 1000 + ep)
        for idx in torch.randperm(len(z), generator=gen).split(256):
            target = z[idx, 1:]
            act = u[idx, None].expand(-1, 6, -1)
            if mode == "multi":
                cur = z[idx, 0]
                rollout = []
                for j in range(6):
                    cur = cur + model(torch.cat([cur, act[:, j]], 1))
                    rollout.append(cur)
                pred = torch.stack(rollout, 1)
            else:
                prev = z[idx, :-1]
                pred = prev + model(torch.cat([prev, act], 2))
            loss = (pred - target).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if (ep + 1) % 10 == 0:
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(epoch=ep + 1, model=model.state_dict(), opt=opt.state_dict()), tmp
            )
            tmp.replace(path)
            print(name, mode, seed, ep + 1, float(loss.detach()), flush=True)
    return model.eval()


@torch.no_grad()
def evaluate(model, x, u, ids, y, z, decode, mode, seed):
    n = len(x)

    def pairs(a):
        return a.reshape(2 * n, 2, -1)

    def step(a, b):
        return a + model(torch.cat([a, b], -1))

    cur = z[:, :, 0]
    # Local central finite difference at the shared start along each action axis.
    jac = sum(
        ((step(cur, u + e * 0.001) - step(cur, u - e * 0.001)) / 0.002).square().sum(-1)
        for e in torch.eye(u.size(-1))
    ).sqrt()
    rows = []
    for h in range(1, 7):
        cur = step(cur, u)
        if h not in (1, 3, 6):
            continue
        target = z[:, :, h]
        rgb = x[:, :, h]
        for protocol, pred in [("open", cur), ("teacher", step(z[:, :, h - 1], u))]:
            latent = metrics(pairs(pred), pairs(target))
            decoded = decode(pred)
            pixel = metrics(pairs(decoded), pairs(rgb))
            # Match each of four true RGB goals to one predicted RGB candidate.
            cost = (decoded[:, None] - rgb[:, :, None]).square().mean(-1)
            best = cost.argmin(-1)
            actual = (rgb[:, None] - rgb[:, :, None]).square().mean(-1)
            chosen = actual.gather(2, best.unsqueeze(-1)).squeeze(-1)
            state = torch.tensor(y[:, :, h])
            physical = state - state.gather(1, best[:, :, None].expand_as(state))
            # Push-T block translation only, Pendulum unit-circle chord only.
            physical = (
                physical[:, :, 2:4] if state.size(-1) == 5 else physical[:, :, :2]
            )

            def avg(a):
                return a.reshape(2 * n, 2).mean(1)

            row = {
                **latent,
                **{"rgb_" + k: v for k, v in pixel.items()},
                "jac": avg(jac),
                "recon": avg((decode(target) - rgb).square().mean(-1)),
                "persist": avg((x[:, :, 0] - rgb).square().mean(-1)),
                "regret": avg(chosen),
                "physical": avg(physical.norm(dim=-1)),
                "retrieval": avg((best == torch.arange(4)).float()),
            }
            df = pd.DataFrame({k: v.numpy() for k, v in row.items()})
            df["state"] = np.repeat(ids, 2)
            df["pair"] = np.tile([0, 1], n)
            df["model"], df["seed"], df["h"], df["protocol"] = mode, seed, h, protocol
            rows.append(df)
    return pd.concat(rows)


def run(name, split, modes, seeds):
    train, action, it, _ = read(name, "train")
    x, u, ids, y = read(name, split)
    assert not set(it) & set(ids)
    mu, v, s = basis(name, train)
    for mode in modes:
        dim = 16 if mode == "dim16" else 48
        vec = v[:, :dim]
        scale = s[:dim].clamp_min(0.0001) if mode == "white" else s[:48].mean()
        z = ((train[:, 0] - mu) @ vec) / scale
        val = ((x - mu) @ vec) / scale
        a_scale = 0.1 if mode == "weak" else 1.0

        def decode(a):
            return (a * scale) @ vec.T + mu

        for seed in seeds:
            path = OUT / f"{name}_{split}_{mode}_{seed}.csv.gz"
            if path.exists():
                continue
            model = fit(name, mode, seed, z, action[:, 0] * a_scale)
            table = evaluate(model, x, u * a_scale, ids, y, val, decode, mode, seed)
            tmp = path.with_suffix(".tmp")
            table.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(path)
            print(
                path,
                table.query("protocol=='open'")
                .groupby("h")[["cos", "ratio", "rgb_cos", "retrieval"]]
                .median(),
                flush=True,
            )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        for name in ("push", "pend_clean"):
            run(
                name,
                split,
                MODES[:2] if split == "pilot" else MODES,
                SEEDS[:1] if split == "pilot" else SEEDS,
            )

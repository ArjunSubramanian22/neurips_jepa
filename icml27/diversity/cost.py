"""Goal costs on a frozen M1 encoder.

temporal: an MLP on (z, g) features regressing log1p of the step separation
between two frames of the same logged episode, with a 0.2-quantile loss so
the estimate tracks short (near first-hit) separations rather than detours.
Trained on observed latents from a cost dataset that may differ from the
world-model dataset, which is how the goal-cost factor is crossed.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from icml27.diversity import data
from icml27.diversity.model import WorldModel
from icml27.diversity.train import RUNS, atomic_save, split_episodes

TAU = 0.2


class TemporalHead(nn.Module):
    def __init__(self, dim=192, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))

    def forward(self, z, g):
        z, g = (z - self.mu) / self.sd, (g - self.mu) / self.sd
        return self.net(torch.cat([z, g, z - g, (z - g).abs()], -1))[..., 0]


def load_world_model(run, device):
    ck = torch.load(RUNS / run / "final.pt", map_location=device, weights_only=False)
    cfg = ck["config"]
    d = data.Episodes(cfg["dataset"])
    m = WorldModel(cfg["encoder"], size=d.meta["size"], action_dim=10).to(device)
    m.load_state_dict(ck["model"])
    return m.eval(), cfg


@torch.no_grad()
def encode_episodes(model, ds, episodes, device, batch=1024):
    lat = torch.empty(len(episodes), data.LENGTH + 1, 192, dtype=torch.float16)
    for i, e in enumerate(episodes):
        pix = torch.from_numpy(np.array(ds.pixels[e]))[None].to(device)
        lat[i] = model.encode(pix)[0].half().cpu()
    return lat


def fit_temporal(name, wm_run, dataset, episodes=3000, steps=6000, batch=4096, seed=0, device="mps",
                 pairs_mode="log", target="log"):
    """pairs_mode: 'log' samples the separation k log-uniformly (original), 'uniform'
    samples it uniformly on [0, L - t1] (E1 fix F1). target: 'log' regresses log1p(k)
    (original), 'linear' regresses k / L (E1 fix F2). episodes <= 0 means all training episodes."""
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        return
    model, _ = load_world_model(wm_run, device)
    ds = data.Episodes(dataset)
    train_eps, val_eps = split_episodes(ds.meta["episodes"], seed)
    rng = np.random.default_rng(seed)
    n_pick = len(train_eps) if episodes <= 0 else min(episodes, len(train_eps))
    pick = np.sort(rng.choice(train_eps, n_pick, replace=False))
    vpick = val_eps[: max(1, episodes // 20)]
    t0 = time.time()
    lat, vlat = encode_episodes(model, ds, pick, device), encode_episodes(model, ds, vpick, device)
    encode_seconds = time.time() - t0
    head = TemporalHead().to(device)
    flat = lat.float().flatten(0, 1)
    head.mu.copy_(flat.mean(0).to(device))
    head.sd.copy_(flat.std(0).clamp_min(1e-3).to(device))
    lat, vlat = lat.to(device), vlat.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    L = data.LENGTH

    def pairs(src, n):
        e = torch.randint(len(src), (n,), generator=g)
        t1 = torch.randint(L + 1, (n,), generator=g)
        room = (L - t1).float()
        if pairs_mode == "uniform":
            k = torch.floor(torch.rand(n, generator=g) * (room + 1))
        else:
            k = torch.floor(torch.exp(torch.rand(n, generator=g) * torch.log1p(room))) - 1
        k = k.clamp(min=0).minimum(room).long()
        y = k.float() / L if target == "linear" else torch.log1p(k.float())
        return src[e, t1].float(), src[e, t1 + k].float(), y.to(device)

    def qloss(pred, y):
        r = y - pred
        return torch.maximum(TAU * r, (TAU - 1) * r).mean()

    log = open(out / "log.jsonl", "w")
    for step in range(1, steps + 1):
        a, b, y = pairs(lat, batch)
        loss = qloss(head(a, b), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            with torch.no_grad():
                va, vb, vy = pairs(vlat, 8192)
                vp = head(va, vb)
                vl = qloss(vp, vy).item()
                rho = float(np.corrcoef(vp.cpu().numpy(), vy.cpu().numpy())[0, 1])
            log.write(json.dumps({"step": step, "loss": loss.item(), "val_loss": vl, "val_corr": rho}) + "\n")
            log.flush()
    cfg = {"wm_run": wm_run, "dataset": dataset, "episodes": int(len(pick)), "steps": steps, "batch": batch,
           "seed": seed, "tau": TAU, "pairs_mode": pairs_mode, "target": target, "encode_seconds": encode_seconds, "seconds": time.time() - t0}
    atomic_save({"head": head.state_dict(), "config": cfg}, out / "final.pt")
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "DONE").write_text("")


def load_temporal(name, device):
    ck = torch.load(RUNS / name / "final.pt", map_location=device, weights_only=False)
    h = TemporalHead().to(device)
    h.load_state_dict(ck["head"])
    return h.eval()


def temporal_cost(head):
    def factory(goal):
        def cost(pred, index):
            return head(pred[:, -1], goal[index])

        return cost

    return factory


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("wm_run")
    p.add_argument("dataset")
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--pairs", default="log", choices=("log", "uniform"))
    p.add_argument("--target", default="log", choices=("log", "linear"))
    a = p.parse_args()
    fit_temporal(a.name, a.wm_run, a.dataset, a.episodes, a.steps, pairs_mode=a.pairs, target=a.target)

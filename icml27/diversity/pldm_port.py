"""PLDM reimplementation (Sobal et al., arXiv 2502.14819) for E2-style mazes.

Follows the released code (github.com/vladisai/PLDM, commit 1bd7e564, MIT;
config pldm/configs/diverse_maze/icml/small_diverse_5maps.yaml):
  encoder   MeNet6 'd4rl_a' conv stack on 64x64 RGB -> 16x26x26, velocity
            expanded to 2 planes -> 18x26x26 encoding
  predictor ConvPredictor 'd4rl_b_p' (20->32->32->18, GroupNorm(4), ReLU), residual,
            action expanded to 2 planes
  loss      VICRegObs (sim 1, std 35.026, cov 11.925, std_t 2.9199, sim_t 0.10193,
            std/cov on the first step, adjusted covariance), IDM (conv 'a', coeff
            5.3964), PredictionPropio (coeff 1.4108); 15-step sequences
  optim     Adam, base lr 0.041037 x batch/256, 10% warmup then cosine to 0.1%,
            batch 128, 10 epochs
  planner   MPPI, 500 samples, noise sigma 5, lambda 0.0025, one update per
            command, nominal plan shifted between commands, running cost = mean
            squared difference of the observation planes to the goal, horizon =
            min(100, steps left), replan every 4 steps, 200-step episodes,
            success within 0.5 maze units.
Not ported: pickled datasets, wandb, probing, the uncertainty ensemble (K=1 in
the maze config, so its cost term is zero).
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from icml27.diversity import data
from icml27.diversity.train import RUNS, atomic_save, split_episodes

SEQ = 15
CFG = dict(sim=1.0, std=35.026, cov=11.925, std_t=2.9199, sim_t=0.10193, idm=5.3964, propio=1.4108,
           base_lr=0.041037, batch=128, epochs=10)


def conv_stack(spec, cin):
    layers = []
    for i, (_, cout, k, s, p) in enumerate(spec):
        layers.append(nn.Conv2d(cin, cout, k, s, p))
        if i < len(spec) - 1:
            layers += [nn.GroupNorm(cout // 4, cout), nn.ReLU()]  # released build_conv
        cin = cout
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    SPEC = [(6, 16, 5, 1, 0), (16, 32, 5, 2, 0), (32, 32, 3, 1, 0), (32, 32, 3, 1, 1), (32, 16, 1, 1, 0)]

    def __init__(self):
        super().__init__()
        self.layers = conv_stack(self.SPEC, 3)

    def forward(self, img, vel):
        """img uint8 (B, H, W, 3), vel (B, 2) normalized -> (B, 18, 26, 26)."""
        x = img.permute(0, 3, 1, 2).float() / 255.0
        obs = self.layers(x)
        return torch.cat([obs, vel[:, :, None, None].expand(-1, -1, *obs.shape[-2:])], 1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(20, 32, 3, 1, 1), nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 18, 3, 1, 1))

    def forward(self, s, a):
        return s + self.net(torch.cat([s, a[:, :, None, None].expand(-1, -1, *s.shape[-2:])], 1))


class IDM(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(36, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(32 * 6 * 6, 2))

    def forward(self, a, b):
        return self.net(torch.cat([a, b], 1))


class PLDM(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.predictor, self.idm = Encoder(), Predictor(), IDM()
        self.register_buffer("vel_mu", torch.zeros(2))
        self.register_buffer("vel_sd", torch.ones(2))
        self.register_buffer("act_mu", torch.zeros(2))
        self.register_buffer("act_sd", torch.ones(2))

    def encode(self, img, state):
        return self.encoder(img, (state[..., 2:4] - self.vel_mu) / self.vel_sd)


def std_loss(x, margin=1.0):
    x = x - x.mean(1, keepdim=True)
    return F.relu(margin - torch.sqrt(x.var(1) + 1e-4)).mean(-1)


def cov_loss(x):
    b, d = x.shape[1], x.shape[-1]
    x = x - x.mean(1, keepdim=True)
    # Off-diagonal covariance energy via the Gram trick: ||X^T X||_F^2 = ||X X^T||_F^2.
    gram = torch.einsum("tbi,tci->tbc", x, x) / (b - 1)
    total = gram.pow(2).sum((-1, -2))
    diag = (x.pow(2).sum(1) / (b - 1)).pow(2).sum(-1)
    return (total - diag) / d / (d - 1)


def loss_fn(model, img, state, act):
    """img (T, B, H, W, 3), state (T, B, 4), act (T-1, B, 2) normalized."""
    t, b = img.shape[:2]
    enc = model.encode(img.flatten(0, 1), state.flatten(0, 1)).view(t, b, 18, 26, 26)
    preds = [enc[0]]
    for k in range(t - 1):
        preds.append(model.predictor(preds[-1], act[k]))
    pred = torch.stack(preds)
    obs, pobs = enc[:, :, :16], pred[:, :, :16]
    sim = (obs[1:] - pobs[1:]).pow(2).mean()
    sim_t = (obs[1:] - obs[:-1]).pow(2).mean()
    flat = obs.flatten(2)
    std = std_loss(flat[:1]).mean()
    cov = cov_loss(flat[:1]).mean()
    std_t = std_loss(flat[1:].permute(1, 0, 2)).mean()
    propio = (enc[1:, :, 16:] - pred[1:, :, 16:]).pow(2).mean()
    idm = (model.idm(enc[:-1].flatten(0, 1), enc[1:].flatten(0, 1)) - act.flatten(0, 1)).pow(2).mean()
    total = (CFG["sim"] * sim + CFG["std"] * std + CFG["cov"] * cov + CFG["std_t"] * std_t
             + CFG["sim_t"] * sim_t + CFG["idm"] * idm + CFG["propio"] * propio)
    return total, {"sim": sim.item(), "std": std.item(), "cov": cov.item(), "std_t": std_t.item(),
                   "idm": idm.item(), "propio": propio.item()}


def train(name, dataset, seed=0, device="mps", epochs=None, save_minutes=10.0):
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        return
    torch.manual_seed(seed)
    ds = data.Episodes(dataset)
    tr, va = split_episodes(ds.meta["episodes"], seed)
    model = PLDM().to(device)
    st = np.asarray(ds.states[tr[:500]])
    model.vel_mu.copy_(torch.tensor(st[..., 2:4].reshape(-1, 2).mean(0)))
    model.vel_sd.copy_(torch.tensor(st[..., 2:4].reshape(-1, 2).std(0)))
    model.act_mu.copy_(torch.tensor(ds.mean))
    model.act_sd.copy_(torch.tensor(ds.std))
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=0.0)
    epochs = epochs or CFG["epochs"]
    windows = data.LENGTH + 1 - SEQ + 1
    steps_per_epoch = len(tr) * windows // CFG["batch"]
    total = epochs * steps_per_epoch
    warm = int(0.1 * total)
    base = CFG["base_lr"] * CFG["batch"] / 256
    step = 0
    state_path = out / "state.pt"
    if state_path.exists():
        ck = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
    (out / "config.json").write_text(json.dumps({"dataset": dataset, "seed": seed, "epochs": epochs,
                                                  "total_steps": total, **CFG}, indent=1))
    rng = np.random.default_rng(seed + step)
    log = open(out / "log.jsonl", "a")
    last = time.time()
    t0 = time.time()
    while step < total:
        if step < warm:
            lr = base * step / max(1, warm)
        else:
            q = 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            lr = base * q + base * 1e-3 * (1 - q)
        for g in opt.param_groups:
            g["lr"] = lr
        ep = rng.choice(tr, CFG["batch"])
        t = rng.integers(0, windows, CFG["batch"])
        order = np.argsort(ep, kind="stable")
        img = np.empty((CFG["batch"], SEQ) + ds.pixels.shape[2:], np.uint8)
        stt = np.empty((CFG["batch"], SEQ, 4), np.float32)
        act = np.empty((CFG["batch"], SEQ - 1, 2), np.float32)
        for i in order:
            img[i] = ds.pixels[ep[i], t[i] : t[i] + SEQ]
            stt[i] = ds.states[ep[i], t[i] : t[i] + SEQ]
            act[i] = ds.normalize(ds.actions[ep[i], t[i] : t[i] + SEQ - 1])
        img = torch.from_numpy(img).to(device).transpose(0, 1)
        stt = torch.from_numpy(stt).to(device).transpose(0, 1)
        act = torch.from_numpy(act).to(device).transpose(0, 1)
        loss, parts = loss_fn(model, img, stt, act)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if step % 200 == 0:
            log.write(json.dumps({"step": step, "loss": loss.item(), "lr": lr, **parts,
                                  "sec_per_step": (time.time() - t0) / 200}) + "\n")
            log.flush()
            t0 = time.time()
        if time.time() - last > save_minutes * 60 or step == total:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, state_path)
            last = time.time()
    atomic_save({"model": model.state_dict(), "config": {"dataset": dataset, "seed": seed}}, out / "final.pt")
    (out / "DONE").write_text("")


# ---------------------------------------------------------------- planning


@torch.no_grad()
def mppi_episodes(model, env, unit, pairs, device, seed, samples=500, sigma=5.0, lam=0.0025, max_plan=100,
                  replan=4, budget=200):
    """One environment at a time (the released planner also keeps one MPPI per env)."""
    gen = torch.Generator().manual_seed(seed)
    results = []
    for start, goal in pairs:
        sim = env.sim(unit)
        state = np.asarray(start, np.float64)
        sim.set(goal)
        gimg = torch.from_numpy(sim.image())[None].to(device)
        gz = model.encode(gimg, torch.tensor(goal, dtype=torch.float32, device=device)[None])[0, :16]
        u = torch.zeros(max_plan, 2, device=device)
        done, steps, t = False, 0, 0
        lo = (-1 - model.act_mu) / model.act_sd
        hi = (1 - model.act_mu) / model.act_sd
        while t < budget and not done:
            h = min(max_plan, budget - t)
            u = u[:h]
            sim.set(state)
            z = model.encode(torch.from_numpy(sim.image())[None].to(device),
                             torch.tensor(state, dtype=torch.float32, device=device)[None])
            noise = torch.randn(samples, h, 2, generator=gen).to(device) * sigma
            pert = torch.maximum(torch.minimum(u + noise, hi), lo)
            noise = pert - u
            s = z.expand(samples, -1, -1, -1)
            cost = torch.zeros(samples, device=device)
            for k in range(h):
                s = model.predictor(s, pert[:, k])
                cost += (s[:, :16] - gz).pow(2).mean((1, 2, 3))
            cost += (lam * noise / sigma**2 * u).sum((1, 2))
            w = torch.exp(-(cost - cost.min()) / lam)
            w = w / w.sum()
            u = u + (w[:, None, None] * noise).sum(0)
            raw = (u[:replan] * model.act_sd + model.act_mu).clamp(-1, 1).cpu().numpy()
            for a in raw:
                state = env.step(unit, state, a)
                steps += 1
                t += 1
                if env.success(state, goal, unit):
                    done = True
                    break
            u = torch.cat([u[replan:], torch.zeros(replan, 2, device=device)])
        results.append({"success": done, "steps": steps, "final_state": np.asarray(state).tolist()})
    return results


# ---------------------------------------------------------------- reproduction protocol

TRAIN_SEED, TEST_SEED = 318000, 318500  # development mazes (Phase 0 only)


def distinct_mazes(first_seed, count, exclude=()):
    from icml27.diversity import e2

    out, seen, s = [], {m.key() for m in exclude}, first_seed
    while len(out) < count:
        m = e2.sample_maze(s)
        if m.key() not in seen:
            seen.add(m.key())
            out.append(m)
        s += 1
    return out


def build_repro(n_maps=5):
    train_maps = distinct_mazes(TRAIN_SEED, n_maps)
    per = 10000 // n_maps
    return data.build(f"pldm{n_maps}_e2r4", "e2r4", [(m.to_dict(), per) for m in train_maps], seed=318900)


def test_pairs(n_maps=5, layouts=40, trials=5, min_cells=3):
    from icml27.diversity import e2

    train_maps = distinct_mazes(TRAIN_SEED, n_maps)
    rng = np.random.default_rng(318700)
    out = []
    for m in distinct_mazes(TEST_SEED, layouts, exclude=train_maps):
        cells = e2.Sim(m, render=False).free_cells()
        k = 0
        while k < trials:
            s, g = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
            if e2.cell_paths(m, g)[s] < min_cells:
                continue
            sp = np.r_[e2.cell_center(s) + rng.uniform(-0.25, 0.25, 2), 0.0, 0.0]
            gp = np.r_[e2.cell_center(g) + rng.uniform(-0.25, 0.25, 2), 0.0, 0.0]
            ed = min(int((np.array(m.cells) != np.array(t.cells)).sum()) for t in train_maps)
            out.append((m, sp, gp, ed))
            k += 1
    return out


def evaluate(run, n_maps=5, device="mps", random_policy=False):
    from icml27.diversity import envs

    env = envs.get("e2r4")
    out = Path("reports/icml27/diversity/phase0/pldm")
    out.mkdir(parents=True, exist_ok=True)
    pairs = test_pairs(n_maps)
    rows = []
    if random_policy:
        rng = np.random.default_rng(318800)
        for m, s, g, ed in pairs:
            st, ok = s.copy(), False
            for _ in range(env.BUDGET):
                st = env.step(m, st, rng.uniform(-1, 1, 2))
                if env.success(st, g, m):
                    ok = True
                    break
            rows.append({"maze": m.key(), "edit": ed, "success": ok})
        name = "random"
    else:
        model = PLDM().to(device)
        model.load_state_dict(torch.load(RUNS / run / "final.pt", map_location=device, weights_only=False)["model"])
        model.eval()
        t0 = time.time()
        for i, (m, s, g, ed) in enumerate(pairs):
            r = mppi_episodes(model, env, m, [(s, g)], device, seed=318800 + i)[0]
            rows.append({"maze": m.key(), "edit": ed, "start": s.tolist(), "goal": g.tolist(), **r})
        name = run
    (out / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    succ = np.array([r["success"] for r in rows])
    summary = {"run": name, "episodes": len(rows), "success": int(succ.sum()), "rate": float(succ.mean()),
               "layouts": len({r["maze"] for r in rows})}
    print(json.dumps(summary))
    with open(out / "summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("op", choices=("build", "train", "eval", "random"))
    p.add_argument("--name", default="pldm5_s0")
    p.add_argument("--dataset", default="pldm5_e2r4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    a = p.parse_args()
    if a.op == "build":
        print(build_repro())
    elif a.op == "train":
        train(a.name, a.dataset, a.seed, epochs=a.epochs)
    elif a.op == "eval":
        evaluate(a.name)
    else:
        evaluate("random", random_policy=True)

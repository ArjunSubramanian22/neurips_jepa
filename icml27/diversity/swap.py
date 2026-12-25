"""Component swaps for diagnosing planning failures.

Each arm keeps the M1 CEM planner (same samples, iterations, elites, horizon,
replanning and observed context) and swaps one component for a privileged
one:

  LL  learned dynamics (M1 predictor)   + learned cost (temporal head or latent L2)
  TL  true simulator rollouts           + learned cost on the encoded true final frame
  LP  learned dynamics                  + privileged cost on the probed final state
  TP  true simulator rollouts           + privileged cost on the true final state

The privileged cost is the true shortest-path distance for E1 (geodesic on
the 2-px lattice) and the true pose error for E3. LP reads the state out of
the predicted latent with a ridge probe fit on training-split frames; the
probe's held-out R^2 is reported with every run, since probe error is part of
that arm.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import cost as costs
from icml27.diversity import data, e1, e2, e3, envs
from icml27.diversity import smoke
from icml27.diversity.train import RUNS, split_episodes

OUT = smoke.path(Path("reports/icml27/diversity/phase0/swaps"), "swaps")


# ---------------------------------------------------------------- probe


def state_features(env_name, states):
    s = np.asarray(states, np.float64)
    if env_name == "e1":
        return s[..., :2]
    if env_name in ("e3", "e3b"):
        return np.concatenate([s[..., 2:4], np.cos(s[..., 4:5]), np.sin(s[..., 4:5])], -1)
    return s[..., :2]


@torch.no_grad()
def fit_probe(model, dataset, env_name, device, episodes=400, ridge=1e-2, seed=0):
    ds = data.Episodes(dataset)
    train_eps, val_eps = split_episodes(ds.meta["episodes"], seed)
    rng = np.random.default_rng(seed)

    def collect(eps):
        zs, ys = [], []
        for e in eps:
            pix = torch.from_numpy(np.array(ds.pixels[e]))[None].to(device)
            zs.append(model.encode(pix)[0].cpu().double().numpy())
            ys.append(state_features(env_name, ds.states[e]))
        return np.concatenate(zs), np.concatenate(ys)

    z, y = collect(np.sort(rng.choice(train_eps, episodes, replace=False)))
    zv, yv = collect(val_eps[:40])
    mu = z.mean(0)
    x = np.c_[z - mu, np.ones(len(z))]
    w = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
    pred = np.c_[zv - mu, np.ones(len(zv))] @ w
    r2 = 1 - ((pred - yv) ** 2).sum(0) / ((yv - yv.mean(0)) ** 2).sum(0)
    return torch.tensor(mu, dtype=torch.float32), torch.tensor(w, dtype=torch.float32), r2.tolist()


# ---------------------------------------------------------------- privileged costs


class E1Field:
    def __init__(self, layout, goal):
        g = e1.Geodesic(layout, goal)
        self.dist = np.where(np.isfinite(g.dist), g.dist, np.nan)
        # Fill unreachable lattice cells with the nearest finite value + penalty.
        finite = np.isfinite(self.dist)
        big = np.nanmax(self.dist) + 50.0
        self.dist = np.where(finite, self.dist, big)
        self.x0, self.n = g.xs[0], len(g.xs)

    def __call__(self, pos):
        idx = np.clip(np.rint((np.asarray(pos)[..., :2] - self.x0) / e1.GRID), 0, self.n - 1).astype(int)
        return self.dist[idx[..., 0], idx[..., 1]]


class E2Field:
    """True shortest-path distance to an E2 goal (e2.Geodesic), vectorized over positions."""

    def __init__(self, maze, goal):
        g = e2.Geodesic(maze, np.asarray(goal)[:2])
        finite = np.isfinite(g.dist)
        self.dist = np.where(finite, g.dist, g.dist[finite].max() + 1.0)
        self.x0, self.n = g.xs[0], len(g.xs)

    def __call__(self, pos):
        idx = np.clip(np.rint((np.asarray(pos)[..., :2] - self.x0) / e2.FINE), 0, self.n - 1).astype(int)
        return self.dist[idx[..., 0], idx[..., 1]]


def privileged_fields(env, unit, targets):
    if env.name == "e1":
        return [E1Field(unit, t) for t in targets]
    if env.name in ("e2", "e2r4"):
        return [E2Field(unit, t) for t in targets]
    return [e3_pose_cost(t, unit.symmetry) for t in targets]


def e3_pose_cost(goal, symmetry):
    period = 2 * np.pi / symmetry

    def f(feat):
        pos = np.linalg.norm(feat[..., :2] - goal[2:4], axis=-1) / e3.POSITION_TOL
        ang = np.arctan2(feat[..., 3], feat[..., 2]) if feat.shape[-1] == 4 else feat[..., 2]
        d = (ang - goal[4]) % period
        return np.maximum(pos, np.minimum(d, period - d) / e3.ANGLE_TOL)

    return f


# ---------------------------------------------------------------- true rollouts


def true_final(env, unit, state, raw_actions):
    """state: (S, state_dim); raw_actions: (S, steps, 2) -> final states (S, state_dim)."""
    if env.name == "e1":
        p = np.asarray(state, np.float64)
        for k in range(raw_actions.shape[1]):
            p = e1.step(unit, p, raw_actions[:, k])
        return p
    sim = env.sim(unit)
    out = np.empty_like(state)
    for i in range(len(state)):
        sim.set(state[i])
        for k in range(raw_actions.shape[1]):
            s = sim.step(raw_actions[i, k])
        out[i] = s
    return out


# ---------------------------------------------------------------- episodes


@torch.no_grad()
def run_arm(arm, model, env, unit, pairs, budget, ds, head, probe, device, seed, samples=300, iterations=30,
            elites=30, horizon=5, context=2, batch=16):
    mean_a = torch.tensor(ds.mean, device=device)
    std_a = torch.tensor(ds.std, device=device)
    A = env.ACTION_DIM
    width = 5 * A
    gen = torch.Generator().manual_seed(seed)
    mu, w = (probe[0].to(device), probe[1].to(device)) if probe is not None else (None, None)
    results = []
    for lo in range(0, len(pairs), batch):
        chunk = pairs[lo : lo + batch]
        n = len(chunk)
        pos = np.array([np.asarray(p[0], np.float64) for p in chunk])
        tgt = np.array([np.asarray(p[1], np.float64) for p in chunk])
        gz = model.encode(torch.from_numpy(env.render_many([unit] * n, tgt))[:, None].to(device))[:, 0]
        fields = privileged_fields(env, unit, tgt)
        done = np.zeros(n, bool)
        steps = np.zeros(n, int)
        traces = [[] for _ in range(n)]
        past_z, past_a = [], []
        t = 0
        while t < budget and not done.all():
            z = model.encode(torch.from_numpy(env.render_many([unit] * n, pos))[:, None].to(device))[:, 0]
            pz = torch.stack(past_z[-context:], 1) if context and past_z else None
            pa = torch.stack(past_a[-context:], 1) if context and past_a else None
            m = torch.zeros(n, horizon, width, device=device)
            sd = torch.ones_like(m)
            index = torch.arange(n, device=device).repeat_interleave(samples)
            idx_np = index.cpu().numpy()
            for _ in range(iterations):
                noise = torch.randn(n, samples, horizon, width, generator=gen).to(device)
                acts = m[:, None] + sd[:, None] * noise
                acts[:, 0] = m
                flat = acts.flatten(0, 1)
                if arm[0] == "L":
                    pred = model.rollout(z[index], flat, None if pz is None else pz[index],
                                         None if pa is None else pa[index])[:, -1]
                    if arm[1] == "L":
                        c = head(pred, gz[index]) if head is not None else (pred - gz[index]).square().sum(-1)
                    else:
                        feat = (((pred - mu) @ w[:-1]) + w[-1]).cpu().numpy()
                        c = torch.tensor(np.concatenate([fields[i](feat[idx_np == i]) for i in range(n)]),
                                         device=device, dtype=torch.float32)
                else:
                    raw = (flat.view(len(flat), -1, A) * std_a + mean_a).clamp(-1, 1).cpu().numpy()
                    final = true_final(env, unit, pos[idx_np], raw)
                    if arm[1] == "L":
                        img = torch.from_numpy(env.render_many([unit] * len(final), final))[:, None].to(device)
                        zf = torch.cat([model.encode(x)[:, 0] for x in img.split(2400)])
                        c = head(zf, gz[index]) if head is not None else (zf - gz[index]).square().sum(-1)
                    else:
                        feat = state_features(env.name, final)
                        c = torch.tensor(np.concatenate([fields[i](feat[idx_np == i]) for i in range(n)]),
                                         device=device, dtype=torch.float32)
                c = c.view(n, samples)
                el = c.topk(elites, largest=False).indices
                ch = torch.gather(acts, 1, el[..., None, None].expand(-1, -1, horizon, width))
                m, sd = ch.mean(1), ch.std(1)
            raw0 = (m[:, 0].view(n, -1, A) * std_a + mean_a).clamp(-1, 1)
            past_z.append(z)
            past_a.append(((raw0 - mean_a) / std_a).view(n, -1))
            acts_np = raw0.cpu().numpy()
            for k in range(acts_np.shape[1]):
                if t >= budget:
                    break
                for i in range(n):
                    if done[i]:
                        continue
                    pos[i] = env.step(unit, pos[i], acts_np[i, k])
                    traces[i].append(acts_np[i, k].tolist())
                    steps[i] += 1
                    if env.success(pos[i], tgt[i], unit):
                        done[i] = True
                t += 1
        for i in range(n):
            results.append({"success": bool(done[i]), "steps": int(steps[i]), "final_state": pos[i].tolist(),
                            "actions": traces[i]})
    return results


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--cost", default="temporal", help="learned cost: a temporal head run name or 'latent'")
    p.add_argument("--goals-file", required=True, help="home-eval jsonl; its failed goals are used")
    p.add_argument("--arms", default="LL,TL,LP,TP")
    p.add_argument("--all-goals", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    device = a.device
    model, cfg = costs.load_world_model(a.run, device)
    ds = data.Episodes(cfg["dataset"])
    env = envs.get(ds.meta["env"])
    if hasattr(env, "SIZE"):
        env.SIZE = ds.meta["size"]
    unit = env.NOMINAL
    rows = [json.loads(l) for l in open(a.goals_file)]
    if not a.all_goals:
        rows = [r for r in rows if not r["success"]]
    if a.limit:
        rows = rows[: a.limit]
    pairs = [(np.array(r["start"]), np.array(r["target"])) for r in rows]
    head = None if a.cost == "latent" else costs.load_temporal(a.cost, device)
    mu, w, r2 = fit_probe(model, cfg["dataset"], env.name, device)
    OUT.mkdir(parents=True, exist_ok=True)
    seed = 315000
    for arm in a.arms.split(","):
        t0 = time.time()
        res = run_arm(arm, model, env, unit, pairs, env.BUDGET, ds, head, (mu, w) if "P" in arm else None,
                      device, seed)
        out = OUT / f"{a.run}_{a.cost}{a.tag}_{arm}.jsonl"
        out.write_text("\n".join(json.dumps({"goal": r["goal"], "stratum": r["stratum"], **x})
                                 for r, x in zip(rows, res)) + "\n")
        s = np.array([x["success"] for x in res])
        summary = {"run": a.run, "cost": a.cost, "arm": arm, "goals": len(res), "success": int(s.sum()),
                   "rate": float(s.mean()), "probe_r2": r2, "seconds": time.time() - t0,
                   "goals_file": a.goals_file, "failed_only": not a.all_goals, "tag": a.tag}
        print(json.dumps(summary), flush=True)
        with open(OUT / "summary.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()

"""Phase 0 commands: single-layout datasets, throughput benchmarks, home planning."""

import argparse
import json
import time

import numpy as np
import torch

from icml27.diversity import data, e1


def build_e1_nominal():
    meta = data.build("e1_nominal_1m", "e1", [(e1.NOMINAL.to_dict(), 10000)], seed=311000)
    print(meta["episodes"], meta["action_mean"], meta["action_std"])


def build_home(env_name, size=64):
    from icml27.diversity import envs

    env = envs.get(env_name)
    name = f"{env_name}_nominal_1m" + ("" if size == 64 else f"_{size}")
    meta = data.build(name, env_name, [(env.NOMINAL.to_dict(), 10000)], seed={"e2": 321000, "e3": 341000, "e3b": 341500}[env_name], size=size)
    print(name, meta["episodes"], meta["action_mean"], meta["action_std"])


def bench(dataset, encoder, steps=200, batch=128, device="mps"):
    from icml27.diversity.model import WorldModel, parameters

    d = data.Episodes(dataset)
    m = WorldModel(encoder, action_dim=10).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    rng = np.random.default_rng(0)
    eps = np.arange(d.meta["episodes"])
    load, compute = 0.0, 0.0
    for i in range(steps + 20):
        t0 = time.perf_counter()
        pix, act = d.sample(rng, batch, eps)
        pix, act = pix.to(device), act.to(device)
        t1 = time.perf_counter()
        loss, _, _ = m.loss(pix, act)
        opt.zero_grad(), loss.backward(), opt.step()
        if device == "mps":
            torch.mps.synchronize()
        t2 = time.perf_counter()
        if i >= 20:
            load += t1 - t0
            compute += t2 - t1
    row = {"encoder": encoder, "params": parameters(m), "batch": batch, "steps": steps,
           "load_s_per_step": load / steps, "compute_s_per_step": compute / steps,
           "total_s_per_step": (load + compute) / steps,
           "mps_alloc_gb": torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else None}
    print(json.dumps(row))
    return row


def home_eval(run, goals=192, seed=None, device="mps", iterations=30, samples=300, cost="latent", tag="",
              context=2, horizon=5):
    """Unseen start-goal pairs in the training unit."""
    from pathlib import Path

    from icml27.diversity import envs, plan
    from icml27.diversity.model import WorldModel
    from icml27.diversity.train import RUNS

    ck = torch.load(RUNS / run / "final.pt", map_location=device, weights_only=False)
    cfg = ck["config"]
    d = data.Episodes(cfg["dataset"])
    env = envs.get(d.meta["env"])
    if hasattr(env, "SIZE"):
        env.SIZE = d.meta["size"]
    seed = seed if seed is not None else {"e1": 312000, "e2": 322000, "e3": 342000, "e3b": 342500}[env.name]
    rng = np.random.default_rng(seed)
    unit = env.NOMINAL
    pairs = env.goals(unit, goals, rng)
    model = WorldModel(cfg["encoder"], size=d.meta["size"], action_dim=10).to(device)
    model.load_state_dict(ck["model"])
    units = [unit] * len(pairs)
    if cost == "latent":
        cost_fn = plan.latent_l2
    else:
        from icml27.diversity import cost as costs

        cost_fn = costs.temporal_cost(costs.load_temporal(cost, device))
    t0 = time.time()
    res = plan.run_episodes(model, env, units, [p[0] for p in pairs], [p[1] for p in pairs], env.BUDGET,
                            d.mean, d.std, plan.CEM(samples=samples, iterations=iterations, horizon=horizon), cost_fn,
                            device=device, seed=seed, context=context)
    seconds = time.time() - t0
    rr = np.random.default_rng(seed + 1)
    random_ok = []
    for s, g, _, _ in pairs:
        p, ok = np.array(s, np.float64), False
        for _ in range(env.BUDGET):
            p = env.step(unit, p, rr.uniform(-1, 1, 2))
            if env.success(p, g, unit):
                ok = True
                break
        random_ok.append(ok)
    rows = [{"goal": i, "stratum": p[3], "difficulty": p[2], "start": np.asarray(p[0]).tolist(),
             "target": np.asarray(p[1]).tolist(), "random_success": bool(r), **res[i]}
            for i, (p, r) in enumerate(zip(pairs, random_ok))]
    out = Path("reports/icml27/diversity/phase0") / f"home_{run}_{cost}{tag}_c{context}_i{iterations}_s{samples}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    succ = np.array([r["success"] for r in rows])
    strata = np.array([r["stratum"] for r in rows])
    summary = {"run": run, "cost": cost, "env": env.name, "goals": len(rows), "success": int(succ.sum()), "rate": float(succ.mean()),
               "by_stratum": [float(succ[strata == k].mean()) for k in range(3)], "random": float(np.mean(random_ok)),
               "seconds": seconds, "iterations": iterations, "samples": samples, "context": context, "seed": seed, "tag": tag, "horizon": horizon,
               "env_steps": int(sum(r["steps"] for r in rows))}
    print(json.dumps(summary))
    with open(Path("reports/icml27/diversity/phase0") / "home_summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=("build-e1-nominal", "build-home", "bench", "home-eval"))
    p.add_argument("--env", default="e1")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--run", default="")
    p.add_argument("--goals", type=int, default=192)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--cost", default="latent")
    p.add_argument("--context", type=int, default=2)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--samples", type=int, default=300)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--dataset", default="e1_nominal_1m")
    p.add_argument("--encoder", default="conv")
    p.add_argument("--steps", type=int, default=200)
    a = p.parse_args()
    if a.op == "build-e1-nominal":
        build_e1_nominal()
    elif a.op == "build-home":
        build_home(a.env, a.size)
    elif a.op == "home-eval":
        home_eval(a.run, a.goals, seed=a.seed, iterations=a.iterations, samples=a.samples, cost=a.cost,
                  context=a.context, tag=a.tag, horizon=a.horizon)
    else:
        bench(a.dataset, a.encoder, a.steps)

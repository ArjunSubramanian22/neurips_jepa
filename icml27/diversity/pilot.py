"""Stage 2 pilot: staged encoder / dynamics / cost cells at fixed total data.

Run names (training seed s, environment e):
  encoder (with its temporary joint predictor)  {e}_enc_K{k}_s{s}     train on D_k
  dynamics (fresh predictor, frozen encoder)     {e}_dyn_E{ke}_D{kd}_s{s}
  goal cost (temporal head on real latents)      {e}_cost_E{ke}_C{kc}_s{s}
D_k is pools.dataset_name(e, s, k): 1M transitions over the first k layouts of
replicate s's nested pool. Every part gets the same transitions and optimizer
steps at every K; only the number of distinct layouts changes.

A cell (ke, kd, kc) plans with dyn_E{ke}_D{kd} and cost_E{ke}_C{kc}. The joint
reference "J{k}" plans with the encoder's own temporary predictor and cost_E{k}_C{k}.
Evaluation goals come from the validation split only (pools.splits(e)["val"]) and are
identical for every cell of an environment (paired).
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import pools, smoke

OUT = Path("reports/icml27/diversity/pilot")
WRITE = smoke.path(OUT, "pilot")  # real runs: WRITE == OUT; smoke: writes go to $ICML_SMOKE/pilot, reads stay real
STEPS = smoke.pick(20000, 30)
COST = dict(episodes=smoke.pick(0, 200), steps=smoke.pick(18000, 30), pairs_mode="uniform", target="linear")  # E1 fix F2 (docs/ICML_DIVERSITY_E1_FIX.md)
ITERATIONS = 10  # reduced planner 300/10/30 (docs/ICML_DIVERSITY_PLANNER_BUDGET.md)
CELLS = [(1, 1, 1), (8, 8, 8), (64, 64, 64), (64, 1, 1), (1, 64, 1), (1, 1, 64), (1, 64, 64), (64, 1, 64),
         (64, 64, 1)]
GOALS_PER_UNIT = 6
GOAL_SEED = {"e1": 316900, "e2": 326900, "e3": 346900, "e3b": 346700}
CEM_SEED = {"e1": 316950, "e2": 326950, "e3": 346950, "e3b": 346750}


def enc(e, k, s):
    return f"{e}_enc_K{k}_s{s}"


def dyn(e, ke, kd, s):
    return f"{e}_dyn_E{ke}_D{kd}_s{s}"


def cst(e, ke, kc, s):
    return f"{e}_cost_E{ke}_C{kc}_s{s}"


def needed(e, s, cells=CELLS):
    """Training jobs implied by a set of cells, in dependency order."""
    encs = sorted({c[0] for c in cells} | {c[1] for c in cells if c[0] == c[1]})
    dyns = sorted({(c[0], c[1]) for c in cells})
    costs = sorted({(c[0], c[2]) for c in cells})
    return encs, dyns, costs


def train_encoder(e, k, s):
    from icml27.diversity.train import train

    return train(enc(e, k, s), pools.dataset_name(e, s, k), STEPS, seed=s)


def train_dynamics(e, ke, kd, s):
    from icml27.diversity.train import train

    return train(dyn(e, ke, kd, s), pools.dataset_name(e, s, kd), STEPS, seed=s, frozen_encoder=enc(e, ke, s))


def train_cost(e, ke, kc, s):
    from icml27.diversity.cost import fit_temporal

    return fit_temporal(cst(e, ke, kc, s), enc(e, ke, s), pools.dataset_name(e, s, kc), seed=s, **COST)


def val_goals(e):
    """Validation goals, cached in OUT/<e>/val_goals.json after the first draw."""
    from icml27.diversity import envs

    units = pools.splits(e)["val"]
    cache = OUT / e / "val_goals.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        return [(r[0], r[1], units[r[0]][1], np.array(r[2]), np.array(r[3]), r[4], r[5]) for r in raw]
    env = envs.get(e)
    rng = np.random.default_rng(GOAL_SEED[e])
    rows = []
    for ui, (useed, unit) in enumerate(units):
        for s, g, d, k in env.goals(unit, GOALS_PER_UNIT, rng):
            rows.append((ui, useed, unit, np.asarray(s), np.asarray(g), float(d), int(k)))
    cache = WRITE / e / "val_goals.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([[r[0], r[1], r[3].tolist(), r[4].tolist(), r[5], r[6]] for r in rows]))
    return rows


def evaluate(e, s, cell, device="mps", iterations=ITERATIONS, samples=300, horizon=5, tag="", override=None,
             goal_rows=None, env_wrap=None):
    """cell: (ke, kd, kc) or ('J', k). override: optional (run, head, label, out_dir) to plan other runs with this
    exact recipe (default None: unchanged). goal_rows: optional goal list in val_goals' format (default: val_goals).
    env_wrap: optional callable applied to the environment class (default None: unchanged)."""
    from icml27.diversity import cost as costs
    from icml27.diversity import data, envs, plan
    from icml27.diversity.model import WorldModel
    from icml27.diversity.train import RUNS

    if cell[0] == "J":
        run, head, label = enc(e, cell[1], s), cst(e, cell[1], cell[1], s), f"J{cell[1]}"
    else:
        ke, kd, kc = cell
        run, head, label = dyn(e, ke, kd, s), cst(e, ke, kc, s), f"E{ke}_D{kd}_C{kc}"
    write = WRITE
    if override is not None:
        run, head, label, write = override
    out = write / e / f"{label}_s{s}{tag}.jsonl"
    if out.exists():
        return out
    ck = torch.load(RUNS / run / "final.pt", map_location=device, weights_only=False)
    d = data.Episodes(ck["config"]["dataset"])
    env = envs.get(e) if env_wrap is None else env_wrap(envs.get(e))
    model = WorldModel(ck["config"]["encoder"], size=d.meta["size"], action_dim=10).to(device)
    model.load_state_dict(ck["model"])
    goals = val_goals(e) if goal_rows is None else goal_rows
    goals = smoke.pick(goals, goals[:2])
    t0 = time.time()
    res = plan.run_episodes(model, env, [g[2] for g in goals], [g[3] for g in goals], [g[4] for g in goals],
                            env.BUDGET, d.mean, d.std,
                            plan.CEM(samples=samples, iterations=iterations, horizon=horizon),
                            costs.temporal_cost(costs.load_temporal(head, device)), device=device,
                            seed=CEM_SEED[e], context=2)
    rows = [{"env": e, "seed": s, "cell": label, "goal_index": i, "unit": g[0], "unit_seed": g[1],
             "difficulty": g[5], "stratum": g[6], "start": np.asarray(g[3]).tolist(),
             "target": np.asarray(g[4]).tolist(), **r}
            for i, (g, r) in enumerate(zip(goals, res))]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    tmp.replace(out)
    succ = np.array([r["success"] for r in rows])
    summary = {"env": e, "seed": s, "cell": label, "run": run, "cost": head, "goals": len(rows),
               "success": int(succ.sum()), "rate": float(succ.mean()), "seconds": time.time() - t0,
               "iterations": iterations, "samples": samples, "horizon": horizon, "tag": tag}
    with open(write / "summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary))
    return out


def chain(e, ke, s):
    """Everything that hangs off encoder K_E = ke for replicate s, in dependency order:
    the encoder, its dynamics and costs, then its cells and the joint reference."""
    cells = [c for c in CELLS if c[0] == ke]
    train_encoder(e, ke, s)
    for kd in sorted({c[1] for c in cells}):
        train_dynamics(e, ke, kd, s)
    for kc in sorted({c[2] for c in cells}):
        train_cost(e, ke, kc, s)
    for c in cells:
        evaluate(e, s, c)
    evaluate(e, s, ("J", ke))


def parse_cell(text):
    if text.startswith("J"):
        return ("J", int(text[1:]))
    return tuple(int(x) for x in text.split(","))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("op", choices=("encoder", "dynamics", "cost", "eval", "plan", "chain"))
    p.add_argument("--env", default="e1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", default="1")
    p.add_argument("--cell", default="1,1,1")
    p.add_argument("--iterations", type=int, default=ITERATIONS)
    a = p.parse_args()
    if a.op == "encoder":
        train_encoder(a.env, int(a.k), a.seed)
    elif a.op == "dynamics":
        ke, kd = (int(x) for x in a.k.split(","))
        train_dynamics(a.env, ke, kd, a.seed)
    elif a.op == "cost":
        ke, kc = (int(x) for x in a.k.split(","))
        train_cost(a.env, ke, kc, a.seed)
    elif a.op == "chain":
        chain(a.env, int(a.k), a.seed)
    elif a.op == "eval":
        evaluate(a.env, a.seed, parse_cell(a.cell), iterations=a.iterations)
    else:
        print(json.dumps(dict(zip(("encoders", "dynamics", "costs"), needed(a.env, a.seed)))))
        print(len(val_goals(a.env)), "validation goals")

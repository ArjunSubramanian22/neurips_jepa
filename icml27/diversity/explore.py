"""EXPLORATORY follow-ups to the Stage 2 pilot. Nothing here is confirmatory.

Every goal, unit and seed used here is development data from now on.
Outputs: reports/icml27/diversity/explore/.

  paired     paired per-seed differences between two pilot cells, with 95% CIs
  probe      build small held-out episode sets for measuring dynamics error
  dynerr     open-loop latent rollout error and cost error of a dynamics run on a probe set
  plan       closed-loop planning of any (dynamics run, cost head) on a goal set
  swap       component swaps (LL, TL, LP, TP) on a pilot cell's goals
  longenc    a longer-trained encoder plus its cost head (undertraining check)

Probe sets (fresh episodes, logging policy, new data seeds):
  val        the 16 validation units x 8 episodes (unseen by every training set)
  tr1_s{s}   training unit 0 of replicate s x 64 episodes (seen by K = 1, 8, 64)
  tr64_s{s}  training units 8..23 of replicate s x 8 episodes (seen only by K = 64)
Goal sets: 'val' is the pilot's validation goal list; 'tr1' and 'tr64' draw new
goals on the same units as the probe sets.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import pilot, pools, smoke

OUT = smoke.path(Path("reports/icml27/diversity/explore"), "explore")
PROBE_SEED = {"e1": 319300, "e2": 329300, "e3b": 349300}  # e1 added 24 Dec for docs/ICML_DIVERSITY_E1_EXPLORATORY.md
TRGOAL_SEED = {"e2": 329400, "e3b": 349400}


# ------------------------------------------------------------ paired differences


def load_cell(env, seed, label):
    path = pilot.OUT / env / f"{label}_s{seed}.jsonl"
    return [json.loads(l) for l in open(path)]


def paired(env, a, b, seeds=(0, 1), draws=10000, rng_seed=0):
    """S(a) - S(b): goals within units, then units. Per seed, a bootstrap over units and
    goals within units (cells paired on goals). Pooled: mean of the per-seed values, with
    units and goals resampled inside each seed (replicates held fixed; with two
    replicates a replicate-level bootstrap is not meaningful, so both seeds are shown)."""
    rng = np.random.default_rng(rng_seed)
    per = {}
    boots = []
    for s in seeds:
        ra, rb = load_cell(env, s, a), load_cell(env, s, b)
        assert [r["goal_index"] for r in ra] == [r["goal_index"] for r in rb]
        units = sorted({r["unit"] for r in ra})
        d = [np.array([float(x["success"]) - float(y["success"]) for x, y in zip(ra, rb) if x["unit"] == u])
             for u in units]
        est = float(np.mean([v.mean() for v in d]))
        bs = np.empty(draws)
        for k in range(draws):
            ui = rng.integers(len(d), size=len(d))
            bs[k] = np.mean([d[u][rng.integers(len(d[u]), size=len(d[u]))].mean() for u in ui])
        sa = float(np.mean([np.mean([r["success"] for r in ra if r["unit"] == u]) for u in units]))
        sb = float(np.mean([np.mean([r["success"] for r in rb if r["unit"] == u]) for u in units]))
        disc = (sum(x["success"] and not y["success"] for x, y in zip(ra, rb)),
                sum(y["success"] and not x["success"] for x, y in zip(ra, rb)))
        per[s] = {"S_a": sa, "S_b": sb, "diff": est, "ci": [float(np.quantile(bs, 0.025)),
                                                          float(np.quantile(bs, 0.975))],
                  "a_only": disc[0], "b_only": disc[1], "goals": len(ra)}
        boots.append(bs)
    pooled = np.mean(boots, 0)
    return {"env": env, "a": a, "b": b, "per_seed": per,
            "pooled": {"diff": float(np.mean([per[s]["diff"] for s in seeds])),
                       "ci_units_goals": [float(np.quantile(pooled, 0.025)), float(np.quantile(pooled, 0.975))]},
            "same_sign": len({np.sign(per[s]["diff"]) for s in seeds}) == 1}


# ------------------------------------------------------------ probe sets


def probe_specs(env, name):
    sp = pools.splits(env)
    if name == "val":
        return [(u.to_dict(), 8) for _, u in sp["val"]]
    kind, s = name.split("_s")
    tr = sp[f"train_s{int(s)}"]
    if kind == "tr1":
        return [(tr[0][1].to_dict(), 64)]
    if kind == "tr64":
        return [(u.to_dict(), 8) for _, u in tr[8:24]]
    if kind == "tr8":
        return [(u.to_dict(), 8) for _, u in tr[0:8]]
    raise ValueError(name)


def probe_dataset(env, name):
    from icml27.diversity import data

    ds = f"{env}_probe_{name}"
    salt = {"val": 0, "tr1_s0": 1, "tr1_s1": 2, "tr64_s0": 3, "tr64_s1": 4, "tr8_s0": 5, "tr8_s1": 6}[name]
    data.build(ds, env, probe_specs(env, name), seed=PROBE_SEED[env] + salt, size=64, workers=6)
    return ds


# ------------------------------------------------------------ dynamics error


@torch.no_grad()
def dynerr(env, dyn_run, head_run, probe, device="cpu", horizon=5, starts=(10, 25, 40, 55, 70)):
    """Open-loop rollout of the true logged actions from frame t0 with two observed context
    frames (as in planning). Reports, per horizon h (blocks of 5 steps):
      rel   mean ||z^_h - z_h||^2 / mean ||z - mean z||^2 (scale-free across encoders)
      copy  mean ||z^_h - z_h||^2 / mean ||z_0 - z_h||^2 (below 1: better than predicting no motion)
    and the cost error at h = horizon against the episode's final frame as goal:
      |head(z^_H, g) - head(z_H, g)| and the Spearman correlation of the two over all rollouts."""
    from scipy.stats import spearmanr

    from icml27.diversity import cost as costs
    from icml27.diversity import data

    model, cfg = costs.load_world_model(dyn_run, device)
    norm = data.Episodes(cfg["dataset"])
    pr = data.Episodes(probe_dataset(env, probe))
    n = pr.meta["episodes"]
    lat = costs.encode_episodes(model, pr, range(n), device).float().to(device)
    acts = torch.from_numpy(norm.normalize(np.asarray(pr.actions))).to(device)  # (n, 100, A)
    A = acts.shape[-1]
    blocks = acts[:, : 100 // 5 * 5].reshape(n, 20, 5 * A)  # block j covers steps 5j..5j+4
    var = (lat - lat.flatten(0, 1).mean(0)).square().sum(-1).mean().item()
    head = costs.load_temporal(head_run, device) if head_run else None
    err = np.zeros(horizon)
    copy = np.zeros(horizon)
    cp, ct = [], []
    for t0 in starts:
        j = t0 // 5
        z0 = lat[:, t0]
        past_z = lat[:, [t0 - 10, t0 - 5]]
        past_a = blocks[:, [j - 2, j - 1]]
        pred = model.rollout(z0, blocks[:, j : j + horizon], past_z, past_a)  # (n, H, D)
        true = lat[:, [t0 + 5 * (h + 1) for h in range(horizon)]]
        err += (pred - true).square().sum(-1).mean(0).cpu().numpy()
        copy += (z0[:, None] - true).square().sum(-1).mean(0).cpu().numpy()
        if head is not None:
            g = lat[:, -1]
            cp.append(head(pred[:, -1], g).cpu().numpy())
            ct.append(head(true[:, -1], g).cpu().numpy())
    err /= len(starts)
    copy /= len(starts)
    out = {"env": env, "dyn_run": dyn_run, "head": head_run, "probe": probe, "episodes": n,
           "latent_var": var, "mse": err.tolist(), "rel": (err / var).tolist(), "copy_ratio": (err / copy).tolist()}
    if head is not None:
        cp, ct = np.concatenate(cp), np.concatenate(ct)
        out["cost_abs_err"] = float(np.abs(cp - ct).mean())
        out["cost_true_sd"] = float(ct.std())
        out["cost_spearman"] = float(spearmanr(cp, ct).statistic)
    return out


def dynerr_grid(env, seeds=(0, 1), probes=None, device="cpu"):
    """Every (K_E, K_D) dynamics run of the pilot, with cost head C1 of the same encoder."""
    res = []
    for s in seeds:
        for probe in probes or ("val", f"tr1_s{s}", f"tr64_s{s}"):
            for ke in (1, 8, 64):
                for kd in sorted({c[1] for c in pilot.CELLS if c[0] == ke}):
                    run = pilot.dyn(env, ke, kd, s)
                    if not (pilot_runs() / run / "final.pt").exists():
                        continue
                    r = dynerr(env, run, pilot.cst(env, ke, 1 if ke != 8 else 8, s), probe, device)
                    r.update(seed=s, ke=ke, kd=kd)
                    print(json.dumps({k: r[k] for k in ("seed", "probe", "ke", "kd")} |
                                     {"rel_H": round(r["rel"][-1], 4), "copy_H": round(r["copy_ratio"][-1], 3),
                                      "cost_rho": round(r.get("cost_spearman", float("nan")), 3)}), flush=True)
                    res.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"dynerr_{env}.json"
    path.write_text(json.dumps(res, indent=1))
    return path


def pilot_runs():
    from icml27.diversity.train import RUNS

    return RUNS


# ------------------------------------------------------------ planning on any goal set


def goal_set(env, name, seed=None):
    """'val': the pilot's goals. 'tr1' / 'tr64': new goals on replicate seed's training units."""
    from icml27.diversity import envs

    if name == "val":
        return pilot.val_goals(env)
    cache = OUT / env / f"goals_{name}_s{seed}.json"
    tr = pools.splits(env)[f"train_s{seed}"]
    units = {"tr1": tr[0:1], "tr8": tr[0:8], "tr64": tr[8:24]}[name]
    if cache.exists():
        raw = json.loads(cache.read_text())
        return [(r[0], r[1], units[r[0]][1], np.array(r[2]), np.array(r[3]), r[4], r[5]) for r in raw]
    e = envs.get(env)
    rng = np.random.default_rng(TRGOAL_SEED[env] + 10 * seed + {"tr1": 0, "tr64": 1, "tr8": 2}[name])
    per = {"tr1": 48, "tr8": 6, "tr64": 3}[name]
    rows = []
    for ui, (useed, unit) in enumerate(units):
        for st, g, d, k in e.goals(unit, per, rng):
            rows.append((ui, useed, unit, np.asarray(st), np.asarray(g), float(d), int(k)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([[r[0], r[1], r[3].tolist(), r[4].tolist(), r[5], r[6]] for r in rows]))
    return rows


def plan_eval(env, seed, dyn_run, head_run, label, goals="val", device="mps", iterations=pilot.ITERATIONS):
    from icml27.diversity import cost as costs
    from icml27.diversity import data, envs, plan

    out = OUT / env / f"plan_{label}_{goals}_s{seed}.jsonl"
    if out.exists():
        return out
    model, cfg = costs.load_world_model(dyn_run, device)
    d = data.Episodes(cfg["dataset"])
    e = envs.get(env)
    gs = goal_set(env, goals, seed)
    gs = smoke.pick(gs, gs[:2])
    t0 = time.time()
    res = plan.run_episodes(model, e, [g[2] for g in gs], [g[3] for g in gs], [g[4] for g in gs], e.BUDGET,
                            d.mean, d.std, plan.CEM(samples=300, iterations=iterations, horizon=5),
                            costs.temporal_cost(costs.load_temporal(head_run, device)), device=device,
                            seed=pilot.CEM_SEED[env], context=2)
    rows = [{"env": env, "seed": seed, "label": label, "goals": goals, "goal_index": i, "unit": g[0],
             "stratum": g[6], "success": r["success"], "steps": r["steps"]} for i, (g, r) in enumerate(zip(gs, res))]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = np.array([r["success"] for r in rows])
    summary = {"op": "plan", "env": env, "seed": seed, "label": label, "dyn_run": dyn_run, "head": head_run,
               "goals": goals, "n": len(s), "success": int(s.sum()), "rate": float(s.mean()),
               "seconds": time.time() - t0}
    with open(OUT / "summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)
    return out


def resolve(env, seed, cell):
    """Pilot cell label -> (dynamics run, cost head)."""
    c = pilot.parse_cell(cell) if "," in cell or cell.startswith("J") else tuple(
        int(x[1:]) for x in cell.split("_"))
    if c[0] == "J":
        return pilot.enc(env, c[1], seed), pilot.cst(env, c[1], c[1], seed)
    return pilot.dyn(env, c[0], c[1], seed), pilot.cst(env, c[0], c[2], seed)


# ------------------------------------------------------------ swaps


def swap_cell(env, seed, cell, arms="LL,TL,LP,TP", goals="val", only=None, limit=0, iterations=pilot.ITERATIONS,
              device="mps", tag=""):
    """Component swaps on a pilot cell (planner as in the pilot: 300/10/30, horizon 5, context 2).
    only: 'failed' restricts to goals the cell failed in the pilot, 'all' or None uses all goals."""
    from icml27.diversity import cost as costs
    from icml27.diversity import data, envs, swap

    dyn_run, head_run = resolve(env, seed, cell)
    model, cfg = costs.load_world_model(dyn_run, device)
    ds = data.Episodes(cfg["dataset"])
    e = envs.get(env)
    gs = goal_set(env, goals, seed)
    idx = list(range(len(gs)))
    if only == "failed":
        pilot_rows = load_cell(env, seed, cell)
        idx = [i for i in idx if not pilot_rows[i]["success"]]
    if limit:
        idx = idx[:limit]
    head = costs.load_temporal(head_run, device)
    probe = None
    if "P" in arms.replace("TP", ""):
        mu, w, r2 = swap.fit_probe(model, cfg["dataset"], env, device)
        probe = (mu, w)
    else:
        r2 = None
    out_all = {}
    for arm in arms.split(","):
        out = OUT / env / f"swap_{cell}_s{seed}_{goals}{tag}_{arm}.jsonl"
        if out.exists():
            out_all[arm] = out
            continue
        t0 = time.time()
        res = []
        by_unit = {}
        for i in idx:
            by_unit.setdefault(gs[i][0], []).append(i)
        for u, ids in by_unit.items():
            pairs = [(gs[i][3], gs[i][4]) for i in ids]
            r = swap.run_arm(arm, model, e, gs[ids[0]][2], pairs, e.BUDGET, ds, head,
                             probe if "P" in arm else None, device, pilot.CEM_SEED[env] + u,
                             iterations=iterations)
            res += [{"goal_index": i, "unit": u, "success": x["success"], "steps": x["steps"]} for i, x in zip(ids, r)]
        res.sort(key=lambda r: r["goal_index"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(r) for r in res) + "\n")
        s = np.array([r["success"] for r in res])
        summary = {"op": "swap", "env": env, "seed": seed, "cell": cell, "arm": arm, "goals": goals, "only": only,
                   "n": len(s), "success": int(s.sum()), "rate": float(s.mean()) if len(s) else None,
                   "probe_r2": r2, "iterations": iterations, "seconds": time.time() - t0, "tag": tag}
        with open(OUT / "summary.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        print(json.dumps(summary), flush=True)
        out_all[arm] = out
    return out_all


# ------------------------------------------------------------ longer training


def longenc(env, k, seed, factor=3):
    """Encoder K trained factor x longer (same data, same schedule shape), its cost head C_K,
    then J_K planning on the validation goals and on the training-unit goals."""
    from icml27.diversity.cost import fit_temporal
    from icml27.diversity.train import train

    name = f"{pilot.enc(env, k, seed)}_x{factor}"
    head = f"{pilot.cst(env, k, k, seed)}_x{factor}"
    train(name, pools.dataset_name(env, seed, k), pilot.STEPS * factor, seed=seed)
    fit_temporal(head, name, pools.dataset_name(env, seed, k), seed=seed, **pilot.COST)
    plan_eval(env, seed, name, head, f"J{k}x{factor}", "val")
    plan_eval(env, seed, name, head, f"J{k}x{factor}", "tr64" if k == 64 else ("tr1" if k == 1 else "tr64"))


# ------------------------------------------------------------ encoder content


@torch.no_grad()
def encoder_content(env, seeds=(0, 1), device="cpu"):
    """Per pilot encoder: share of latent variance that is within an episode (moves with the
    agent/object) versus between episodes, and a ridge probe of the state on held-out
    layouts (fit on half the probe episodes, scored on the other half, by layout)."""
    from icml27.diversity import cost as costs
    from icml27.diversity import data, swap

    res = []
    for s in seeds:
        for k in (1, 8, 64):
            run = pilot.enc(env, k, s)
            if not (pilot_runs() / run / "final.pt").exists():
                continue
            model, _ = costs.load_world_model(run, device)
            for probe in ("val", f"tr1_s{s}"):
                pr = data.Episodes(probe_dataset(env, probe))
                n = pr.meta["episodes"]
                z = costs.encode_episodes(model, pr, range(n), device).double().numpy()  # (n, T, D)
                total = ((z - z.reshape(-1, z.shape[-1]).mean(0)) ** 2).sum(-1).mean()
                within = ((z - z.mean(1, keepdims=True)) ** 2).sum(-1).mean()
                y = swap.state_features(env, np.asarray(pr.states))
                units = pr.units
                tr = np.isin(units, np.unique(units)[::2]) if len(np.unique(units)) > 1 else np.arange(n) % 2 == 0
                x = z.reshape(n, -1, z.shape[-1])
                xa, ya = x[tr].reshape(-1, x.shape[-1]), y[tr].reshape(-1, y.shape[-1])
                xb, yb = x[~tr].reshape(-1, x.shape[-1]), y[~tr].reshape(-1, y.shape[-1])
                mu = xa.mean(0)
                A = np.c_[xa - mu, np.ones(len(xa))]
                w = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ ya)
                pred = np.c_[xb - mu, np.ones(len(xb))] @ w
                r2 = 1 - ((pred - yb) ** 2).sum(0) / ((yb - yb.mean(0)) ** 2).sum(0)
                r = {"env": env, "seed": s, "k": k, "probe": probe, "latent_var": float(total),
                     "within_episode_share": float(within / max(total, 1e-12)), "state_probe_r2": r2.tolist()}
                print(json.dumps(r), flush=True)
                res.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"encoder_content_{env}.json").write_text(json.dumps(res, indent=1))
    return res


def random_floor(env, goals="val", seed=None, repeats=4, rng_seed=0):
    """Random-action success (uniform actions in [-1, 1] for the budget) on a goal set: the
    floor named in the pilot protocol. `repeats` independent action draws per goal."""
    from icml27.diversity import envs

    e = envs.get(env)
    gs = goal_set(env, goals, seed)
    rng = np.random.default_rng(rng_seed)
    rows = []
    for i, g in enumerate(gs):
        hits = 0
        for _ in range(repeats):
            st = np.asarray(g[3], np.float64)
            for t in range(e.BUDGET):
                st = e.step(g[2], st, rng.uniform(-1, 1, e.ACTION_DIM))
                if e.success(st, g[4], g[2]):
                    hits += 1
                    break
        rows.append({"goal_index": i, "unit": g[0], "rate": hits / repeats})
    per_unit = [np.mean([r["rate"] for r in rows if r["unit"] == u]) for u in sorted({r["unit"] for r in rows})]
    out = {"op": "random_floor", "env": env, "goals": goals, "seed": seed, "n": len(rows), "repeats": repeats,
           "rate": float(np.mean(per_unit))}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out), flush=True)
    return out


# ------------------------------------------------------------ repaired loss (docs/ICML_DIVERSITY_E2_REPAIR.md)

REPAIR = {"tv1": dict(time_var=1.0, time_margin=0.5), "tv3": dict(time_var=3.0, time_margin=0.5),
          "tv3idm": dict(time_var=3.0, time_margin=0.5, idm=1.0)}
MIX = "p5"  # narrow dynamics data with 5% of episodes replaced by episodes from training layouts 24..63


def r_enc(e, k, s, tag):
    return f"{e}_enc_K{k}_s{s}_{tag}"


def r_dyn(e, ke, kd, s, tag):
    return f"{e}_dyn_E{ke}{tag}_D{kd}_s{s}"


def r_cst(e, ke, kc, s, tag):
    return f"{e}_cost_E{ke}{tag}_C{kc}_s{s}"


MIX_LAYOUTS = range(24, 64)  # remedy layouts: training layouts 24..63 only (never layout 0..7, the narrow
# set, nor 8..23, which serve as the tr64 evaluation goals/probes); fixed before any remedy run
EPISODES_MIX = 500


def mix_dataset(e, s, k=1):
    """Narrow dynamics data with 5% diverse episodes REPLACING narrow ones: the K-layout narrow
    set gets 9,500 episodes (split evenly over its K layouts as in D_K) and 500 go to training
    layouts 24..63 of replicate s (12 or 13 each). Total 10,000 episodes, as for every D_K."""
    from icml27.diversity import data

    tr = pools.splits(e)[f"train_s{s}"]
    total, n_mix = smoke.pick(pools.EPISODES, 200), smoke.pick(EPISODES_MIX, 40)
    narrow = total - n_mix
    nper = [narrow // k + (i < narrow % k) for i in range(k)]
    m = len(MIX_LAYOUTS)
    mper = [n_mix // m + (i < n_mix % m) for i in range(m)]
    specs = [(tr[i][1].to_dict(), n) for i, n in enumerate(nper)] + \
            [(tr[j][1].to_dict(), n) for j, n in zip(MIX_LAYOUTS, mper)]
    assert sum(n for _, n in specs) == total
    name = f"{e}_K{k}{MIX}_s{s}"
    data.build(name, e, specs, seed=pools.BASE[e] + 950 + 10 * s + k, size=64)
    return name


def dataset_for(e, s, k):
    k = str(k)
    if k.endswith(MIX):
        return mix_dataset(e, s, int(k[: -len(MIX)]))
    return pools.dataset_name(e, s, int(k))


def r_train_encoder(e, k, s, tag):
    """The repaired encoder exactly as r_chain trains it (same run name, data, steps, seed, loss)."""
    from icml27.diversity.train import train

    return train(r_enc(e, k, s, tag), pools.dataset_name(e, s, k), pilot.STEPS, seed=s, **REPAIR[tag])


def r_chain(e, s, tag, cells, goalsets=("val",)):
    """Train what the cells need on the repaired encoders, then plan each cell on each goal set.
    cells: iterable of (ke, kd, kc); kd may be '1p5' (the 5%-mix dynamics data)."""
    from icml27.diversity.cost import fit_temporal
    from icml27.diversity.train import train

    for ke in sorted({c[0] for c in cells}):
        r_train_encoder(e, ke, s, tag)
    for ke, kd in sorted({(c[0], str(c[1])) for c in cells}):
        train(r_dyn(e, ke, kd, s, tag), dataset_for(e, s, kd), pilot.STEPS, seed=s, frozen_encoder=r_enc(e, ke, s, tag))
    for ke, kc in sorted({(c[0], c[2]) for c in cells}):
        fit_temporal(r_cst(e, ke, kc, s, tag), r_enc(e, ke, s, tag), pools.dataset_name(e, s, kc), seed=s, **pilot.COST)
    for c in cells:
        for g in goalsets:
            plan_eval(e, s, r_dyn(e, c[0], str(c[1]), s, tag), r_cst(e, c[0], c[2], s, tag),
                      f"R{tag}_E{c[0]}_D{c[1]}_C{c[2]}", g)


def content_runs(env, runs, probes=("val", "tr1_s0"), device="cpu"):
    """encoder_content for arbitrary encoder runs (replicate 0 probe sets)."""
    from icml27.diversity import cost as costs
    from icml27.diversity import data, swap

    res = []
    for run in runs:
        model, _ = costs.load_world_model(run, device)
        for probe in probes:
            pr = data.Episodes(probe_dataset(env, probe))
            n = pr.meta["episodes"]
            z = costs.encode_episodes(model, pr, range(n), device).double().numpy()
            total = ((z - z.reshape(-1, z.shape[-1]).mean(0)) ** 2).sum(-1).mean()
            within = ((z - z.mean(1, keepdims=True)) ** 2).sum(-1).mean()
            y = swap.state_features(env, np.asarray(pr.states))
            u = pr.units
            tr = np.isin(u, np.unique(u)[::2]) if len(np.unique(u)) > 1 else np.arange(n) % 2 == 0
            xa, ya = z[tr].reshape(-1, z.shape[-1]), y[tr].reshape(-1, y.shape[-1])
            xb, yb = z[~tr].reshape(-1, z.shape[-1]), y[~tr].reshape(-1, y.shape[-1])
            mu = xa.mean(0)
            A = np.c_[xa - mu, np.ones(len(xa))]
            w = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ ya)
            pred = np.c_[xb - mu, np.ones(len(xb))] @ w
            r2 = 1 - ((pred - yb) ** 2).sum(0) / ((yb - yb.mean(0)) ** 2).sum(0)
            r = {"env": env, "run": run, "probe": probe, "latent_var": float(total),
                 "within_episode_share": float(within / max(total, 1e-12)), "state_probe_r2": r2.tolist()}
            print(json.dumps(r), flush=True)
            res.append(r)
    with open(OUT / "content_summary.jsonl", "a") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    return res


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("op", choices=("paired", "probe", "dynerr", "plan", "swap", "longenc", "rchain", "renc"))
    p.add_argument("--rtag", default="tv1")
    p.add_argument("--cells", default="")
    p.add_argument("--goalsets", default="val")
    p.add_argument("--env", default="e3b")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--a")
    p.add_argument("--b")
    p.add_argument("--cell")
    p.add_argument("--goals", default="val")
    p.add_argument("--arms", default="LL,TL,LP,TP")
    p.add_argument("--only")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--probes")
    p.add_argument("--device", default="mps")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    seeds = tuple(int(x) for x in a.seeds.split(","))
    if a.op == "paired":
        print(json.dumps(paired(a.env, a.a, a.b, seeds), indent=1))
    elif a.op == "probe":
        for name in (a.probes or "val,tr1_s0,tr1_s1,tr64_s0,tr64_s1").split(","):
            print(probe_dataset(a.env, name))
    elif a.op == "dynerr":
        print(dynerr_grid(a.env, seeds, a.probes.split(",") if a.probes else None, a.device))
    elif a.op == "plan":
        dr, hr = resolve(a.env, a.seed, a.cell)
        plan_eval(a.env, a.seed, dr, hr, a.cell, a.goals, a.device)
    elif a.op == "swap":
        swap_cell(a.env, a.seed, a.cell, a.arms, a.goals, a.only, a.limit, device=a.device, tag=a.tag)
    elif a.op == "renc":
        r_train_encoder(a.env, a.k, a.seed, a.rtag)
    elif a.op == "rchain":
        cells = [tuple(int(x) if x.isdigit() else x for x in c.split(",")) for c in a.cells.split(";")]
        r_chain(a.env, a.seed, a.rtag, cells, tuple(a.goalsets.split(",")))
    else:
        longenc(a.env, a.k, a.seed)

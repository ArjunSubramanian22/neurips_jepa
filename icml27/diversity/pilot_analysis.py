"""Stage 2 pilot analysis: cell success, component contrasts, hierarchical paired
bootstrap, variance components, power analysis and the G1 rule
(docs/ICML_DIVERSITY_PILOT_PROTOCOL.md).

Input rows (one per goal): env, seed, cell (label), unit (int), goal (int, index in
the shared goal list), success (bool). Cells of one environment share goal indices.

    python3.13 -m icml27.diversity.pilot_analysis            # real pilot rows
    python3.13 -m icml27.diversity.pilot_analysis --synthetic # self-test with known effects
"""

import json
from pathlib import Path

import numpy as np

FLOOR, CEIL, MID = "E1_D1_C1", "E64_D64_C64", "E8_D8_C8"
UP = {"E": "E64_D1_C1", "D": "E1_D64_C1", "C": "E1_D1_C64"}
DOWN = {"E": "E1_D64_C64", "D": "E64_D1_C64", "C": "E64_D64_C1"}
CELLS = [FLOOR, CEIL, MID, *UP.values(), *DOWN.values()]
OUT = Path("reports/icml27/diversity/pilot")


def tensor(rows, env):
    """success[seed, cell, unit, slot] with mask; goals grouped by unit in a fixed order."""
    rows = [r for r in rows if r["env"] == env]
    seeds = sorted({r["seed"] for r in rows})
    units = sorted({r["unit"] for r in rows})
    goals_by_unit = {u: sorted({r["goal"] for r in rows if r["unit"] == u}) for u in units}
    slots = max(len(g) for g in goals_by_unit.values())
    x = np.full((len(seeds), len(CELLS), len(units), slots), np.nan)
    for r in rows:
        if r["cell"] not in CELLS:
            continue
        u = units.index(r["unit"])
        x[seeds.index(r["seed"]), CELLS.index(r["cell"]), u, goals_by_unit[r["unit"]].index(r["goal"])] = r["success"]
    mask = ~np.isnan(x[0, 0])  # (unit, slot): goals that exist
    return x, mask, seeds, units


def cell_means(x, mask, seed_idx=None, unit_idx=None, goal_idx=None):
    """Mean over goals within unit, then units, then seeds. Index arrays resample (paired)."""
    s = x if seed_idx is None else x[seed_idx]
    m = mask
    if unit_idx is not None:
        s, m = s[:, :, unit_idx], m[unit_idx]
    if goal_idx is not None:  # goal_idx: (units, slots) indices into valid slots per unit
        s = np.take_along_axis(s, goal_idx[None, None], axis=3)
        m = np.ones_like(goal_idx, bool)
    per_unit = np.where(m[None, None], s, 0).sum(-1) / m.sum(-1)[None, None]
    return per_unit.mean(-1)  # (seeds, cells)


def contrasts(sc):
    """sc: (..., cells) success -> dict of contrasts (...)."""
    c = {n: sc[..., i] for i, n in enumerate(CELLS)}
    out = {"range": c[CEIL] - c[FLOOR]}
    for k in "EDC":
        out[f"up_{k}"] = c[UP[k]] - c[FLOOR]
        out[f"down_{k}"] = c[CEIL] - c[DOWN[k]]
        out[f"eff_{k}"] = (out[f"up_{k}"] + out[f"down_{k}"]) / 2
    return out


def bootstrap(x, mask, draws=10000, seed=0):
    rng = np.random.default_rng(seed)
    n_seed, _, n_unit, _ = x.shape
    valid = [np.flatnonzero(mask[u]) for u in range(n_unit)]
    slots = max(len(v) for v in valid)
    res = {}
    for b in range(draws):
        si = rng.integers(n_seed, size=n_seed)
        ui = rng.integers(n_unit, size=n_unit)
        gi = np.stack([np.r_[valid[u][rng.integers(len(valid[u]), size=len(valid[u]))],
                             np.full(slots - len(valid[u]), -1)] for u in ui])
        sub = x[si][:, :, ui]
        gmask = gi >= 0
        g = np.where(gmask, gi, 0)
        vals = np.take_along_axis(sub, g[None, None], axis=3)
        per_unit = np.where(gmask[None, None], vals, 0).sum(-1) / gmask.sum(-1)[None, None]
        sc = per_unit.mean(-1).mean(0)
        for k, v in contrasts(sc).items():
            res.setdefault(k, []).append(v)
        for i, n in enumerate(CELLS):
            res.setdefault(n, []).append(sc[i])
    return {k: np.array(v) for k, v in res.items()}


def variance_components(x, mask, a, b):
    """Method-of-moments components of a paired contrast cellA - cellB (or a pair-average
    for component effects: a, b are lists of (sign, cell) terms)."""
    d = sum(sg * x[:, CELLS.index(c)] for sg, c in a)  # (seed, unit, slot)
    n_seed, n_unit = d.shape[:2]
    g_counts = mask.sum(-1)
    unit_mean = np.where(mask[None], d, 0).sum(-1) / g_counts[None]
    within = np.array([[np.var(d[r, u, mask[u]], ddof=1) if g_counts[u] > 1 else 0.0 for u in range(n_unit)]
                       for r in range(n_seed)])
    g_bar = float(g_counts.mean())
    s_g = float(within.mean())
    s_u = max(0.0, float(np.var(unit_mean, axis=1, ddof=1).mean()) - s_g / g_bar)
    seed_mean = unit_mean.mean(1)
    s_r = max(0.0, float(np.var(seed_mean, ddof=1)) - (s_u / n_unit + s_g / (n_unit * g_bar))) if n_seed > 1 else 0.0
    return {"goal": s_g, "unit": s_u, "replicate": s_r, "goals_per_unit": g_bar}


def effect_terms(k):
    return [(0.5, UP[k]), (-0.5, FLOOR), (0.5, CEIL), (-0.5, DOWN[k])]


def power(vc, replicates, units, goals, delta=0.07, alpha=0.05 / 3, sims=20000, seed=0):
    """Simulated power for a component effect of `delta` with the given design.

    The estimate's variance has three nested terms (replicate, unit, goal). Each
    simulated study estimates every term with chi-square noise on its own degrees of
    freedom, and the test uses a Satterthwaite t reference."""
    from scipy.stats import t as tdist

    rng = np.random.default_rng(seed)
    terms = [(vc["replicate"] / replicates, replicates - 1),
             (vc["unit"] / (replicates * units), replicates * (units - 1)),
             (vc["goal"] / (replicates * units * goals), replicates * units * (goals - 1))]
    se = float(np.sqrt(sum(v for v, _ in terms)))
    est = delta + rng.normal(0, se, sims)
    var_hat = sum(v * rng.chisquare(max(df, 1), sims) / max(df, 1) for v, df in terms)
    df_eff = var_hat**2 / sum((v * rng.chisquare(max(df, 1), sims) / max(df, 1))**2 / max(df, 1) + 1e-30
                              for v, df in terms)
    crit = tdist.ppf(1 - alpha / 2, np.maximum(df_eff, 1))
    return float(np.mean(np.abs(est) / np.sqrt(var_hat) > crit)), se


def design_search(vc, max_r=8, units=(16, 32, 64), goals=(6, 12)):
    out = []
    for r in range(2, max_r + 1):
        for u in units:
            for g in goals:
                p, se = power(vc, r, u, g)
                out.append({"replicates": r, "units": u, "goals": g, "power": round(p, 3), "se": round(se, 4)})
    return out


def analyse(rows, envs, draws=10000):
    report = {}
    for env in envs:
        x, mask, seeds, units = tensor(rows, env)
        if np.isnan(x[:, :, mask]).any():
            report[env] = {"status": "incomplete", "missing": int(np.isnan(x[:, :, mask]).sum())}
            continue
        per_seed = cell_means(x, mask)
        point = contrasts(per_seed.mean(0))
        by_seed = contrasts(per_seed)
        bs = bootstrap(x, mask, draws)
        ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
        vcs = {k: variance_components(x, mask, effect_terms(k), None) for k in "EDC"}
        worst = max(vcs.values(), key=lambda v: v["replicate"] + v["unit"] + v["goal"])
        report[env] = {
            "seeds": seeds, "units": len(units), "goals": int(mask.sum()),
            "cells": {n: float(per_seed.mean(0)[i]) for i, n in enumerate(CELLS)},
            "cells_by_seed": {n: per_seed[:, i].tolist() for i, n in enumerate(CELLS)},
            "contrasts": {k: float(v) for k, v in point.items()},
            "contrasts_by_seed": {k: v.tolist() for k, v in by_seed.items()},
            "ci95": ci, "variance_components": vcs,
            "power_designs": design_search(worst),
        }
    return report


def g1(report, forecast_hours=None, budget_hours=300):
    envs = [e for e, r in report.items() if r.get("status") != "incomplete"]
    c1 = [e for e in envs if report[e]["contrasts"]["range"] >= 0.15]
    big = {}
    for e in envs:
        for k in "EDC":
            v, bys = report[e]["contrasts"][f"eff_{k}"], report[e]["contrasts_by_seed"][f"eff_{k}"]
            if v >= 0.10 and all(np.sign(s) == np.sign(v) for s in bys):
                big.setdefault(k, []).append(e)
    c2 = any(len(v) >= 2 for v in big.values())
    spread = [e for e in envs if max(report[e]["contrasts"][f"eff_{k}"] for k in "EDC")
              - min(report[e]["contrasts"][f"eff_{k}"] for k in "EDC") >= 0.07]
    c3 = len(spread) >= 2
    c4 = None if forecast_hours is None else forecast_hours <= budget_hours
    if not c1:
        decision = "STOP"
    elif len(c1) >= 2 and c2 and c3 and c4 is not False:
        decision = "GO" if c4 else "GO pending forecast"
    else:
        decision = "PIVOT"
    return {"criterion1_envs": c1, "criterion2_components": big, "criterion3_envs": spread,
            "criterion4": c4, "decision": decision}


def synthetic(seed=0, effects=None):
    """Rows with known cell probabilities: logit-free additive model in probability."""
    effects = effects or {"E": 0.20, "D": 0.02, "C": 0.08}
    rng = np.random.default_rng(seed)
    base = 0.30
    rows = []
    for env in ("s1", "s2"):
        unit_dev = rng.normal(0, 0.08, 16)
        for s in (0, 1):
            rep_dev = rng.normal(0, 0.02)
            for cell in CELLS:
                ke, kd, kc = (int(t[1:]) for t in cell.split("_"))
                p = base + sum(effects[k] * (np.log(kx) / np.log(64)) for k, kx in zip("EDC", (ke, kd, kc)))
                for u in range(16):
                    for g in range(6):
                        pr = float(np.clip(p + unit_dev[u] + rep_dev, 0.01, 0.99))
                        rows.append({"env": env, "seed": s, "cell": cell, "unit": u, "goal": u * 6 + g,
                                     "success": bool(rng.random() < pr)})
    return rows, effects


def load_rows():
    rows = []
    for f in sorted(OUT.glob("*/*.jsonl")):
        if f.name == "summary.jsonl":
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows.append({"env": r["env"], "seed": r["seed"], "cell": r["cell"], "unit": r["unit"],
                         "goal": r["goal_index"], "success": r["success"]})
    return rows


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--forecast-hours", type=float, default=None)
    a = p.parse_args()
    if a.synthetic:
        rows, eff = synthetic()
        rep = analyse(rows, ["s1", "s2"], draws=a.draws)
        for env, r in rep.items():
            print(env, "true", eff, "est", {k: round(r["contrasts"][f"eff_{k}"], 3) for k in "EDC"},
                  "ci", {k: [round(x, 3) for x in r["ci95"][f"eff_{k}"]] for k in "EDC"})
            print("  range", round(r["contrasts"]["range"], 3), "vc(E)",
                  {k: round(v, 5) for k, v in r["variance_components"]["E"].items()})
            print("  power (R, U, G) -> p:", [(d["replicates"], d["units"], d["goals"], d["power"])
                                            for d in r["power_designs"] if d["units"] == 16 and d["goals"] == 6])
        print("G1:", g1(rep, forecast_hours=200))
    else:
        rows = load_rows()
        envs = sorted({r["env"] for r in rows})
        rep = analyse(rows, envs, draws=a.draws)
        rep["G1"] = g1({e: rep[e] for e in envs}, a.forecast_hours)
        (OUT / "analysis.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep["G1"], indent=1))
